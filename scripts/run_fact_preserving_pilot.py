#!/usr/bin/env python3
"""
Fact-preserving pipeline ablation.

Arms (no gold in any generation prompt):
  A raw                       : informal → EER
  B naive_rewrite             : informal → strict prose rewrite → EER
  C fact_rewrite              : informal → inventory → rewrite → EER
  D fact_audit_rewrite        : informal → inventory → audit → rewrite → EER
  F fact_direct               : informal → inventory → (audit) → EER (skip rewrite)
  G semi_structured           : inventory → schema-aligned text → EER
  I factcheck_rewrite         : inventory → semi-structured → re-extract → repair → EER
  E fact_audit_rewrite_refine : D + procedural verify-then-refine

Text cohorts:
  noise_t1      : human_ablation/T1_indirection on DEFAULT_IDS (legacy pilot)
  case_studies  : verbatim real-world published requirements (human-authored)
  layman        : instructional + web human (layperson) paraphrases
  both          : case_studies + layman  (≥50 by default = all available)

Usage::
    cd Research/Codes
    # Full scale (≥50): real-world published + educational layperson texts
    python3 -u run_fact_preserving_pilot.py \\
        --cohort both --arms A,F,G,I --tag scale_afgi_cs_layman --limit 0

    # Case studies only (n=54)
    python3 -u run_fact_preserving_pilot.py --cohort case_studies --arms A,F --limit 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.eval_methods.triple_extraction import score_triple_extraction
from eer.fact_preserving_pipeline import (
    audit_inventory,
    extract_inventory,
    run_arm_fact_audit_rewrite_refine,
    run_arm_fact_direct,
    run_arm_fact_rewrite,
    run_arm_factcheck_rewrite,
    run_arm_naive_rewrite,
    run_arm_raw,
    run_arm_semi_structured,
)
from eer.facts import extract_facts, _match_facts
from eer.semantic_match import match_facts_semantic

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
TEXT_ABLATION = RESEARCH / "Dataset" / "texts" / "human_ablation"
HUMAN_TEXT = RESEARCH / "Dataset" / "texts" / "human"
OUT_ROOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"

DEFAULT_IDS = [
    "internet-2",
    "internet-12",
    "internet-14",
    "internet-27",
    "internet-33",
    "internet-37",
    "internet-38",
    "internet-41",
    "books-elmasri_14",
    "books-elmasri_16",
    "books-elmasri_17",
    "books-elmasri_18",
]

ARM_NAMES = {
    "A": "raw",
    "B": "naive_rewrite",
    "C": "fact_rewrite",
    "D": "fact_audit_rewrite",
    "F": "fact_direct",
    "G": "semi_structured",
    "I": "factcheck_rewrite",
    "E": "fact_audit_rewrite_refine",
}

# Arms that share one inventory backbone per (record, condition).
SHARED_INV_ARMS = {"F", "G", "I", "C", "D"}


def soft_fact_f1(gold, pred) -> float:
    g = extract_facts(gold)
    p = extract_facts(pred)
    sem = match_facts_semantic(p, g)
    n_g, n_p = len(g), len(p)
    sp = sem.n_matched / n_p if n_p else 0.0
    sr = sem.n_matched / n_g if n_g else 0.0
    return (2 * sp * sr / (sp + sr)) if (sp + sr) else 0.0


def exact_fact_f1(gold, pred) -> float:
    g = extract_facts(gold)
    p = extract_facts(pred)
    m, _, _ = _match_facts(p, g)
    n_g, n_p = len(g), len(p)
    ep = len(m) / n_p if n_p else 0.0
    er = len(m) / n_g if n_g else 0.0
    return (2 * ep * er / (ep + er)) if (ep + er) else 0.0


def score_prediction(gold, text: str, pred_graph) -> Dict[str, float]:
    dec = score_decomposed(gold, pred_graph)
    proc = score_procedural_application(pred_graph, gold)
    soft_txt = score_triple_extraction(gold, text, mode="soft")
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
        "soft_fact_f1": soft_fact_f1(gold, pred_graph),
        "exact_fact_f1": exact_fact_f1(gold, pred_graph),
        "text_soft_recall": float(soft_txt.get("core_triple_recall_soft") or 0.0),
    }


def enrich_soft_pr(gold, pred_graph, scores: Dict[str, float]) -> Dict[str, float]:
    g = extract_facts(gold)
    p = extract_facts(pred_graph)
    sem = match_facts_semantic(p, g)
    scores["n_gold_facts"] = float(len(g))
    scores["n_pred_facts"] = float(len(p))
    scores["soft_precision"] = float(sem.n_matched / len(p)) if p else 0.0
    scores["soft_recall"] = float(sem.n_matched / len(g)) if g else 0.0
    return scores


def mean_dict(rows: List[Dict[str, float]], keys: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        xs = [r[k] for r in rows if k in r and isinstance(r[k], (int, float))]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    out["n"] = float(len(rows))
    return out


def load_human_text(record, rid: str, source: str) -> Optional[str]:
    """Load layman/human channel text for a record."""
    t = record.load_text(variant="human")
    if t and t.strip():
        return t.strip()
    p = HUMAN_TEXT / source / f"{rid}.txt"
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    # Case study / books / internet nested layouts already tried; last fallbacks:
    for sub in ("case_studies", "books", "internet", "benchmark"):
        p2 = HUMAN_TEXT / sub / f"{rid}.txt"
        if p2.exists():
            return p2.read_text(encoding="utf-8").strip()
    return None


def resolve_jobs(
    cohort: str,
    ids: Optional[List[str]],
    conditions: List[str],
    limit: int,
    records: Dict[str, Any],
) -> List[Tuple[str, str, str, str]]:
    """
    Return list of (rid, condition_label, source_text, cohort_tag).

    condition_label is used as the cell folder/key (noise condition or channel label).
    """
    jobs: List[Tuple[str, str, str, str]] = []

    if cohort == "noise_t1":
        pick = list(ids or DEFAULT_IDS)
        if limit > 0:
            pick = pick[:limit]
        for cond in conditions:
            for rid in pick:
                sp = TEXT_ABLATION / cond / f"{rid}.txt"
                if not sp.exists():
                    print(f"  SKIP missing {sp}", flush=True)
                    continue
                jobs.append((rid, cond, sp.read_text(encoding="utf-8"), "noise_t1"))
        return jobs

    wanted_sources: List[str] = []
    if cohort in ("case_studies", "both"):
        wanted_sources.append("case_studies")
    if cohort in ("layman", "both"):
        wanted_sources.extend(["books", "internet"])
    if cohort in ("books", "internet", "case_studies"):
        wanted_sources = [cohort]

    # Stable order for resume
    ordered: List[Any] = []
    for src in wanted_sources:
        ordered.extend(sorted([r for r in records.values() if r.source == src], key=lambda r: r.id))
    if ids:
        idset = set(ids)
        ordered = [r for r in ordered if r.id in idset]
    if limit > 0:
        ordered = ordered[:limit]

    for r in ordered:
        text = load_human_text(r, r.id, r.source)
        if not text:
            print(f"  SKIP no human text for {r.id}", flush=True)
            continue
        # Condition label encodes channel so artifacts nest cleanly.
        cond = f"human_{r.source}"
        jobs.append((r.id, cond, text, r.source))
    return jobs


def run_one_arm(
    arm: str,
    source: str,
    gold,
    model: str,
    inventory: Optional[Dict[str, Any]] = None,
    audited_inventory: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute one arm and return scored result dict."""
    t0 = time.time()
    shared = dict(inventory=inventory, audited_inventory=audited_inventory)
    if arm == "A":
        res = run_arm_raw(source, model=model)
        text_for_score = source
    elif arm == "B":
        res = run_arm_naive_rewrite(source, gold, model=model)
        text_for_score = res.rewrite_text or source
    elif arm == "C":
        res = run_arm_fact_rewrite(source, model=model, audit=False, closed_loop=True)
        text_for_score = res.rewrite_text or source
    elif arm == "D":
        res = run_arm_fact_rewrite(source, model=model, audit=True, closed_loop=True)
        text_for_score = res.rewrite_text or source
    elif arm == "F":
        res = run_arm_fact_direct(source, model=model, audit=True, **shared)
        text_for_score = source
    elif arm == "G":
        res = run_arm_semi_structured(source, model=model, audit=True, **shared)
        text_for_score = res.rewrite_text or source
    elif arm == "I":
        res = run_arm_factcheck_rewrite(source, model=model, audit=True, **shared)
        text_for_score = res.rewrite_text or source
    elif arm == "E":
        res = run_arm_fact_audit_rewrite_refine(source, gold, model=model)
        text_for_score = res.rewrite_text or source
    else:
        raise ValueError(f"Unknown arm {arm}")

    if res.predicted_graph is None:
        raise RuntimeError(f"arm {arm} produced no graph")
    scores = score_prediction(gold, text_for_score, res.predicted_graph)
    enrich_soft_pr(gold, res.predicted_graph, scores)
    payload = res.to_dict()
    payload["scores"] = scores
    payload["elapsed_s"] = round(time.time() - t0, 1)
    payload["score_text_channel"] = (
        "rewrite" if arm in ("B", "C", "D", "E", "G", "I") and res.rewrite_text else "source"
    )
    return payload


def slim_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Index row for per_cell.json: scores + keys, drop bulky payloads."""
    keep = {
        "id",
        "condition",
        "cohort",
        "source",
        "arm_code",
        "arm",
        "ok",
        "error",
        "scores",
        "elapsed_s",
        "score_text_channel",
        "n_inventory_atoms",
        "notes",
        "rewrite_meta",
    }
    return {k: row[k] for k in keep if k in row}


def write_summary(
    out: Path,
    args: argparse.Namespace,
    jobs: List[Tuple[str, str, str, str]],
    arms: List[str],
    per_cell: List[dict],
) -> None:
    metrics = [
        "node_f1",
        "edge_f1",
        "procedural",
        "soft_fact_f1",
        "exact_fact_f1",
        "text_soft_recall",
        "soft_precision",
        "soft_recall",
        "n_pred_facts",
    ]
    job_keys = {(rid, cond) for rid, cond, _, _ in jobs}
    rid_to_cohort = {rid: cohort for rid, _, _, cohort in jobs}

    def filtered(arm: str, cohort: Optional[str] = None) -> List[Dict[str, float]]:
        rows = []
        for r in per_cell:
            if not r.get("ok"):
                continue
            if r.get("arm_code") != arm:
                continue
            if (r.get("id"), r.get("condition")) not in job_keys:
                continue
            if cohort is not None:
                c = r.get("cohort") or rid_to_cohort.get(r.get("id"))
                if cohort == "layman":
                    if c not in ("books", "internet", "layman"):
                        continue
                elif c != cohort:
                    continue
            rows.append(r["scores"])
        return rows

    cohorts_present = sorted({c for *_, c in jobs})
    summary: Dict[str, Any] = {
        "model": args.model,
        "tag": args.tag,
        "cohort": args.cohort,
        "n_jobs": len(jobs),
        "arms": {a: ARM_NAMES[a] for a in arms},
        "ids": sorted({rid for rid, *_ in jobs}),
        "conditions": sorted({cond for _, cond, *_ in jobs}),
        "overall": {"means": {}, "delta_vs_raw": {}, "n_cells_ok": {}},
        "by_cohort": {},
    }

    raw_means = None
    for a in arms:
        m = mean_dict(filtered(a), metrics)
        summary["overall"]["means"][ARM_NAMES[a]] = m
        summary["overall"]["n_cells_ok"][ARM_NAMES[a]] = int(m.get("n") or 0)
        if a == "A":
            raw_means = m
    if raw_means:
        for a in arms:
            if a == "A":
                continue
            name = ARM_NAMES[a]
            m = summary["overall"]["means"][name]
            summary["overall"]["delta_vs_raw"][name] = {
                k: round(m[k] - raw_means[k], 4) for k in metrics
            }

    # Cohort slices: case_studies, books, internet, and layman=books+internet
    for cohort_key in list(cohorts_present) + (["layman"] if any(
        c in cohorts_present for c in ("books", "internet")
    ) else []):
        block: Dict[str, Any] = {"means": {}, "delta_vs_raw": {}, "n_cells_ok": {}}
        raw_c = None
        for a in arms:
            m = mean_dict(filtered(a, cohort=cohort_key), metrics)
            block["means"][ARM_NAMES[a]] = m
            block["n_cells_ok"][ARM_NAMES[a]] = int(m.get("n") or 0)
            if a == "A":
                raw_c = m
        if raw_c and raw_c.get("n"):
            for a in arms:
                if a == "A":
                    continue
                name = ARM_NAMES[a]
                m = block["means"][name]
                if not m.get("n"):
                    continue
                block["delta_vs_raw"][name] = {
                    k: round(m[k] - raw_c[k], 4) for k in metrics
                }
        summary["by_cohort"][cohort_key] = block

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def table_block(title: str, means: dict, deltas: dict) -> List[str]:
        lines = [
            f"## {title}",
            "",
            "| Arm | n | Node | Edge | Proc | SoftF1 | SoftP | SoftR | n_pred | ExactF1 |",
            "|-----|--:|-----:|-----:|-----:|-------:|------:|------:|-------:|--------:|",
        ]
        for a in arms:
            name = ARM_NAMES[a]
            m = means.get(name) or {}
            lines.append(
                f"| {a} {name} | {int(m.get('n', 0))} | {m.get('node_f1', 0):.3f} | "
                f"{m.get('edge_f1', 0):.3f} | {m.get('procedural', 0):.3f} | "
                f"{m.get('soft_fact_f1', 0):.3f} | {m.get('soft_precision', 0):.3f} | "
                f"{m.get('soft_recall', 0):.3f} | {m.get('n_pred_facts', 0):.0f} | "
                f"{m.get('exact_fact_f1', 0):.3f} |"
            )
        if deltas:
            lines += ["", "### Δ vs raw (A)", "",
                      "| Arm | Δ node | Δ edge | Δ proc | Δ softF1 |",
                      "|-----|-------:|-------:|-------:|---------:|"]
            for a in arms:
                if a == "A":
                    continue
                name = ARM_NAMES[a]
                d = deltas.get(name) or {}
                lines.append(
                    f"| {a} {name} | {d.get('node_f1', 0):+.3f} | {d.get('edge_f1', 0):+.3f} | "
                    f"{d.get('procedural', 0):+.3f} | {d.get('soft_fact_f1', 0):+.3f} |"
                )
        lines.append("")
        return lines

    lines = [
        f"# Fact-preserving scale run (`{args.tag}`)",
        "",
        f"Model: `{args.model}`  ",
        f"Cohort: `{args.cohort}`  ",
        f"Jobs: {len(jobs)}  ",
        f"Arms: {', '.join(arms)}  ",
        "",
    ]
    lines += table_block(
        "Overall means",
        summary["overall"]["means"],
        summary["overall"]["delta_vs_raw"],
    )
    for ck, block in summary["by_cohort"].items():
        if not any((block["means"].get(ARM_NAMES[a]) or {}).get("n") for a in arms):
            continue
        lines += table_block(
            f"Cohort: {ck}",
            block["means"],
            block.get("delta_vs_raw") or {},
        )
    lines += [
        "## Arms",
        "",
        "- **A raw**: human/informal → EER",
        "- **F fact_direct**: inventory → EER",
        "- **G semi_structured**: inventory → schema-aligned text → EER",
        "- **I factcheck_rewrite**: inventory → text → self fact-check → EER",
        "",
        "No gold facts injected into generation prompts.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[ok] wrote {out / 'summary.json'}", flush=True)
    print((out / "summary.md").read_text(encoding="utf-8"), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="openai/gpt-5.5")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max records (0 = all). For noise_t1 default list, 0 uses full DEFAULT_IDS.",
    )
    ap.add_argument(
        "--cohort",
        default="noise_t1",
        choices=["noise_t1", "case_studies", "layman", "books", "internet", "both"],
        help="Text cohort. Internal keys: case_studies=real-world published; books/internet=educational (instructional/web); both = published + educational human texts.",
    )
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=["T1_indirection"],
        help="Only used for cohort=noise_t1",
    )
    ap.add_argument(
        "--arms",
        default="A,F,G,I",
        help="Comma-separated arms",
    )
    ap.add_argument("--tag", default="scale_afgi")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_NAMES:
            raise SystemExit(f"Unknown arm {a}; choose from {list(ARM_NAMES)}")

    out = OUT_ROOT / f"{args.tag}_{args.model.replace('/', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    cells_path = out / "per_cell.json"
    per_cell: List[dict] = []
    if cells_path.exists() and not args.force:
        per_cell = json.loads(cells_path.read_text(encoding="utf-8"))

    done = {(r["id"], r["condition"], r["arm_code"]) for r in per_cell if r.get("ok")}

    ds = UnifiedDataset.load()
    records = {r.id: r for r in ds.records}
    jobs = resolve_jobs(args.cohort, args.ids, args.conditions, args.limit, records)
    if not jobs:
        raise SystemExit("No jobs resolved — check cohort / texts.")

    print(
        f"[fact-preserve] model={args.model} cohort={args.cohort} "
        f"jobs={len(jobs)} arms={arms} tag={args.tag}",
        flush=True,
    )
    by_cohort: Dict[str, int] = defaultdict(int)
    for *_, c in jobs:
        by_cohort[c] += 1
    print(f"  by_cohort={dict(by_cohort)}", flush=True)

    # Group jobs so shared inventory is reused for F/G/I on same record.
    for job_i, (rid, cond, source, cohort) in enumerate(jobs, 1):
        if rid not in records:
            print(f"  SKIP unknown id {rid}", flush=True)
            continue
        gold = records[rid].to_graph()
        print(f"\n[{job_i}/{len(jobs)}] {cohort} {rid} ({cond})", flush=True)

        # Shared inventory backbone when any shared arm still needs work.
        inv = None
        audited = None
        need_shared = any(
            a in SHARED_INV_ARMS and (rid, cond, a) not in done for a in arms
        ) or args.force
        if need_shared and any(a in SHARED_INV_ARMS for a in arms):
            try:
                print("  inventory extract+audit ...", flush=True)
                t0 = time.time()
                inv = extract_inventory(source, model=args.model)
                audited = audit_inventory(source, inv, model=args.model)
                print(f"  inventory ready {time.time()-t0:.1f}s", flush=True)
            except Exception as exc:
                print(f"  inventory FAIL {exc}", flush=True)
                inv, audited = None, None

        for arm in arms:
            key = (rid, cond, arm)
            if key in done and not args.force:
                print(f"  arm={arm} SKIP", flush=True)
                continue
            print(f"  arm={ARM_NAMES[arm]} ...", flush=True)
            try:
                shared_kw = {}
                if arm in SHARED_INV_ARMS and inv is not None:
                    shared_kw = {"inventory": inv, "audited_inventory": audited}
                payload = run_one_arm(
                    arm, source, gold, args.model, **shared_kw
                )
                row = {
                    "id": rid,
                    "condition": cond,
                    "cohort": cohort,
                    "source": records[rid].source,
                    "arm_code": arm,
                    "arm": ARM_NAMES[arm],
                    "ok": True,
                    **payload,
                }
                print(
                    f"    → node={payload['scores']['node_f1']:.3f} "
                    f"edge={payload['scores']['edge_f1']:.3f} "
                    f"proc={payload['scores']['procedural']:.3f} "
                    f"softF1={payload['scores']['soft_fact_f1']:.3f} "
                    f"{payload['elapsed_s']}s",
                    flush=True,
                )
            except Exception as exc:
                row = {
                    "id": rid,
                    "condition": cond,
                    "cohort": cohort,
                    "source": records[rid].source,
                    "arm_code": arm,
                    "arm": ARM_NAMES[arm],
                    "ok": False,
                    "error": str(exc)[:500],
                }
                print(f"    → FAIL {exc}", flush=True)

            # Full cell artifact
            art = out / "cells" / cond / rid / f"{arm}_{ARM_NAMES[arm]}.json"
            art.parent.mkdir(parents=True, exist_ok=True)
            art.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")

            # Slim index
            per_cell = [
                r
                for r in per_cell
                if not (
                    r.get("id") == rid
                    and r.get("condition") == cond
                    and r.get("arm_code") == arm
                )
            ]
            per_cell.append(slim_row(row))
            cells_path.write_text(
                json.dumps(per_cell, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if row.get("ok"):
                done.add(key)

        # Checkpoint summary every 10 jobs
        if job_i % 10 == 0 or job_i == len(jobs):
            write_summary(out, args, jobs, arms, per_cell)

    write_summary(out, args, jobs, arms, per_cell)


if __name__ == "__main__":
    main()
