#!/usr/bin/env python3
"""
Canonicalization rewrite intervention for the register-tax axis.

Flow: noisy text → soft-gated technical rewrite → extract → compare vs
raw noisy extract and technical baseline.

Primary eval surfaces:
  - Noise-menu conditions T1–T6 (pilot n=12) — per-transform before/after
  - Paraphrase-v1 human hard cohort (GPT n=37) — comparable to §5.19

Usage::
    python3 run_canonicalize_rewrite.py --phase all --surface noise_pilot --model gpt
    python3 run_canonicalize_rewrite.py --phase all --surface paraphrase_v1 --model gpt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.canonicalize_text import REWRITE_METHODS, canonicalize_register
from eer.env_loader import load_dotenv
from eer.eval_methods.suite import DEFAULT_METHODS, EvalContext, run_all_methods
from eer.eval_methods.triple_extraction import score_triple_extraction
from eer.extractor import save_extractor_output
from eer.facts import extract_facts, _match_facts
from eer.pipeline import run_full_pipeline
from eer.semantic_match import match_facts_semantic

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT_ROOT = EVAL / "canonicalize_rewrite"
TEXT_ABLATION = RESEARCH / "Dataset" / "texts" / "human_ablation"
TEXT_CANON = RESEARCH / "Dataset" / "texts" / "canonicalized"
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"
COHORTS = EVAL / "tech_vs_human_paraphrase_v1" / "cohorts.json"
NOISE_PILOT_IDS = EVAL / "noise_menu_ablation" / "pilot_ids.json"

MODELS = {
    "gpt": {
        "model": "openai/gpt-5.5",
        "slug": "openai_gpt-5.3-chat",
        "tech_pipe": "openai_gpt-5.3-chat/all_ready_326",
    },
    "gemini": {
        "model": "google/gemini-3-flash-preview",
        "slug": "google_gemini-3-flash-preview",
        "tech_pipe": "google_gemini-3-flash-preview/all_ready_326",
    },
}

NOISE_CONDS = [
    "T1_indirection",
    "T2_distribution",
    "T3_implicitness",
    "T4_vocab",
    "T5_reordering",
    "T6_all",
]

CORE_METRICS = [
    ("decomposed_scoring", "node_f1"),
    ("decomposed_scoring", "edge_f1"),
    ("declarative_procedural", "procedural.procedural_accuracy"),
]


def dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def get_metric(methods: dict, method: str, key: str) -> Optional[float]:
    m = methods.get(method) or {}
    v = dig(m, key) if "." in key else m.get(key)
    return float(v) if isinstance(v, (int, float)) else None


def fact_scores(gold, pred) -> Dict[str, float]:
    g = extract_facts(gold)
    p = extract_facts(pred)
    exact_m, _, _ = _match_facts(p, g)
    sem = match_facts_semantic(p, g)
    n_g, n_p = len(g), len(p)
    ep = len(exact_m) / n_p if n_p else 0.0
    er = len(exact_m) / n_g if n_g else 0.0
    ef = (2 * ep * er / (ep + er)) if (ep + er) else 0.0
    sp = sem.n_matched / n_p if n_p else 0.0
    sr = sem.n_matched / n_g if n_g else 0.0
    sf = (2 * sp * sr / (sp + sr)) if (sp + sr) else 0.0
    return {"exact_f1": round(ef, 4), "soft_f1": round(sf, 4)}


def pilot_ids() -> List[str]:
    if NOISE_PILOT_IDS.exists():
        return list(json.loads(NOISE_PILOT_IDS.read_text(encoding="utf-8"))["ids"])
    data = json.loads(COHORTS.read_text(encoding="utf-8"))
    gpt = data["cohorts"]["gpt"]["ids"]
    books = sorted(i for i in gpt if i.startswith("books-"))[:4]
    internet = sorted(i for i in gpt if i.startswith("internet-"))[:8]
    return books + internet


def gpt_hard_ids() -> List[str]:
    return list(json.loads(COHORTS.read_text(encoding="utf-8"))["cohorts"]["gpt"]["ids"])


def source_text_path(surface: str, cond: str, rid: str) -> Path:
    if surface == "noise_pilot":
        return TEXT_ABLATION / cond / f"{rid}.txt"
    # paraphrase_v1 human channel
    # texts live under Dataset/texts/human/{books,internet}/
    src = "books" if rid.startswith("books-") else "internet"
    return RESEARCH / "Dataset" / "texts" / "human" / src / f"{rid}.txt"


def _arm_tag(no_gold: bool, method: str = "default") -> str:
    """Path / reporting tag for rewrite arms."""
    m = (method or "default").strip().lower()
    if m in ("strict", "twostep", "twostep_strict"):
        return f"nogold_{m}"
    return "nogold" if no_gold else "with_gold"


def rewritten_path(
    surface: str,
    cond: str,
    rid: str,
    no_gold: bool = False,
    method: str = "default",
) -> Path:
    """Canonicalized text path; each method/arm is isolated for fair compare."""
    m = (method or "default").strip().lower()
    if m in ("strict", "twostep", "twostep_strict"):
        return TEXT_CANON / surface / m / cond / f"{rid}.txt"
    if no_gold:
        return TEXT_CANON / surface / "nogold" / cond / f"{rid}.txt"
    return TEXT_CANON / surface / cond / f"{rid}.txt"


def raw_pipe_dir(slug: str, surface: str, cond: str) -> Path:
    """Existing noisy extracts when available; else dedicated raw extract dir."""
    if surface == "noise_pilot":
        return PIPE_ROOT / slug / f"noise_ablation_{cond}"
    return PIPE_ROOT / slug / "human_hard_paraphrase_v1"


def rewrite_pipe_dir(
    slug: str,
    surface: str,
    cond: str,
    no_gold: bool = False,
    method: str = "default",
) -> Path:
    """Pipeline outputs for rewritten extracts; separate dir per method/arm."""
    m = (method or "default").strip().lower()
    base = f"canon_rewrite_{surface}_{cond}"
    if m in ("strict", "twostep", "twostep_strict"):
        base = f"{base}_{m}"
    elif no_gold:
        base = f"{base}_nogold"
    return PIPE_ROOT / slug / base


def has_pipe(d: Path, rid: str) -> bool:
    p = d / rid / "pipeline.json"
    if not p.exists():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(data.get("canonical"))


def phase_rewrite(
    records,
    ids: List[str],
    surface: str,
    conditions: Sequence[str],
    model: str,
    force: bool,
    out: Path,
    no_gold: bool = False,
    method: str = "default",
) -> None:
    """Soft-gated technical rewrite of noisy sources."""
    idset = set(ids)
    subset = [r for r in records if r.id in idset]
    meta: List[dict] = []
    # Structured / two-step methods never inject gold.
    m = (method or "default").strip().lower()
    if m in ("strict", "twostep", "twostep_strict"):
        no_gold = True
    arm = _arm_tag(no_gold, method=m)
    print(
        f"[rewrite] surface={surface} arm={arm} method={m} "
        f"n={len(subset)}×{len(conditions)}",
        flush=True,
    )
    for cond in conditions:
        for i, rec in enumerate(subset, 1):
            src_p = source_text_path(surface, cond, rec.id)
            dst_p = rewritten_path(surface, cond, rec.id, no_gold=no_gold, method=m)
            if dst_p.exists() and not force:
                print(f"  [{cond}] [{i}/{len(subset)}] {rec.id} SKIP", flush=True)
                meta.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "skipped": True,
                        "arm": arm,
                        "method": m,
                    }
                )
                continue
            if not src_p.exists():
                print(f"  [{cond}] [{i}/{len(subset)}] {rec.id} FAIL no source", flush=True)
                meta.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "ok": False,
                        "error": "no source",
                        "arm": arm,
                        "method": m,
                    }
                )
                continue
            source = src_p.read_text(encoding="utf-8")
            print(f"  [{cond}] [{i}/{len(subset)}] {rec.id}...", flush=True)
            t0 = time.time()
            try:
                os.environ.setdefault("OPENROUTER_USE_CHEAP_TEXT", "1")
                result = canonicalize_register(
                    rec.to_graph(),
                    source,
                    model=model,
                    inject_gold_facts=not no_gold,
                    method=m,
                )
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                dst_p.write_text(result.text + "\n", encoding="utf-8")
                # Persist extracted fact list for two-step audits.
                d = result.to_dict()
                facts = d.pop("extracted_facts", None)
                if facts:
                    (dst_p.parent / f"{rec.id}.facts.txt").write_text(
                        facts + "\n", encoding="utf-8"
                    )
                row = {
                    "id": rec.id,
                    "condition": cond,
                    "ok": True,
                    "arm": arm,
                    "method": m,
                    "inject_gold_facts": not no_gold and m == "default",
                    "elapsed_s": round(time.time() - t0, 1),
                    **{k: v for k, v in d.items() if k != "text"},
                }
                meta.append(row)
                status = "PASS" if result.accepted else "best_effort"
                n_facts = result.n_extracted_facts
                facts_note = f" facts={n_facts}" if n_facts else ""
                print(
                    f"    → {status} soft {result.source_soft_recall:.3f}→"
                    f"{result.rewrite_soft_recall:.3f}{facts_note} "
                    f"{row['elapsed_s']}s",
                    flush=True,
                )
            except Exception as exc:
                meta.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "ok": False,
                        "arm": arm,
                        "method": m,
                        "error": str(exc)[:400],
                    }
                )
                print(f"    → FAIL {exc}", flush=True)
            (out / "rewrite_meta.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )


def phase_extract(
    records,
    ids: List[str],
    surface: str,
    conditions: Sequence[str],
    model: str,
    slug: str,
    force: bool,
    out: Path,
    no_gold: bool = False,
    method: str = "default",
) -> None:
    """Extract from rewritten texts."""
    idset = set(ids)
    subset = [r for r in records if r.id in idset]
    results: List[dict] = []
    m = (method or "default").strip().lower()
    if m in ("strict", "twostep", "twostep_strict"):
        no_gold = True
    arm = _arm_tag(no_gold, method=m)
    print(
        f"[extract] model={model} arm={arm} method={m} "
        f"n={len(subset)}×{len(conditions)}",
        flush=True,
    )
    for cond in conditions:
        dest = rewrite_pipe_dir(slug, surface, cond, no_gold=no_gold, method=m)
        dest.mkdir(parents=True, exist_ok=True)
        for i, rec in enumerate(subset, 1):
            if has_pipe(dest, rec.id) and not force:
                print(f"  [{cond}] [{i}/{len(subset)}] {rec.id} SKIP", flush=True)
                results.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "ok": True,
                        "skipped": True,
                        "arm": arm,
                        "method": m,
                    }
                )
                continue
            tp = rewritten_path(surface, cond, rec.id, no_gold=no_gold, method=m)
            if not tp.exists():
                results.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "ok": False,
                        "error": "no rewrite",
                        "arm": arm,
                        "method": m,
                    }
                )
                print(f"  [{cond}] [{i}/{len(subset)}] {rec.id} FAIL no rewrite", flush=True)
                continue
            text = tp.read_text(encoding="utf-8")
            print(f"  [{cond}] [{i}/{len(subset)}] {rec.id}...", flush=True)
            t0 = time.time()
            try:
                full = run_full_pipeline(text, model=model)
                d = dest / rec.id
                d.mkdir(parents=True, exist_ok=True)
                (d / "pipeline.json").write_text(
                    json.dumps(full.to_dict(), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                save_extractor_output(full.extractor, str(d / "extractor_raw.json"))
                results.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "ok": True,
                        "arm": arm,
                        "method": m,
                        "elapsed_s": round(time.time() - t0, 1),
                    }
                )
                print(f"    → ok {results[-1]['elapsed_s']}s", flush=True)
            except Exception as exc:
                results.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "ok": False,
                        "arm": arm,
                        "method": m,
                        "error": str(exc)[:400],
                    }
                )
                print(f"    → FAIL {exc}", flush=True)
            (out / "extract_summary.json").write_text(
                json.dumps(
                    {
                        "model": model,
                        "arm": arm,
                        "method": m,
                        "inject_gold_facts": not no_gold and m == "default",
                        "results": results,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )


def _eval_one(gold, text: str, pred) -> dict:
    ctx = EvalContext(
        gold=gold,
        text=text,
        predicted=pred,
        reconstructions=[],
        use_llm=False,
        use_nli=False,
    )
    methods = run_all_methods(ctx, methods=DEFAULT_METHODS)
    soft_txt = score_triple_extraction(gold, text, mode="soft")
    return {
        "methods": methods,
        "fact": fact_scores(gold, pred),
        "text_soft_recall": float(soft_txt.get("core_triple_recall_soft") or 0.0),
    }


def phase_eval(
    records,
    ids: List[str],
    surface: str,
    conditions: Sequence[str],
    slug: str,
    tech_pipe: Path,
    out: Path,
    no_gold: bool = False,
    method: str = "default",
) -> None:
    """Score tech / raw-noisy / rewritten extracts."""
    idset = set(ids)
    subset = [r for r in records if r.id in idset]
    m = (method or "default").strip().lower()
    if m in ("strict", "twostep", "twostep_strict"):
        no_gold = True
    arm = _arm_tag(no_gold, method=m)
    print(
        f"[eval] arm={arm} method={m} n={len(subset)} conditions={list(conditions)}",
        flush=True,
    )

    tech_rows = []
    for i, rec in enumerate(subset, 1):
        gold = rec.to_graph()
        tp = tech_pipe / rec.id / "pipeline.json"
        if not tp.exists():
            continue
        pred = from_dict(json.loads(tp.read_text(encoding="utf-8"))["canonical"])
        text = rec.load_text(variant="technical") or ""
        tech_rows.append({"id": rec.id, "arm": "tech", **_eval_one(gold, text, pred)})
        print(f"  [tech] [{i}/{len(subset)}] {rec.id}", flush=True)
    (out / "tech" / "per_record.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "tech" / "per_record.json").write_text(
        json.dumps(tech_rows, indent=2), encoding="utf-8"
    )

    for cond in conditions:
        raw_rows, rewrite_rows = [], []
        raw_dir = raw_pipe_dir(slug, surface, cond)
        rew_dir = rewrite_pipe_dir(slug, surface, cond, no_gold=no_gold, method=m)
        for i, rec in enumerate(subset, 1):
            gold = rec.to_graph()
            # raw noisy
            if has_pipe(raw_dir, rec.id):
                pred = from_dict(
                    json.loads((raw_dir / rec.id / "pipeline.json").read_text(encoding="utf-8"))[
                        "canonical"
                    ]
                )
                src = source_text_path(surface, cond, rec.id)
                text = src.read_text(encoding="utf-8") if src.exists() else ""
                raw_rows.append(
                    {"id": rec.id, "arm": "raw", "condition": cond, **_eval_one(gold, text, pred)}
                )
            # rewritten
            if has_pipe(rew_dir, rec.id):
                pred = from_dict(
                    json.loads((rew_dir / rec.id / "pipeline.json").read_text(encoding="utf-8"))[
                        "canonical"
                    ]
                )
                rp = rewritten_path(surface, cond, rec.id, no_gold=no_gold, method=m)
                text = rp.read_text(encoding="utf-8") if rp.exists() else ""
                rewrite_rows.append(
                    {
                        "id": rec.id,
                        "arm": "rewrite",
                        "condition": cond,
                        "method": m,
                        "inject_gold_facts": not no_gold and m == "default",
                        **_eval_one(gold, text, pred),
                    }
                )
            print(f"  [{cond}] [{i}/{len(subset)}] {rec.id}", flush=True)
        (out / cond / "raw_per_record.json").parent.mkdir(parents=True, exist_ok=True)
        (out / cond / "raw_per_record.json").write_text(
            json.dumps(raw_rows, indent=2), encoding="utf-8"
        )
        (out / cond / "rewrite_per_record.json").write_text(
            json.dumps(rewrite_rows, indent=2), encoding="utf-8"
        )


def _mean_delta(pairs: List[dict], label: str) -> Optional[dict]:
    vals = [p["deltas"][label] for p in pairs if label in p["deltas"]]
    if not vals:
        return None
    return {
        "raw_mean": round(sum(v["raw"] for v in vals) / len(vals), 4),
        "rewrite_mean": round(sum(v["rewrite"] for v in vals) / len(vals), 4),
        "tech_mean": round(sum(v["tech"] for v in vals) / len(vals), 4),
        "delta_rewrite_minus_raw": round(
            sum(v["rewrite"] - v["raw"] for v in vals) / len(vals), 4
        ),
        "delta_rewrite_minus_tech": round(
            sum(v["rewrite"] - v["tech"] for v in vals) / len(vals), 4
        ),
        "n": len(vals),
    }


def phase_compare(
    ids: List[str],
    conditions: Sequence[str],
    model: str,
    out: Path,
    no_gold: bool = False,
    method: str = "default",
) -> None:
    """Compare rewrite vs raw vs tech on node/edge/proc/facts."""
    tech = {
        r["id"]: r
        for r in json.loads((out / "tech" / "per_record.json").read_text(encoding="utf-8"))
    }
    m = (method or "default").strip().lower()
    if m in ("strict", "twostep", "twostep_strict"):
        no_gold = True
    arm = _arm_tag(no_gold, method=m)
    summary: Dict[str, Any] = {
        "model": model,
        "n_ids": len(ids),
        "arm": arm,
        "method": m,
        "inject_gold_facts": not no_gold and m == "default",
        "conditions": {},
        "hypothesis": (
            f"No-gold method={m}: should lift node F1 vs raw without gold leakage. "
            "strict = zero-omission single-pass; twostep = extract-then-rewrite."
            if no_gold or m != "default"
            else
            "General technical rewrite should lift all high-cost transforms "
            "(T1–T4, T6) toward tech; T5 (reordering) already mild so smaller lift."
        ),
    }
    labels = [
        "decomposed_scoring.node_f1",
        "decomposed_scoring.edge_f1",
        "declarative_procedural.procedural.procedural_accuracy",
        "fact.exact_f1",
        "fact.soft_f1",
        "text_soft_recall",
    ]

    for cond in conditions:
        raw_path = out / cond / "raw_per_record.json"
        rew_path = out / cond / "rewrite_per_record.json"
        if not raw_path.exists() or not rew_path.exists():
            continue
        raw = {r["id"]: r for r in json.loads(raw_path.read_text(encoding="utf-8"))}
        rew = {r["id"]: r for r in json.loads(rew_path.read_text(encoding="utf-8"))}
        pairs = []
        for rid in ids:
            t, a, b = tech.get(rid), raw.get(rid), rew.get(rid)
            if not t or not a or not b:
                continue
            deltas = {}
            for method, key in CORE_METRICS:
                label = f"{method}.{key}"
                tv = get_metric(t.get("methods") or {}, method, key)
                av = get_metric(a.get("methods") or {}, method, key)
                bv = get_metric(b.get("methods") or {}, method, key)
                if None in (tv, av, bv):
                    continue
                deltas[label] = {"tech": tv, "raw": av, "rewrite": bv}
            deltas["fact.exact_f1"] = {
                "tech": t["fact"]["exact_f1"],
                "raw": a["fact"]["exact_f1"],
                "rewrite": b["fact"]["exact_f1"],
            }
            deltas["fact.soft_f1"] = {
                "tech": t["fact"]["soft_f1"],
                "raw": a["fact"]["soft_f1"],
                "rewrite": b["fact"]["soft_f1"],
            }
            deltas["text_soft_recall"] = {
                "tech": t["text_soft_recall"],
                "raw": a["text_soft_recall"],
                "rewrite": b["text_soft_recall"],
            }
            pairs.append({"id": rid, "deltas": deltas})

        overall = {"n_paired": len(pairs)}
        for label in labels:
            means = _mean_delta(pairs, label)
            if means:
                overall[label] = means
        summary["conditions"][cond] = {"overall": overall, "pairs": pairs}
        node = overall.get("decomposed_scoring.node_f1") or {}
        print(
            f"[{cond}] n={overall['n_paired']} "
            f"raw→rewrite Δnode={node.get('delta_rewrite_minus_raw')} "
            f"rewrite−tech={node.get('delta_rewrite_minus_tech')}",
            flush=True,
        )

    (out / "compare.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rew_method = m  # preserve name; do not overwrite with metric means
    lines = [
        f"# Canonicalize rewrite — {out.name}",
        "",
        f"Model: `{model}` · n={len(ids)} · arm=`{arm}` · method=`{rew_method}` · "
        f"inject_gold_facts=`{not no_gold and rew_method == 'default'}`",
        "",
        "IDs: " + ", ".join(ids),
        "",
        "| Condition | n | Raw node | Rewrite node | Tech node | Δ(rew−raw) | Δ(rew−tech) |",
        "|-----------|--:|---------:|-------------:|----------:|-----------:|------------:|",
    ]
    for cond in conditions:
        o = (summary["conditions"].get(cond) or {}).get("overall") or {}
        n = o.get("decomposed_scoring.node_f1") or {}
        if not n:
            continue
        lines.append(
            f"| {cond} | {o.get('n_paired')} | {n.get('raw_mean'):.3f} | "
            f"{n.get('rewrite_mean'):.3f} | {n.get('tech_mean'):.3f} | "
            f"{n.get('delta_rewrite_minus_raw'):+.3f} | "
            f"{n.get('delta_rewrite_minus_tech'):+.3f} |"
        )
    lines.append("")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        default="all",
        choices=["all", "rewrite", "extract", "eval", "compare"],
    )
    ap.add_argument(
        "--surface",
        default="noise_pilot",
        choices=["noise_pilot", "paraphrase_v1"],
    )
    ap.add_argument("--model", default="gpt", choices=list(MODELS))
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="Default: all T1–T6 for noise_pilot; human for paraphrase_v1",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="Smoke: first N ids")
    ap.add_argument(
        "--no-gold-facts",
        action="store_true",
        help=(
            "Ablation: do not put gold fact checklist / missing-fact lists in the "
            "rewrite prompt (source text only). Soft gate still scores offline."
        ),
    )
    ap.add_argument(
        "--rewrite-method",
        default="default",
        choices=list(REWRITE_METHODS),
        help=(
            "Rewrite strategy. strict/twostep/twostep_strict are always no-gold: "
            "zero-omission single-pass or extract-then-rewrite pipelines."
        ),
    )
    ap.add_argument(
        "--ids",
        nargs="+",
        default=None,
        help="Optional explicit record ids (overrides pilot/cohort default)",
    )
    args = ap.parse_args()

    cfg = MODELS[args.model]
    model, slug = cfg["model"], cfg["slug"]
    tech_pipe = PIPE_ROOT / cfg["tech_pipe"]
    method = (args.rewrite_method or "default").strip().lower()
    no_gold = bool(args.no_gold_facts) or method in (
        "strict",
        "twostep",
        "twostep_strict",
    )

    if args.ids:
        ids = list(args.ids)
    elif args.surface == "noise_pilot":
        ids = pilot_ids()
    else:
        ids = gpt_hard_ids()
    if args.surface == "noise_pilot":
        conditions = args.conditions or NOISE_CONDS
    else:
        conditions = args.conditions or ["human_paraphrase_v1"]
    if args.limit and args.limit > 0:
        ids = ids[: args.limit]

    if method in ("strict", "twostep", "twostep_strict"):
        suffix = f"_{method}"
    elif no_gold:
        suffix = "_nogold"
    else:
        suffix = ""
    out = OUT_ROOT / f"{args.surface}_{args.model}{len(ids)}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    print(
        f"[*] surface={args.surface} model={model} n={len(ids)} "
        f"arm={_arm_tag(no_gold, method=method)} method={method} "
        f"inject_gold_facts={not no_gold and method == 'default'} "
        f"conditions={conditions} out={out}",
        flush=True,
    )

    ds = UnifiedDataset.load()
    records = list(ds.records)

    if args.phase in ("all", "rewrite"):
        phase_rewrite(
            records, ids, args.surface, conditions, model, args.force, out,
            no_gold=no_gold,
            method=method,
        )
    if args.phase in ("all", "extract"):
        phase_extract(
            records, ids, args.surface, conditions, model, slug, args.force, out,
            no_gold=no_gold,
            method=method,
        )
    if args.phase in ("all", "eval"):
        phase_eval(
            records, ids, args.surface, conditions, slug, tech_pipe, out,
            no_gold=no_gold,
            method=method,
        )
    if args.phase in ("all", "compare"):
        phase_compare(ids, conditions, model, out, no_gold=no_gold, method=method)


if __name__ == "__main__":
    main()
