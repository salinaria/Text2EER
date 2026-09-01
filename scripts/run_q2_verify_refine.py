#!/usr/bin/env python3
"""
Q2: verify-then-refine on high-text procedural failures.

Pre-filter to records with core_triple_recall >= 0.85 (text-quality confound
removed), then compare one-shot baseline extract vs a second call that sees
the draft + failed procedural-rule feedback.

Usage::
    python3 run_q2_verify_refine.py --model google/gemini-3-flash-preview --dry-run
    python3 run_q2_verify_refine.py --model google/gemini-3-flash-preview --limit 30
    python3 run_q2_verify_refine.py --model google/gemini-3-flash-preview
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from eer import UnifiedDataset, from_dict
from eer.eval_methods.declarative_procedural import (
    score_procedural_application,
    run_declarative_probes,
)
from eer.eval_methods.decomposed import score_decomposed
from eer.extractor import EXTRACTOR_JSON_FORMAT, EXTRACTOR_SYSTEM, extract_from_text
from eer.llm_client import call_llm, extract_json
from eer.pipeline import canonicalize_and_validate

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"
OUT_ROOT = EVAL / "q2_verify_refine"

# Eval per_record locations for high-text filtering
EVAL_SOURCES = {
    "google/gemini-3-flash-preview": EVAL / "scale_up" / "google_gemini-3-flash-preview_326" / "per_record.json",
    "qwen/qwen3.7-plus": EVAL / "scale_up" / "qwen_qwen3.7-plus_326" / "per_record.json",
    "openai/gpt-5.5": EVAL / "scale_up" / "openai_gpt-5.3-chat_326" / "per_record.json",
    "openai/gpt-oss-20b-free": EVAL / "scaled_free" / "openai_gpt-oss-20b-free" / "per_record.json",
}

PIPE_DIRS = {
    "google/gemini-3-flash-preview": PIPE_ROOT / "google_gemini-3-flash-preview" / "all_ready_326",
    "qwen/qwen3.7-plus": PIPE_ROOT / "qwen_qwen3.7-plus" / "all_ready_326",
    "openai/gpt-5.5": PIPE_ROOT / "openai_gpt-5.3-chat" / "all_ready_326",
    "openai/gpt-oss-20b-free": PIPE_ROOT / "openai_gpt-oss-20b-free" / "all_ready",
}

# Extra baseline pipes (e.g. generated_hard quarter for annotation-scale Q2)
PIPE_EXTRA = {
    "google/gemini-3-flash-preview": PIPE_ROOT
    / "google_gemini-3-flash-preview"
    / "hard_quarter_annotation",
}

HIGH_TRIPLE = 0.85

REFINE_SYSTEM = EXTRACTOR_SYSTEM + """

You are in a VERIFY-THEN-REFINE pass.
You will receive: (1) the requirements text, (2) a draft EER JSON you produced,
(3) a checklist of database-design rules that the draft FAILED to apply.
Revise the draft to fix those rule violations while remaining faithful to the text.
Do NOT invent entities/relationships absent from the text.
Output ONLY valid JSON in the required format."""

REFINE_USER = """Requirements text:
{text}

Draft EER JSON:
{draft}

Failed procedural rules to fix:
{failures}

Revised JSON format:
{format}

Output ONLY the revised JSON object."""


def _slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "-")


def dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def load_eval_rows(path: Path) -> List[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [r for r in data if isinstance(r, dict) and "id" in r]


def triple_recall(row: dict) -> Optional[float]:
    m = (row.get("methods") or {}).get("triple_extraction") or {}
    for key in ("core_triple_recall", "triple_recall", "recall"):
        v = m.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    v = dig(m, "core.core_triple_recall") or dig(m, "summary.core_triple_recall")
    return float(v) if isinstance(v, (int, float)) else None


def procedural_from_row(row: dict) -> Optional[float]:
    m = (row.get("methods") or {}).get("declarative_procedural") or {}
    p = m.get("procedural")
    if isinstance(p, dict) and isinstance(p.get("procedural_accuracy"), (int, float)):
        return float(p["procedural_accuracy"])
    if isinstance(m.get("procedural_accuracy"), (int, float)):
        return float(m["procedural_accuracy"])
    return None


def node_f1_from_row(row: dict) -> Optional[float]:
    m = (row.get("methods") or {}).get("decomposed_scoring") or {}
    v = m.get("node_f1")
    return float(v) if isinstance(v, (int, float)) else None


def select_high_text(
    rows: List[dict],
    min_triple: float = HIGH_TRIPLE,
    failures_only: bool = False,
) -> List[dict]:
    """Select cohort with confirmed good text coverage."""
    out = []
    for r in rows:
        tr = triple_recall(r)
        if tr is None or tr < min_triple:
            continue
        proc = procedural_from_row(r)
        if failures_only and (proc is None or proc >= 0.5):
            continue
        out.append(
            {
                "id": r["id"],
                "core_triple_recall": tr,
                "baseline_procedural": proc,
                "baseline_node_f1": node_f1_from_row(r),
            }
        )
    return out


def format_failures(checks: List[dict]) -> str:
    lines = []
    for c in checks:
        if c.get("skipped"):
            continue
        if c.get("applied"):
            continue
        lines.append(f"- FAIL [{c.get('rule')}]: {c.get('detail')}")
    if not lines:
        return "- (no failed rules — revise only if you see clear design issues)"
    return "\n".join(lines)


def refine_extract(
    text: str,
    draft_json: Dict[str, Any],
    failures: str,
    model: str,
    temperature: float = 0.2,
) -> Dict[str, Any]:
    """Second LLM call with verify feedback."""
    messages = [
        {"role": "system", "content": REFINE_SYSTEM},
        {
            "role": "user",
            "content": REFINE_USER.format(
                text=text.strip(),
                draft=json.dumps(draft_json, indent=2, ensure_ascii=False)[:12000],
                failures=failures,
                format=EXTRACTOR_JSON_FORMAT,
            ),
        },
    ]
    response = call_llm(messages, model=model, task="extractor", temperature=temperature)
    return extract_json(response)


def wilcoxon_p(deltas: List[float]) -> Optional[float]:
    """Two-sided Wilcoxon signed-rank p-value if scipy available; else None."""
    xs = [d for d in deltas if d != 0]
    if len(xs) < 5:
        return None
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(xs).pvalue)
    except Exception:
        return None


def mean(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def resolve_baseline_pipe(model: str, rid: str) -> Optional[Path]:
    """Find pipeline.json for rid in primary or extra pipe dirs."""
    primary = PIPE_DIRS.get(model)
    extra = PIPE_EXTRA.get(model)
    for root in (primary, extra):
        if root is None:
            continue
        p = root / rid / "pipeline.json"
        if p.exists():
            return p
    return None


def load_ids_file(path: Path) -> List[str]:
    """Load sample ids from JSON list, {all_ids:[...]}, or newline text."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, list):
            return [str(x) for x in data]
        if isinstance(data, dict):
            for key in ("all_ids", "ids", "sample_ids"):
                if key in data and isinstance(data[key], list):
                    return [str(x) for x in data[key]]
        raise SystemExit(f"Unrecognized ids JSON shape in {path}")
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def run_one(
    rec,
    baseline_pipe: Path,
    model: str,
    canonicalizer,
    reextract_baseline: bool,
    skip_if_clean: bool = True,
) -> Dict[str, Any]:
    text = rec.load_text() or rec.generated_text or rec.instruction or ""
    gold = rec.to_graph()

    if reextract_baseline:
        base_ext = extract_from_text(text, model=model)
        base_pipe = canonicalize_and_validate(
            base_ext.raw_json, canonicalizer=canonicalizer, source_text=text
        )
        draft = base_ext.raw_json
        pred_base = base_pipe.graph
    else:
        data = json.loads(baseline_pipe.read_text(encoding="utf-8"))
        draft = data.get("raw") or data.get("canonical") or {}
        pred_base = from_dict(data["canonical"])

    proc_base = score_procedural_application(pred_base, gold)
    dec_base = score_decomposed(pred_base, gold)
    failures = format_failures(proc_base.get("checks") or [])
    clean = failures.startswith("- (no failed rules")

    if skip_if_clean and clean:
        return {
            "id": rec.id,
            "source": rec.source,
            "failures_prompt": failures,
            "skipped_refine": True,
            "baseline": {
                "procedural": proc_base["procedural_accuracy"],
                "checks": proc_base["checks"],
                "node_f1": dec_base.get("node_f1"),
                "edge_f1": dec_base.get("edge_f1"),
            },
            "refined": {
                "procedural": proc_base["procedural_accuracy"],
                "checks": proc_base["checks"],
                "node_f1": dec_base.get("node_f1"),
                "edge_f1": dec_base.get("edge_f1"),
            },
            "delta_procedural": 0.0,
            "delta_node_f1": 0.0,
        }

    refined_raw = refine_extract(text, draft, failures, model=model)
    refined_pipe = canonicalize_and_validate(
        refined_raw, canonicalizer=canonicalizer, source_text=text
    )
    pred_ref = refined_pipe.graph
    proc_ref = score_procedural_application(pred_ref, gold)
    dec_ref = score_decomposed(pred_ref, gold)

    return {
        "id": rec.id,
        "source": rec.source,
        "failures_prompt": failures,
        "skipped_refine": False,
        "baseline": {
            "procedural": proc_base["procedural_accuracy"],
            "checks": proc_base["checks"],
            "node_f1": dec_base.get("node_f1"),
            "edge_f1": dec_base.get("edge_f1"),
        },
        "refined": {
            "procedural": proc_ref["procedural_accuracy"],
            "checks": proc_ref["checks"],
            "node_f1": dec_ref.get("node_f1"),
            "edge_f1": dec_ref.get("edge_f1"),
        },
        "delta_procedural": round(
            proc_ref["procedural_accuracy"] - proc_base["procedural_accuracy"], 4
        ),
        "delta_node_f1": round(
            (dec_ref.get("node_f1") or 0) - (dec_base.get("node_f1") or 0), 4
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="google/gemini-3-flash-preview")
    ap.add_argument("--min-triple", type=float, default=HIGH_TRIPLE)
    ap.add_argument(
        "--failures-only",
        action="store_true",
        help="Secondary slice: only baseline procedural < 0.5",
    )
    ap.add_argument("--limit", type=int, default=0, help="0 = all high-text IDs")
    ap.add_argument("--dry-run", action="store_true", help="List cohort only; no API")
    ap.add_argument(
        "--reextract-baseline",
        action="store_true",
        help="Re-run one-shot extract instead of reusing pipeline.json",
    )
    ap.add_argument(
        "--skip-if-clean",
        action="store_true",
        default=True,
        help="Skip refine when verify checklist has no failures (default on)",
    )
    ap.add_argument(
        "--always-refine",
        action="store_true",
        help="Refine even when baseline already passes all procedural checks",
    )
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument(
        "--out-subdir",
        default="",
        help="Optional subdirectory under model slug (e.g. full114)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip IDs already present in out_dir/per_record.json",
    )
    ap.add_argument(
        "--seed-from",
        default="",
        help="Copy completed rows from another per_record.json before resume",
    )
    ap.add_argument(
        "--ids-file",
        default="",
        help="JSON/text list of sample ids (bypasses high-text filter when set)",
    )
    ap.add_argument(
        "--pipe-subdir",
        default="",
        help="Override baseline pipe folder under text-to-eerd/<model_slug>/ "
        "(e.g. case_studies_54). Also searched by resolve_baseline_pipe.",
    )
    args = ap.parse_args()
    if args.always_refine:
        args.skip_if_clean = False

    eval_path = EVAL_SOURCES.get(args.model)
    pipe_dir = PIPE_DIRS.get(args.model)
    if args.pipe_subdir:
        override = PIPE_ROOT / _slug(args.model) / args.pipe_subdir
        PIPE_EXTRA[args.model] = override
        pipe_dir = override
        # Prefer case-studies eval if present
        cs_eval = (
            EVAL
            / "scale_up"
            / f"{_slug(args.model)}_{args.pipe_subdir}"
            / "per_record.json"
        )
        if cs_eval.exists():
            eval_path = cs_eval
    if not pipe_dir or not pipe_dir.exists():
        raise SystemExit(f"Missing pipe dir for {args.model}: {pipe_dir}")

    if args.ids_file:
        ids_path = Path(args.ids_file)
        if not ids_path.is_absolute():
            ids_path = (Path.cwd() / ids_path).resolve()
        if not ids_path.exists():
            raise SystemExit(f"Missing --ids-file {ids_path}")
        id_list = load_ids_file(ids_path)
        if args.limit and args.limit > 0:
            id_list = id_list[: args.limit]
        # Optional enrich from eval rows when available
        by_eval = {}
        if eval_path and eval_path.exists():
            by_eval = {r["id"]: r for r in load_eval_rows(eval_path)}
        cohort = []
        for rid in id_list:
            er = by_eval.get(rid) or {}
            cohort.append(
                {
                    "id": rid,
                    "core_triple_recall": triple_recall(er) if er else None,
                    "baseline_procedural": (
                        dig(er, "methods.declarative_procedural.procedural_accuracy")
                        if er
                        else None
                    ),
                    "baseline_node_f1": node_f1_from_row(er) if er else None,
                }
            )
    else:
        if not eval_path or not eval_path.exists():
            raise SystemExit(f"Missing eval per_record for {args.model}: {eval_path}")
        rows = load_eval_rows(eval_path)
        cohort = select_high_text(
            rows, min_triple=args.min_triple, failures_only=args.failures_only
        )
        if args.limit and args.limit > 0:
            cohort = cohort[: args.limit]

    out_dir = OUT_ROOT / _slug(args.model)
    if args.out_subdir:
        out_dir = out_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional seed + resume: reuse half-pilot rows when finishing full cohort
    per_record: List[dict] = []
    done_ids: set = set()
    if args.seed_from:
        seed_path = Path(args.seed_from)
        if not seed_path.is_absolute():
            seed_path = (OUT_ROOT / _slug(args.model) / args.seed_from).resolve()
            if not seed_path.exists():
                seed_path = Path(args.seed_from)
        if seed_path.exists():
            seeded = json.loads(seed_path.read_text(encoding="utf-8"))
            per_record = [r for r in seeded if isinstance(r, dict) and r.get("id")]
            done_ids = {r["id"] for r in per_record if "error" not in r}
            print(f"[*] seeded {len(done_ids)} rows from {seed_path}", flush=True)
    if args.resume and (out_dir / "per_record.json").exists():
        existing = json.loads((out_dir / "per_record.json").read_text(encoding="utf-8"))
        by_id = {r["id"]: r for r in per_record if isinstance(r, dict) and r.get("id")}
        for r in existing:
            if isinstance(r, dict) and r.get("id") and "error" not in r:
                by_id[r["id"]] = r
        per_record = list(by_id.values())
        done_ids = {r["id"] for r in per_record}
        print(f"[*] resume: {len(done_ids)} already done in {out_dir}", flush=True)
    (out_dir / "sample_ids.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "min_triple": args.min_triple,
                "failures_only": args.failures_only,
                "n": len(cohort),
                "ids": [c["id"] for c in cohort],
                "cohort": cohort,
                "note": (
                    "Q2 high-text cohort (core_triple_recall >= threshold). "
                    "Primary DV = procedural_accuracy; verify-then-refine intervention."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[*] cohort n={len(cohort)}  min_triple={args.min_triple}  "
        f"failures_only={args.failures_only}",
        flush=True,
    )
    if cohort:
        procs = [
            c["baseline_procedural"]
            for c in cohort
            if isinstance(c.get("baseline_procedural"), (int, float))
        ]
        m = mean(procs)
        if m is not None:
            print(
                f"    baseline procedural mean={m:.3f}  "
                f"(n_scored={len(procs)})",
                flush=True,
            )
        else:
            print(
                "    baseline procedural mean=n/a  (no prior eval scores on this cohort)",
                flush=True,
            )

    if args.dry_run:
        print(f"[dry-run] wrote {out_dir / 'sample_ids.json'}")
        return

    dataset = UnifiedDataset.load()
    by_id = {r.id: r for r in dataset.records}
    canonicalizer = dataset.fit_canonicalizer()

    # Optional: cache declarative probes once per model
    decl = run_declarative_probes(use_llm=False)

    n_skip_done = 0
    for i, item in enumerate(cohort, 1):
        rid = item["id"]
        if rid in done_ids:
            n_skip_done += 1
            print(f"[{i}/{len(cohort)}] RESUME-SKIP {rid}", flush=True)
            continue
        rec = by_id.get(rid)
        ppath = resolve_baseline_pipe(args.model, rid)
        if rec is None or (ppath is None and not args.reextract_baseline):
            print(f"[{i}/{len(cohort)}] SKIP {rid} (no baseline pipe)", flush=True)
            continue
        if ppath is None:
            # reextract path: placeholder under primary pipe dir
            ppath = pipe_dir / rid / "pipeline.json"
        print(f"[{i}/{len(cohort)}] {rid} …", flush=True)
        try:
            row = run_one(
                rec,
                ppath,
                model=args.model,
                canonicalizer=canonicalizer,
                reextract_baseline=args.reextract_baseline,
                skip_if_clean=args.skip_if_clean,
            )
            row["core_triple_recall"] = item.get("core_triple_recall")
            row["declarative_cache"] = {
                "declarative_accuracy": decl.get("declarative_accuracy"),
                "backend": decl.get("backend"),
            }
            per_record.append(row)
            done_ids.add(rid)
            print(
                f"    proc {row['baseline']['procedural']:.3f} → "
                f"{row['refined']['procedural']:.3f}  "
                f"(Δ={row['delta_procedural']:+.3f})",
                flush=True,
            )
        except Exception as exc:
            print(f"    ERROR {exc}", flush=True)
            per_record.append({"id": rid, "error": str(exc)[:300]})
        # Checkpoint after each record
        (out_dir / "per_record.json").write_text(
            json.dumps(per_record, indent=2), encoding="utf-8"
        )
        time.sleep(args.sleep)
    if n_skip_done:
        print(f"[*] resume skipped {n_skip_done} already-done IDs", flush=True)

    deltas = [
        r["delta_procedural"]
        for r in per_record
        if isinstance(r.get("delta_procedural"), (int, float))
    ]
    base_p = [
        r["baseline"]["procedural"]
        for r in per_record
        if isinstance((r.get("baseline") or {}).get("procedural"), (int, float))
    ]
    ref_p = [
        r["refined"]["procedural"]
        for r in per_record
        if isinstance((r.get("refined") or {}).get("procedural"), (int, float))
    ]
    base_n = [
        r["baseline"]["node_f1"]
        for r in per_record
        if isinstance((r.get("baseline") or {}).get("node_f1"), (int, float))
    ]
    ref_n = [
        r["refined"]["node_f1"]
        for r in per_record
        if isinstance((r.get("refined") or {}).get("node_f1"), (int, float))
    ]

    summary = {
        "model": args.model,
        "min_triple": args.min_triple,
        "failures_only": args.failures_only,
        "n_attempted": len(cohort),
        "n_ok": len(deltas),
        "baseline_procedural_mean": round(mean(base_p) or 0, 4),
        "refined_procedural_mean": round(mean(ref_p) or 0, 4),
        "delta_procedural_mean": round(mean(deltas) or 0, 4),
        "wilcoxon_p_procedural": wilcoxon_p(deltas),
        "baseline_node_f1_mean": round(mean(base_n) or 0, 4) if base_n else None,
        "refined_node_f1_mean": round(mean(ref_n) or 0, 4) if ref_n else None,
        "delta_node_f1_mean": round(
            mean([b - a for a, b in zip(base_n, ref_n)]) or 0, 4
        )
        if base_n and ref_n and len(base_n) == len(ref_n)
        else None,
        "skip_if_clean": args.skip_if_clean,
        "n_skipped_refine": sum(
            1 for r in per_record if r.get("skipped_refine") is True
        ),
        "n_improved": sum(
            1
            for r in per_record
            if isinstance(r.get("delta_procedural"), (int, float))
            and r["delta_procedural"] > 0
        ),
        "n_same": sum(
            1
            for r in per_record
            if isinstance(r.get("delta_procedural"), (int, float))
            and r["delta_procedural"] == 0
        ),
        "n_worse": sum(
            1
            for r in per_record
            if isinstance(r.get("delta_procedural"), (int, float))
            and r["delta_procedural"] < 0
        ),
        "reading": (
            "Positive Δ procedural on high-text cohort ⇒ prompting can mitigate "
            "model-side Diagramnesia when text is already complete. "
            "Watch node F1: refine must not trade structure for rules."
        ),
    }
    (out_dir / "per_record.json").write_text(
        json.dumps(per_record, indent=2), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"[ok] → {out_dir}")


if __name__ == "__main__":
    main()
