#!/usr/bin/env python3
"""
Extra inventory-guard episodes from cached Externalize drafts.

Reuses published-pin F graphs + inventories (no re-extract). Each seed is one
inventory-activated refine + inventory guard + classify_repair label. Used to
grow Table 12 denominators for Llama / Qwen / Gemma.

Usage::

    LLM_BACKEND=ollama OLLAMA_HOST=http://127.0.0.1:11450 \\
      python3 -u run_guard_expand_cached.py --model qwen3.5:35b --tag qwen --n-seeds 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.fact_preserving_pipeline import procedural_refine
from eer.inventory_guard import apply_inventory_guard, classify_repair
from eer.pipeline import canonicalize_and_validate

load_dotenv()

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
OUT_ROOT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "guard_expand"

STACK_PREFIX = {
    "qwen": "stack_f_q2_goldfree_ollama_qwen3.5_35b",
    "llama": "stack_f_q2_goldfree_ollama_llama3.1_8b",
    "gemma": "stack_f_q2_goldfree_ollama_gemma3_27b_cs16",
    "claude": "stack_f_q2_goldfree_claude_cs16_anthropic_claude-sonnet-4.5",
}


def resolve_stack_dir(prefix: str) -> Optional[Path]:
    """Find a stack directory, including Exxact ``{prefix}_{model}`` names."""
    exact = PILOT / prefix
    if (exact / "cells").is_dir():
        return exact
    matches = sorted(p for p in PILOT.glob(prefix + "*") if (p / "cells").is_dir())
    return matches[0] if matches else None


def resolve_text(rec) -> str:
    """Load published narrative text with filesystem fallbacks."""
    for variant in ("human", "source", "technical"):
        try:
            text = rec.load_text(variant=variant) or ""
        except Exception:
            text = ""
        if text.strip():
            return text
    rid = rec.id
    p = RESEARCH / "Dataset" / "texts" / "human" / "case_studies" / f"{rid}.txt"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def score_all(gold, pred_graph) -> Dict[str, float]:
    """Node/edge F1 plus gold-activated EER-RC (for classify_repair)."""
    dec = score_decomposed(gold, pred_graph)
    proc = score_procedural_application(pred_graph, gold)
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def pct(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round(100.0 * num / den, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-seeds", type=int, default=2, help="Extra refine seeds per draft")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    tag = args.tag or args.model.split(":")[0].split("/")[0]
    stack = resolve_stack_dir(STACK_PREFIX.get(tag, tag))
    if stack is None:
        raise SystemExit(f"no stack for tag={tag}")
    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    cells_path = out / "per_cell.json"
    per_cell: List[dict] = []
    if cells_path.exists() and not args.force:
        per_cell = json.loads(cells_path.read_text(encoding="utf-8"))
    done = {(r["id"], r.get("seed")) for r in per_cell if r.get("ok")}

    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    cell_files = sorted((stack / "cells").glob("*.json"))
    if args.limit:
        cell_files = cell_files[: args.limit]

    print(
        f"[guard-expand] tag={tag} model={args.model} drafts={len(cell_files)} "
        f"seeds={args.n_seeds} stack={stack.name} host={os.environ.get('OLLAMA_HOST')}",
        flush=True,
    )

    for i, path in enumerate(cell_files, 1):
        src = json.loads(path.read_text(encoding="utf-8"))
        rid = src.get("id") or path.stem
        rec = by_id.get(rid)
        f_json = src.get("predicted_json_F")
        inv = src.get("inventory") or {}
        if rec is None or not isinstance(f_json, dict) or not f_json:
            print(f"  [{i}/{len(cell_files)}] {rid} SKIP no F draft", flush=True)
            continue
        text = resolve_text(rec)
        gold = rec.to_graph()
        if not text.strip() or not gold.entities:
            continue
        f_graph = canonicalize_and_validate(f_json, source_text=text).graph
        f_scores = score_all(gold, f_graph)

        for seed in range(args.n_seeds):
            if (rid, seed) in done and not args.force:
                print(f"  [{i}/{len(cell_files)}] {rid} seed={seed} SKIP", flush=True)
                continue
            print(f"  [{i}/{len(cell_files)}] {rid} seed={seed} ...", flush=True)
            t0 = time.time()
            try:
                pipe, meta = procedural_refine(
                    text, f_json, gold, model=args.model, inventory=inv
                )
                raw_scores = score_all(gold, pipe.graph)
                chosen, accepted, why, report = apply_inventory_guard(
                    inv, f_graph, pipe.graph, f_scores, raw_scores
                )
                label = classify_repair(f_scores, raw_scores, accepted)
                row = {
                    "id": rid,
                    "ok": True,
                    "seed": seed,
                    "model": args.model,
                    "draft_scores": f_scores,
                    "refine_raw": raw_scores,
                    "guard_accepted": accepted,
                    "guard_reason": why,
                    "repair_label": label,
                    "n_failures": meta.get("n_failures"),
                    "skipped_refine": meta.get("skipped_refine"),
                    "elapsed_s": round(time.time() - t0, 1),
                    "inventory_guard": {
                        k: report.get(k)
                        for k in (
                            "accept",
                            "reasons",
                            "deleted_entities",
                            "introduced_entities",
                        )
                    },
                }
                print(
                    f"    {label} accept={accepted} "
                    f"Δrc={raw_scores['procedural'] - f_scores['procedural']:+.3f} "
                    f"{row['elapsed_s']}s",
                    flush=True,
                )
            except Exception as exc:
                row = {
                    "id": rid,
                    "ok": False,
                    "seed": seed,
                    "error": str(exc)[:500],
                }
                print(f"    FAIL {exc}", flush=True)
            per_cell = [
                r for r in per_cell if not (r.get("id") == rid and r.get("seed") == seed)
            ]
            per_cell.append(row)
            dump_json(cells_path, per_cell)

    ok = [r for r in per_cell if r.get("ok")]
    counts = Counter(r["repair_label"] for r in ok)
    ben = counts.get("beneficial", 0) + counts.get("rejected_beneficial", 0)
    harm = counts.get("harmful", 0) + counts.get("rejected_harmful", 0)
    summary = {
        "model": args.model,
        "tag": tag,
        "n_episodes": len(ok),
        "repair_counts": dict(counts),
        "guard_pct": {
            "accepted_beneficial": pct(counts.get("beneficial", 0), ben),
            "rejected_beneficial": pct(counts.get("rejected_beneficial", 0), ben),
            "accepted_harmful": pct(counts.get("harmful", 0), harm),
            "rejected_harmful": pct(counts.get("rejected_harmful", 0), harm),
        },
        "n_beneficial": ben,
        "n_harmful": harm,
    }
    dump_json(out / "summary.json", summary)
    lines = [
        f"# Guard expand (`{tag}`)",
        "",
        f"Episodes: {len(ok)}  beneficial={ben}  harmful={harm}",
        "",
        json.dumps(summary["guard_pct"], indent=2),
        "",
        json.dumps(dict(counts), indent=2),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
