#!/usr/bin/env python3
"""
Cost/latency calibration for Raw / VTR / FEV on a sample of published cases.

Meters prompt/completion tokens, wall time, and estimated USD via usage_meter.

Usage::
    cd Research/Codes
    OPENROUTER_PIN_MODEL=1 python3 -u run_cost_latency.py --limit 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.fact_preserving_pipeline import (
    procedural_refine,
    run_arm_fact_direct,
    run_arm_raw,
)
from eer.usage_meter import aggregate_usage_rows, pop_meter, reset_meter

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"
os.environ.setdefault("OPENROUTER_PIN_MODEL", "1")

RESEARCH = Path(__file__).resolve().parents[1]
STACK = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_f_q2_cs20_gpt55_openai_gpt-5.5"
)
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "cost_latency"


def _resolve_text(rec) -> str:
    for v in ("human", "source", "technical"):
        try:
            t = rec.load_text(variant=v) or ""
        except Exception:
            t = ""
        if t.strip():
            return t
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="openai/gpt-5.5")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ids = [
        r["id"]
        for r in json.loads((STACK / "per_cell.json").read_text(encoding="utf-8"))
        if r.get("ok")
    ][: args.limit]
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}

    OUT.mkdir(parents=True, exist_ok=True)
    cells_path = OUT / "per_cell.json"
    per_cell: List[dict] = []
    if cells_path.exists() and not args.force:
        per_cell = json.loads(cells_path.read_text(encoding="utf-8"))
    done = {r["id"] for r in per_cell if r.get("ok")}

    print(f"[cost] n={len(ids)} model={args.model}", flush=True)
    for i, rid in enumerate(ids, 1):
        if rid in done and not args.force:
            continue
        rec = by_id[rid]
        gold = rec.to_graph()
        text = _resolve_text(rec)
        print(f"  [{i}/{len(ids)}] {rid}", flush=True)
        row: Dict[str, Any] = {"id": rid, "ok": False}
        try:
            # Raw
            reset_meter()
            t0 = time.time()
            raw = run_arm_raw(text, model=args.model)
            usage_raw = pop_meter()
            usage_raw["wall_s"] = round(time.time() - t0, 2)

            # VTR = raw draft + refine
            reset_meter()
            t0 = time.time()
            # reuse raw json to avoid double extract; meter only refine call(s)
            procedural_refine(text, raw.predicted_json, gold, model=args.model)
            usage_vtr_refine = pop_meter()
            usage_vtr = {
                "prompt_tokens": usage_raw["prompt_tokens"]
                + usage_vtr_refine["prompt_tokens"],
                "completion_tokens": usage_raw["completion_tokens"]
                + usage_vtr_refine["completion_tokens"],
                "total_tokens": usage_raw["total_tokens"] + usage_vtr_refine["total_tokens"],
                "latency_s": round(
                    usage_raw["latency_s"] + usage_vtr_refine["latency_s"], 3
                ),
                "cost_usd": round(usage_raw["cost_usd"] + usage_vtr_refine["cost_usd"], 6),
                "n_calls": usage_raw["n_calls"] + usage_vtr_refine["n_calls"],
            }
            usage_vtr["wall_s"] = round(time.time() - t0 + usage_raw.get("wall_s", 0), 2)

            # FEV = inventory(+audit) + refine
            reset_meter()
            t0 = time.time()
            f = run_arm_fact_direct(text, model=args.model, audit=True)
            procedural_refine(text, f.predicted_json, gold, model=args.model)
            usage_fev = pop_meter()
            usage_fev["wall_s"] = round(time.time() - t0, 2)

            row.update(
                {
                    "ok": True,
                    "usage": {"Raw": usage_raw, "VTR": usage_vtr, "FEV": usage_fev},
                }
            )
            print(
                f"    Raw ${usage_raw['cost_usd']:.4f} / VTR ${usage_vtr['cost_usd']:.4f} / "
                f"FEV ${usage_fev['cost_usd']:.4f}",
                flush=True,
            )
        except Exception as exc:
            try:
                pop_meter()
            except Exception:
                pass
            row["error"] = str(exc)[:400]
            print(f"    FAIL {exc}", flush=True)
        per_cell = [r for r in per_cell if r.get("id") != rid]
        per_cell.append(row)
        cells_path.write_text(json.dumps(per_cell, indent=2), encoding="utf-8")

    summary = {"n_ok": sum(1 for r in per_cell if r.get("ok")), "arms": {}}
    for arm in ("Raw", "VTR", "FEV"):
        rows = [
            r["usage"][arm]
            for r in per_cell
            if r.get("ok") and (r.get("usage") or {}).get(arm)
        ]
        agg = aggregate_usage_rows(rows)
        if rows:
            agg["mean_wall_s"] = round(
                sum(float(r.get("wall_s") or 0) for r in rows) / len(rows), 2
            )
            # Extrapolate to n=54
            agg["est_54_cost_usd"] = round(agg["mean_cost_usd"] * 54, 4)
            agg["est_54_prompt_tokens"] = int(agg["mean_prompt_tokens"] * 54)
            agg["est_54_completion_tokens"] = int(agg["mean_completion_tokens"] * 54)
            agg["est_54_latency_s"] = round(agg.get("mean_latency_s", 0) * 54, 1)
        summary["arms"][arm] = agg

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Cost / latency (calibration)",
        "",
        f"n_ok={summary['n_ok']} model=`{args.model}` (extrapolated ×54 where noted)",
        "",
        "| Method | Mean in tok | Mean out tok | Mean time (s) | Mean $ | Est. 54 $ |",
        "|--------|------------:|-------------:|--------------:|-------:|----------:|",
    ]
    for arm, a in summary["arms"].items():
        lines.append(
            f"| {arm} | {a.get('mean_prompt_tokens',0):.0f} | {a.get('mean_completion_tokens',0):.0f} | "
            f"{a.get('mean_latency_s',0):.1f} | {a.get('mean_cost_usd',0):.4f} | "
            f"{a.get('est_54_cost_usd',0):.2f} |"
        )
    lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
