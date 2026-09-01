#!/usr/bin/env python3
"""
Apply an accept-if-node-preserved guard to Q2 verify-then-refine outputs.

No API calls. For each row:
  - accept refined output if refined.node_f1 >= baseline.node_f1 - epsilon
  - otherwise reject and fall back to baseline metrics

Writes guarded_per_record.json and guarded_summary.json next to the input run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional


RESEARCH = Path(__file__).resolve().parents[1]
Q2 = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "q2_verify_refine"
    / "google_gemini-3-flash-preview"
)


def avg(vals: List[float]) -> Optional[float]:
    return round(mean(vals), 4) if vals else None


def get_num(obj: Dict[str, Any], key: str) -> Optional[float]:
    value = obj.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def apply_guard(run_dir: Path, epsilon: float) -> dict:
    rows = json.loads((run_dir / "per_record.json").read_text(encoding="utf-8"))
    guarded = []
    for row in rows:
        if "error" in row:
            guarded.append({**row, "guard_error": True})
            continue
        base = row.get("baseline") or {}
        ref = row.get("refined") or {}
        b_node = get_num(base, "node_f1")
        r_node = get_num(ref, "node_f1")
        b_edge = get_num(base, "edge_f1")
        r_edge = get_num(ref, "edge_f1")
        b_proc = get_num(base, "procedural")
        r_proc = get_num(ref, "procedural")
        accept = (
            b_node is None
            or r_node is None
            or r_node >= b_node - epsilon
        )
        chosen = ref if accept else base
        chosen_proc = get_num(chosen, "procedural")
        chosen_node = get_num(chosen, "node_f1")
        chosen_edge = get_num(chosen, "edge_f1")
        guarded.append(
            {
                **row,
                "guard": {
                    "epsilon": epsilon,
                    "accepted_refine": accept,
                    "reason": "node_preserved" if accept else "node_drop_rejected",
                    "baseline_node_f1": b_node,
                    "refined_node_f1": r_node,
                    "chosen_procedural": chosen_proc,
                    "chosen_node_f1": chosen_node,
                    "chosen_edge_f1": chosen_edge,
                    "delta_proc_guarded_vs_baseline": (
                        round(chosen_proc - b_proc, 4)
                        if chosen_proc is not None and b_proc is not None
                        else None
                    ),
                    "delta_node_guarded_vs_baseline": (
                        round(chosen_node - b_node, 4)
                        if chosen_node is not None and b_node is not None
                        else None
                    ),
                    "delta_edge_guarded_vs_baseline": (
                        round(chosen_edge - b_edge, 4)
                        if chosen_edge is not None and b_edge is not None
                        else None
                    ),
                },
            }
        )

    ok = [r for r in guarded if not r.get("guard_error")]
    base_proc = [r["baseline"]["procedural"] for r in ok if isinstance(r["baseline"].get("procedural"), (int, float))]
    ref_proc = [r["refined"]["procedural"] for r in ok if isinstance(r["refined"].get("procedural"), (int, float))]
    guard_proc = [r["guard"]["chosen_procedural"] for r in ok if isinstance(r["guard"].get("chosen_procedural"), (int, float))]
    base_node = [r["baseline"]["node_f1"] for r in ok if isinstance(r["baseline"].get("node_f1"), (int, float))]
    ref_node = [r["refined"]["node_f1"] for r in ok if isinstance(r["refined"].get("node_f1"), (int, float))]
    guard_node = [r["guard"]["chosen_node_f1"] for r in ok if isinstance(r["guard"].get("chosen_node_f1"), (int, float))]
    base_edge = [r["baseline"]["edge_f1"] for r in ok if isinstance(r["baseline"].get("edge_f1"), (int, float))]
    ref_edge = [r["refined"]["edge_f1"] for r in ok if isinstance(r["refined"].get("edge_f1"), (int, float))]
    guard_edge = [r["guard"]["chosen_edge_f1"] for r in ok if isinstance(r["guard"].get("chosen_edge_f1"), (int, float))]

    summary = {
        "run_dir": str(run_dir),
        "epsilon": epsilon,
        "n": len(rows),
        "n_ok": len(ok),
        "n_accepted_refine": sum(1 for r in ok if r["guard"]["accepted_refine"]),
        "n_rejected_node_drop": sum(1 for r in ok if not r["guard"]["accepted_refine"]),
        "baseline_procedural_mean": avg(base_proc),
        "refined_procedural_mean": avg(ref_proc),
        "guarded_procedural_mean": avg(guard_proc),
        "delta_refined_proc": round((avg(ref_proc) or 0) - (avg(base_proc) or 0), 4),
        "delta_guarded_proc": round((avg(guard_proc) or 0) - (avg(base_proc) or 0), 4),
        "baseline_node_f1_mean": avg(base_node),
        "refined_node_f1_mean": avg(ref_node),
        "guarded_node_f1_mean": avg(guard_node),
        "delta_refined_node": round((avg(ref_node) or 0) - (avg(base_node) or 0), 4),
        "delta_guarded_node": round((avg(guard_node) or 0) - (avg(base_node) or 0), 4),
        "baseline_edge_f1_mean": avg(base_edge),
        "refined_edge_f1_mean": avg(ref_edge),
        "guarded_edge_f1_mean": avg(guard_edge),
        "delta_refined_edge": round((avg(ref_edge) or 0) - (avg(base_edge) or 0), 4),
        "delta_guarded_edge": round((avg(guard_edge) or 0) - (avg(base_edge) or 0), 4),
    }
    (run_dir / "guarded_per_record.json").write_text(
        json.dumps(guarded, indent=2), encoding="utf-8"
    )
    (run_dir / "guarded_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs",
        nargs="+",
        default=["annotation_scale_147", "full114", "half57"],
        help="Run subdirectories under q2_verify_refine/google_gemini-3-flash-preview",
    )
    ap.add_argument("--epsilon", type=float, default=0.0)
    args = ap.parse_args()

    summaries = []
    for run in args.runs:
        run_dir = Q2 / run
        if not (run_dir / "per_record.json").exists():
            print(f"[skip] missing {run_dir / 'per_record.json'}")
            continue
        summary = apply_guard(run_dir, args.epsilon)
        summaries.append(summary)
        print(json.dumps(summary, indent=2))

    out = Q2 / "guarded_compare.json"
    out.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"[ok] wrote {out}")


if __name__ == "__main__":
    main()
