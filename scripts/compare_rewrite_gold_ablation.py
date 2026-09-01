#!/usr/bin/env python3
"""
Compare canonicalize-rewrite arms: gold-fact checklist vs source-text-only.

Reads existing with-gold pilot results and a no-gold batch, then reports
paired mean node / edge / proc / soft-text metrics on shared IDs × conditions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


EVAL = Path(__file__).resolve().parents[1] / "Experiments" / "eval_methods"
CORE = [
    ("decomposed_scoring", "node_f1", "node_f1"),
    ("decomposed_scoring", "edge_f1", "edge_f1"),
    ("declarative_procedural", "procedural.procedural_accuracy", "proc_acc"),
]


def dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def metric(row: dict, method: str, key: str) -> Optional[float]:
    m = (row.get("methods") or {}).get(method) or {}
    v = dig(m, key) if "." in key else m.get(key)
    return float(v) if isinstance(v, (int, float)) else None


def load_arm_rows(root: Path, cond: str) -> Dict[str, dict]:
    """Load rewrite_per_record keyed by id (plus raw for reference)."""
    rew_path = root / cond / "rewrite_per_record.json"
    if not rew_path.exists():
        return {}
    return {r["id"]: r for r in json.loads(rew_path.read_text(encoding="utf-8"))}


def load_raw_rows(root: Path, cond: str) -> Dict[str, dict]:
    p = root / cond / "raw_per_record.json"
    if not p.exists():
        return {}
    return {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))}


def mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--with-gold",
        type=Path,
        default=EVAL / "canonicalize_rewrite" / "noise_pilot_gpt12",
        help="Directory of gold-checklist rewrite eval (default: noise_pilot_gpt12)",
    )
    ap.add_argument(
        "--no-gold",
        type=Path,
        required=True,
        help="Directory of no-gold rewrite eval batch",
    )
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=["T1_indirection", "T6_all"],
    )
    args = ap.parse_args()

    report: Dict[str, Any] = {
        "with_gold_dir": str(args.with_gold),
        "no_gold_dir": str(args.no_gold),
        "conditions": {},
        "overall": {},
    }
    lines = [
        "# Gold-fact ablation: canonicalize rewrite",
        "",
        f"- **With gold checklist:** `{args.with_gold.name}`",
        f"- **No gold in prompt:** `{args.no_gold.name}`",
        "",
        "Rewrite model still soft-gated offline against gold; only the *prompt* differs.",
        "",
    ]

    pooled_gap_node: List[float] = []

    for cond in args.conditions:
        gold = load_arm_rows(args.with_gold, cond)
        bare = load_arm_rows(args.no_gold, cond)
        raw_g = load_raw_rows(args.with_gold, cond)
        raw_b = load_raw_rows(args.no_gold, cond) or raw_g
        ids = sorted(set(gold) & set(bare))
        if not ids:
            lines.append(f"## {cond}")
            lines.append("")
            lines.append("_No overlapping rewrite rows._")
            lines.append("")
            continue

        cols: Dict[str, List[float]] = {
            "raw_node": [],
            "with_gold_node": [],
            "no_gold_node": [],
            "raw_edge": [],
            "with_gold_edge": [],
            "no_gold_edge": [],
            "raw_proc": [],
            "with_gold_proc": [],
            "no_gold_proc": [],
            "with_gold_soft": [],
            "no_gold_soft": [],
            "gap_node_with_minus_no": [],
        }
        pairs = []
        for rid in ids:
            g, b = gold[rid], bare[rid]
            r = raw_b.get(rid) or raw_g.get(rid) or {}
            row = {"id": rid}
            gn = metric(g, "decomposed_scoring", "node_f1")
            bn = metric(b, "decomposed_scoring", "node_f1")
            rn = metric(r, "decomposed_scoring", "node_f1") if r else None
            ge = metric(g, "decomposed_scoring", "edge_f1")
            be = metric(b, "decomposed_scoring", "edge_f1")
            re = metric(r, "decomposed_scoring", "edge_f1") if r else None
            gp = metric(g, "declarative_procedural", "procedural.procedural_accuracy")
            bp = metric(b, "declarative_procedural", "procedural.procedural_accuracy")
            rp = (
                metric(r, "declarative_procedural", "procedural.procedural_accuracy")
                if r
                else None
            )
            gs = float(g.get("text_soft_recall") or 0.0)
            bs = float(b.get("text_soft_recall") or 0.0)
            if None not in (rn, gn, bn):
                cols["raw_node"].append(rn)
                cols["with_gold_node"].append(gn)
                cols["no_gold_node"].append(bn)
                cols["gap_node_with_minus_no"].append(gn - bn)
                pooled_gap_node.append(gn - bn)
            if None not in (re, ge, be):
                cols["raw_edge"].append(re)
                cols["with_gold_edge"].append(ge)
                cols["no_gold_edge"].append(be)
            if None not in (rp, gp, bp):
                cols["raw_proc"].append(rp)
                cols["with_gold_proc"].append(gp)
                cols["no_gold_proc"].append(bp)
            cols["with_gold_soft"].append(gs)
            cols["no_gold_soft"].append(bs)
            row.update(
                {
                    "raw_node": rn,
                    "with_gold_node": gn,
                    "no_gold_node": bn,
                    "gap_node": None if None in (gn, bn) else round(gn - bn, 4),
                    "with_gold_soft_recall": round(gs, 4),
                    "no_gold_soft_recall": round(bs, 4),
                }
            )
            pairs.append(row)

        summary = {
            "n": len(ids),
            "ids": ids,
            "raw_node_mean": mean(cols["raw_node"]),
            "with_gold_node_mean": mean(cols["with_gold_node"]),
            "no_gold_node_mean": mean(cols["no_gold_node"]),
            "delta_with_gold_minus_raw": mean(
                [a - b for a, b in zip(cols["with_gold_node"], cols["raw_node"])]
            ),
            "delta_no_gold_minus_raw": mean(
                [a - b for a, b in zip(cols["no_gold_node"], cols["raw_node"])]
            ),
            "gap_node_with_minus_no": mean(cols["gap_node_with_minus_no"]),
            "raw_edge_mean": mean(cols["raw_edge"]),
            "with_gold_edge_mean": mean(cols["with_gold_edge"]),
            "no_gold_edge_mean": mean(cols["no_gold_edge"]),
            "raw_proc_mean": mean(cols["raw_proc"]),
            "with_gold_proc_mean": mean(cols["with_gold_proc"]),
            "no_gold_proc_mean": mean(cols["no_gold_proc"]),
            "with_gold_soft_mean": mean(cols["with_gold_soft"]),
            "no_gold_soft_mean": mean(cols["no_gold_soft"]),
            "pairs": pairs,
        }
        report["conditions"][cond] = summary

        lines.extend(
            [
                f"## {cond} (n={summary['n']})",
                "",
                "| Arm | Node F1 | Edge F1 | Proc acc | Text soft recall | Δ node vs raw |",
                "|-----|--------:|--------:|---------:|-----------------:|--------------:|",
                (
                    f"| Raw noisy | {summary['raw_node_mean']} | "
                    f"{summary['raw_edge_mean']} | {summary['raw_proc_mean']} | — | — |"
                ),
                (
                    f"| Rewrite **with gold** | {summary['with_gold_node_mean']} | "
                    f"{summary['with_gold_edge_mean']} | {summary['with_gold_proc_mean']} | "
                    f"{summary['with_gold_soft_mean']} | "
                    f"{summary['delta_with_gold_minus_raw']:+} |"
                    if summary["delta_with_gold_minus_raw"] is not None
                    else ""
                ),
                (
                    f"| Rewrite **no gold** | {summary['no_gold_node_mean']} | "
                    f"{summary['no_gold_edge_mean']} | {summary['no_gold_proc_mean']} | "
                    f"{summary['no_gold_soft_mean']} | "
                    f"{summary['delta_no_gold_minus_raw']:+} |"
                    if summary["delta_no_gold_minus_raw"] is not None
                    else ""
                ),
                "",
                (
                    f"**Gap (with-gold − no-gold) on node F1:** "
                    f"`{summary['gap_node_with_minus_no']}` "
                    f"(positive → gold checklist inflates rewrite quality)"
                ),
                "",
            ]
        )

    report["overall"] = {
        "n_pairs": len(pooled_gap_node),
        "mean_gap_node_with_minus_no": mean(pooled_gap_node),
    }
    lines.extend(
        [
            "## Overall",
            "",
            f"- Paired cells (id×condition): **{report['overall']['n_pairs']}**",
            f"- Mean node gap (with-gold − no-gold): "
            f"**{report['overall']['mean_gap_node_with_minus_no']}**",
            "",
            "### Reading",
            "",
            "- If no-gold still lifts raw substantially, rewrite-as-register-fix is real.",
            "- If with-gold >> no-gold, prior scaffold gains overstate intervention utility.",
            "",
        ]
    )

    out_json = args.no_gold / "gold_ablation_compare.json"
    out_md = args.no_gold / "gold_ablation_compare.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"[wrote] {out_md}")
    print(f"[wrote] {out_json}")


if __name__ == "__main__":
    main()
