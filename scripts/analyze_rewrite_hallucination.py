#!/usr/bin/env python3
"""
Offline hallucination check for canonicalization-rewrite outputs.

Reads existing canonicalize_rewrite per-record JSON files and compares
raw noisy, rewritten, and technical arms on strict hallucination metrics:

- strict_hallucination.rate
- strict_extra_count
- raw_extra_count
- whitelist-adjusted node precision

No API calls.
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional


ROOT = (
    Path(__file__).resolve().parents[1]
    / "Experiments"
    / "eval_methods"
    / "canonicalize_rewrite"
    / "noise_pilot_gpt12"
)


def dig(obj: Dict[str, Any], path: str) -> Optional[float]:
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return float(cur) if isinstance(cur, (int, float)) else None


def load_rows(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))}


def metric(row: dict, name: str) -> Optional[float]:
    if name == "strict_rate":
        return dig(row, "methods.decoupled_metrics.strict_hallucination.rate")
    if name == "strict_extra_count":
        return dig(row, "methods.decoupled_metrics.strict_hallucination.strict_extra_count")
    if name == "raw_extra_count":
        return dig(row, "methods.decoupled_metrics.strict_hallucination.raw_extra_count")
    if name == "whitelisted_extra_count":
        return dig(
            row,
            "methods.decoupled_metrics.strict_hallucination.whitelisted_extra_count",
        )
    if name == "whitelist_adjusted_node_precision":
        return dig(
            row,
            "methods.decomposed_scoring.whitelist_adjusted_node_precision",
        )
    if name == "node_f1":
        return dig(row, "methods.decomposed_scoring.node_f1")
    if name == "soft_f1":
        return dig(row, "fact.soft_f1")
    return None


def summarize_values(vals: List[float]) -> dict:
    return {
        "n": len(vals),
        "mean": round(mean(vals), 4) if vals else None,
        "min": round(min(vals), 4) if vals else None,
        "max": round(max(vals), 4) if vals else None,
    }


def analyze(root: Path) -> dict:
    """Compare strict hallucination metrics across tech/raw/rewrite arms."""
    tech = load_rows(root / "tech" / "per_record.json")
    conditions = sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith("T") and (p / "rewrite_per_record.json").exists()
    )
    conditions += sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir()
        and not p.name.startswith("T")
        and (p / "rewrite_per_record.json").exists()
    )
    metrics = [
        "strict_rate",
        "strict_extra_count",
        "raw_extra_count",
        "whitelisted_extra_count",
        "whitelist_adjusted_node_precision",
        "node_f1",
        "soft_f1",
    ]
    result: Dict[str, Any] = {"root": str(root), "conditions": {}}

    for cond in conditions:
        raw = load_rows(root / cond / "raw_per_record.json")
        rewrite = load_rows(root / cond / "rewrite_per_record.json")
        ids = sorted(set(tech) & set(raw) & set(rewrite))
        rows = []
        for rid in ids:
            row = {"id": rid}
            for arm, source in (("tech", tech), ("raw", raw), ("rewrite", rewrite)):
                row[arm] = {m: metric(source[rid], m) for m in metrics}
            row["delta_rewrite_minus_raw"] = {
                m: (
                    round(row["rewrite"][m] - row["raw"][m], 4)
                    if row["rewrite"][m] is not None and row["raw"][m] is not None
                    else None
                )
                for m in metrics
            }
            row["delta_rewrite_minus_tech"] = {
                m: (
                    round(row["rewrite"][m] - row["tech"][m], 4)
                    if row["rewrite"][m] is not None and row["tech"][m] is not None
                    else None
                )
                for m in metrics
            }
            rows.append(row)

        overall: Dict[str, Any] = {"n": len(rows), "arms": {}, "deltas": {}}
        for arm in ("tech", "raw", "rewrite"):
            overall["arms"][arm] = {
                m: summarize_values(
                    [r[arm][m] for r in rows if isinstance(r[arm].get(m), (int, float))]
                )
                for m in metrics
            }
        for dname in ("delta_rewrite_minus_raw", "delta_rewrite_minus_tech"):
            overall["deltas"][dname] = {
                m: summarize_values(
                    [r[dname][m] for r in rows if isinstance(r[dname].get(m), (int, float))]
                )
                for m in metrics
            }
        # Count whether rewrite worsens strict hallucination relative to raw/tech.
        overall["strict_rate_worse_than_raw"] = sum(
            1
            for r in rows
            if isinstance(r["delta_rewrite_minus_raw"]["strict_rate"], (int, float))
            and r["delta_rewrite_minus_raw"]["strict_rate"] > 0
        )
        overall["strict_rate_worse_than_tech"] = sum(
            1
            for r in rows
            if isinstance(r["delta_rewrite_minus_tech"]["strict_rate"], (int, float))
            and r["delta_rewrite_minus_tech"]["strict_rate"] > 0
        )
        result["conditions"][cond] = {"overall": overall, "rows": rows}

    (root / "hallucination_check.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    lines = [
        "# Canonicalization Rewrite — Hallucination Check",
        "",
        "Lower strict hallucination rate / strict extras is better. Positive deltas mean rewrite added hallucination risk.",
        "",
        "| Condition | n | Raw strict rate | Rewrite strict rate | Tech strict rate | Δ rew-raw | Δ rew-tech | Worse than raw | Worse than tech |",
        "|-----------|--:|----------------:|--------------------:|-----------------:|----------:|-----------:|---------------:|----------------:|",
    ]
    for cond, data in result["conditions"].items():
        o = data["overall"]
        raw = o["arms"]["raw"]["strict_rate"]["mean"]
        rew = o["arms"]["rewrite"]["strict_rate"]["mean"]
        tech_m = o["arms"]["tech"]["strict_rate"]["mean"]
        d_raw = o["deltas"]["delta_rewrite_minus_raw"]["strict_rate"]["mean"]
        d_tech = o["deltas"]["delta_rewrite_minus_tech"]["strict_rate"]["mean"]
        lines.append(
            f"| {cond} | {o['n']} | {raw:.3f} | {rew:.3f} | {tech_m:.3f} | "
            f"{d_raw:+.3f} | {d_tech:+.3f} | {o['strict_rate_worse_than_raw']} | "
            f"{o['strict_rate_worse_than_tech']} |"
        )

    lines += [
        "",
        "## Reading",
        "",
        "- If rewrite improves node F1 while strict hallucination rate also rises, the rewrite result is not a clean win.",
        "- If rewrite is no worse than raw and close to tech on strict rate, the rewrite is safer to report.",
        "- This check is offline and uses existing whitelist/decoupled metrics; no new API calls.",
        "",
    ]
    (root / "hallucination_check.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="canonicalize_rewrite run directory",
    )
    args = ap.parse_args()
    root = args.root.resolve()
    analyze(root)
    print((root / "hallucination_check.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
