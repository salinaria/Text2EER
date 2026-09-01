#!/usr/bin/env python3
"""
Compare multiple no-gold canonicalize rewrite methods against raw + prior arms.

Loads rewrite_per_record.json from each method eval dir and scores paired
mean node / edge / proc / soft-text on shared ids × conditions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


EVAL = Path(__file__).resolve().parents[1] / "Experiments" / "eval_methods"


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


def load_rows(root: Path, cond: str, name: str) -> Dict[str, dict]:
    p = root / cond / name
    if not p.exists():
        return {}
    return {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))}


def mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arms",
        nargs="+",
        required=True,
        help="name=path pairs, e.g. raw_ref=... strict=... twostep=...",
    )
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=["T1_indirection", "T6_all"],
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for method_compare.md / .json",
    )
    args = ap.parse_args()

    arms: Dict[str, Path] = {}
    for spec in args.arms:
        if "=" not in spec:
            raise SystemExit(f"Bad arm spec {spec!r}; use name=path")
        name, path = spec.split("=", 1)
        arms[name] = Path(path)

    # Prefer raw rows from first available method dir (same raw for pilot).
    raw_source = next(iter(arms.values()))
    report: Dict[str, Any] = {
        "arms": {k: str(v) for k, v in arms.items()},
        "conditions": {},
    }
    lines = [
        "# No-gold rewrite methods vs raw",
        "",
        "All methods below never see gold facts in the rewrite prompt.",
        "",
        "Arms:",
    ]
    for k, v in arms.items():
        lines.append(f"- `{k}`: `{v.name}`")
    lines.append("")

    goal_hits = []

    for cond in args.conditions:
        raw = load_rows(raw_source, cond, "raw_per_record.json")
        method_rows = {
            name: load_rows(path, cond, "rewrite_per_record.json")
            for name, path in arms.items()
        }
        # Intersect ids present in raw and all rewrite arms that have data.
        present = [n for n, rows in method_rows.items() if rows]
        if not present or not raw:
            lines.extend([f"## {cond}", "", "_Missing raw or rewrite rows._", ""])
            continue
        ids = set(raw)
        for n in present:
            ids &= set(method_rows[n])
        ids = sorted(ids)
        if not ids:
            lines.extend([f"## {cond}", "", "_No overlapping ids._", ""])
            continue

        col: Dict[str, List[float]] = {"raw_node": [], "raw_edge": [], "raw_proc": [], "raw_soft": []}
        for name in present:
            col[f"{name}_node"] = []
            col[f"{name}_edge"] = []
            col[f"{name}_proc"] = []
            col[f"{name}_soft"] = []
            col[f"{name}_dnode"] = []

        for rid in ids:
            r = raw[rid]
            rn = metric(r, "decomposed_scoring", "node_f1")
            re = metric(r, "decomposed_scoring", "edge_f1")
            rp = metric(r, "declarative_procedural", "procedural.procedural_accuracy")
            rs = float(r.get("text_soft_recall") or 0.0)
            if rn is not None:
                col["raw_node"].append(rn)
            if re is not None:
                col["raw_edge"].append(re)
            if rp is not None:
                col["raw_proc"].append(rp)
            col["raw_soft"].append(rs)
            for name in present:
                b = method_rows[name][rid]
                bn = metric(b, "decomposed_scoring", "node_f1")
                be = metric(b, "decomposed_scoring", "edge_f1")
                bp = metric(b, "declarative_procedural", "procedural.procedural_accuracy")
                bs = float(b.get("text_soft_recall") or 0.0)
                if bn is not None:
                    col[f"{name}_node"].append(bn)
                if be is not None:
                    col[f"{name}_edge"].append(be)
                if bp is not None:
                    col[f"{name}_proc"].append(bp)
                col[f"{name}_soft"].append(bs)
                if rn is not None and bn is not None:
                    col[f"{name}_dnode"].append(bn - rn)

        summary = {
            "n": len(ids),
            "ids": ids,
            "raw": {
                "node": mean(col["raw_node"]),
                "edge": mean(col["raw_edge"]),
                "proc": mean(col["raw_proc"]),
                "soft": mean(col["raw_soft"]),
            },
            "methods": {},
        }
        lines.extend(
            [
                f"## {cond} (n={len(ids)})",
                "",
                "| Arm | Node F1 | Edge F1 | Proc | Text soft | Δ node vs raw |",
                "|-----|--------:|--------:|-----:|----------:|--------------:|",
                (
                    f"| **Raw** | {summary['raw']['node']} | {summary['raw']['edge']} | "
                    f"{summary['raw']['proc']} | {summary['raw']['soft']} | 0 |"
                ),
            ]
        )
        for name in present:
            dn = mean(col[f"{name}_dnode"])
            row = {
                "node": mean(col[f"{name}_node"]),
                "edge": mean(col[f"{name}_edge"]),
                "proc": mean(col[f"{name}_proc"]),
                "soft": mean(col[f"{name}_soft"]),
                "delta_node_vs_raw": dn,
            }
            summary["methods"][name] = row
            beat = dn is not None and dn > 0
            goal_hits.append((cond, name, beat, dn))
            mark = " ✅" if beat else ""
            lines.append(
                f"| {name}{mark} | {row['node']} | {row['edge']} | {row['proc']} | "
                f"{row['soft']} | {dn:+} |"
                if dn is not None
                else f"| {name} | {row['node']} | {row['edge']} | {row['proc']} | {row['soft']} | — |"
            )
        lines.append("")
        report["conditions"][cond] = summary

    lines.extend(
        [
            "## Goal check",
            "",
            "Methods that beat raw on node F1 (✅ above):",
            "",
        ]
    )
    any_beat = False
    for cond, name, beat, dn in goal_hits:
        if beat:
            any_beat = True
            lines.append(f"- `{name}` on `{cond}`: Δnode={dn:+}")
    if not any_beat:
        lines.append("- _None in this batch beat raw on node F1._")
    lines.append("")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "method_compare.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (args.out / "method_compare.md").write_text("\n".join(lines), encoding="utf-8")
    print((args.out / "method_compare.md").read_text(encoding="utf-8"))
    print(f"[wrote] {args.out / 'method_compare.md'}")


if __name__ == "__main__":
    main()
