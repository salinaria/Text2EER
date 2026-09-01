#!/usr/bin/env python3
"""Summarize negfix_* ablation stacks (Direct vs FEV proc)."""

from __future__ import annotations

import json
from pathlib import Path

PILOT = Path(__file__).resolve().parents[1] / "Experiments/eval_methods/fact_preserving_pilot"


def main() -> None:
    rows = []
    for p in sorted(PILOT.glob("negfix_*")):
        sfile = p / "summary.json"
        if not sfile.exists():
            cells = list((p / "cells").glob("*.json")) if (p / "cells").is_dir() else []
            if not cells:
                continue
            scores = [json.loads(c.read_text())["scores"] for c in cells if json.loads(c.read_text()).get("ok")]
            if not scores:
                continue
            a = sum(x["A"]["procedural"] for x in scores) / len(scores)
            f = sum(x["F_Q2"]["procedural"] for x in scores) / len(scores)
            n = len(scores)
            partial = True
        else:
            s = json.loads(sfile.read_text())
            m = s["means"]
            a, f = m["A"]["procedural"], m["F_Q2"]["procedural"]
            n = int(s.get("n_ok") or 0)
            partial = False
        tag = p.name.replace("negfix_", "")
        rows.append((tag, a, f, f - a, n, partial))

    if not rows:
        print("No negfix stacks yet.")
        return

    print(f"{'tag':40} {'A':>6} {'FEV':>6} {'Δ':>7} {'n':>4} partial")
    print("-" * 72)
    for tag, a, f, d, n, partial in sorted(rows):
        mark = " ***" if d < -0.01 else (" ++" if d > 0.05 else "")
        print(f"{tag:40} {a:6.3f} {f:6.3f} {d:+7.3f} {n:4d} {'Y' if partial else 'N'}{mark}")


if __name__ == "__main__":
    main()
