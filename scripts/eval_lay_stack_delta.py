#!/usr/bin/env python3
"""Score a FEV stack pilot: mean delta deployable F_Q2 vs Direct A."""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_rows(stack_dir: Path) -> list:
    pc = stack_dir / "per_cell.json"
    if pc.exists():
        return [r for r in json.loads(pc.read_text(encoding="utf-8")) if r.get("ok")]
    rows = []
    cells = stack_dir / "cells"
    if cells.is_dir():
        for p in sorted(cells.glob("*.json")):
            row = json.loads(p.read_text(encoding="utf-8"))
            if row.get("ok"):
                rows.append(row)
    return rows


def summarize(rows: list) -> dict:
    if not rows:
        return {"n": 0, "delta": -1.0, "a": 0.0, "fq2": 0.0, "wins": 0, "losses": 0}
    a, fq = [], []
    wins = losses = 0
    for r in rows:
        sc = r.get("scores") or {}
        ap = float(sc["A"]["procedural"])
        fp = float(sc["F_Q2"]["procedural"])
        a.append(ap)
        fq.append(fp)
        if fp > ap + 1e-9:
            wins += 1
        elif fp < ap - 1e-9:
            losses += 1
    ma, mf = st.mean(a), st.mean(fq)
    return {
        "n": len(rows),
        "a": round(ma, 4),
        "fq2": round(mf, 4),
        "delta": round(mf - ma, 4),
        "wins": wins,
        "losses": losses,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-root", type=Path, required=True)
    ap.add_argument("--tag-glob", required=True, help="e.g. stack_f_q2_goldfree_pilot24_hybrid_ollama_qwen*")
    ap.add_argument("--min-delta", type=float, default=0.02)
    args = ap.parse_args()

    matches = sorted(args.pilot_root.glob(args.tag_glob))
    if not matches:
        print(json.dumps({"ok": False, "reason": "no stack dir", "glob": args.tag_glob}))
        sys.exit(1)
    d = matches[-1]
    rows = load_rows(d)
    s = summarize(rows)
    s["stack"] = d.name
    s["ok"] = s["n"] >= 12 and s["delta"] >= args.min_delta
    print(json.dumps(s, indent=2))
    sys.exit(0 if s["ok"] else 2)


if __name__ == "__main__":
    main()
