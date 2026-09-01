#!/usr/bin/env python3
"""
2-point rate-distortion curves from tech vs human paired texts (existing data).

Usage::
    python3 compute_rd_two_point.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "mining" / "rd_two_point_tech_human.json"
from eer.text_layout import text_abspath


def tokens(s: str) -> int:
    return max(1, len(s.split()))


def mget(methods: dict, method: str, key: str) -> Optional[float]:
    m = methods.get(method) or {}
    if "." in key:
        cur: Any = m
        for p in key.split("."):
            if not isinstance(cur, dict):
                return None
            cur = cur.get(p)
        return float(cur) if isinstance(cur, (int, float)) else None
    v = m.get(key)
    return float(v) if isinstance(v, (int, float)) else None


def main() -> None:
    paired = json.loads((EVAL / "tech_vs_human" / "paired_deltas.json").read_text())
    llama = {
        r["id"]: r
        for r in json.loads(
            (EVAL / "scaled_free" / "meta-llama_llama-3.1-8b-instruct" / "per_record.json").read_text()
        )
    }
    human = {
        r["id"]: r
        for r in json.loads((EVAL / "tech_vs_human" / "per_record.json").read_text())
    }

    points: List[Dict[str, Any]] = []
    for p in paired.get("pairs") or []:
        rid = p["id"]
        tp = text_abspath(RESEARCH / "Dataset", rid, "technical")
        hp = text_abspath(RESEARCH / "Dataset", rid, "human")
        t_txt = tp.read_text(encoding="utf-8") if tp.exists() else ""
        h_txt = hp.read_text(encoding="utf-8") if hp.exists() else ""
        tr = llama.get(rid)
        hr = human.get(rid)
        if not tr or not hr:
            continue
        t_f1 = mget(tr["methods"], "ged_smatch", "fact_metrics.f1") or mget(
            tr["methods"], "decomposed_scoring", "node_f1"
        )
        h_f1 = mget(hr["methods"], "ged_smatch", "fact_metrics.f1") or mget(
            hr["methods"], "decomposed_scoring", "node_f1"
        )
        # distortion proxy = 1 - f1
        t_tok, h_tok = tokens(t_txt), tokens(h_txt)
        points.append(
            {
                "id": rid,
                "tech": {
                    "n_tokens": t_tok,
                    "n_chars": len(t_txt),
                    "reconstruction_f1": t_f1,
                    "distortion": round(1.0 - (t_f1 or 0), 4),
                    "efficiency_f1_per_100tok": round(100 * (t_f1 or 0) / t_tok, 4),
                },
                "human": {
                    "n_tokens": h_tok,
                    "n_chars": len(h_txt),
                    "reconstruction_f1": h_f1,
                    "distortion": round(1.0 - (h_f1 or 0), 4),
                    "efficiency_f1_per_100tok": round(100 * (h_f1 or 0) / h_tok, 4),
                },
            }
        )

    def avg(key_path):
        # key_path like tech.n_tokens
        side, field = key_path.split(".", 1)
        xs = [p[side][field] for p in points if p[side].get(field) is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    out = {
        "note": (
            "Supplementary diagnostic only — not a trained rate-distortion optimizer. "
            "Two operating points per hard schema (tech vs human text) under Llama extract."
        ),
        "n_paired": len(points),
        "means": {
            "tech_tokens": avg("tech.n_tokens"),
            "human_tokens": avg("human.n_tokens"),
            "tech_f1": avg("tech.reconstruction_f1"),
            "human_f1": avg("human.reconstruction_f1"),
            "tech_efficiency": avg("tech.efficiency_f1_per_100tok"),
            "human_efficiency": avg("human.efficiency_f1_per_100tok"),
            "tech_distortion": avg("tech.distortion"),
            "human_distortion": avg("human.distortion"),
        },
        "reading": (
            "Human texts are longer (higher rate) but lower reconstruction F1 "
            "(higher distortion) → dominated operating point vs tech on this slice."
        ),
        "points": points,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ok] → {OUT}")
    print(json.dumps(out["means"], indent=2))


if __name__ == "__main__":
    main()
