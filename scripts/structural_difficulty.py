#!/usr/bin/env python3
"""
Structural difficulty features beyond entity+relationship count.

Usage::
    python3 structural_difficulty.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from eer import UnifiedDataset
from eer.ir import BinaryRelationship, ISARelationship

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "mining" / "structural_difficulty.json"


def features(rec) -> Dict[str, Any]:
    g = rec.to_graph()
    n_e = len(g.entities)
    n_r = len(g.relationships)
    size = n_e + n_r
    isa = sum(1 for r in g.relationships if isinstance(r, ISARelationship))
    mn = 0
    for r in g.relationships:
        if isinstance(r, BinaryRelationship) and r.cardinality:
            cards = [c.lower() for c in r.cardinality]
            if any("n" in c or "m" in c or "*" in c for c in cards):
                # crude M:N: two sides many
                many = sum(1 for c in cards if c in ("n", "m", "n:m", "m:n", "*") or "n" == c[-1:])
                if many >= 2 or "n" in "".join(cards) and cards.count("1") == 0:
                    mn += 1
                elif len(cards) >= 2 and cards[0] not in ("1", "0..1") and cards[1] not in ("1", "0..1"):
                    mn += 1
    weak = sum(1 for e in g.entities.values() if e.weak)
    n_attr = sum(len(e.attributes) for e in g.entities.values())
    composite = sum(
        1
        for e in g.entities.values()
        for a in e.attributes
        if (a.role or "") == "composite"
    )
    # structural score: size + 2*ISA + 2*MN + weak + composites
    structural = size + 2 * isa + 2 * mn + weak + composite
    band = "small" if size <= 8 else ("medium" if size <= 14 else "large")
    return {
        "id": rec.id,
        "source": rec.source,
        "size": size,
        "size_band": band,
        "n_entities": n_e,
        "n_relationships": n_r,
        "n_isa": isa,
        "n_mn_like": mn,
        "n_weak": weak,
        "n_attributes": n_attr,
        "n_composite_attrs": composite,
        "structural_score": structural,
        "attr_density": round(n_attr / max(n_e, 1), 3),
    }


def pearson(xs, ys):
    n = len(xs)
    if n < 5:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx < 1e-12 or deny < 1e-12:
        return None
    return round(num / (denx * deny), 4)


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ds = UnifiedDataset.load()
    free = {
        r["id"]: r
        for r in json.loads(
            (EVAL / "scaled_free" / "openai_gpt-oss-20b-free" / "per_record.json").read_text()
        )
    }
    rows = []
    for rec in ds.records:
        if rec.source not in ("books", "internet"):
            continue
        if rec.id not in free:
            continue
        try:
            feat = features(rec)
        except Exception:
            continue
        fr = free[rec.id]
        methods = fr.get("methods") or {}
        feat["node_f1"] = (methods.get("decomposed_scoring") or {}).get("node_f1")
        feat["edge_f1"] = (methods.get("decomposed_scoring") or {}).get("edge_f1")
        feat["procedural"] = dig_proc(methods)
        feat["cycle"] = (methods.get("cycle_consistency") or {}).get("cycle_score")
        rows.append(feat)

    def corr(feat_key, metric):
        pairs = [
            (r[feat_key], r[metric])
            for r in rows
            if isinstance(r.get(feat_key), (int, float)) and isinstance(r.get(metric), (int, float))
        ]
        if len(pairs) < 5:
            return None
        xs, ys = zip(*pairs)
        return pearson(list(xs), list(ys))

    summary = {
        "n": len(rows),
        "note": (
            "Size band (entity+rel count) is thin. Structural score adds ISA, M:N-like, "
            "weak entities, composites. Compare correlations with procedural/node F1."
        ),
        "correlations": {
            "size_vs_procedural": corr("size", "procedural"),
            "structural_score_vs_procedural": corr("structural_score", "procedural"),
            "size_vs_node_f1": corr("size", "node_f1"),
            "structural_score_vs_node_f1": corr("structural_score", "node_f1"),
            "n_isa_vs_procedural": corr("n_isa", "procedural"),
            "n_mn_like_vs_procedural": corr("n_mn_like", "procedural"),
            "size_vs_cycle": corr("size", "cycle"),
            "structural_score_vs_cycle": corr("structural_score", "cycle"),
        },
        "records": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ok] → {OUT}")
    print(json.dumps(summary["correlations"], indent=2))


def dig_proc(methods: dict) -> Optional[float]:
    p = methods.get("declarative_procedural") or {}
    v = (p.get("procedural") or {}).get("procedural_accuracy")
    if isinstance(v, (int, float)):
        return float(v)
    v = p.get("procedural_accuracy")
    return float(v) if isinstance(v, (int, float)) else None


if __name__ == "__main__":
    main()
