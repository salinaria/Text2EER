#!/usr/bin/env python3
"""
Offline inventory-guard Pareto sweep on cached F vs F_Q2 graphs.

Varies match_thresh in {0.6, 0.75, 0.8} and churn / max_new_* in {1, 2, 3}.
No LLM calls.

Usage::
    cd Research/Codes
    python3 -u run_guard_threshold_sweep.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.inventory_guard import apply_inventory_guard, classify_repair
from eer.pipeline import canonicalize_and_validate

RESEARCH = Path(__file__).resolve().parents[1]
STACK = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "stack_f_q2_cs20_gpt55_openai_gpt-5.5"
)
SCALE = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "scale_afgi_cs_layman_openai_gpt-5.3-chat"
    / "cells"
    / "human_case_studies"
)
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "guard_threshold_sweep"


def score_all(gold, pred_graph) -> Dict[str, float]:
    dec = score_decomposed(pred_graph, gold)
    proc = score_procedural_application(pred_graph, gold)
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }


def mean_of(rows: List[Dict[str, float]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        xs = [float(r[k]) for r in rows if k in r]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    out["n"] = float(len(rows))
    return out


def load_json(path: Path) -> Dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    cells = json.loads((STACK / "per_cell.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in cells if r.get("ok")]
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}

    packed: List[Dict[str, Any]] = []
    for rid in ids:
        rec = by_id.get(rid)
        if not rec:
            continue
        gold = rec.to_graph()
        f_cell = load_json(SCALE / rid / "F_fact_direct.json")
        fev_cell = load_json(STACK / "cells" / f"{rid}.json")
        if not f_cell or not fev_cell:
            continue
        f_json = f_cell.get("predicted_json")
        fev_json = fev_cell.get("predicted_json_F_Q2")
        inv = f_cell.get("audited_inventory") or f_cell.get("inventory") or {}
        if not f_json or not fev_json:
            continue
        f_g = canonicalize_and_validate(f_json).graph
        fev_g = canonicalize_and_validate(fev_json).graph
        f_scores = score_all(gold, f_g)
        fev_scores = score_all(gold, fev_g)
        packed.append(
            {
                "id": rid,
                "inv": inv,
                "f_g": f_g,
                "fev_g": fev_g,
                "f_scores": f_scores,
                "fev_scores": fev_scores,
            }
        )

    metrics = ["node_f1", "edge_f1", "procedural"]
    rows: List[Dict[str, Any]] = []
    for thresh in (0.6, 0.75, 0.8):
        for budget in (1, 2, 3):
            chosen: List[Dict[str, float]] = []
            n_accept = 0
            repairs: Dict[str, int] = {}
            for item in packed:
                scores, acc, _why, _rep = apply_inventory_guard(
                    item["inv"],
                    item["f_g"],
                    item["fev_g"],
                    item["f_scores"],
                    item["fev_scores"],
                    match_thresh=thresh,
                    max_entity_churn=budget,
                    max_rel_churn=budget,
                    max_new_entities=budget,
                    max_new_rels=budget,
                )
                chosen.append(scores)
                n_accept += int(acc)
                lab = classify_repair(item["f_scores"], item["fev_scores"], acc)
                repairs[lab] = repairs.get(lab, 0) + 1
            means = mean_of(chosen, metrics)
            rows.append(
                {
                    "match_thresh": thresh,
                    "churn_budget": budget,
                    "n": len(packed),
                    "n_accept": n_accept,
                    "accept_rate": round(n_accept / len(packed), 4) if packed else 0.0,
                    "means": means,
                    "repair": repairs,
                }
            )

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sweep.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = [
        "# Inventory-guard threshold sweep (cached F vs F_Q2, n={})".format(len(packed)),
        "",
        "Default published setting: match_thresh=0.75, churn/max_new=2.",
        "",
        "| thresh | budget | accept | node | edge | proc |",
        "|-------:|-------:|-------:|-----:|-----:|-----:|",
    ]
    for r in rows:
        m = r["means"]
        star = ""
        if r["match_thresh"] == 0.75 and r["churn_budget"] == 2:
            star = " *"
        lines.append(
            f"| {r['match_thresh']:.2f} | {r['churn_budget']} | "
            f"{r['n_accept']}/{r['n']} ({r['accept_rate']:.2f}) | "
            f"{m['node_f1']:.3f} | {m['edge_f1']:.3f} | {m['procedural']:.3f} |{star}"
        )
    lines += ["", "\\* default deployable setting.", ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
