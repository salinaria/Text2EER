#!/usr/bin/env python3
"""
Offline matching-robustness experiment on cached FEV stack predictions.

Compares greedy vs Hungarian for soft fact / soft node / soft edge F1.
Exact node/edge F1 (paper primary) are matcher-independent and reported too.

Usage::
    cd Research/Codes
    python3 -u run_matching_robustness.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.decomposed import score_decomposed
from eer.facts import extract_facts
from eer.ir import BinaryRelationship, EERGraph, ISARelationship
from eer.pipeline import canonicalize_and_validate
from eer.semantic_match import (
    _match_pairs,
    label_similarity,
    match_facts_semantic,
    uniform_thresholds,
)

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
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "matching_robustness"


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", (s or "").lower())


def soft_fact_f1(gold, pred, *, matcher: str, thresh: Optional[float]) -> float:
    g = extract_facts(gold)
    p = extract_facts(pred)
    th = uniform_thresholds(thresh) if thresh is not None else None
    sem = match_facts_semantic(p, g, thresholds=th, matcher=matcher)  # type: ignore[arg-type]
    n_g, n_p = len(g), len(p)
    sp = sem.n_matched / n_p if n_p else 0.0
    sr = sem.n_matched / n_g if n_g else 0.0
    return (2 * sp * sr / (sp + sr)) if (sp + sr) else 0.0


def soft_node_f1(
    gold: EERGraph, pred: EERGraph, *, matcher: str, thresh: float
) -> float:
    """Entity F1 under soft label alignment (greedy or Hungarian)."""
    g_labs = list(gold.entities.keys())
    p_labs = list(pred.entities.keys())
    if not g_labs and not p_labs:
        return 1.0
    if not g_labs or not p_labs:
        return 0.0
    scores: List[Tuple[float, int, int]] = []
    for i, g in enumerate(g_labs):
        for j, p in enumerate(p_labs):
            if _norm(g) == _norm(p):
                scores.append((1.0, i, j))
            else:
                scores.append((label_similarity(g, p), i, j))
    pairs = _match_pairs(
        scores, len(g_labs), len(p_labs), thresh, matcher=matcher  # type: ignore[arg-type]
    )
    tp = len(pairs)
    prec = tp / len(p_labs)
    rec = tp / len(g_labs)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def soft_edge_f1(
    gold: EERGraph, pred: EERGraph, *, matcher: str, thresh: float
) -> float:
    """Relationship/ISA edge F1 under soft name+endpoint similarity."""

    def edges(graph: EERGraph) -> List[Tuple[str, Tuple[str, ...]]]:
        out = []
        for rel in graph.relationships:
            if isinstance(rel, BinaryRelationship):
                ends = tuple(sorted(_norm(e) for e in rel.entities))
                out.append((rel.name, ends))
            elif isinstance(rel, ISARelationship):
                for sub in rel.subclasses:
                    out.append(
                        (rel.rel_name or "IsA", (_norm(rel.superclass), _norm(sub)))
                    )
        return out

    g_e = edges(gold)
    p_e = edges(pred)
    if not g_e and not p_e:
        return 1.0
    if not g_e or not p_e:
        return 0.0
    scores: List[Tuple[float, int, int]] = []
    for i, (gn, ge) in enumerate(g_e):
        for j, (pn, pe) in enumerate(p_e):
            name_sc = label_similarity(gn, pn)
            if ge and pe:
                inter = len(set(ge) & set(pe))
                union = len(set(ge) | set(pe))
                end_sc = inter / union if union else 0.0
            else:
                end_sc = 0.0
            scores.append((0.45 * name_sc + 0.55 * end_sc, i, j))
    pairs = _match_pairs(
        scores, len(g_e), len(p_e), thresh, matcher=matcher  # type: ignore[arg-type]
    )
    tp = len(pairs)
    prec = tp / len(p_e)
    rec = tp / len(g_e)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def load_pred_json(rid: str, arm: str) -> Optional[Dict[str, Any]]:
    if arm == "A":
        p = SCALE / rid / "A_raw.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")).get("predicted_json")
    if arm == "F":
        p = SCALE / rid / "F_fact_direct.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")).get("predicted_json")
    if arm == "F_Q2":
        p = STACK / "cells" / f"{rid}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")).get("predicted_json_F_Q2")
    return None


def mean(xs: List[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stack", default=str(STACK))
    args = ap.parse_args()
    stack = Path(args.stack)
    cells = json.loads((stack / "per_cell.json").read_text(encoding="utf-8"))
    ids = [r["id"] for r in cells if r.get("ok")]
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}

    configs = [
        ("greedy", 0.55),
        ("hungarian", 0.55),
        ("greedy", 0.8),
        ("hungarian", 0.8),
        ("greedy", 0.9),
        ("hungarian", 0.9),
        ("greedy", 0.95),
        ("hungarian", 0.95),
    ]

    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {"configs": {}, "exact": {}, "n": 0}
    exact_a_node, exact_f_node = [], []
    exact_a_edge, exact_f_edge = [], []

    for rid in ids:
        rec = by_id.get(rid)
        if not rec:
            continue
        try:
            gold = rec.to_graph()
        except Exception:
            continue
        a_json = load_pred_json(rid, "A")
        f_json = load_pred_json(rid, "F_Q2")
        if not a_json or not f_json:
            continue
        # Prefer gold-guarded FEV: if stack rejected refine, use F draft instead.
        stack_cell = json.loads((stack / "cells" / f"{rid}.json").read_text(encoding="utf-8"))
        accepted = (stack_cell.get("refine_meta") or {}).get("F_Q2", {}).get("guard_accepted")
        if accepted is False:
            f_draft = load_pred_json(rid, "F")
            if f_draft:
                f_json = f_draft
        a_g = canonicalize_and_validate(a_json).graph
        f_g = canonicalize_and_validate(f_json).graph

        a_ex = score_decomposed(a_g, gold)
        f_ex = score_decomposed(f_g, gold)
        exact_a_node.append(float(a_ex["node_f1"]))
        exact_f_node.append(float(f_ex["node_f1"]))
        exact_a_edge.append(float(a_ex["edge_f1"]))
        exact_f_edge.append(float(f_ex["edge_f1"]))

        row: Dict[str, Any] = {"id": rid, "scores": {}}
        for matcher, thresh in configs:
            key = f"{matcher}_{thresh}"
            a_sf = soft_fact_f1(gold, a_g, matcher=matcher, thresh=thresh)
            f_sf = soft_fact_f1(gold, f_g, matcher=matcher, thresh=thresh)
            a_sn = soft_node_f1(gold, a_g, matcher=matcher, thresh=thresh)
            f_sn = soft_node_f1(gold, f_g, matcher=matcher, thresh=thresh)
            et = max(0.55, thresh - 0.05)
            a_se = soft_edge_f1(gold, a_g, matcher=matcher, thresh=et)
            f_se = soft_edge_f1(gold, f_g, matcher=matcher, thresh=et)
            row["scores"][key] = {
                "A_soft_fact_f1": round(a_sf, 4),
                "F_Q2_soft_fact_f1": round(f_sf, 4),
                "delta_soft_fact": round(f_sf - a_sf, 4),
                "A_soft_node_f1": round(a_sn, 4),
                "F_Q2_soft_node_f1": round(f_sn, 4),
                "delta_soft_node": round(f_sn - a_sn, 4),
                "A_soft_edge_f1": round(a_se, 4),
                "F_Q2_soft_edge_f1": round(f_se, 4),
                "delta_soft_edge": round(f_se - a_se, 4),
            }
        rows.append(row)

    summary["exact"] = {
        "A_node_f1": mean(exact_a_node),
        "F_Q2_node_f1": mean(exact_f_node),
        "delta_node": mean([f - a for a, f in zip(exact_a_node, exact_f_node)]),
        "A_edge_f1": mean(exact_a_edge),
        "F_Q2_edge_f1": mean(exact_f_edge),
        "delta_edge": mean([f - a for a, f in zip(exact_a_edge, exact_f_edge)]),
        "n": len(exact_a_node),
    }

    keys = list(rows[0]["scores"].keys()) if rows else []
    for key in keys:

        def col(name: str) -> List[float]:
            return [r["scores"][key][name] for r in rows]

        dn = col("delta_soft_node")
        de = col("delta_soft_edge")
        summary["configs"][key] = {
            "A_soft_node_f1": mean(col("A_soft_node_f1")),
            "F_Q2_soft_node_f1": mean(col("F_Q2_soft_node_f1")),
            "delta_soft_node": mean(dn),
            "n_node_pos": sum(1 for d in dn if d > 0),
            "A_soft_edge_f1": mean(col("A_soft_edge_f1")),
            "F_Q2_soft_edge_f1": mean(col("F_Q2_soft_edge_f1")),
            "delta_soft_edge": mean(de),
            "n_edge_pos": sum(1 for d in de if d > 0),
            "A_soft_fact_f1": mean(col("A_soft_fact_f1")),
            "F_Q2_soft_fact_f1": mean(col("F_Q2_soft_fact_f1")),
            "delta_soft_fact": mean(col("delta_soft_fact")),
            "n": len(dn),
        }
    summary["n"] = len(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "per_cell.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ex = summary["exact"]
    lines = [
        "# Matching robustness (offline)",
        "",
        f"n={summary['n']}",
        "",
        "## Exact node/edge F1 (matcher-independent; paper primary)",
        "",
        "| Arm | Node | Edge |",
        "|-----|-----:|-----:|",
        f"| Raw (A) | {ex['A_node_f1']:.3f} | {ex['A_edge_f1']:.3f} |",
        f"| FEV | {ex['F_Q2_node_f1']:.3f} | {ex['F_Q2_edge_f1']:.3f} |",
        f"| Δ | {ex['delta_node']:+.3f} | {ex['delta_edge']:+.3f} |",
        "",
        "## Soft node/edge F1 under greedy vs Hungarian × thresholds",
        "",
        "| Config | Δ soft node | #node>0 | Δ soft edge | #edge>0 | Δ soft fact |",
        "|--------|------------:|--------:|------------:|--------:|------------:|",
    ]
    for key, m in summary["configs"].items():
        lines.append(
            f"| {key} | {m['delta_soft_node']:+.3f} | {m['n_node_pos']}/{m['n']} | "
            f"{m['delta_soft_edge']:+.3f} | {m['n_edge_pos']}/{m['n']} | "
            f"{m['delta_soft_fact']:+.3f} |"
        )
    lines += [
        "",
        "Soft fact F1 can fall under denser FEV inventories (known); soft node/edge",
        "are structural analogues under alternative matching.",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
