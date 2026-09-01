"""
Challenge 2 — Decomposed scoring with structural whitelist.

Separates Node Precision, Edge Recall, and Constraint Accuracy, and applies the
whitelist so PK/FK/junction additions are not punished as hallucination.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Set, Tuple

from ..facts import extract_facts
from ..ir import BinaryRelationship, EERGraph, ISARelationship
from .whitelist import filter_hallucination_candidates, is_whitelisted_fact


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", s.lower())


def _entity_set(graph: EERGraph) -> Set[str]:
    return {_norm(n) for n in graph.entities}


def _edge_set(graph: EERGraph) -> Set[Tuple[str, ...]]:
    edges: Set[Tuple[str, ...]] = set()
    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            ents = tuple(sorted(_norm(e) for e in rel.entities))
            edges.add(("bin",) + ents)
        elif isinstance(rel, ISARelationship):
            for sub in rel.subclasses:
                edges.add(("isa", _norm(rel.superclass), _norm(sub)))
    return edges


def _cardinality_set(graph: EERGraph) -> Set[Tuple[str, ...]]:
    cards: Set[Tuple[str, ...]] = set()
    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            for i, ent in enumerate(rel.entities):
                if i < len(rel.cardinality):
                    cards.add(
                        (_norm(rel.name), _norm(ent), rel.cardinality[i].upper())
                    )
    return cards


def score_decomposed(
    predicted: EERGraph,
    gold: EERGraph,
    apply_whitelist: bool = True,
) -> Dict[str, Any]:
    """
    Decomposed metrics:

    - node_precision / node_recall (entities)
    - edge_precision / edge_recall (relationships + ISA)
    - constraint_accuracy (cardinality match among shared edges)
    - attribute F1
    - whitelist-adjusted node/attr precision (strict hallucination)
    """
    pred_nodes = _entity_set(predicted)
    gold_nodes = _entity_set(gold)
    node_tp = len(pred_nodes & gold_nodes)
    node_precision = node_tp / len(pred_nodes) if pred_nodes else 0.0
    node_recall = node_tp / len(gold_nodes) if gold_nodes else 0.0

    pred_edges = _edge_set(predicted)
    gold_edges = _edge_set(gold)
    edge_tp = len(pred_edges & gold_edges)
    # Vacuous match: both graphs have no edges (e.g. ISA-only with empty subclasses)
    if not pred_edges and not gold_edges:
        edge_precision = edge_recall = 1.0
    else:
        edge_precision = edge_tp / len(pred_edges) if pred_edges else 0.0
        edge_recall = edge_tp / len(gold_edges) if gold_edges else 0.0

    pred_cards = _cardinality_set(predicted)
    gold_cards = _cardinality_set(gold)
    # Constraint accuracy: among gold cardinalities, how many match predicted
    if gold_cards:
        # Align by (rel_norm skipped — use entity pair + side). Simpler: set overlap
        card_tp = len(pred_cards & gold_cards)
        constraint_accuracy = card_tp / len(gold_cards)
    else:
        constraint_accuracy = 1.0

    # Attribute-level via facts
    pred_facts = extract_facts(predicted)
    gold_facts = extract_facts(gold)
    pred_attrs = {f.canonical() for f in pred_facts if f.kind == "attribute"}
    gold_attrs = {f.canonical() for f in gold_facts if f.kind == "attribute"}
    attr_tp = len(pred_attrs & gold_attrs)
    attr_p = attr_tp / len(pred_attrs) if pred_attrs else 0.0
    attr_r = attr_tp / len(gold_attrs) if gold_attrs else 0.0
    attr_f1 = 2 * attr_p * attr_r / (attr_p + attr_r) if (attr_p + attr_r) else 0.0

    # Whitelist-adjusted precision: remove structural extras from pred facts
    pred_only = []
    gold_canon = {f.canonical() for f in gold_facts}
    for f in pred_facts:
        if f.canonical() not in gold_canon:
            pred_only.append(f)

    if apply_whitelist:
        strict_extras = filter_hallucination_candidates(set(pred_only), predicted, gold)
    else:
        strict_extras = set(pred_only)

    # Whitelist-adjusted node precision: drop junction-only extras
    extra_entities = [
        f for f in pred_only if f.kind == "entity"
    ]
    if apply_whitelist:
        strict_extra_entities = [
            f for f in extra_entities if not is_whitelisted_fact(f, predicted, gold)
        ]
    else:
        strict_extra_entities = extra_entities

    adj_pred_node_count = len(pred_nodes) - (len(extra_entities) - len(strict_extra_entities))
    # Recompute: TP stays same; FP = strict extras only
    adj_fp = len(strict_extra_entities)
    adj_node_precision = (
        node_tp / (node_tp + adj_fp) if (node_tp + adj_fp) else 0.0
    )

    def _f1(p: float, r: float) -> float:
        return 2 * p * r / (p + r) if (p + r) else 0.0

    return {
        "method": "decomposed_scoring",
        "node_precision": round(node_precision, 4),
        "node_recall": round(node_recall, 4),
        "node_f1": round(_f1(node_precision, node_recall), 4),
        "edge_precision": round(edge_precision, 4),
        "edge_recall": round(edge_recall, 4),
        "edge_f1": round(_f1(edge_precision, edge_recall), 4),
        "constraint_accuracy": round(constraint_accuracy, 4),
        "attribute_precision": round(attr_p, 4),
        "attribute_recall": round(attr_r, 4),
        "attribute_f1": round(attr_f1, 4),
        "whitelist_adjusted_node_precision": round(adj_node_precision, 4),
        "strict_extra_facts": len(strict_extras),
        "raw_extra_facts": len(pred_only),
        "apply_whitelist": apply_whitelist,
    }
