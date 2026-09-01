"""
Challenge 2 — Decoupled metrics: Faithfulness / Schema Quality / Strict Hallucination.

Three independent axes so a single bad score doesn't bury a valid trade-off
between text fidelity and database design pragmatics.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..facts import extract_facts, extract_text_facts
from ..ir import EERGraph
from ..validator import validate_eer
from .decomposed import score_decomposed
from .execution_match import score_execution_match
from .whitelist import count_whitelisted_additions, filter_hallucination_candidates


def score_decoupled(
    predicted: EERGraph,
    gold: EERGraph,
    source_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Return three independent scores:

    1. Faithfulness — coverage of explicit text / gold business facts
    2. Schema Quality — validator CSR + execution match + PK coverage
    3. Strict Hallucination — non-whitelisted extras (lower is better)
    """
    decomp = score_decomposed(predicted, gold, apply_whitelist=True)
    validation = validate_eer(predicted)
    exec_m = score_execution_match(predicted)
    wl = count_whitelisted_additions(predicted, gold)

    # --- Faithfulness ---
    # Prefer text-grounded recall when text is available; else gold edge/node recall
    if source_text:
        text_facts = extract_text_facts(source_text)
        pred_facts = extract_facts(predicted)
        # Entity overlap with text mentions
        text_ents = {
            f.payload[0].lower() for f in text_facts if f.kind == "entity" and f.payload
        }
        pred_ents = {n.lower() for n in predicted.entities}
        if text_ents:
            covered = len(text_ents & pred_ents)
            faithfulness_recall = covered / len(text_ents)
        else:
            faithfulness_recall = decomp["node_recall"]
        faithfulness = {
            "score": round(
                0.5 * decomp["edge_recall"] + 0.5 * faithfulness_recall, 4
            ),
            "edge_recall": decomp["edge_recall"],
            "text_entity_recall": round(faithfulness_recall, 4),
            "node_recall": decomp["node_recall"],
        }
    else:
        faithfulness = {
            "score": round(0.5 * decomp["node_recall"] + 0.5 * decomp["edge_recall"], 4),
            "node_recall": decomp["node_recall"],
            "edge_recall": decomp["edge_recall"],
        }

    # --- Schema Quality ---
    pk_entities = sum(1 for e in predicted.entities.values() if e.primary_keys)
    pk_rate = pk_entities / len(predicted.entities) if predicted.entities else 0.0
    schema_quality = {
        "score": round(
            0.4 * validation.constraint_satisfaction_rate
            + 0.4 * exec_m["execution_score"]
            + 0.2 * pk_rate,
            4,
        ),
        "constraint_satisfaction_rate": validation.constraint_satisfaction_rate,
        "execution_score": exec_m["execution_score"],
        "primary_key_coverage": round(pk_rate, 4),
        "ddl_compilable": exec_m["soft_ddl_compilable"],
    }

    # --- Strict Hallucination (lower is better; also report inverted score) ---
    pred_facts = extract_facts(predicted)
    gold_facts = extract_facts(gold)
    gold_canon = {f.canonical() for f in gold_facts}
    extras = {f for f in pred_facts if f.canonical() not in gold_canon}
    strict = filter_hallucination_candidates(extras, predicted, gold)
    denom = max(len(pred_facts), 1)
    hall_rate = len(strict) / denom
    strict_hallucination = {
        "rate": round(hall_rate, 4),
        "score": round(1.0 - hall_rate, 4),  # higher = less hallucination
        "strict_extra_count": len(strict),
        "whitelisted_extra_count": wl["whitelisted"],
        "raw_extra_count": wl["extra_facts"],
    }

    # Combined (for convenience only — prefer reporting axes separately)
    combined = round(
        (faithfulness["score"] + schema_quality["score"] + strict_hallucination["score"])
        / 3.0,
        4,
    )

    return {
        "method": "decoupled_metrics",
        "faithfulness": faithfulness,
        "schema_quality": schema_quality,
        "strict_hallucination": strict_hallucination,
        "combined_mean": combined,
        "decomposed": {
            "node_f1": decomp["node_f1"],
            "edge_f1": decomp["edge_f1"],
            "constraint_accuracy": decomp["constraint_accuracy"],
            "whitelist_adjusted_node_precision": decomp[
                "whitelist_adjusted_node_precision"
            ],
        },
    }
