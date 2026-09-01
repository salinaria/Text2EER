"""
Challenge 1 — Cycle consistency / round-trip text quality.

Score a diagram-derived text by reconstructing a diagram from it and comparing
the reconstruction to the original gold graph (GED + fact F1).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..evaluator import graph_edit_distance
from ..facts import fact_precision_recall_f1
from ..ir import EERGraph


def score_cycle_consistency(
    gold: EERGraph,
    reconstructed: EERGraph,
    text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compare reconstructed diagram to gold after text round-trip.

    High fact F1 / low normalized GED ⇒ text preserved structural information.
    """
    facts = fact_precision_recall_f1(reconstructed, gold)
    ged = graph_edit_distance(reconstructed, gold)
    # Composite: prefer high F1 and low distortion
    distortion = ged["ged_normalized"]
    fidelity = facts.get("f1", 0.0)
    cycle_score = round(fidelity * (1.0 - min(distortion, 1.0)), 4)

    return {
        "method": "cycle_consistency",
        "fact_metrics": facts,
        "ged_metrics": ged,
        "cycle_score": cycle_score,
        "text_length": len(text) if text else None,
        "interpretation": (
            "high cycle_score ⇒ text is reconstructible / information-preserving"
        ),
    }
