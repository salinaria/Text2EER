"""
Lewis signaling-game / emergent-communication framing (lightweight stub).

Not a full multi-agent training loop — provides an evaluation-time analogue:
speaker cost (text length) + listener success (reconstruction / downstream)
under an efficiency constraint. Flagged as future-work scaffolding.
"""

from __future__ import annotations

from typing import Any, Dict

from ..evaluator import graph_edit_distance
from ..facts import fact_precision_recall_f1
from ..ir import EERGraph
from .downstream_queries import score_downstream_queries
from .rate_distortion import text_rate


def score_signaling_game(
    gold: EERGraph,
    reconstructed: EERGraph,
    text: str,
    length_penalty: float = 0.001,
) -> Dict[str, Any]:
    """
    Communication utility = listener_success - λ * speaker_cost.

    listener_success: reconstruction F1 blended with downstream query support
    speaker_cost: token length
    """
    facts = fact_precision_recall_f1(reconstructed, gold)
    ged = graph_edit_distance(reconstructed, gold)
    downstream = score_downstream_queries(reconstructed, gold)
    rate = text_rate(text)

    listener_success = round(
        0.6 * facts.get("f1", 0.0) + 0.4 * downstream["query_support_rate"],
        4,
    )
    speaker_cost = rate["n_tokens"]
    utility = round(listener_success - length_penalty * speaker_cost, 4)

    return {
        "method": "signaling_game",
        "listener_success": listener_success,
        "speaker_cost_tokens": speaker_cost,
        "length_penalty_lambda": length_penalty,
        "utility": utility,
        "reconstruction_f1": facts.get("f1", 0.0),
        "ged_normalized": ged["ged_normalized"],
        "downstream_query_support": downstream["query_support_rate"],
        "status": "eval_time_analogue",
        "note": (
            "Full speaker/listener training under cost constraint is future work; "
            "this is an evaluation-time Lewis-game analogue for ranking texts/models"
        ),
    }
