"""
Gricean Maxim of Quantity scoring for diagram-derived texts.

Separates under-description (missing explicit business content) from
over-description (extra content not licensed by the diagram). Theoretical
framing from Referring Expression Generation / NLG.
"""

from __future__ import annotations

from typing import Any, Dict

from ..facts import extract_facts
from ..ir import EERGraph
from ..nli_scorer import _fact_to_assertions, _span_entailed
# Fact kinds expected to appear in human-facing descriptions
_CORE_KINDS = frozenset({"entity", "relationship", "attribute", "isa", "cardinality"})
# Often legitimately omitted in concise human text
_OMISSIBLE_KINDS = frozenset({"key", "participation", "weak", "attribute_role", "isa_disjoint", "isa_total"})


def score_gricean(gold: EERGraph, text: str) -> Dict[str, Any]:
    """
    Maxim of Quantity:

    - under_description: core gold facts not evidenced in text
    - over_description: text entity mentions not in gold (approx)
    - quantity_score: 1 - mean(under, over)
    """
    from ..facts import extract_text_facts

    gold_facts = extract_facts(gold)
    core = [f for f in gold_facts if f.kind in _CORE_KINDS]
    if not core:
        under = 0.0
        under_missed = []
    else:
        under_missed = []
        for f in core:
            assertions = _fact_to_assertions(f)
            anchor = assertions[1] if len(assertions) > 1 else (assertions[0] if assertions else "")
            if not _span_entailed(text, anchor):
                under_missed.append({"kind": f.kind, "payload": list(f.payload)})
        under = len(under_missed) / len(core)

    text_facts = extract_text_facts(text)
    gold_ent = {f.payload[0].lower() for f in gold_facts if f.kind == "entity"}
    text_ent = [f.payload[0] for f in text_facts if f.kind == "entity"]
    over_items = [e for e in text_ent if e.lower() not in gold_ent]
    over = len(over_items) / max(len(text_ent), 1) if text_ent else 0.0

    # Omissible rate: how often keys/etc. are absent (informational, not a penalty)
    omissible = [f for f in gold_facts if f.kind in _OMISSIBLE_KINDS]
    omitted_ok = 0
    for f in omissible:
        assertions = _fact_to_assertions(f)
        anchor = assertions[1] if len(assertions) > 1 else (assertions[0] if assertions else "")
        if not _span_entailed(text, anchor):
            omitted_ok += 1
    omission_of_structural = (
        round(omitted_ok / len(omissible), 4) if omissible else 0.0
    )

    quantity_score = round(1.0 - 0.5 * (under + over), 4)

    return {
        "method": "gricean_quantity",
        "under_description": round(under, 4),
        "over_description": round(over, 4),
        "quantity_score": quantity_score,
        "structural_omission_rate": omission_of_structural,
        "n_core_facts": len(core),
        "n_under_missed": len(under_missed),
        "over_entities": over_items[:20],
        "under_missed_sample": under_missed[:15],
        "interpretation": (
            "Maxim of Quantity: penalize under- and over-informativeness separately; "
            "structural_omission_rate reflects legitimate human underspecification"
        ),
    }
