"""
Challenge 1 — NLI-based text quality vs diagram facts.

Treats gold diagram facts as premises and generated text assertions as
hypotheses (and the reverse direction for hallucination detection).
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..facts import extract_facts
from ..ir import EERGraph
from ..nli_scorer import _fact_to_assertions, _get_nli_pipeline, _span_entailed


def _nli_label(premise: str, hypothesis: str) -> str:
    """
    Return ENTAILMENT / CONTRADICTION / NEUTRAL using the shared NLI pipeline,
    falling back to span matching when transformers are unavailable.
    """
    pipe = _get_nli_pipeline()
    if pipe:
        try:
            result = pipe({"text": premise[:512], "text_pair": hypothesis[:256]})
            if isinstance(result, list) and result:
                labels = {r["label"].upper(): r["score"] for r in result[0]}
                # Normalize deberta-style labels
                mapping = {
                    "ENTAILMENT": "ENTAILMENT",
                    "LABEL_0": "CONTRADICTION",
                    "LABEL_1": "NEUTRAL",
                    "LABEL_2": "ENTAILMENT",
                    "CONTRADICTION": "CONTRADICTION",
                    "NEUTRAL": "NEUTRAL",
                }
                best = max(labels, key=labels.get)
                return mapping.get(best, best)
        except Exception:
            pass

    # Span fallback: if hypothesis anchor is in premise → entailment-ish
    assertions = [hypothesis]
    # Try last token as anchor
    anchor = hypothesis.split()[-1] if hypothesis.split() else hypothesis
    if _span_entailed(premise, anchor):
        return "ENTAILMENT"
    return "NEUTRAL"


def score_nli_text_quality(
    gold: EERGraph,
    text: str,
    use_nli: bool = True,
) -> Dict[str, Any]:
    """
    Bidirectional NLI scoring:

    - Coverage (diagram → text): fraction of gold facts entailed by text
    - Contradiction rate: gold facts contradicted by text
    - Hallucination proxy (text → diagram): text claims not entailed by diagram
      fact list (serialized as premise)
    """
    facts = sorted(extract_facts(gold), key=lambda f: f.canonical())
    if not facts:
        return {
            "method": "nli_text_quality",
            "coverage": 1.0,
            "contradiction_rate": 0.0,
            "neutral_rate": 0.0,
            "fact_details": [],
        }

    # Build a compact premise from gold facts for reverse direction
    gold_premise_lines: List[str] = []
    for fact in facts:
        assertions = _fact_to_assertions(fact)
        if assertions:
            gold_premise_lines.append(assertions[0])
    gold_premise = ". ".join(gold_premise_lines[:80])

    entail, contra, neutral = 0, 0, 0
    details: List[Dict[str, Any]] = []

    for fact in facts:
        assertions = _fact_to_assertions(fact)
        hypothesis = assertions[0] if assertions else str(fact.payload)
        anchor = assertions[1] if len(assertions) > 1 else hypothesis

        if not use_nli:
            label = "ENTAILMENT" if _span_entailed(text, anchor) else "NEUTRAL"
        else:
            # Premise = text, hypothesis = diagram fact (does text support this fact?)
            label = _nli_label(text, hypothesis)
            if label == "NEUTRAL" and _span_entailed(text, anchor):
                label = "ENTAILMENT"

        if label == "ENTAILMENT":
            entail += 1
        elif label == "CONTRADICTION":
            contra += 1
        else:
            neutral += 1

        details.append(
            {
                "fact": {"kind": fact.kind, "payload": list(fact.payload)},
                "hypothesis": hypothesis,
                "label": label,
            }
        )

    n = len(facts)

    # Reverse: sample entity mentions in text that are not in gold → hallucination
    from ..facts import extract_text_facts

    text_facts = extract_text_facts(text)
    gold_canon = {f.canonical() for f in facts}
    text_entities = {f for f in text_facts if f.kind == "entity"}
    hallucinated = []
    for f in text_entities:
        # Compare normalized entity names only
        name = f.payload[0] if f.payload else ""
        if not any(g.kind == "entity" and g.payload and _norm_eq(g.payload[0], name) for g in facts):
            # Check reverse NLI against gold premise
            hyp = f"The schema includes entity {name}"
            label = _nli_label(gold_premise, hyp) if use_nli else "NEUTRAL"
            if label != "ENTAILMENT":
                hallucinated.append(name)

    return {
        "method": "nli_text_quality",
        "coverage": round(entail / n, 4),
        "contradiction_rate": round(contra / n, 4),
        "neutral_rate": round(neutral / n, 4),
        "text_entity_hallucinations": hallucinated,
        "text_hallucination_count": len(hallucinated),
        "n_facts": n,
        "fact_details": details,
    }


def _norm_eq(a: str, b: str) -> bool:
    import re

    def n(s: str) -> str:
        return re.sub(r"[_\- .]", "", s.lower())

    return n(a) == n(b)
