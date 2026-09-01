"""
Fact-level explicitness scoring via NLI (with structured span-matching fallback).

For each fact f in Facts(G), checks whether T explicitly entails f,
whether f is recoverable via world-knowledge inference, or genuinely absent.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set

from .facts import Fact, extract_facts
from .ir import EERGraph


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", s.lower())


def _fact_to_assertions(fact: Fact) -> List[str]:
    """Convert a structural fact to minimal NL assertions for entailment check."""
    kind, payload = fact.kind, fact.payload
    if kind == "entity":
        return [f"The schema includes entity {payload[0]}", payload[0]]
    if kind == "attribute":
        return [f"Entity {payload[0]} has attribute {payload[1]}", payload[1]]
    if kind == "key":
        return [f"{payload[1]} is a key of {payload[0]}", payload[1]]
    if kind == "weak":
        return [f"{payload[0]} is a weak entity", payload[0]]
    if kind == "relationship":
        ents = ", ".join(payload[1:])
        return [f"Relationship {payload[0]} connects {ents}", payload[0]]
    if kind == "cardinality":
        return [
            f"{payload[1]} has cardinality {payload[2]} in {payload[0]}",
            payload[2],
        ]
    if kind == "participation":
        return [
            f"{payload[1]} has {payload[2]} participation in {payload[0]}",
            payload[2],
        ]
    if kind == "isa":
        return [f"{payload[1]} is a subclass of {payload[0]}", payload[1]]
    if kind == "isa_disjoint":
        return [f"ISA {payload[0]} is {payload[1]}", payload[0]]
    if kind == "isa_total":
        return [f"ISA {payload[0]} coverage is {payload[1]}", payload[0]]
    return [str(payload)]


def _span_entailed(text: str, anchor: str) -> bool:
    """Check whether anchor term appears as an explicit span in text."""
    if not anchor:
        return False
    text_norm = _norm(text)
    anchor_norm = _norm(anchor)
    if len(anchor_norm) < 2:
        return False
    return anchor_norm in text_norm


def _world_knowledge_entailed(fact: Fact, text: str) -> bool:
    """
    Heuristic: fact inferable from domain language without naming G's labels.

    E.g. "students enroll in courses" licenses Student/Course without exact names.
    """
    text_lower = text.lower()
    kind, payload = fact.kind, fact.payload

    domain_pairs = {
        ("student", "course"): fact.kind in ("entity", "relationship"),
        ("patient", "doctor"): fact.kind in ("entity", "relationship"),
        ("customer", "order"): fact.kind in ("entity", "relationship"),
        ("employee", "department"): fact.kind in ("entity", "relationship"),
    }
    for (a, b), ok in domain_pairs.items():
        if ok and a in text_lower and b in text_lower:
            for token in payload:
                if _norm(token) in (_norm(a), _norm(b)):
                    return True
    return False


_nli_pipeline = None


def _get_nli_pipeline():
    """Lazy-load transformers NLI pipeline when available."""
    global _nli_pipeline
    if _nli_pipeline is not None:
        return _nli_pipeline
    try:
        from transformers import pipeline

        _nli_pipeline = pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-small",
            top_k=None,
        )
    except Exception:
        _nli_pipeline = False
    return _nli_pipeline


def _nli_entailed(text: str, hypothesis: str) -> bool:
    """Run NLI: premise=text, hypothesis=assertion. Returns True if entailment."""
    pipe = _get_nli_pipeline()
    if not pipe:
        return False
    try:
        result = pipe({"text": text[:512], "text_pair": hypothesis[:256]})
        if isinstance(result, list) and result:
            labels = {r["label"].upper(): r["score"] for r in result[0]}
            return labels.get("ENTAILMENT", 0) > 0.5
    except Exception:
        pass
    return False


def measure_explicitness(
    text: str,
    graph: EERGraph,
    use_nli: bool = True,
) -> Dict[str, Any]:
    """
    Measure explicitness rate and per-fact entailment status for (T, G).

    Returns
    -------
    explicitness_rate : fraction of Facts(G) with explicit span in T
    world_knowledge_rate : inferable but not explicitly named
    absent_rate : not licensed by T at all
    fact_details : per-fact breakdown
    """
    facts = extract_facts(graph)
    if not facts:
        return {
            "explicitness_rate": 1.0,
            "world_knowledge_rate": 0.0,
            "absent_rate": 0.0,
            "fact_details": [],
        }

    explicit, world, absent = 0, 0, 0
    details: List[Dict[str, Any]] = []

    for fact in sorted(facts, key=lambda f: f.canonical()):
        assertions = _fact_to_assertions(fact)
        hypothesis = assertions[0] if assertions else ""
        anchor = assertions[1] if len(assertions) > 1 else assertions[0] if assertions else ""

        status = "absent"
        if _span_entailed(text, anchor):
            status = "explicit"
            explicit += 1
        elif use_nli and _nli_entailed(text, hypothesis):
            status = "explicit"
            explicit += 1
        elif _world_knowledge_entailed(fact, text):
            status = "world_knowledge"
            world += 1
        else:
            absent += 1

        details.append(
            {
                "fact": {"kind": fact.kind, "payload": list(fact.payload)},
                "status": status,
                "hypothesis": hypothesis,
            }
        )

    n = len(facts)
    return {
        "explicitness_rate": round(explicit / n, 4),
        "world_knowledge_rate": round(world / n, 4),
        "absent_rate": round(absent / n, 4),
        "fact_details": details,
    }
