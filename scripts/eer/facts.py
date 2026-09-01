"""
Fact extraction and faithfulness metrics for EER graphs.

Faithfulness is defined as bidirectional entailment over a shared fact vocabulary:
  precision = |Facts(pred) ∩ Facts(text)| / |Facts(pred)|
  recall    = |Facts(pred) ∩ Facts(text)| / |Facts(text)|

When no source text is available, Facts(text) is derived from the gold graph
(for evaluation) or left empty (for open-ended generation).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from .ir import BinaryRelationship, EERGraph, ISARelationship


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", s.lower())


def _as_str(value: object) -> str:
    """Coerce IR field values to hashable strings (lists appear in some model outputs)."""
    if isinstance(value, list):
        return ",".join(_as_str(v) for v in value if v is not None and v != [])
    if isinstance(value, dict):
        import json

        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


@dataclass(frozen=True)
class Fact:
    """Atomic fact in the shared vocabulary."""

    kind: str  # entity | attribute | relationship | cardinality | isa | key | weak
    payload: Tuple[str, ...]

    def canonical(self) -> Tuple[str, Tuple[str, ...]]:
        return (self.kind, tuple(_norm(p) for p in self.payload))


def extract_facts(graph: EERGraph) -> Set[Fact]:
    """Extract all structural facts from a canonical EER graph."""
    facts: Set[Fact] = set()

    for name, ent in graph.entities.items():
        facts.add(Fact("entity", (name,)))
        if ent.weak:
            facts.add(Fact("weak", (name,)))
        for pk in ent.primary_keys:
            facts.add(Fact("key", (name, _as_str(pk))))
        for attr in ent.attributes:
            aname = _as_str(attr.name)
            # Nested dicts can appear after re-canonicalizing already-shaped JSON.
            if aname.startswith("{") and "name" in aname:
                try:
                    import json as _json
                    if isinstance(attr.name, dict) and attr.name.get("name"):
                        aname = str(attr.name["name"])
                except Exception:
                    pass
            facts.add(Fact("attribute", (name, aname)))
            if attr.role != "simple":
                facts.add(Fact("attribute_role", (name, aname, _as_str(attr.role))))

    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            ents = tuple(sorted(rel.entities))
            facts.add(Fact("relationship", (rel.name,) + ents))
            if rel.weak:
                facts.add(Fact("weak_relationship", (rel.name,)))
            for i, ent in enumerate(rel.entities):
                if i < len(rel.cardinality):
                    facts.add(
                        Fact("cardinality", (rel.name, ent, _as_str(rel.cardinality[i])))
                    )
                if i < len(rel.participation):
                    facts.add(
                        Fact(
                            "participation",
                            (rel.name, ent, _as_str(rel.participation[i])),
                        )
                    )

        elif isinstance(rel, ISARelationship):
            for sub in rel.subclasses:
                facts.add(Fact("isa", (rel.superclass, sub)))
            if rel.disjoint is not None:
                facts.add(Fact("isa_disjoint", (rel.superclass, str(rel.disjoint))))
            if rel.total is not None:
                facts.add(Fact("isa_total", (rel.superclass, str(rel.total))))

    return facts


def extract_text_facts(text: str) -> Set[Fact]:
    """
    Extract candidate facts mentioned in natural-language requirements.

    Uses lightweight pattern matching; an NLI-based extractor can replace this
    in the GRPO fine-tuning pipeline.
    """
    facts: Set[Fact] = set()
    if not text:
        return facts

    # Entity-like Title Case or known domain nouns
    for match in re.finditer(r"\b([A-Z][a-z]+(?:_[A-Z][a-z]+)*)\b", text):
        name = match.group(1)
        if name.lower() not in {"the", "each", "every", "design", "model", "schema"}:
            facts.add(Fact("entity", (name,)))

    # Cardinality phrases
    for match in re.finditer(
        r"(\w+)\s+(?:has|have|contains|includes)\s+(?:many|multiple|several|one|exactly one|at most one)",
        text,
        re.IGNORECASE,
    ):
        entity = match.group(1)
        card_word = re.search(
            r"(many|multiple|several|one|exactly one|at most one)", match.group(0), re.IGNORECASE
        )
        if card_word:
            card = "N" if card_word.group(1).lower() in ("many", "multiple", "several") else "1"
            facts.add(Fact("cardinality_mention", (entity, card)))

    # ISA / specialization language
    for match in re.finditer(
        r"(\w+)\s+(?:is a|are|specializ\w+|subclass\w+|type of)\s+(\w+)",
        text,
        re.IGNORECASE,
    ):
        sub, sup = match.group(1), match.group(2)
        facts.add(Fact("isa_mention", (sup, sub)))

    return facts


def _match_facts(pred: Set[Fact], gold: Set[Fact]) -> Tuple[Set[Fact], Set[Fact], Set[Fact]]:
    """Match facts under canonical label normalization."""
    pred_canon = {f.canonical(): f for f in pred}
    gold_canon = {f.canonical(): f for f in gold}

    matched = set(pred_canon.keys()) & set(gold_canon.keys())
    missed = set(gold_canon.keys()) - set(pred_canon.keys())
    extra = set(pred_canon.keys()) - set(gold_canon.keys())
    return matched, missed, extra


def fact_precision_recall_f1(
    predicted: EERGraph,
    gold: EERGraph,
    by_kind: bool = True,
) -> Dict[str, float]:
    """
    Compute fact-level precision, recall, and F1 between predicted and gold graphs.
    """
    pred_facts = extract_facts(predicted)
    gold_facts = extract_facts(gold)

    matched, missed, extra = _match_facts(pred_facts, gold_facts)

    p = len(matched) / len(pred_facts) if pred_facts else 0.0
    r = len(matched) / len(gold_facts) if gold_facts else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0

    result = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    if by_kind:
        kinds = set(f.kind for f in pred_facts | gold_facts)
        for kind in sorted(kinds):
            pk = {f for f in pred_facts if f.kind == kind}
            gk = {f for f in gold_facts if f.kind == kind}
            m, _, _ = _match_facts(pk, gk)
            pk_p = len(m) / len(pk) if pk else 0.0
            pk_r = len(m) / len(gk) if gk else 0.0
            pk_f1 = 2 * pk_p * pk_r / (pk_p + pk_r) if (pk_p + pk_r) else 0.0
            result[f"{kind}_precision"] = round(pk_p, 4)
            result[f"{kind}_recall"] = round(pk_r, 4)
            result[f"{kind}_f1"] = round(pk_f1, 4)

    return result


def faithfulness_against_text(predicted: EERGraph, text: str) -> Dict[str, float]:
    """Compute faithfulness of a predicted graph against source NL text."""
    pred_facts = extract_facts(predicted)
    text_facts = extract_text_facts(text)

    # Align graph facts to text-extracted facts (subset matching)
    pred_canon = {f.canonical() for f in pred_facts}
    text_canon = {f.canonical() for f in text_facts}

    if not pred_canon:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # For text facts, only entity/isa/cardinality kinds participate
    text_entity = {c for c in text_canon if c[0] in ("entity", "isa_mention", "cardinality_mention")}
    pred_entity = {c for c in pred_canon if c[0] in ("entity", "isa", "cardinality")}

    matched = pred_entity & text_entity if text_entity else pred_canon & text_canon
    p = len(matched) / len(pred_canon) if pred_canon else 0.0
    r = len(matched) / len(text_canon) if text_canon else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
