"""
Whitelist of structural DB-design additions that must NOT count as hallucination.

Primary keys, foreign-key attributes, surrogate ``id`` columns, and junction /
associative entities for M:N are treated as valid pragmatic inference, not
strict hallucination.
"""

from __future__ import annotations

import re
from typing import FrozenSet, Set

from ..facts import Fact
from ..ir import BinaryRelationship, EERGraph

# Fact kinds that are structural best-practice when added without explicit text.
STRUCTURAL_WHITELIST: FrozenSet[str] = frozenset(
    {
        "key",
        "pk_attr",
        "fk_attr",
        "surrogate_id",
        "junction_entity",
        "junction_relationship",
    }
)

_SURROGATE_RE = re.compile(r"^(id|_id|pk)$", re.IGNORECASE)
_FK_RE = re.compile(r".+_id$", re.IGNORECASE)


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", s.lower())


def is_surrogate_id(attr_name: str) -> bool:
    """True if attribute looks like a surrogate primary key."""
    return bool(_SURROGATE_RE.match(attr_name.strip()))


def is_fk_like(attr_name: str, entity_names: Set[str]) -> bool:
    """True if attribute looks like a foreign key to a known entity."""
    if not _FK_RE.match(attr_name):
        return False
    stem = attr_name[:-3]  # strip _id
    stems = {_norm(stem), _norm(stem) + "s", _norm(stem).rstrip("s")}
    entity_norms = {_norm(e) for e in entity_names}
    return bool(stems & entity_norms)


def is_junction_entity(name: str, graph: EERGraph) -> bool:
    """
    Heuristic: entity whose name encodes two other entities, or whose PKs are
    mostly FK-like columns referencing other entities.
    """
    ent = graph.entities.get(name)
    if not ent:
        return False
    others = set(graph.entities) - {name}
    name_n = _norm(name)
    for a in others:
        for b in others:
            if a == b:
                continue
            if _norm(a) in name_n and _norm(b) in name_n:
                return True
    if len(ent.primary_keys) >= 2:
        fk_like = sum(1 for pk in ent.primary_keys if is_fk_like(pk, others))
        if fk_like >= 2:
            return True
    return False


def is_whitelisted_fact(fact: Fact, predicted: EERGraph, gold: EERGraph | None = None) -> bool:
    """
    Return True if an extra predicted fact should be ignored by hallucination
    (precision) metrics because it is standard DB design inference.
    """
    kind, payload = fact.kind, fact.payload
    entity_names = set(predicted.entities.keys())
    if gold:
        entity_names |= set(gold.entities.keys())

    if kind == "key":
        return True

    if kind == "attribute" and len(payload) >= 2:
        attr = payload[1]
        if is_surrogate_id(attr) or is_fk_like(attr, entity_names):
            return True

    if kind == "entity" and len(payload) >= 1:
        if is_junction_entity(payload[0], predicted):
            return True

    if kind == "relationship" and len(payload) >= 3:
        # Associative / junction-style relationship names
        name = payload[0].lower()
        if any(tok in name for tok in ("associat", "link", "junction", "bridge", "has_")):
            return True

    return False


def filter_hallucination_candidates(
    extra_facts: Set[Fact],
    predicted: EERGraph,
    gold: EERGraph | None = None,
) -> Set[Fact]:
    """Drop whitelisted structural facts from a set of 'extra' predicted facts."""
    return {f for f in extra_facts if not is_whitelisted_fact(f, predicted, gold)}


def count_whitelisted_additions(
    predicted: EERGraph,
    gold: EERGraph,
) -> dict:
    """Count how many predicted-only facts are whitelisted structural additions."""
    from ..facts import extract_facts

    pred = extract_facts(predicted)
    gold_f = extract_facts(gold)
    pred_c = {f.canonical(): f for f in pred}
    gold_c = {f.canonical() for f in gold_f}
    extras = [f for c, f in pred_c.items() if c not in gold_c]
    whitelisted = [f for f in extras if is_whitelisted_fact(f, predicted, gold)]
    return {
        "extra_facts": len(extras),
        "whitelisted": len(whitelisted),
        "strict_extras": len(extras) - len(whitelisted),
        "whitelist_ratio": round(len(whitelisted) / len(extras), 4) if extras else 0.0,
    }


def has_mn_without_junction(graph: EERGraph) -> bool:
    """True if graph has an M:N binary relationship (junction may be implicit)."""
    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship) and len(rel.cardinality) >= 2:
            cards = {c.upper() for c in rel.cardinality}
            if cards >= {"M", "N"} or cards >= {"N", "N"} or "M" in cards and "N" in cards:
                return True
            # Also treat N:N as M:N
            if rel.cardinality.count("N") >= 2:
                return True
    return False
