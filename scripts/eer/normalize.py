"""
Ground-truth normalization for Real-world conceptual ERD JSON.

Repairs common annotation inconsistencies (null ISA subclasses, empty
cardinalities, duplicate ISA entries) without inventing unstated constraints.
Items that cannot be resolved are flagged ``unresolved``.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set

from .ir import BinaryRelationship, EERGraph, ISARelationship
from .schema_convert import to_canonical


def _infer_isa_subclass(rel_name: str, superclass: str, entity_names: Set[str]) -> List[str]:
    """
    Infer a missing ISA subclass from rel_name patterns like ``IsA-Employee``.

    Returns an empty list when inference is ambiguous or invalid.
    """
    m = re.match(r"IsA[-_](.+)", rel_name or "")
    if not m:
        return []
    candidate = m.group(1).replace(" ", "_")
    # Try exact and normalized matches against entity names
    for ent in entity_names:
        if ent == candidate or ent.replace("_", "") == candidate.replace("_", ""):
            if ent != superclass:
                return [ent]
    return []


def _dedupe_isa(rels: List) -> List:
    """Remove duplicate ISA entries with identical (superclass, subclasses) pairs."""
    seen: Set[tuple] = set()
    out = []
    for rel in rels:
        if isinstance(rel, ISARelationship):
            key = (rel.superclass, tuple(sorted(rel.subclasses)))
            if key in seen:
                continue
            seen.add(key)
        out.append(rel)
    return out


def normalize_ground_truth(
    raw: dict,
    source: str = "",
    source_id: str = "",
) -> EERGraph:
    """
    Convert raw ground-truth JSON to canonical IR with repairs applied.

    Repairs:
      - Infer ISA subclasses from ``IsA-<Name>`` rel_name when subclasses is null
      - Mark empty cardinalities as unresolved (never invent values)
      - Remove orphan entity references from relationships
      - Deduplicate identical ISA hierarchies
    """
    graph = to_canonical(raw, source=source, source_id=source_id)
    entity_names = set(graph.entities.keys())

    normalized_rels = []
    for rel in graph.relationships:
        if isinstance(rel, ISARelationship):
            subclasses = list(rel.subclasses)
            if not subclasses:
                inferred = _infer_isa_subclass(rel.rel_name, rel.superclass, entity_names)
                if inferred:
                    subclasses = inferred
                else:
                    rel.unresolved.append("isa_subclasses")

            # Drop references to entities not in the graph
            subclasses = [s for s in subclasses if s in entity_names]
            if not subclasses and "isa_subclasses" not in rel.unresolved:
                rel.unresolved.append("isa_subclasses")

            rel.subclasses = subclasses
            if rel.disjoint is None:
                rel.unresolved.append("isa_disjoint")
            if rel.total is None:
                rel.unresolved.append("isa_total")

            normalized_rels.append(rel)

        elif isinstance(rel, BinaryRelationship):
            # Filter entity list to known entities
            ents = [e for e in rel.entities if e in entity_names]
            if len(ents) != len(rel.entities):
                rel.unresolved.append("orphan_entity_reference")
            rel.entities = ents

            if not rel.cardinality and rel.entities:
                rel.unresolved.append("cardinality")
            elif rel.cardinality and len(rel.cardinality) < len(rel.entities):
                rel.unresolved.append("cardinality")

            if not rel.participation and rel.entities and rel.cardinality:
                rel.unresolved.append("participation")

            # Weak entity must have exactly one identifying relationship
            if rel.weak and len(rel.entities) < 2:
                rel.unresolved.append("weak_identifying_relationship")

            normalized_rels.append(rel)

    graph.relationships = _dedupe_isa(normalized_rels)

    # Entity-level checks
    for name, ent in graph.entities.items():
        if ent.weak and not ent.primary_keys:
            ent.unresolved.append("weak_entity_key")
        if not ent.weak and not ent.primary_keys and ent.attributes:
            # Many real-world GT diagrams omit explicit PKs; flag but don't invent
            ent.unresolved.append("primary_key")

    # Weak entity identifying relationship count
    weak_entities = {n for n, e in graph.entities.items() if e.weak}
    for w in weak_entities:
        id_rels = [
            r
            for r in graph.relationships
            if isinstance(r, BinaryRelationship) and r.weak and w in r.entities
        ]
        if len(id_rels) == 0:
            graph.unresolved.append(f"weak_entity_no_identifying_rel:{w}")
        elif len(id_rels) > 1:
            graph.unresolved.append(f"weak_entity_multiple_identifying_rels:{w}")

    graph.compute_metrics()
    return graph
