"""
Convert canonical EER IR to Family-1 conceptual JSON for graph.py rendering.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .ir import BinaryRelationship, EERGraph, ISARelationship


def to_conceptual_json(graph: EERGraph) -> Dict[str, Any]:
    """
    Map canonical IR → Family-1 conceptual JSON consumed by graph.py / GUI.

    Preserves unresolved flags in a top-level metadata block so renderers can
    annotate underspecified constraints without polluting the legacy schema.
    """
    entities: Dict[str, Any] = {}

    for name, ent in graph.entities.items():
        simple = [a.name for a in ent.attributes if a.role == "simple"]
        multivalued = [a.name for a in ent.attributes if a.role == "multivalued"]
        derived = [a.name for a in ent.attributes if a.role == "derived"]
        composite = {
            a.name: list(a.composite_of or [])
            for a in ent.attributes
            if a.role == "composite"
        }

        entities[name] = {
            "attributes": simple,
            "primary_keys": list(ent.primary_keys),
            "multivalued": multivalued,
            "derived": derived,
            "composite": composite,
            "weak": ent.weak,
        }

    relationships: List[Dict[str, Any]] = []
    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            card = list(rel.cardinality)
            while len(card) < len(rel.entities):
                card.append("")
            relationships.append(
                {
                    "name": rel.name,
                    "entities": list(rel.entities),
                    "cardinality": card,
                    "participation": list(rel.participation),
                    "attributes": list(rel.attributes),
                    "weak": rel.weak,
                }
            )
        elif isinstance(rel, ISARelationship):
            entry: Dict[str, Any] = {
                "rel_name": rel.rel_name,
                "superclass": rel.superclass,
                "subclasses": list(rel.subclasses),
            }
            if rel.disjoint is not None:
                entry["disjoint"] = rel.disjoint
            if rel.total is not None:
                entry["total"] = rel.total
            relationships.append(entry)

    return {
        "entities": entities,
        "relationships": relationships,
        "_ir_metadata": {
            "source": graph.source,
            "source_id": graph.source_id,
            "unresolved": list(graph.unresolved),
            "metrics": graph.metrics.__dict__ if graph.metrics else {},
        },
    }
