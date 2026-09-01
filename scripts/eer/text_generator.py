"""
Single-variant text generation (one channel sample).

For v2 dataset construction, use ``text_pool.generate_text_pool`` which
generates a pool of candidates and measures channel θ post-hoc.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional

from .ir import BinaryRelationship, EERGraph, ISARelationship


@dataclass
class ComplexityProfile:
    """Controllable text-generation parameters (all numeric)."""

    constraint_explicitness: float = 0.8  # 0.0–1.0: fraction of constraints stated explicitly
    sentence_count_target: int = 0  # 0 = auto from entity count
    include_isa: bool = True
    include_weak_entities: bool = True
    include_cardinality: bool = True
    include_participation: bool = False
    seed: int = 42

    def to_dict(self) -> dict:
        return {
            "constraint_explicitness": self.constraint_explicitness,
            "sentence_count_target": self.sentence_count_target,
            "include_isa": self.include_isa,
            "include_weak_entities": self.include_weak_entities,
            "include_cardinality": self.include_cardinality,
            "include_participation": self.include_participation,
        }


def _cardinality_phrase(card: str) -> str:
    c = card.upper()
    if c in ("N", "M", "MANY", "*"):
        return "many"
    return "exactly one"


def generate_text(
    graph: EERGraph,
    profile: Optional[ComplexityProfile] = None,
) -> dict:
    """
    Generate a natural-language schema description from a gold EER graph.

    Returns a dict with the text and computed complexity metrics for the
    generated description (all axes are numeric and reportable).
    """
    profile = profile or ComplexityProfile()
    rng = random.Random(profile.seed)
    graph.compute_metrics()

    sentences: List[str] = []
    total_constraints = 0
    stated_constraints = 0

    # Opening sentence
    domain_hint = graph.source.replace("_", " ") if graph.source else "application"
    sentences.append(
        f"Design an E/R diagram for a {domain_hint} that captures the following data requirements."
    )

    # Entity descriptions
    for name, ent in graph.entities.items():
        attr_names = [a.name for a in ent.attributes if a.role == "simple"]
        parts = []
        if attr_names:
            parts.append(f"attributes {', '.join(attr_names)}")
        if ent.primary_keys:
            total_constraints += 1
            if rng.random() < profile.constraint_explicitness:
                parts.append(f"primary key {', '.join(ent.primary_keys)}")
                stated_constraints += 1
        if ent.weak and profile.include_weak_entities:
            parts.append("modeled as a weak entity")
        comp = [a for a in ent.attributes if a.role == "composite"]
        for c in comp:
            parts.append(f"composite attribute {c.name} consisting of {', '.join(c.composite_of or [])}")

        desc = f"The entity {name}"
        if parts:
            desc += " has " + "; ".join(parts)
        desc += "."
        sentences.append(desc)

    # Relationship descriptions
    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship) and rel.entities:
            ents = ", ".join(rel.entities)
            sent = f"A {rel.name} relationship connects {ents}."
            sentences.append(sent)

            if profile.include_cardinality and rel.cardinality:
                for i, ent in enumerate(rel.entities):
                    if i < len(rel.cardinality):
                        total_constraints += 1
                        if rng.random() < profile.constraint_explicitness:
                            card = _cardinality_phrase(rel.cardinality[i])
                            sentences.append(f"Each {ent} participates in {card} {rel.name} relationships.")
                            stated_constraints += 1

            if profile.include_participation and rel.participation:
                for i, ent in enumerate(rel.entities):
                    if i < len(rel.participation):
                        total_constraints += 1
                        if rng.random() < profile.constraint_explicitness:
                            sentences.append(
                                f"Participation of {ent} in {rel.name} is {rel.participation[i]}."
                            )
                            stated_constraints += 1

        elif isinstance(rel, ISARelationship) and profile.include_isa and rel.subclasses:
            subs = ", ".join(rel.subclasses)
            sentences.append(f"{subs} specialize the entity {rel.superclass} (ISA hierarchy).")
            total_constraints += 2  # disjoint + total
            if rng.random() < profile.constraint_explicitness and rel.disjoint is not None:
                d = "disjoint" if rel.disjoint else "overlapping"
                sentences.append(f"The specialization is {d}.")
                stated_constraints += 1
            if rng.random() < profile.constraint_explicitness and rel.total is not None:
                t = "total" if rel.total else "partial"
                sentences.append(f"The specialization coverage is {t}.")
                stated_constraints += 1

    # Trim or pad to target sentence count
    target = profile.sentence_count_target or max(3, len(graph.entities) + 1)
    if len(sentences) > target:
        # Keep opening + sample the rest
        opening = sentences[0]
        rest = sentences[1:]
        rng.shuffle(rest)
        sentences = [opening] + rest[: target - 1]
    elif len(sentences) < target:
        sentences.append("Identify all entity sets, relationship sets, keys, and constraints.")

    text = " ".join(sentences)
    explicitness = stated_constraints / total_constraints if total_constraints else 1.0

    return {
        "text": text,
        "complexity_axes": {
            "entity_count": graph.metrics.entity_count if graph.metrics else 0,
            "relationship_count": graph.metrics.relationship_count if graph.metrics else 0,
            "isa_count": graph.metrics.isa_count if graph.metrics else 0,
            "weak_entity_count": graph.metrics.weak_entity_count if graph.metrics else 0,
            "relationship_density": graph.metrics.relationship_density if graph.metrics else 0.0,
            "max_isa_depth": graph.metrics.max_isa_depth if graph.metrics else 0,
            "sentence_count": len(sentences),
            "constraint_explicitness": round(explicitness, 4),
            "word_count": len(text.split()),
        },
        "profile": profile.to_dict(),
    }
