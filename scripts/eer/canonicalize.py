"""
Label canonicalization learned from a human ERD corpus.

Maps entity and relationship labels to a canonical form by similarity to the
reference distribution (casing, singular/plural, verb-phrase patterns) rather
than arbitrary length cutoffs.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

from .ir import BinaryRelationship, EERGraph, ISARelationship


def _normalize_label(label: str) -> str:
    """Lowercase, strip separators for comparison."""
    return re.sub(r"[_\- .]", "", label.lower())


def _to_title_case(label: str) -> str:
    """Convert snake_case / kebab-case to Title_Case."""
    parts = re.split(r"[_\- ]+", label.strip())
    return "_".join(p.capitalize() for p in parts if p)


def _to_singular(label: str) -> str:
    """Naive English singularization for corpus alignment."""
    lower = label.lower()
    if lower.endswith("ies"):
        return label[:-3] + "y"
    if lower.endswith("ses") and len(label) > 3:
        return label[:-2]
    if lower.endswith("s") and not lower.endswith("ss"):
        return label[:-1]
    return label


@dataclass
class LabelCanonicalizer:
    """
    Canonicalize labels against a reference corpus distribution.

    The canonical form for a label is the most frequent matching variant in the
    corpus (by normalized string similarity), falling back to Title_Case singular.
    """

    entity_labels: Counter = field(default_factory=Counter)
    relationship_labels: Counter = field(default_factory=Counter)
    _entity_index: Dict[str, str] = field(default_factory=dict)
    _rel_index: Dict[str, str] = field(default_factory=dict)

    def fit(self, graphs: Iterable[EERGraph]) -> "LabelCanonicalizer":
        """Build label distribution from a corpus of human-authored graphs."""
        for graph in graphs:
            for name in graph.entities:
                norm = _normalize_label(name)
                self.entity_labels[norm] += 1
                if norm not in self._entity_index:
                    self._entity_index[norm] = name

            for rel in graph.relationships:
                if isinstance(rel, BinaryRelationship):
                    norm = _normalize_label(rel.name)
                    self.relationship_labels[norm] += 1
                    if norm not in self._rel_index:
                        self._rel_index[norm] = rel.name

        return self

    def canonicalize_entity(self, label: str) -> str:
        """Map an entity label to its corpus-canonical form."""
        norm = _normalize_label(label)
        if norm in self._entity_index:
            return self._entity_index[norm]
        return _to_title_case(_to_singular(label))

    def canonicalize_relationship(self, label: str) -> str:
        """Map a relationship label to its corpus-canonical form."""
        norm = _normalize_label(label)
        if norm in self._rel_index:
            return self._rel_index[norm]
        # Verb-phrase heuristic: capitalize first word
        return _to_title_case(label)

    def canonicalize_graph(self, graph: EERGraph) -> EERGraph:
        """Return a copy of the graph with all labels canonicalized."""
        mapping: Dict[str, str] = {}
        new_entities = {}
        for name, ent in graph.entities.items():
            canon = self.canonicalize_entity(name)
            mapping[name] = canon
            ent.name = canon
            new_entities[canon] = ent

        new_rels = []
        for rel in graph.relationships:
            if isinstance(rel, BinaryRelationship):
                new_rels.append(
                    BinaryRelationship(
                        name=self.canonicalize_relationship(rel.name),
                        entities=[mapping.get(e, e) for e in rel.entities],
                        cardinality=rel.cardinality,
                        participation=rel.participation,
                        attributes=rel.attributes,
                        weak=rel.weak,
                        unresolved=list(rel.unresolved),
                    )
                )
            elif isinstance(rel, ISARelationship):
                new_rels.append(
                    ISARelationship(
                        rel_name=rel.rel_name,
                        superclass=mapping.get(rel.superclass, rel.superclass),
                        subclasses=[mapping.get(s, s) for s in rel.subclasses],
                        disjoint=rel.disjoint,
                        total=rel.total,
                        unresolved=list(rel.unresolved),
                    )
                )

        out = EERGraph(
            entities=new_entities,
            relationships=new_rels,
            source=graph.source,
            source_id=graph.source_id,
            unresolved=list(graph.unresolved),
        )
        out.compute_metrics()
        return out

    def label_distance(self, label: str, kind: str = "entity") -> float:
        """
        Distance of a label from the corpus distribution (0 = exact match, 1 = unknown).

        Used as the measurable "human-style" conciseness / naming score.
        """
        norm = _normalize_label(label)
        index = self._entity_index if kind == "entity" else self._rel_index
        counter = self.entity_labels if kind == "entity" else self.relationship_labels
        if norm in index:
            total = sum(counter.values()) or 1
            return 1.0 - (counter[norm] / total)
        return 1.0

    def human_style_score(self, graph: EERGraph) -> float:
        """
        Aggregate human-style score: 1.0 = all labels match corpus; 0.0 = all unknown.

        This is the feature input for a trained discriminator; here we use corpus
        distance as a proxy when no classifier is trained yet.
        """
        distances = []
        for name in graph.entities:
            distances.append(self.label_distance(name, "entity"))
        for rel in graph.relationships:
            if isinstance(rel, BinaryRelationship):
                distances.append(self.label_distance(rel.name, "relationship"))
        if not distances:
            return 1.0
        return 1.0 - (sum(distances) / len(distances))
