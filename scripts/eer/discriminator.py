"""
Human-style discriminator: distinguish real human-authored ERDs from generated ones.

Trains a logistic classifier on structural + label features extracted from
canonical IR graphs.  Uses human (books + internet) as positive class and
benchmark/synthetic-generated as negative class during training.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .canonicalize import LabelCanonicalizer
from .ir import BinaryRelationship, EERGraph, from_dict


@dataclass
class GraphFeatures:
    """Structural + label feature vector for one EER graph."""

    entity_count: float = 0.0
    relationship_count: float = 0.0
    isa_count: float = 0.0
    weak_entity_count: float = 0.0
    attribute_count: float = 0.0
    relationship_density: float = 0.0
    max_isa_depth: float = 0.0
    n_ary_count: float = 0.0
    mean_entity_label_len: float = 0.0
    mean_rel_label_len: float = 0.0
    cardinality_complete_rate: float = 0.0
    unresolved_rate: float = 0.0
    label_corpus_distance: float = 0.0

    def to_vector(self) -> List[float]:
        return [
            self.entity_count,
            self.relationship_count,
            self.isa_count,
            self.weak_entity_count,
            self.attribute_count,
            self.relationship_density,
            self.max_isa_depth,
            self.n_ary_count,
            self.mean_entity_label_len,
            self.mean_rel_label_len,
            self.cardinality_complete_rate,
            self.unresolved_rate,
            self.label_corpus_distance,
        ]

    @staticmethod
    def feature_names() -> List[str]:
        return [
            "entity_count",
            "relationship_count",
            "isa_count",
            "weak_entity_count",
            "attribute_count",
            "relationship_density",
            "max_isa_depth",
            "n_ary_count",
            "mean_entity_label_len",
            "mean_rel_label_len",
            "cardinality_complete_rate",
            "unresolved_rate",
            "label_corpus_distance",
        ]


def extract_features(
    graph: EERGraph,
    canonicalizer: Optional[LabelCanonicalizer] = None,
) -> GraphFeatures:
    """Extract structural + label features from a canonical graph."""
    graph.compute_metrics()
    m = graph.metrics

    ent_labels = list(graph.entities.keys())
    rel_labels = [
        r.name for r in graph.relationships if isinstance(r, BinaryRelationship)
    ]

    binary = [r for r in graph.relationships if isinstance(r, BinaryRelationship)]
    complete_card = sum(
        1 for r in binary if r.cardinality and len(r.cardinality) >= len(r.entities)
    )
    card_rate = complete_card / len(binary) if binary else 1.0

    total_unresolved = len(graph.unresolved) + sum(
        len(e.unresolved) for e in graph.entities.values()
    )
    total_slots = max(len(graph.entities) + len(binary), 1)

    label_dist = 0.0
    if canonicalizer:
        label_dist = 1.0 - canonicalizer.human_style_score(graph)

    return GraphFeatures(
        entity_count=float(m.entity_count),
        relationship_count=float(m.relationship_count),
        isa_count=float(m.isa_count),
        weak_entity_count=float(m.weak_entity_count),
        attribute_count=float(m.attribute_count),
        relationship_density=float(m.relationship_density),
        max_isa_depth=float(m.max_isa_depth),
        n_ary_count=float(m.n_ary_relationship_count),
        mean_entity_label_len=(
            sum(len(e) for e in ent_labels) / len(ent_labels) if ent_labels else 0.0
        ),
        mean_rel_label_len=(
            sum(len(r) for r in rel_labels) / len(rel_labels) if rel_labels else 0.0
        ),
        cardinality_complete_rate=card_rate,
        unresolved_rate=total_unresolved / total_slots,
        label_corpus_distance=label_dist,
    )


@dataclass
class DiscriminatorReport:
    """Classification result for one graph."""

    is_human: bool
    human_probability: float
    features: GraphFeatures


class HumanStyleDiscriminator:
    """
    Classifier distinguishing human-authored from generated ERDs.

    Uses sklearn LogisticRegression when available; falls back to a
    threshold-based heuristic on label_corpus_distance + cardinality_complete_rate.
    """

    def __init__(self):
        self._model = None
        self._canonicalizer: Optional[LabelCanonicalizer] = None
        self._trained = False
        self._accuracy: float = 0.0

    def fit(
        self,
        human_graphs: List[EERGraph],
        generated_graphs: List[EERGraph],
        canonicalizer: Optional[LabelCanonicalizer] = None,
    ) -> "HumanStyleDiscriminator":
        """Train on human (label=1) vs generated (label=0) graphs."""
        self._canonicalizer = canonicalizer
        X: List[List[float]] = []
        y: List[int] = []

        for g in human_graphs:
            X.append(extract_features(g, canonicalizer).to_vector())
            y.append(1)
        for g in generated_graphs:
            X.append(extract_features(g, canonicalizer).to_vector())
            y.append(0)

        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import cross_val_score
            from sklearn.preprocessing import StandardScaler

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            model = LogisticRegression(max_iter=1000, random_state=42)
            scores = cross_val_score(model, X_scaled, y, cv=min(5, len(y) // 2 or 1))
            model.fit(X_scaled, y)
            self._model = (scaler, model)
            self._accuracy = float(scores.mean()) if len(scores) else 0.0
        except ImportError:
            self._model = None
            # Heuristic fallback accuracy estimate
            correct = sum(
                1
                for g, label in [(h, 1) for h in human_graphs]
                + [(g, 0) for g in generated_graphs]
                if self._heuristic_predict(g) == label
            )
            self._accuracy = correct / len(y) if y else 0.0

        self._trained = True
        return self

    def _heuristic_predict(self, graph: EERGraph) -> int:
        """Fallback: human if low unresolved rate and low label distance."""
        feats = extract_features(graph, self._canonicalizer)
        score = (
            (1.0 - feats.unresolved_rate) * 0.4
            + (1.0 - feats.label_corpus_distance) * 0.4
            + feats.cardinality_complete_rate * 0.2
        )
        return 1 if score > 0.5 else 0

    def predict(self, graph: EERGraph) -> DiscriminatorReport:
        """Classify a single graph as human-authored or generated."""
        feats = extract_features(graph, self._canonicalizer)
        if self._model is not None:
            scaler, model = self._model
            vec = scaler.transform([feats.to_vector()])
            prob = float(model.predict_proba(vec)[0][1])
            return DiscriminatorReport(
                is_human=prob >= 0.5,
                human_probability=round(prob, 4),
                features=feats,
            )

        is_human = self._heuristic_predict(graph) == 1
        prob = 0.75 if is_human else 0.25
        return DiscriminatorReport(
            is_human=is_human,
            human_probability=prob,
            features=feats,
        )

    @property
    def training_accuracy(self) -> float:
        return round(self._accuracy, 4)

    def save(self, path: Path) -> None:
        """Persist trained discriminator."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self._model, "accuracy": self._accuracy}, f)

    @classmethod
    def load(cls, path: Path) -> "HumanStyleDiscriminator":
        """Load a previously trained discriminator."""
        disc = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        disc._model = data["model"]
        disc._accuracy = data.get("accuracy", 0.0)
        disc._trained = True
        return disc

    def save_report_json(self, path: Path) -> None:
        """Save training metadata."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "training_accuracy": self.training_accuracy,
                    "feature_names": GraphFeatures.feature_names(),
                    "backend": "sklearn" if self._model else "heuristic",
                },
                f,
                indent=2,
            )
