"""
Learned structural prior P(G) over realistic EER graphs.

Fit on human-authored corpus (books + internet) to approximate log P(G)
for MAP decoding / GRPO reward composition:
  reward ≈ log P(T|G) + log P(G)
"""

from __future__ import annotations

import json
import math
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .ir import EERGraph


@dataclass
class SchemaPrior:
    """Empirical prior over graph structural features."""

    entity_count_dist: Counter = field(default_factory=Counter)
    rel_density_dist: Counter = field(default_factory=Counter)
    isa_count_dist: Counter = field(default_factory=Counter)
    weak_count_dist: Counter = field(default_factory=Counter)
    n_entities: int = 0

    def fit(self, graphs: List[EERGraph]) -> "SchemaPrior":
        for g in graphs:
            g.compute_metrics()
            m = g.metrics
            self.entity_count_dist[m.entity_count] += 1
            bucket = round(m.relationship_density, 1)
            self.rel_density_dist[bucket] += 1
            self.isa_count_dist[m.isa_count] += 1
            self.weak_count_dist[m.weak_entity_count] += 1
        self.n_entities = len(graphs)
        return self

    def _log_prob(self, dist: Counter, key) -> float:
        total = sum(dist.values()) or 1
        count = dist.get(key, 0)
        # Laplace smoothing
        return math.log((count + 1) / (total + len(dist) + 1))

    def log_prior(self, graph: EERGraph) -> float:
        """Compute log P(G) under empirical structural prior."""
        graph.compute_metrics()
        m = graph.metrics
        lp = (
            self._log_prob(self.entity_count_dist, m.entity_count)
            + self._log_prob(self.rel_density_dist, round(m.relationship_density, 1))
            + self._log_prob(self.isa_count_dist, m.isa_count)
            + self._log_prob(self.weak_count_dist, m.weak_entity_count)
        )
        return round(lp, 4)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "SchemaPrior":
        with open(path, "rb") as f:
            return pickle.load(f)

    def save_report(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_graphs": self.n_entities,
                    "entity_count_top": dict(self.entity_count_dist.most_common(10)),
                    "isa_count_top": dict(self.isa_count_dist.most_common(5)),
                },
                f,
                indent=2,
            )
