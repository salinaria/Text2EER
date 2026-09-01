"""
Discourse scatter: sentence-distance between co-referring entity/rel mentions.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .ir import BinaryRelationship, EERGraph


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", s.lower())


def _sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def _mention_positions(label: str, sentences: List[str]) -> List[int]:
    norm = _norm(label)
    positions = []
    for i, sent in enumerate(sentences):
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9_]*", sent)
        if any(_norm(t) == norm or norm in _norm(t) for t in tokens):
            positions.append(i)
    return positions


def measure_discourse_scatter(text: str, graph: EERGraph) -> Dict[str, Any]:
    """
    For each entity/relationship label mentioned 2+ times, compute mean
    sentence-distance between co-referring mentions.
    """
    sents = _sentences(text)
    if len(sents) < 2:
        return {"mean_scatter": 0.0, "per_label": []}

    labels = list(graph.entities.keys())
    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            labels.append(rel.name)

    scatters: List[float] = []
    per_label: List[Dict[str, Any]] = []

    for label in labels:
        positions = _mention_positions(label, sents)
        if len(positions) < 2:
            continue
        gaps = [positions[i + 1] - positions[i] for i in range(len(positions) - 1)]
        mean_gap = sum(gaps) / len(gaps)
        scatters.append(mean_gap)
        per_label.append({"label": label, "mentions": len(positions), "mean_gap": round(mean_gap, 2)})

    mean_scatter = sum(scatters) / len(scatters) if scatters else 0.0
    return {"mean_scatter": round(mean_scatter, 4), "per_label": per_label}
