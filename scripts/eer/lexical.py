"""
Lexical distance between text surface vocabulary and graph canonical names.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .facts import extract_facts
from .ir import BinaryRelationship, EERGraph


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", s.lower())


def _edit_distance(a: str, b: str) -> float:
    """Normalized Levenshtein distance in [0, 1]."""
    a, b = _norm(a), _norm(b)
    if a == b:
        return 0.0
    if not a or not b:
        return 1.0
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, lb + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[lb] / max(la, lb)


def _text_tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9_]*", text)


def _best_token_distance(label: str, tokens: List[str]) -> float:
    if not tokens:
        return 1.0
    norm_label = _norm(label)
    for tok in tokens:
        if _norm(tok) == norm_label:
            return 0.0
    return min(_edit_distance(label, tok) for tok in tokens)


def measure_lexical_distance(text: str, graph: EERGraph) -> Dict[str, Any]:
    """
    Per-fact lexical distance: embedding/edit distance between T vocabulary
    and G's canonical entity/relationship names.
    """
    tokens = _text_tokens(text)
    distances: List[float] = []
    per_fact: List[Dict[str, Any]] = []

    for name in graph.entities:
        d = _best_token_distance(name, tokens)
        distances.append(d)
        per_fact.append({"label": name, "kind": "entity", "distance": round(d, 4)})

    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            d = _best_token_distance(rel.name, tokens)
            distances.append(d)
            per_fact.append({"label": rel.name, "kind": "relationship", "distance": round(d, 4)})

    mean_d = sum(distances) / len(distances) if distances else 0.0
    return {"mean_distance": round(mean_d, 4), "per_fact": per_fact}
