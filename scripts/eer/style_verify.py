"""
Stylistic verification: measure burstiness, function-word distribution,
sentence-length variance. Discard texts too close to typical LLM output.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List


FUNCTION_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "can", "need", "dare",
    "ought", "used", "to", "of", "in", "for", "on", "with", "at", "by",
    "from", "as", "into", "through", "during", "before", "after", "above",
    "below", "between", "under", "again", "further", "then", "once",
    "and", "but", "or", "nor", "so", "yet", "both", "either", "neither",
    "not", "only", "own", "same", "than", "too", "very", "just", "that",
    "this", "these", "those", "it", "its", "they", "them", "their",
}


@dataclass
class StyleScore:
    burstiness: float
    function_word_entropy: float
    sentence_length_variance: float
    llm_likeness: float
    passes: bool

    def to_dict(self) -> dict:
        return {
            "burstiness": round(self.burstiness, 4),
            "function_word_entropy": round(self.function_word_entropy, 4),
            "sentence_length_variance": round(self.sentence_length_variance, 4),
            "llm_likeness": round(self.llm_likeness, 4),
            "passes": self.passes,
        }


def _tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _burstiness(tokens: List[str]) -> float:
    """
    Burstiness ≈ (σ - μ) / (σ + μ) of word-frequency distribution.
    Human text tends toward higher burstiness than uniform LLM prose.
    """
    if len(tokens) < 5:
        return 0.0
    counts = Counter(tokens)
    freqs = list(counts.values())
    mu = sum(freqs) / len(freqs)
    var = sum((f - mu) ** 2 for f in freqs) / len(freqs)
    sigma = math.sqrt(var)
    if sigma + mu == 0:
        return 0.0
    return (sigma - mu) / (sigma + mu)


def _function_word_entropy(tokens: List[str]) -> float:
    fw = [t for t in tokens if t in FUNCTION_WORDS]
    if not fw:
        return 0.0
    counts = Counter(fw)
    total = len(fw)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    return entropy


def _sentence_length_variance(sentences: List[str]) -> float:
    if len(sentences) < 2:
        return 0.0
    lengths = [len(s.split()) for s in sentences]
    mu = sum(lengths) / len(lengths)
    return sum((l - mu) ** 2 for l in lengths) / len(lengths)


def score_style(text: str, llm_threshold: float = 0.65) -> StyleScore:
    """
    Score text stylistic features and estimate LLM-likeness.

    LLM-likeness heuristic: low burstiness + low sentence variance + mid entropy
    (typical of uniform LLM output). Texts scoring above threshold are rejected.
    """
    tokens = _tokens(text)
    sents = _sentences(text)
    burst = _burstiness(tokens)
    fw_ent = _function_word_entropy(tokens)
    sl_var = _sentence_length_variance(sents)

    # Heuristic LLM-likeness in [0,1]: high when prose is too uniform
    llm_score = (
        max(0, 0.5 - burst) * 0.4
        + max(0, 5.0 - sl_var) / 5.0 * 0.35
        + (1.0 - min(fw_ent / 4.0, 1.0)) * 0.25
    )
    llm_score = min(max(llm_score, 0.0), 1.0)

    passes = llm_score < llm_threshold and len(tokens) >= 10
    return StyleScore(
        burstiness=burst,
        function_word_entropy=fw_ent,
        sentence_length_variance=sl_var,
        llm_likeness=llm_score,
        passes=passes,
    )
