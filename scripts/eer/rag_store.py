"""
RAG store for style exemplars and domain context.

Indexes human-register text from instructions.csv and retrieves the most
relevant exemplars for a given gold EER graph (by domain + entity overlap).
Uses TF-IDF — no external embedding API required.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .ir import EERGraph
from .style_exemplars import DOMAIN_KEYWORDS, _infer_domain

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class RagDocument:
    """One retrievable document in the RAG index."""

    doc_id: str
    text: str
    domain: str
    tokens: List[str] = field(default_factory=list)
    tf: Counter = field(default_factory=Counter)


class RagStore:
    """
    Lightweight TF-IDF retrieval over instruction exemplars.

    At generation time, retrieves style/register exemplars matched to the
    target graph's domain and entity vocabulary.
    """

    def __init__(self, instructions_path: Optional[Path] = None):
        self.instructions_path = instructions_path or PROJECT_ROOT / "instructions.csv"
        self.documents: List[RagDocument] = []
        self.idf: Dict[str, float] = {}
        self._indexed = False

    def index(self) -> "RagStore":
        """Build TF-IDF index from instructions.csv."""
        if not self.instructions_path.exists():
            return self

        df: Counter = Counter()
        docs_raw: List[Tuple[str, str, str]] = []

        with open(self.instructions_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                text = row.get("instruction", "").strip()
                if not text:
                    continue
                domain = _infer_domain([], source=text)
                docs_raw.append((row.get("id", ""), text, domain))

        n = len(docs_raw) or 1
        for doc_id, text, domain in docs_raw:
            tokens = _tokenize(text)
            tf = Counter(tokens)
            for t in set(tokens):
                df[t] += 1
            self.documents.append(
                RagDocument(doc_id=doc_id, text=text, domain=domain, tokens=tokens, tf=tf)
            )

        self.idf = {t: math.log(n / (df[t] + 1)) + 1 for t in df}
        self._indexed = True
        return self

    def _graph_query_tokens(self, graph: EERGraph) -> List[str]:
        tokens = []
        for name, ent in graph.entities.items():
            tokens.extend(_tokenize(name))
            for a in ent.attributes:
                tokens.extend(_tokenize(a.name))
        for rel in graph.relationships:
            if hasattr(rel, "name"):
                tokens.extend(_tokenize(rel.name))
        domain = _infer_domain(list(graph.entities.keys()), source=graph.source)
        tokens.extend(DOMAIN_KEYWORDS.get(domain, []))
        return tokens

    def _score(self, query_tf: Counter, doc: RagDocument) -> float:
        score = 0.0
        for term, qf in query_tf.items():
            if term in doc.tf:
                score += qf * doc.tf[term] * self.idf.get(term, 1.0)
        # Domain match boost
        return score

    def retrieve(self, graph: EERGraph, k: int = 3) -> List[RagDocument]:
        """Retrieve top-k style exemplars for graph G."""
        if not self._indexed:
            self.index()
        if not self.documents:
            return []

        query_tokens = self._graph_query_tokens(graph)
        query_tf = Counter(query_tokens)
        domain = _infer_domain(list(graph.entities.keys()), source=graph.source)

        scored = []
        for doc in self.documents:
            s = self._score(query_tf, doc)
            if doc.domain == domain:
                s *= 1.5
            scored.append((s, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:k]]

    def format_context(self, docs: List[RagDocument]) -> str:
        """Format retrieved docs as RAG context block for the LLM prompt."""
        if not docs:
            return "No style exemplars retrieved."
        parts = []
        for i, doc in enumerate(docs, 1):
            parts.append(f"--- Exemplar {i} (domain={doc.domain}) ---\n{doc.text[:600]}")
        return "\n\n".join(parts)
