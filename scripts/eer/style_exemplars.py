"""
Style exemplars for channel text generation.

Retrieves human-register exemplars per domain from instructions.csv and
benchmark domain names. Content comes from G; register/style from exemplars.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Map graph sources / subsources to instruction.csv domain keywords
DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "library": ["library", "book", "member", "loan"],
    "hospital": ["hospital", "patient", "physician", "ward"],
    "bank": ["bank", "account", "customer", "transaction"],
    "university": ["university", "student", "course", "department"],
    "airline": ["airline", "flight", "aircraft", "passenger"],
    "hotel": ["hotel", "guest", "reservation", "room"],
    "ecommerce": ["e-commerce", "ecommerce", "order", "product"],
    "social": ["social network", "post", "comment", "message"],
    "sports": ["sports", "team", "player", "match"],
    "music": ["music", "artist", "song", "album"],
    "restaurant": ["restaurant", "menu", "order", "supplier"],
    "rental": ["car rental", "vehicle", "rental"],
    "government": ["government", "citizen", "registry", "document"],
    "school": ["school", "teacher", "classroom", "grade"],
    "marketplace": ["marketplace", "auction", "listing", "bid"],
    "logistics": ["logistics", "shipment", "depot", "route"],
    "fitness": ["fitness", "gym", "membership", "trainer"],
    "research": ["research", "experiment", "publication", "grant"],
    "generic": ["database", "schema", "entity", "relationship"],
}


def _infer_domain(graph_entities: List[str], source: str = "") -> str:
    """Infer domain from entity names and record source."""
    blob = " ".join(graph_entities + [source]).lower()
    best_domain, best_hits = "generic", 0
    for domain, keywords in DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in blob)
        if hits > best_hits:
            best_hits = hits
            best_domain = domain
    return best_domain


class StyleExemplarBank:
    """Bank of human-register text exemplars keyed by domain."""

    def __init__(self, instructions_path: Optional[Path] = None):
        self.instructions_path = instructions_path or PROJECT_ROOT / "instructions.csv"
        self._by_domain: Dict[str, List[str]] = defaultdict(list)
        self._load()

    def _load(self) -> None:
        if not self.instructions_path.exists():
            return
        with open(self.instructions_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                text = row.get("instruction", "")
                if not text:
                    continue
                domain = self._classify_instruction(text)
                self._by_domain[domain].append(text)

    def _classify_instruction(self, text: str) -> str:
        lower = text.lower()
        for domain, keywords in DOMAIN_KEYWORDS.items():
            if domain == "generic":
                continue
            if any(kw in lower for kw in keywords):
                return domain
        return "generic"

    def get_exemplars(self, domain: str, k: int = 3) -> List[str]:
        """Return up to k exemplar texts for a domain."""
        pool = self._by_domain.get(domain) or self._by_domain.get("generic", [])
        return pool[:k]

    def get_for_graph(self, entity_names: List[str], source: str = "", k: int = 2) -> List[str]:
        domain = _infer_domain(entity_names, source)
        return self.get_exemplars(domain, k=k)

    def style_prefix(self, exemplars: List[str]) -> str:
        """Build a style-conditioning prefix decoupled from graph content."""
        if not exemplars:
            return "Write in the register of a professional database design brief."
        sample = exemplars[0][:300]
        return (
            "Write in the same register as this exemplar (match tone and sentence rhythm, "
            f"but describe the given schema facts): \"{sample}...\""
        )
