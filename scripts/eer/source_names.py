"""Canonical display names for TTD data sources.

Internal keys (record IDs, directories, JSON ``source`` fields) stay stable:
``books``, ``internet``, ``benchmark``, ``generated_hard``, ``case_studies``.
Paper and figure labels use the display names below.

  educational  = instructional (books) + web diagrams (internet)
  production   = production schemas (benchmark / Spider-style)
  synthetic    = synthetic hard diagrams (generated_hard)
  real-world   = verbatim published requirement texts (case_studies)

Graph-derived requirement texts (educational, production, synthetic hard)
are LLM-generated from gold diagrams. The published slice is real-world text.
"""

from __future__ import annotations

from typing import Iterable, Optional

# Stable on-disk / JSON keys.
KEY_INSTRUCTIONAL = "books"
KEY_WEB = "internet"
KEY_PRODUCTION = "benchmark"
KEY_SYNTHETIC_HARD = "generated_hard"
KEY_PUBLISHED = "case_studies"

EDUCATIONAL_KEYS = (KEY_INSTRUCTIONAL, KEY_WEB)
GRAPH_DERIVED_KEYS = EDUCATIONAL_KEYS + (KEY_PRODUCTION, KEY_SYNTHETIC_HARD, "synthetic")

DISPLAY_NAMES = {
    "books": "Instructional diagrams",
    "internet": "Web diagrams",
    "benchmark": "Production schemas",
    "generated_hard": "Synthetic hard",
    "synthetic": "Synthetic hard",
    "case_studies": "Real-world published",
}

FAMILY_NAMES = {
    "books": "Educational diagrams",
    "internet": "Educational diagrams",
    "benchmark": "Production schemas",
    "generated_hard": "Synthetic hard diagrams",
    "synthetic": "Synthetic hard diagrams",
    "case_studies": "Real-world published",
}

# Optional CLI / config aliases → internal keys.
ALIASES = {
    "instructional": "books",
    "instructional_diagrams": "books",
    "web": "internet",
    "web_diagrams": "internet",
    "educational": "books",  # first educational key; expand with EDUCATIONAL_KEYS
    "production": "benchmark",
    "production_schemas": "benchmark",
    "synthetic_hard": "generated_hard",
    "hard": "generated_hard",
    "real_world": "case_studies",
    "published": "case_studies",
    "published_requirements": "case_studies",
}


def canonicalize_source_key(name: str) -> str:
    """Map a display alias or internal key to the stable internal key."""
    raw = (name or "").strip().lower().replace(" ", "_").replace("-", "_")
    if raw in DISPLAY_NAMES:
        return raw
    return ALIASES.get(raw, raw)


def display_name(source: str, *, family: bool = False) -> str:
    """Human-readable label for plots, logs, and the paper."""
    key = canonicalize_source_key(source)
    table = FAMILY_NAMES if family else DISPLAY_NAMES
    return table.get(key, source)


def is_educational(source: str) -> bool:
    """True for instructional + web (educational diagrams)."""
    return canonicalize_source_key(source) in EDUCATIONAL_KEYS


def is_llm_generated_text(source: str) -> bool:
    """True when requirement text was generated from a gold graph by an LLM."""
    return canonicalize_source_key(source) in GRAPH_DERIVED_KEYS


def is_real_world_text(source: str) -> bool:
    """True for verbatim published requirement narratives."""
    return canonicalize_source_key(source) == KEY_PUBLISHED


def expand_source_list(sources: Optional[Iterable[str]]) -> tuple:
    """Expand ``educational`` into instructional+web; otherwise canonicalize."""
    if not sources:
        return ()
    out = []
    for src in sources:
        key = canonicalize_source_key(src)
        raw = (src or "").strip().lower().replace(" ", "_").replace("-", "_")
        if raw == "educational":
            out.extend(EDUCATIONAL_KEYS)
        else:
            out.append(key)
    seen = set()
    unique = []
    for k in out:
        if k not in seen:
            seen.add(k)
            unique.append(k)
    return tuple(unique)
