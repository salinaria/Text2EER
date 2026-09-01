"""
Stage 1: recall-optimized LLM extractor.

Given natural-language requirements, extract every candidate entity, attribute,
relationship, and constraint — verbose and redundant is fine.  Only job: recall.
Output is a raw candidate graph (Family-1 conceptual JSON).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .llm_client import DEFAULT_MODELS, call_llm, extract_json

EXTRACTOR_JSON_FORMAT = """{
  "entities": {
    "EntityName": {
      "attributes": ["attr1", "attr2"],
      "primary_keys": ["attr1"],
      "multivalued": [],
      "derived": [],
      "composite": {},
      "weak": false
    }
  },
  "relationships": [
    {
      "name": "relationship_name",
      "entities": ["EntityA", "EntityB"],
      "cardinality": ["1", "N"],
      "participation": ["total", "partial"],
      "attributes": [],
      "weak": false
    },
    {
      "rel_name": "IsA",
      "superclass": "Person",
      "subclasses": ["Student", "Employee"],
      "disjoint": true,
      "total": false
    }
  ]
}"""

EXTRACTOR_SYSTEM = """You are a recall-optimized EER fact extractor for database design.

Your ONLY job is to extract every entity, attribute, relationship, ISA hierarchy,
weak entity, key, cardinality, and participation constraint that is MENTIONED or
CLEARLY ENTAILED by the text.

Rules:
- Be VERBOSE: include redundant candidates rather than omitting anything plausible.
- Do NOT worry about label length or diagram aesthetics.
- Do NOT invent facts not supported by the text — but DO include everything that is.
- Multivalued attributes: plural/list-valued fields → list the name in entity.multivalued.
- Composite attributes: attributes defined as tuples of parts → entity.composite as {"AttrName": ["part1", "part2"]}.
- If cardinality or participation is not stated, leave those fields as empty lists [].
- If ISA disjoint/total coverage is not stated, omit disjoint and total fields.
- Output ONLY valid JSON in the exact format shown. No prose outside JSON."""

EXTRACTOR_USER_TEMPLATE = """Extract all EER facts from this requirements text:

{text}

Use this exact JSON format:
{format}

Output ONLY the JSON object. Include every entity, attribute, relationship, and
constraint mentioned or entailed. Leave cardinality/participation empty when not stated."""


@dataclass
class ExtractorResult:
    """Raw extractor output before canonicalization."""

    raw_json: Dict[str, Any]
    model: str
    source_text: str
    prompt_tokens_estimate: int = 0
    notes: List[str] = field(default_factory=list)


def extract_from_text(
    text: str,
    model: Optional[str] = None,
    temperature: float = 0.3,
) -> ExtractorResult:
    """
    Stage 1: run recall-optimized LLM extraction on NL requirements.

    Returns raw candidate graph JSON suitable for Stage 2 canonicalization.
    """
    model = model or DEFAULT_MODELS["extractor"]
    messages = [
        {"role": "system", "content": EXTRACTOR_SYSTEM},
        {
            "role": "user",
            "content": EXTRACTOR_USER_TEMPLATE.format(
                text=text.strip(),
                format=EXTRACTOR_JSON_FORMAT,
            ),
        },
    ]
    response = call_llm(messages, model=model, task="extractor", temperature=temperature)
    raw = extract_json(response)
    return ExtractorResult(
        raw_json=raw,
        model=model,
        source_text=text,
        prompt_tokens_estimate=len(text.split()),
    )


def save_extractor_output(result: ExtractorResult, path: str) -> None:
    """Persist raw extractor output to disk."""
    payload = {
        "raw": result.raw_json,
        "model": result.model,
        "source_text": result.source_text,
        "notes": result.notes,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
