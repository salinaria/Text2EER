"""
Vanilla LLM baseline: one-shot ERD generation without IR or validator.

The baseline is asked to produce a conceptual E/R JSON directly (same output
shape as the extractor, but with a standard "design an ERD" prompt rather than
a recall-optimized extraction prompt).  No second-stage canonicalization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .llm_client import DEFAULT_MODELS, call_llm, extract_json

BASELINE_JSON_FORMAT = """{
  "entities": {
    "Person": {
      "attributes": ["id", "name"],
      "primary_keys": ["id"],
      "multivalued": [],
      "derived": [],
      "weak": false
    }
  },
  "relationships": [
    {
      "name": "enrolls_in",
      "entities": ["Person", "Course"],
      "cardinality": ["N", "M"],
      "weak": false
    }
  ]
}"""

BASELINE_SYSTEM = (
    "You are an expert database designer. Read the given instruction and output "
    "ONLY a JSON object representing the E/R diagram. Follow the exact format. "
    "Do not add explanations or text outside the JSON."
)

BASELINE_USER_TEMPLATE = """Design an E/R diagram for the following requirements:

{text}

Use this exact format:
{format}

Output ONLY valid JSON."""


@dataclass
class BaselineResult:
    """One-shot baseline output (no validator pass)."""

    raw_json: Dict[str, Any]
    model: str
    source_text: str
    notes: List[str] = field(default_factory=list)


def run_baseline(
    text: str,
    model: Optional[str] = None,
    temperature: float = 0.2,
) -> BaselineResult:
    """Run vanilla one-shot LLM ERD generation (no IR pipeline)."""
    model = model or DEFAULT_MODELS["baseline"]
    messages = [
        {"role": "system", "content": BASELINE_SYSTEM},
        {
            "role": "user",
            "content": BASELINE_USER_TEMPLATE.format(
                text=text.strip(),
                format=BASELINE_JSON_FORMAT,
            ),
        },
    ]
    response = call_llm(messages, model=model, task="baseline", temperature=temperature)
    raw = extract_json(response)
    return BaselineResult(raw_json=raw, model=model, source_text=text)


def save_baseline_output(result: BaselineResult, path: str) -> None:
    """Persist baseline output to disk."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {"raw": result.raw_json, "model": result.model, "source_text": result.source_text},
            f,
            indent=2,
            ensure_ascii=False,
        )
