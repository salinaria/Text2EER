"""
Challenge 2 — LLM-as-a-Judge with analytical architect questions.

Optional (requires LLM). Falls back to heuristic rubric when LLM is unavailable
so experiments can still run offline.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from ..ir import EERGraph, to_dict
from ..validator import validate_eer


JUDGE_SYSTEM = """You are a senior database architect evaluating an EER diagram
produced from a natural-language requirements text.

Answer ONLY with a JSON object using this schema:
{
  "business_coverage": 0.0-1.0,   // supports all stated business needs?
  "best_practice_extras": 0.0-1.0, // extras look like DB best practices (PK/FK/junction)?
  "destructive_hallucination": 0.0-1.0, // invented business entities/fields? 1=severe
  "cardinality_plausibility": 0.0-1.0,
  "rationale": "short explanation"
}"""


def _heuristic_judge(
    predicted: EERGraph,
    gold: EERGraph,
    text: str,
) -> Dict[str, Any]:
    """Offline rubric approximating the architect questionnaire."""
    from .decoupled import score_decoupled

    dec = score_decoupled(predicted, gold, source_text=text)
    val = validate_eer(predicted)
    return {
        "business_coverage": dec["faithfulness"]["score"],
        "best_practice_extras": min(
            1.0,
            dec["strict_hallucination"]["whitelisted_extra_count"]
            / max(dec["strict_hallucination"]["raw_extra_count"], 1),
        )
        if dec["strict_hallucination"]["raw_extra_count"]
        else 1.0,
        "destructive_hallucination": dec["strict_hallucination"]["rate"],
        "cardinality_plausibility": round(val.constraint_satisfaction_rate, 4),
        "rationale": "heuristic fallback (no LLM)",
        "backend": "heuristic",
    }


def _parse_judge_json(raw: str) -> Optional[Dict[str, Any]]:
    try:
        from ..llm_client import extract_json

        data = extract_json(raw)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def score_llm_judge(
    predicted: EERGraph,
    gold: EERGraph,
    text: str,
    use_llm: bool = False,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Ask an LLM architect (or heuristic fallback) analytical questions.

    Set use_llm=True to call the configured backend; otherwise heuristic only.
    """
    if not use_llm:
        scores = _heuristic_judge(predicted, gold, text)
        return {"method": "llm_judge", **scores}

    try:
        from ..llm_client import call_llm
        from ..openrouter_models import get_model_for_task

        model = model or get_model_for_task("judge")
        user = (
            f"REQUIREMENTS TEXT:\n{text[:3000]}\n\n"
            f"PREDICTED DIAGRAM JSON:\n{json.dumps(to_dict(predicted), indent=2)[:4000]}\n\n"
            f"GOLD DIAGRAM JSON (reference, do not copy blindly):\n"
            f"{json.dumps(to_dict(gold), indent=2)[:4000]}\n\n"
            "Score the predicted diagram."
        )
        raw = call_llm(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user},
            ],
            model=model,
            task="judge",
            temperature=0.1,
        )
        parsed = _parse_judge_json(raw if isinstance(raw, str) else str(raw))
        if not parsed:
            scores = _heuristic_judge(predicted, gold, text)
            scores["backend"] = "heuristic_after_parse_fail"
            return {"method": "llm_judge", **scores}
        return {
            "method": "llm_judge",
            "business_coverage": float(parsed.get("business_coverage", 0)),
            "best_practice_extras": float(parsed.get("best_practice_extras", 0)),
            "destructive_hallucination": float(
                parsed.get("destructive_hallucination", 0)
            ),
            "cardinality_plausibility": float(
                parsed.get("cardinality_plausibility", 0)
            ),
            "rationale": parsed.get("rationale", ""),
            "backend": "llm",
            "model": model,
        }
    except Exception as exc:
        scores = _heuristic_judge(predicted, gold, text)
        scores["backend"] = "heuristic_after_error"
        scores["error"] = str(exc)[:200]
        return {"method": "llm_judge", **scores}
