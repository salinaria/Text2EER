"""
Global LLM usage meter: tokens, wall time, and estimated USD cost.

Callers can ``reset_meter()`` before an arm, then ``snapshot_meter()`` after.
``llm_client`` records each successful API call into the active meter.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# Approximate OpenRouter USD per 1M tokens (prompt / completion). Override via env if needed.
# Conservative mid-2026 public list prices for common pinned models.
DEFAULT_PRICES_PER_MTOK: Dict[str, Dict[str, float]] = {
    "openai/gpt-5.5": {"prompt": 1.25, "completion": 10.0},
    "openai/gpt-4o": {"prompt": 2.5, "completion": 10.0},
    "google/gemini-3.7-flash": {"prompt": 0.1875, "completion": 0.9375},
    "google/gemini-2.5-flash": {"prompt": 0.15, "completion": 0.60},
    "meta-llama/llama-3.1-8b-instruct": {"prompt": 0.06, "completion": 0.06},
    "qwen/qwen3-32b": {"prompt": 0.10, "completion": 0.30},
    "default": {"prompt": 1.0, "completion": 3.0},
}


@dataclass
class CallUsage:
    """Usage record for a single successful LLM call."""

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    backend: str = "openrouter"


@dataclass
class UsageMeter:
    """Accumulates call-level usage for one experiment arm or record."""

    calls: List[CallUsage] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, usage: CallUsage) -> None:
        with self._lock:
            self.calls.append(usage)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            calls = list(self.calls)
        prompt = sum(c.prompt_tokens for c in calls)
        completion = sum(c.completion_tokens for c in calls)
        total = sum(c.total_tokens for c in calls) or (prompt + completion)
        latency = sum(c.latency_s for c in calls)
        cost = sum(c.cost_usd for c in calls)
        return {
            "n_calls": len(calls),
            "prompt_tokens": int(prompt),
            "completion_tokens": int(completion),
            "total_tokens": int(total),
            "latency_s": round(latency, 3),
            "cost_usd": round(cost, 6),
            "by_model": _by_model(calls),
        }

    def clear(self) -> None:
        with self._lock:
            self.calls.clear()


def _by_model(calls: List[CallUsage]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for c in calls:
        bucket = out.setdefault(
            c.model,
            {
                "n_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_s": 0.0,
                "cost_usd": 0.0,
            },
        )
        bucket["n_calls"] += 1
        bucket["prompt_tokens"] += c.prompt_tokens
        bucket["completion_tokens"] += c.completion_tokens
        bucket["latency_s"] = round(bucket["latency_s"] + c.latency_s, 3)
        bucket["cost_usd"] = round(bucket["cost_usd"] + c.cost_usd, 6)
    return out


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    prices: Optional[Dict[str, Dict[str, float]]] = None,
) -> float:
    """Estimate USD cost from token counts and a price table."""
    table = prices or DEFAULT_PRICES_PER_MTOK
    rates = table.get(model) or table.get("default") or {"prompt": 1.0, "completion": 3.0}
    return (prompt_tokens / 1_000_000.0) * float(rates["prompt"]) + (
        completion_tokens / 1_000_000.0
    ) * float(rates["completion"])


_ACTIVE: Optional[UsageMeter] = None
_GLOBAL = UsageMeter()


def get_meter() -> UsageMeter:
    """Return the active meter (scoped) or the process-global meter."""
    return _ACTIVE if _ACTIVE is not None else _GLOBAL


def reset_meter() -> UsageMeter:
    """Clear and activate a fresh scoped meter; return it."""
    global _ACTIVE
    _ACTIVE = UsageMeter()
    return _ACTIVE


def clear_global_meter() -> None:
    """Clear the process-global meter and drop any scoped meter."""
    global _ACTIVE
    _ACTIVE = None
    _GLOBAL.clear()


def snapshot_meter() -> Dict[str, Any]:
    """Return a summary dict of the active meter without clearing it."""
    return get_meter().summary()


def pop_meter() -> Dict[str, Any]:
    """Snapshot then deactivate the scoped meter (falls back to global)."""
    global _ACTIVE
    summary = get_meter().summary()
    if _ACTIVE is not None:
        _ACTIVE = None
    else:
        _GLOBAL.clear()
    return summary


def record_call(
    *,
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    latency_s: float = 0.0,
    backend: str = "openrouter",
) -> CallUsage:
    """Record one call on the active meter and return the CallUsage."""
    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens
    cost = estimate_cost_usd(model, prompt_tokens, completion_tokens)
    usage = CallUsage(
        model=model,
        prompt_tokens=int(prompt_tokens or 0),
        completion_tokens=int(completion_tokens or 0),
        total_tokens=int(total_tokens or 0),
        latency_s=float(latency_s or 0.0),
        cost_usd=cost,
        backend=backend,
    )
    get_meter().record(usage)
    return usage


def aggregate_usage_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean/sum usage over per-record usage dicts (keys from snapshot_meter)."""
    if not rows:
        return {
            "n": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_s": 0.0,
            "cost_usd": 0.0,
            "mean_prompt_tokens": 0.0,
            "mean_completion_tokens": 0.0,
            "mean_latency_s": 0.0,
            "mean_cost_usd": 0.0,
        }
    n = len(rows)
    prompt = sum(int(r.get("prompt_tokens") or 0) for r in rows)
    completion = sum(int(r.get("completion_tokens") or 0) for r in rows)
    total = sum(int(r.get("total_tokens") or 0) for r in rows)
    latency = sum(float(r.get("latency_s") or 0.0) for r in rows)
    cost = sum(float(r.get("cost_usd") or 0.0) for r in rows)
    return {
        "n": n,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "latency_s": round(latency, 3),
        "cost_usd": round(cost, 6),
        "mean_prompt_tokens": round(prompt / n, 1),
        "mean_completion_tokens": round(completion / n, 1),
        "mean_latency_s": round(latency / n, 3),
        "mean_cost_usd": round(cost / n, 6),
    }
