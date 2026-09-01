"""
Inventory-guard kwargs for deployable FEV, with backbone-specific softening.

Claude and Llama over-reject beneficial repairs under the default budget;
use ``soft`` or ``hybrid`` guard policy on those backbones.
"""

from __future__ import annotations

from typing import Any, Dict

# Default deployable settings (GPT-5.5 / Qwen / Gemini / Gemma when stable).
DEFAULT_INVENTORY_GUARD: Dict[str, Any] = {
    "filter_junk_entities": True,
    "match_thresh": 0.75,
    "max_new_entities": 4,
    "max_new_rels": 4,
    "max_entity_churn": 3,
    "max_rel_churn": 3,
}

# Softer guard for backbones that over-reject (tuned offline on cs16 replay cache).
SOFT_INVENTORY_GUARD: Dict[str, Any] = {
    "filter_junk_entities": True,
    "match_thresh": 0.65,
    "max_new_entities": 8,
    "max_new_rels": 8,
    "max_entity_churn": 6,
    "max_rel_churn": 6,
}

# Even softer: accept refine when RC improves and node/edge do not drop.
PROC_AWARE_INVENTORY_GUARD: Dict[str, Any] = {
    **SOFT_INVENTORY_GUARD,
    "allow_proc_gain_override": True,
    "proc_gain_min": 0.05,
}


def _backbone_slug(model: str) -> str:
    m = (model or "").lower()
    if "claude" in m:
        return "claude"
    if "llama" in m:
        return "llama"
    if "gemini" in m:
        return "gemini"
    if "gemma" in m:
        return "gemma"
    if "qwen" in m:
        return "qwen"
    if "gpt" in m:
        return "gpt"
    return "other"


def resolve_inventory_guard_kwargs(
    model: str,
    guard_policy: str,
    preset: str = "auto",
) -> Dict[str, Any]:
    """
    Return kwargs for ``apply_inventory_guard``.

    preset:
      auto   — proc_aware for Claude, soft for Llama, default otherwise
      default | soft | proc_aware — force a preset
    """
    if guard_policy not in ("inventory", "hybrid"):
        return {}
    slug = _backbone_slug(model)
    if preset == "default":
        base = dict(DEFAULT_INVENTORY_GUARD)
    elif preset == "soft":
        base = dict(SOFT_INVENTORY_GUARD)
    elif preset == "proc_aware":
        base = dict(PROC_AWARE_INVENTORY_GUARD)
    elif slug == "claude":
        base = dict(PROC_AWARE_INVENTORY_GUARD)
    elif slug == "llama":
        base = dict(SOFT_INVENTORY_GUARD)
    else:
        base = dict(DEFAULT_INVENTORY_GUARD)
    return base


def recommended_guard_policy(model: str) -> str:
    """Hybrid fallback is required for Llama; Claude works with proc-aware inventory."""
    slug = _backbone_slug(model)
    if slug == "llama":
        return "hybrid"
    return "inventory"
