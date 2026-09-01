"""
OpenRouter free-model pools with rotation on rate limits.

Fast/smaller models first. Rotates through entire pool + alternate API keys on 429.
"""

from __future__ import annotations

import os
from typing import Dict, List

# Valid free models — working slugs first (Aug 2026 OpenRouter). Several
# earlier :free SKUs now 400/404; llm_client persists those as invalid.
FREE_TEXT_MODELS: List[str] = [
    "cohere/north-mini-code:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "poolside/laguna-xs-2.1:free",
    "openrouter/free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
    "meta-llama/llama-3.2-3b-instruct:free",
    "liquid/lfm-2.5-1.2b-instruct:free",
    "liquid/lfm-2.5-1.2b-thinking:free",
    "nvidia/nemotron-nano-9b-v2:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "openai/gpt-oss-20b:free",
    "poolside/laguna-xs.2:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "openai/gpt-oss-120b:free",
    "qwen/qwen3-coder:free",
    "poolside/laguna-m.1:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
]

FREE_EXTRACTOR_MODELS: List[str] = [
    "cohere/north-mini-code:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "poolside/laguna-xs-2.1:free",
    "openrouter/free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
    "openai/gpt-oss-20b:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "qwen/qwen3-coder:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "openai/gpt-oss-120b:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
]

# Cheap/strong chat models from OpenRouter low-cost list (Jul 2026).
# Prefer these for LLM-as-judge / declarative probes (not embeddings).
EVAL_JUDGE_MODELS: List[str] = [
    "inclusionai/ling-2.6-flash",
    "meta-llama/llama-3.1-8b-instruct",
    "mistralai/mistral-nemo",
    "ibm-granite/granite-4.0-h-micro",
]

# Cheap paid chat models for bulk NL generation (OpenRouter, Jul 2026).
# Skips moderation-only / VL-only SKUs from the low-cost list.
CHEAP_TEXT_MODELS: List[str] = [
    "qwen/qwen3-8b",
    "mistralai/ministral-8b-2512",
    "qwen/qwen3-30b-a3b",
    "qwen/qwen3-next-80b-a3b-instruct",
    "tencent/hunyuan-a13b-instruct",
    "tencent/hy3",
    "nousresearch/hermes-4-70b",
    "allenai/olmo-3-32b-think",
    "qwen/qwen3-coder-next",
    "mistralai/mistral-small-2603",
    "kwaipilot/kat-coder-air-v2.5",
]

TASK_POOLS: Dict[str, List[str]] = {
    "text_generation": FREE_TEXT_MODELS,
    "text_generation_cheap": CHEAP_TEXT_MODELS,
    "extractor": FREE_EXTRACTOR_MODELS,
    "baseline": FREE_EXTRACTOR_MODELS,
    "judge": EVAL_JUDGE_MODELS,
}

ENV_OVERRIDES = {
    "text_generation": "OPENROUTER_TEXT_MODEL",
    "text_generation_cheap": "OPENROUTER_TEXT_MODEL",
    "extractor": "OPENROUTER_EXTRACTOR_MODEL",
    "baseline": "OPENROUTER_BASELINE_MODEL",
    "judge": "OPENROUTER_JUDGE_MODEL",
}

TASK_MODELS: Dict[str, str] = {
    "text_generation": FREE_TEXT_MODELS[0],
    "text_generation_cheap": CHEAP_TEXT_MODELS[0],
    "extractor": FREE_EXTRACTOR_MODELS[0],
    "baseline": FREE_EXTRACTOR_MODELS[0],
    "judge": EVAL_JUDGE_MODELS[0],
    "fallback": FREE_TEXT_MODELS[4],
}


def get_model_pool(task: str) -> List[str]:
    # Bulk text jobs can opt into the cheap paid pool
    if task == "text_generation" and os.environ.get("OPENROUTER_USE_CHEAP_TEXT", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        task = "text_generation_cheap"
    env_key = ENV_OVERRIDES.get(task, "")
    if env_key and os.environ.get(env_key):
        override = os.environ[env_key]
        pool = [override] + [m for m in TASK_POOLS.get(task, FREE_TEXT_MODELS) if m != override]
        return pool
    return list(TASK_POOLS.get(task, FREE_TEXT_MODELS))


def get_model_for_task(task: str) -> str:
    return get_model_pool(task)[0]


def all_task_models() -> Dict[str, str]:
    return {task: get_model_for_task(task) for task in TASK_POOLS}
