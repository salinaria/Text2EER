"""
LLM client with OpenRouter (default) and optional local Ollama backends.

OpenRouter rotates through all free models and API keys on rate limits.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import requests

from pathlib import Path

from .env_loader import get_openrouter_api_keys, load_dotenv
from .openrouter_models import get_model_for_task, get_model_pool
from .usage_meter import record_call

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
OLLAMA_CHAT_URL = "/api/chat"

DEFAULT_BACKEND = os.environ.get("LLM_BACKEND", "openrouter")
DEFAULT_MODELS = {
    "text_generation": get_model_for_task("text_generation"),
    "extractor": get_model_for_task("extractor"),
    "baseline": get_model_for_task("baseline"),
    "judge": get_model_for_task("judge"),
}

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

# Round-robin state for model/key rotation across calls
_rr_key_idx = 0
_rr_model_idx: Dict[str, int] = {}
# Keys that returned 401 / "User not found" are skipped for the rest of the process.
_DEAD_KEYS: set = set()
# Models that returned 400/404 "unavailable for free" are skipped process-wide
# and persisted so later jobs do not re-walk a dead pool.
_INVALID_MODELS: set = set()
_EMPTY_COUNTS: Dict[str, int] = {}
_INVALID_MODELS_PATH = (
    Path(__file__).resolve().parents[2]
    / "Experiments"
    / "eval_methods"
    / "reviewer_followup"
    / "invalid_openrouter_models.json"
)


def _load_invalid_models() -> None:
    """Load persisted OpenRouter slugs that are unavailable on the free pool."""
    global _INVALID_MODELS
    try:
        if _INVALID_MODELS_PATH.exists():
            data = json.loads(_INVALID_MODELS_PATH.read_text(encoding="utf-8"))
            _INVALID_MODELS.update(data if isinstance(data, list) else [])
    except Exception:
        pass


def _mark_invalid_model(slug: str) -> None:
    """Remember a dead free-pool slug and persist it for later processes."""
    if not slug or slug in _INVALID_MODELS:
        return
    _INVALID_MODELS.add(slug)
    try:
        _INVALID_MODELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _INVALID_MODELS_PATH.write_text(
            json.dumps(sorted(_INVALID_MODELS), indent=2), encoding="utf-8"
        )
    except Exception:
        pass


_load_invalid_models()


def get_backend() -> str:
    return os.environ.get("LLM_BACKEND", DEFAULT_BACKEND).lower()


def get_ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")


def get_api_key() -> str:
    keys = get_openrouter_api_keys()
    if not keys:
        raise EnvironmentError(
            "No OpenRouter API key set. Add OPENROUTER_API_KEY to Research/Codes/.env"
        )
    return keys[0]


def backoff_sleep(attempt: int, base: float = 0.5, cap: float = 8.0) -> None:
    time.sleep(min(cap, base * (2 ** (attempt - 1))))


def ollama_available() -> bool:
    try:
        r = requests.get(f"{get_ollama_host()}/api/tags", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def ollama_has_model(model: str) -> bool:
    try:
        r = requests.get(f"{get_ollama_host()}/api/tags", timeout=10)
        if r.status_code != 200:
            return False
        names = {m["name"] for m in r.json().get("models", [])}
        base = model.split(":")[0]
        return model in names or any(n.startswith(model) or n.startswith(base) for n in names)
    except Exception:
        return False


def _ollama_options(temperature: float) -> dict:
    opts: dict = {"temperature": temperature, "num_predict": 4096}
    num_gpu = os.environ.get("OLLAMA_NUM_GPU")
    if num_gpu is not None:
        opts["num_gpu"] = int(num_gpu)
    return opts


def _call_ollama(
    messages: List[Dict[str, str]], model: str, temperature: float, timeout: int
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": _ollama_options(temperature),
    }
    if os.environ.get("OLLAMA_JSON_FORMAT", "").strip() in ("1", "true", "True", "yes"):
        payload["format"] = "json"
    # Qwen3.x / reasoning models return empty content unless thinking is off.
    if os.environ.get("OLLAMA_THINK", "").strip() not in ("1", "true", "True", "yes"):
        payload["think"] = False
    t0 = time.perf_counter()
    response = requests.post(
        f"{get_ollama_host()}{OLLAMA_CHAT_URL}", json=payload, timeout=timeout
    )
    latency = time.perf_counter() - t0
    if response.status_code != 200:
        raise RuntimeError(f"Ollama {response.status_code}: {response.text[:500]}")
    data = response.json()
    msg = data.get("message") or {}
    content = msg.get("content") or ""
    if not str(content).strip():
        content = msg.get("thinking") or data.get("thinking") or ""
    if content is None:
        content = ""
    # Ollama may report eval counts; fall back to rough char estimates.
    prompt_tok = int(data.get("prompt_eval_count") or 0)
    completion_tok = int(data.get("eval_count") or 0)
    if prompt_tok <= 0:
        prompt_tok = max(1, sum(len(m.get("content") or "") for m in messages) // 4)
    if completion_tok <= 0:
        completion_tok = max(1, len(content or "") // 4)
    record_call(
        model=model,
        prompt_tokens=prompt_tok,
        completion_tokens=completion_tok,
        latency_s=latency,
        backend="ollama",
    )
    return content


def _call_openrouter(
    messages: List[Dict[str, str]],
    model: str,
    temperature: float,
    timeout: int,
    api_key: str,
) -> str:
    # Large EER schemas need more than 2k tokens; override via OPENROUTER_MAX_TOKENS.
    max_tokens = int(os.environ.get("OPENROUTER_MAX_TOKENS", "8192"))
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    # Cheap Flash SKUs: disable extra thinking tokens when the provider supports it.
    no_think = os.environ.get("OPENROUTER_NO_THINKING", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    # GPT-OSS often burns the token budget on hidden reasoning and returns
    # null/empty content; disable thinking when requested or for these SKUs.
    if (
        no_think
        or "gemini-3.7" in model
        or "gemini-3.5" in model
        or "gpt-oss" in model
    ):
        payload["reasoning"] = {"effort": "low", "exclude": True}
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.environ.get("OPENROUTER_REFERER", "https://github.com/TTD/text-to-eerd"),
        "X-Title": os.environ.get("OPENROUTER_APP_NAME", "Text-to-EERD"),
    }
    t0 = time.perf_counter()
    response = requests.post(
        OPENROUTER_BASE_URL, headers=headers, json=payload, timeout=timeout
    )
    latency = time.perf_counter() - t0
    if response.status_code in (429, 402):
        raise RuntimeError(f"OpenRouter rate limited ({response.status_code}): {response.text[:180]}")
    if response.status_code in (502, 503, 504):
        raise RuntimeError(f"OpenRouter server error ({response.status_code}): {response.text[:180]}")
    if response.status_code in (400, 404):
        # Some SKUs reject the reasoning block; retry once without it.
        if payload.pop("reasoning", None) is not None:
            response = requests.post(
                OPENROUTER_BASE_URL, headers=headers, json=payload, timeout=timeout
            )
            latency = time.perf_counter() - t0
        if response.status_code in (400, 404):
            raise RuntimeError(f"OpenRouter bad model ({response.status_code}): {response.text[:120]}")
    if response.status_code != 200:
        raise RuntimeError(f"OpenRouter {response.status_code}: {response.text[:300]}")
    payload = response.json()
    try:
        msg = payload["choices"][0]["message"]
        content = msg.get("content")
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"OpenRouter malformed response: {str(payload)[:300]}") from exc
    if content is None or (isinstance(content, str) and not str(content).strip()):
        # GPT-OSS / reasoning models sometimes put the answer only in reasoning.
        alt = msg.get("reasoning")
        if not alt:
            details = msg.get("reasoning_details") or []
            texts = [
                d.get("text")
                for d in details
                if isinstance(d, dict) and d.get("text")
            ]
            alt = "\n".join(texts) if texts else None
        if alt and str(alt).strip():
            content = alt
        else:
            raise RuntimeError(f"OpenRouter empty content: {str(payload)[:280]}")
    usage = payload.get("usage") or {}
    prompt_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_tok = int(
        usage.get("completion_tokens") or usage.get("output_tokens") or 0
    )
    total_tok = int(usage.get("total_tokens") or 0)
    if prompt_tok <= 0:
        prompt_tok = max(1, sum(len(m.get("content") or "") for m in messages) // 4)
    if completion_tok <= 0:
        completion_tok = max(1, len(content if isinstance(content, str) else str(content)) // 4)
    record_call(
        model=model,
        prompt_tokens=prompt_tok,
        completion_tokens=completion_tok,
        total_tokens=total_tok,
        latency_s=latency,
        backend="openrouter",
    )
    return content if isinstance(content, str) else str(content)


def _next_model_key(task: str, pool: List[str], keys: List[str]) -> tuple[str, str]:
    """Round-robin next (model, key) pair."""
    global _rr_key_idx
    mi = _rr_model_idx.get(task, 0)
    model = pool[mi % len(pool)]
    key = keys[_rr_key_idx % len(keys)]
    _rr_model_idx[task] = mi + 1
    if _rr_model_idx[task] % len(pool) == 0:
        _rr_key_idx += 1
    return model, key


def call_llm(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    task: str = "extractor",
    max_retries: int = 8,
    temperature: float = 0.2,
    timeout: Optional[int] = None,
) -> str:
    """Call LLM with automatic model + API-key rotation on rate limits."""
    backend = get_backend()

    if timeout is None:
        timeout = 900 if backend == "ollama" else int(os.environ.get("OPENROUTER_TIMEOUT", "60"))

    if backend == "ollama":
        model = model or DEFAULT_MODELS.get(task, DEFAULT_MODELS["extractor"])
        for attempt in range(1, max_retries + 1):
            try:
                return _call_ollama(messages, model, temperature, timeout)
            except Exception as exc:
                if attempt == max_retries:
                    raise
                print(f"[WARN] Ollama/{model} attempt {attempt}: {exc}")
                backoff_sleep(attempt)

    # OpenRouter: rotate through all free models × all API keys.
    # OPENROUTER_PIN_MODEL=1 keeps the requested model (key rotation only) —
    # needed for clean free/Llama/Gemini/Qwen/GPT conditions.
    live_keys = [k for k in get_openrouter_api_keys() if k not in _DEAD_KEYS]
    keys = live_keys or get_openrouter_api_keys()
    pin = os.environ.get("OPENROUTER_PIN_MODEL", "").strip() in ("1", "true", "True", "yes")
    pool = get_model_pool(task)
    if pin and model:
        pool = [model]
    elif model and model not in pool:
        pool = [model] + pool
    elif model:
        pool = [model] + [m for m in pool if m != model]
    if not pin:
        live_pool = [m for m in pool if m not in _INVALID_MODELS]
        pool = live_pool or pool

    total_tries = min(16, max_retries * max(len(pool), 1) * max(len(keys), 1))
    last_err = ""
    for attempt in range(1, total_tries + 1):
        # Always honor the preferred model on the first attempt (round-robin
        # state from prior calls must not skip it).
        if pin and model:
            cur_model = model
            cur_key = keys[(_rr_key_idx + attempt - 1) % len(keys)]
        elif attempt == 1 and model and model not in _INVALID_MODELS:
            cur_model = model
            cur_key = keys[_rr_key_idx % len(keys)]
        else:
            cur_model, cur_key = _next_model_key(task, pool, keys)
            if cur_model in _INVALID_MODELS and not pin:
                live_pool = [m for m in pool if m not in _INVALID_MODELS]
                if live_pool:
                    pool = live_pool
                    cur_model, cur_key = _next_model_key(task, pool, keys)
        try:
            key_label = f"key#{keys.index(cur_key) + 1}"
        except ValueError:
            key_label = "key#?"
        try:
            out = _call_openrouter(messages, cur_model, temperature, timeout, cur_key)
            if attempt > 1:
                print(f"[OK] {cur_model} via key {key_label}")
            return out
        except Exception as exc:
            last_err = str(exc)
            err_short = last_err[:100]
            if "401" in last_err or "User not found" in last_err:
                _DEAD_KEYS.add(cur_key)
                keys = [k for k in keys if k not in _DEAD_KEYS] or keys
                print(f"[DROP KEY] auth failed {key_label}; skipping this key")
                continue
            if "429" in last_err or "402" in last_err or "502" in last_err or "503" in last_err or "504" in last_err:
                print(f"[ROTATE] {cur_model} key={key_label}: {err_short}")
                backoff_sleep(min(attempt, 3), base=0.3, cap=2.0)
                continue
            if "bad model" in last_err or "400" in last_err or "unavailable for free" in last_err:
                print(f"[SKIP] invalid model {cur_model}")
                if not pin:
                    _mark_invalid_model(cur_model)
                    live_pool = [m for m in pool if m not in _INVALID_MODELS]
                    if live_pool:
                        pool = live_pool
                continue
            if "empty content" in last_err or "malformed response" in last_err:
                print(f"[ROTATE] {cur_model} key={key_label}: {err_short}")
                _EMPTY_COUNTS[cur_model] = _EMPTY_COUNTS.get(cur_model, 0) + 1
                if not pin and _EMPTY_COUNTS[cur_model] >= 2:
                    print(f"[SKIP] empty replies {cur_model}")
                    pool = [m for m in pool if m != cur_model] or pool
                continue
            print(f"[WARN] {cur_model} attempt {attempt}: {err_short}")
            backoff_sleep(attempt, base=0.5)

    raise RuntimeError(f"All models/keys exhausted for task={task}. Last: {last_err}")


def extract_json(text: str) -> Dict[str, Any]:
    if text is None or not str(text).strip():
        raise ValueError("Could not extract JSON: model returned empty content.")
    text = str(text).strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = JSON_FENCE_RE.search(text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not extract JSON from model output ({len(text)} chars).")
