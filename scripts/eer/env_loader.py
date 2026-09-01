"""
Load environment variables from a local .env file (never committed).

Supports multiple OpenRouter keys:
  OPENROUTER_API_KEY=sk-or-...
  OPENROUTER_API_KEY_2=sk-or-...
  OPENROUTER_API_KEYS=key1,key2,key3
"""

from __future__ import annotations

import os
from pathlib import Path


def _parse_env_file(path: Path) -> None:
    """Parse KEY=VALUE lines into os.environ (skip if key already set)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def load_dotenv() -> None:
    """Load .env from Research/Codes/ or Research/ root if present."""
    codes_dir = Path(__file__).resolve().parents[1]
    root = codes_dir.parent
    for path in (codes_dir / ".env", root / ".env"):
        _parse_env_file(path)


def get_openrouter_api_keys() -> list[str]:
    """Return all configured OpenRouter API keys (deduplicated, order preserved)."""
    keys: list[str] = []
    if os.environ.get("OPENROUTER_API_KEYS"):
        keys.extend(k.strip() for k in os.environ["OPENROUTER_API_KEYS"].split(",") if k.strip())
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_API_KEY_2", "OPENROUTER_API_KEY_3"):
        val = os.environ.get(name, "").strip()
        if val:
            keys.append(val)
    seen: set[str] = set()
    out: list[str] = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out
