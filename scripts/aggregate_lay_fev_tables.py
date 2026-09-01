#!/usr/bin/env python3
"""Aggregate published-pin and controlled-lay48 FEV RC for §7.5 tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
GUARD = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "goldfree_guard"
GUARD_LLAMA = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "goldfree_guard_llama"

# Published pin stacks (human text, case_studies). GPT uses inventory deployable from offline guard replay.
PIN_STACKS: Dict[str, Path] = {
    "GPT-5.5": PILOT / "stack_f_q2_goldfree_openai_gpt-5.5",
    "Qwen": PILOT / "stack_f_q2_goldfree_ollama_qwen3.5_35b",
    "Llama": PILOT / "stack_f_q2_goldfree_ollama_llama3.1_8b",
    "Gemini": PILOT / "stack_f_q2_goldfree_gemini3_cs16_google_gemini-3-flash-preview",
    "Claude": PILOT / "stack_f_q2_goldfree_claude_cs16_anthropic_claude-sonnet-4.5",
    "Gemma": PILOT / "stack_f_q2_goldfree_gemma3_pin54_google_gemma-3-27b-it",
}
PIN_FALLBACK: Dict[str, Path] = {
    "Gemma": PILOT / "stack_f_q2_goldfree_ollama_gemma3_27b_cs16",
}

# Controlled lay48 (guard=none).
LAY48_STACKS: Dict[str, Path] = {
    "GPT-5.5": PILOT / "stack_f_q2_goldfree_lay48_none_gpt55_openai_gpt-5.5",
    "Qwen": PILOT / "stack_f_q2_goldfree_lay48_none_qwen37_qwen_qwen3.7-plus",
    "Llama": PILOT / "stack_f_q2_goldfree_lay48_none_llama31_meta-llama_llama-3.1-8b-instruct",
    "Gemini": PILOT / "stack_f_q2_goldfree_lay48_none_gemini3_google_gemini-3-flash-preview",
    "Claude": PILOT / "stack_f_q2_goldfree_lay48_none_claude_anthropic_claude-sonnet-4.5",
    "Gemma": PILOT / "stack_f_q2_goldfree_lay48_none_gemma3_google_gemma-3-27b-it",
}


def _load_summary(path: Path) -> Optional[dict]:
    p = path / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _deployable_pin_gpt() -> Tuple[float, float, int]:
    s = json.loads((GUARD / "summary.json").read_text(encoding="utf-8"))
    m = s["means"]
    direct = float(m["A"]["procedural"])
    fev = float(m["guard_inventory"]["procedural"])
    n = int(s["n"])
    return direct, fev, n


def _row_from_summary(s: dict) -> Tuple[float, float, float, int]:
    direct = float(s["means"]["A"]["procedural"])
    fev = float(s["means"]["F_Q2"]["procedural"])
    return direct, fev, round(fev - direct, 3), int(s.get("n_ok", 0))


def pin_row(name: str) -> Dict[str, Any]:
    if name == "GPT-5.5":
        d, f, n = _deployable_pin_gpt()
        return {"model": name, "direct": d, "fev": f, "delta": round(f - d, 3), "n_ok": n, "source": "goldfree_guard inventory"}
    stack = PIN_STACKS[name]
    if not (stack / "summary.json").exists() and name in PIN_FALLBACK:
        stack = PIN_FALLBACK[name]
    s = _load_summary(stack)
    if not s:
        return {"model": name, "missing": True, "path": str(stack)}
    d, f, delta, n = _row_from_summary(s)
    return {"model": name, "direct": d, "fev": f, "delta": delta, "n_ok": n, "source": stack.name}


def lay48_row(name: str) -> Dict[str, Any]:
    stack = LAY48_STACKS[name]
    s = _load_summary(stack)
    if not s:
        return {"model": name, "missing": True, "path": str(stack)}
    d, f, delta, n = _row_from_summary(s)
    return {"model": name, "direct": d, "fev": f, "delta": delta, "n_ok": n, "source": stack.name}


def fmt_row(r: Dict[str, Any]) -> str:
    if r.get("missing"):
        return f"{r['model']:8}  MISSING  ({r.get('path', '')})"
    sign = "+" if r["delta"] >= 0 else ""
    bold_fev = r["delta"] >= 0
    fev_s = f"\\textbf{{{r['fev']:.3f}}}" if bold_fev and r["delta"] == max(
        0, r["delta"]
    ) else f"{r['fev']:.3f}"
    return (
        f"{r['model']:8}  {r['direct']:.3f}  {r['fev']:.3f}  {sign}{r['delta']:.3f}  "
        f"(n={r['n_ok']}, {r['source']})"
    )


def main() -> None:
    print("=== Published pin (case_studies, human) ===")
    pin = [pin_row(m) for m in PIN_STACKS]
    for r in pin:
        print(fmt_row(r))
    print("\n=== Controlled lay48 (guard=none) ===")
    lay = [lay48_row(m) for m in LAY48_STACKS]
    for r in lay:
        print(fmt_row(r))
    out = {"pin": pin, "lay48": lay}
    dest = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "lay_fev_table_numbers.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
