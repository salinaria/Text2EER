#!/usr/bin/env python3
"""Compare rule-level Δ(FEV−Direct) across corpora and pick best for Figure 6."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.pipeline import canonicalize_and_validate
from run_all_model_result_tables import RULES, LABEL, _family_acc, _mean

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
FOLLOW = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup"

MODEL_ORDER = ["GPT-5.5", "Qwen", "Llama", "Gemini", "Claude", "Gemma"]
FAMILIES = ["pk_required", "mn_junction", "weak_identifying", "nary_rel"]
FAM_LABELS = ["PK", "M:N", "Weak ID", "N-ary"]

CORPORA: Dict[str, Dict[str, Path]] = {
    "published_pin": {
        "GPT-5.5": PILOT / "stack_f_q2_goldfree_openai_gpt-5.5",
        "Qwen": PILOT / "stack_f_q2_goldfree_ollama_qwen3.5_35b",
        "Llama": PILOT / "stack_f_q2_goldfree_ollama_llama3.1_8b",
        "Gemini": PILOT / "stack_f_q2_goldfree_gemini3_cs16_google_gemini-3-flash-preview",
        "Claude": PILOT / "stack_f_q2_goldfree_claude_cs16_anthropic_claude-sonnet-4.5",
        "Gemma": PILOT / "stack_f_q2_goldfree_ollama_gemma3_27b_cs16",
    },
    "controlled_lay48": {
        "GPT-5.5": PILOT / "stack_f_q2_goldfree_lay48_none_gpt55_openai_gpt-5.5",
        "Qwen": PILOT / "stack_f_q2_goldfree_lay48_none_qwen37_qwen_qwen3.7-plus",
        "Llama": PILOT / "stack_f_q2_goldfree_lay48_none_llama31_meta-llama_llama-3.1-8b-instruct",
        "Gemini": PILOT / "stack_f_q2_goldfree_lay48_none_gemini3_google_gemini-3-flash-preview",
        "Claude": PILOT / "stack_f_q2_goldfree_lay48_none_claude_anthropic_claude-sonnet-4.5",
        "Gemma": PILOT / "stack_f_q2_goldfree_lay48_none_gemma3_google_gemma-3-27b-it",
    },
}


def _load_cells(stack: Path) -> List[dict]:
    cells_dir = stack / "cells"
    if cells_dir.is_dir():
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cells_dir.glob("*.json"))]
    elif (stack / "per_cell.json").exists():
        rows = json.loads((stack / "per_cell.json").read_text(encoding="utf-8"))
    else:
        return []
    return [r for r in rows if r.get("ok")]


def family_deltas(stack: Path, records: Dict[str, Any]) -> Tuple[Dict[str, Tuple[float, float]], int]:
    """Return {rule: (direct, fev)} macro means and n cells used."""
    fam: Dict[str, Dict[str, List[float]]] = {r: {"A": [], "F_Q2": []} for r in FAMILIES}
    n_ok = 0
    for row in _load_cells(stack):
        rec = records.get(row["id"])
        if rec is None:
            continue
        gold = rec.to_graph()
        graphs = {}
        for arm, key in (("A", "predicted_json_A"), ("F_Q2", "predicted_json_F_Q2")):
            raw = row.get(key)
            if not raw:
                continue
            graphs[arm] = canonicalize_and_validate(raw).graph
        if "A" not in graphs or "F_Q2" not in graphs:
            continue
        n_ok += 1
        for arm in ("A", "F_Q2"):
            acc = _family_acc(gold, graphs[arm])
            for rule in FAMILIES:
                v = acc.get(rule)
                if v is not None:
                    fam[rule][arm].append(v)
    out = {}
    for rule in FAMILIES:
        a, fq = _mean(fam[rule]["A"]), _mean(fam[rule]["F_Q2"])
        if a is not None and fq is not None:
            out[rule] = (a, fq)
    return out, n_ok


def pooled_stacks(pin: Path, lay: Path) -> List[dict]:
    by_id: Dict[str, dict] = {}
    for stack in (pin, lay):
        if not stack.exists():
            continue
        for row in _load_cells(stack):
            if row.get("ok"):
                by_id[row["id"]] = row
    return list(by_id.values())


def score_pooled(pin: Path, lay: Path, records: Dict[str, Any]) -> Tuple[Dict[str, Tuple[float, float]], int]:
    fam: Dict[str, Dict[str, List[float]]] = {r: {"A": [], "F_Q2": []} for r in FAMILIES}
    rows = pooled_stacks(pin, lay)
    for row in rows:
        rec = records.get(row["id"])
        if rec is None:
            continue
        gold = rec.to_graph()
        graphs = {}
        for arm, key in (("A", "predicted_json_A"), ("F_Q2", "predicted_json_F_Q2")):
            raw = row.get(key)
            if not raw:
                continue
            graphs[arm] = canonicalize_and_validate(raw).graph
        if "A" not in graphs or "F_Q2" not in graphs:
            continue
        for arm in ("A", "F_Q2"):
            acc = _family_acc(gold, graphs[arm])
            for rule in FAMILIES:
                v = acc.get(rule)
                if v is not None:
                    fam[rule][arm].append(v)
    out = {}
    for rule in FAMILIES:
        a, fq = _mean(fam[rule]["A"]), _mean(fam[rule]["F_Q2"])
        if a is not None and fq is not None:
            out[rule] = (a, fq)
    return out, len(rows)


def favorability(table: Dict[str, Dict[str, Tuple[float, float]]]) -> Dict[str, float]:
    """Higher = more positive story for FEV."""
    deltas: List[float] = []
    pk_pos = mn_pos = nary_neg = 0
    n = 0
    for model in MODEL_ORDER:
        fam = table.get(model) or {}
        for rule in FAMILIES:
            if rule not in fam:
                continue
            d = fam[rule][1] - fam[rule][0]
            deltas.append(d)
            n += 1
            if rule == "pk_required" and d > 0:
                pk_pos += 1
            if rule == "mn_junction" and d > 0:
                mn_pos += 1
            if rule == "nary_rel" and d < 0:
                nary_neg += 1
    return {
        "mean_delta": sum(deltas) / len(deltas) if deltas else 0.0,
        "sum_delta": sum(deltas),
        "pk_positive_models": pk_pos,
        "mn_positive_models": mn_pos,
        "nary_negative_models": nary_neg,
        "n_cells": n,
    }


def gpt_guard_families() -> Dict[str, Tuple[float, float]]:
    guard = json.loads((FOLLOW / "goldfree_guard" / "summary.json").read_text(encoding="utf-8"))
    out: Dict[str, Tuple[float, float]] = {}
    for rule in FAMILIES:
        block = (guard.get("rule_table") or {}).get(rule) or {}
        a = (block.get("A") or {}).get("accuracy")
        fq = (block.get("F_Q2") or {}).get("accuracy")
        if a is not None and fq is not None:
            out[rule] = (float(a), float(fq))
    return out


def build_corpus(name: str, stacks: Dict[str, Path], records: Dict[str, Any]) -> Dict[str, Dict[str, Tuple[float, float]]]:
    out: Dict[str, Dict[str, Tuple[float, float]]] = {}
    if name == "pooled_all":
        pin_map = CORPORA["published_pin"]
        lay_map = CORPORA["controlled_lay48"]
        for model in MODEL_ORDER:
            fam, _ = score_pooled(pin_map.get(model, Path()), lay_map.get(model, Path()), records)
            if fam:
                out[model] = fam
        gpt = gpt_guard_families()
        if gpt:
            out["GPT-5.5"] = gpt
        return out
    for model, stack in stacks.items():
        if not stack.exists():
            continue
        fam, _ = family_deltas(stack, records)
        if fam:
            out[model] = fam
    if name == "published_pin":
        gpt = gpt_guard_families()
        if gpt:
            out["GPT-5.5"] = gpt
    return out


def main() -> None:
    records = {r.id: r for r in UnifiedDataset.load().records}
    all_corpora = {**CORPORA, "pooled_all": {}}
    scores: Dict[str, Dict[str, Dict[str, Tuple[float, float]]]] = {}
    fav: Dict[str, Dict[str, float]] = {}
    for name in all_corpora:
        scores[name] = build_corpus(name, CORPORA.get(name, {}), records)
        fav[name] = favorability(scores[name])

    print("=== Favorability (higher mean_delta / fewer nary drops = better) ===")
    ranked = sorted(fav.items(), key=lambda kv: (-kv[1]["mean_delta"], kv[1]["nary_negative_models"]))
    for name, f in ranked:
        print(
            f"{name:18} mean_Δ={f['mean_delta']:+.3f}  sum_Δ={f['sum_delta']:+.3f}  "
            f"PK+={f['pk_positive_models']} MN+={f['mn_positive_models']}  "
            f"nary−={f['nary_negative_models']}"
        )
    best = ranked[0][0]
    print(f"\n[pick] {best}")

    out_path = FOLLOW / "family_delta_corpus_compare.json"
    payload = {
        "best_corpus": best,
        "favorability": fav,
        "scores": {
            corp: {
                model: {LABEL.get(r, r): {"direct": v[0], "fev": v[1], "delta": v[1] - v[0]} for r, v in fam.items()}
                for model, fam in models.items()
            }
            for corp, models in scores.items()
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
