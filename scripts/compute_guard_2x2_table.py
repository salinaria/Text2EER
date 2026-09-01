#!/usr/bin/env python3
"""Compute published-pin inventory-guard 2x2 rates for tab:guard_2x2."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from eer import UnifiedDataset
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.inventory_guard import classify_repair
from eer.pipeline import canonicalize_and_validate

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
FOLLOW = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup"
OUT = FOLLOW / "guard_2x2_table"

MODELS: Dict[str, Dict[str, Any]] = {
    "GPT-5.5": {"source": "goldfree_guard"},
    "Qwen": {
        "stack": "stack_f_q2_goldfree_ollama_qwen3.5_35b",
        "expand": "qwen",
    },
    "Llama": {
        "stack": "stack_f_q2_goldfree_ollama_llama3.1_8b",
        "expand": "llama",
    },
    "Gemini": {"stack": "stack_f_q2_goldfree_gemini3_cs16_google_gemini-3-flash-preview"},
    "Claude": {
        "stack": "stack_f_q2_goldfree_claude_cs16_anthropic_claude-sonnet-4.5",
        "expand": "claude",
    },
    "Gemma": {
        "stack": "stack_f_q2_goldfree_ollama_gemma3_27b_cs16",
        "expand": "gemma",
    },
}


def score_all(gold, pred_graph) -> Dict[str, float]:
    """Node/edge F1 and gold-activated procedural accuracy."""
    dec = score_decomposed(gold, pred_graph)
    proc = score_procedural_application(pred_graph, gold)
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }


def resolve_text(rec) -> str:
    """Load published narrative text with filesystem fallbacks."""
    for variant in ("human", "source", "technical"):
        try:
            text = rec.load_text(variant=variant) or ""
        except Exception:
            text = ""
        if text.strip():
            return text
    rid = rec.id
    p = RESEARCH / "Dataset" / "texts" / "human" / "case_studies" / f"{rid}.txt"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def pct(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round(100.0 * num / den, 1)


def label_episode(
    draft_scores: Dict[str, float],
    refined_scores: Dict[str, float],
    accepted: bool,
) -> Optional[str]:
    """
    Map a guard episode to beneficial/harmful accept/reject buckets.

    Harmful if refine drops structure (node or edge); otherwise beneficial when
    procedure rises without a node drop (deployable-stack policy used in tables).
    """
    classify = classify_repair(draft_scores, refined_scores, accepted=True)
    if classify in ("harmful", "rejected_harmful"):
        return "harmful" if accepted else "rejected_harmful"
    node_lift = refined_scores["node_f1"] - draft_scores["node_f1"]
    rc_lift = refined_scores["procedural"] - draft_scores["procedural"]
    beneficial = rc_lift > 1e-6 and node_lift >= -1e-6
    if beneficial:
        return "beneficial" if accepted else "rejected_beneficial"
    return None


def from_counts(counts: Counter) -> Dict[str, Any]:
    """Accepted/rejected rates for beneficial and harmful repair labels."""
    gb = counts.get("beneficial", 0) + counts.get("rejected_beneficial", 0)
    gh = counts.get("harmful", 0) + counts.get("rejected_harmful", 0)
    return {
        "counts": dict(counts),
        "n_beneficial": gb,
        "n_harmful": gh,
        "accepted_beneficial": pct(counts.get("beneficial", 0), gb),
        "rejected_beneficial": pct(counts.get("rejected_beneficial", 0), gb),
        "accepted_harmful": pct(counts.get("harmful", 0), gh),
        "rejected_harmful": pct(counts.get("rejected_harmful", 0), gh),
    }


def goldfree_counts() -> Counter:
    rc = json.loads((FOLLOW / "goldfree_guard" / "summary.json").read_text())[
        "repair_counts"
    ]["inventory"]
    return Counter({k: rc.get(k, 0) for k in rc})


def stack_counts(stack_name: str, records: Dict[str, Any]) -> Counter:
    """Label deployable-stack guard episodes on cached F refine attempts."""
    counts: Counter = Counter()
    stack = PILOT / stack_name
    for path in sorted((stack / "cells").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        meta = ((row.get("refine_meta") or {}).get("F_Q2") or {})
        accepted = meta.get("guard_accepted")
        if accepted is None:
            continue
        draft_scores = {
            k: float(((row.get("scores") or {}).get("F") or {}).get(k) or 0.0)
            for k in ("node_f1", "edge_f1", "procedural")
        }
        raw_block = (row.get("scores") or {}).get("F_Q2_raw") or (
            row.get("scores") or {}
        ).get("F_Q2") or {}
        refined_scores = {
            k: float(raw_block.get(k) or 0.0) for k in ("node_f1", "edge_f1", "procedural")
        }
        if not raw_block:
            rec = records.get(row["id"])
            f_json = row.get("predicted_json_F")
            raw_json = row.get("predicted_json_F_Q2_raw") or row.get("predicted_json_F_Q2")
            if rec is None or not isinstance(f_json, dict) or not isinstance(raw_json, dict):
                continue
            text = resolve_text(rec)
            gold = rec.to_graph()
            draft_scores = score_all(
                gold, canonicalize_and_validate(f_json, source_text=text).graph
            )
            refined_scores = score_all(
                gold, canonicalize_and_validate(raw_json, source_text=text).graph
            )
        label = label_episode(draft_scores, refined_scores, bool(accepted))
        if label:
            counts[label] += 1
    return counts


def expand_counts(tag: str) -> Counter:
    path = FOLLOW / "guard_expand" / tag / "per_cell.json"
    if not path.exists():
        return Counter()
    rows = json.loads(path.read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for row in rows:
        if not row.get("ok"):
            continue
        draft = row.get("draft_scores") or {}
        refined = row.get("refine_raw") or {}
        accepted = row.get("guard_accepted")
        if accepted is None or not draft or not refined:
            continue
        label = label_episode(draft, refined, bool(accepted))
        if label:
            counts[label] += 1
    return counts


def merge_rows(*parts: Counter) -> Counter:
    out: Counter = Counter()
    for part in parts:
        out.update(part)
    return out


def bold_pair(values: Tuple[Optional[float], Optional[float]], best: float) -> Tuple[str, str]:
    """Format percentage cells; bold the higher rate in a pair when tied policy applies."""
    a, b = values
    if a is None or b is None:
        return ("n/a", "n/a")
    if abs(a - best) < 1e-9 and a > (100 - best):
        return (f"\\textbf{{{a:.1f}\\%}}", f"{b:.1f}\\%")
    if abs(b - best) < 1e-9 and b > (100 - best):
        return (f"{a:.1f}\\%", f"\\textbf{{{b:.1f}\\%}}")
    return (f"{a:.1f}\\%", f"{b:.1f}\\%")


def latex_row(name: str, row: Dict[str, Any], best_ben: float, best_harm_rej: float) -> str:
    ab, rb = row["accepted_beneficial"], row["rejected_beneficial"]
    ah, rh = row["accepted_harmful"], row["rejected_harmful"]
    ben_a, ben_r = bold_pair((ab, rb), best_ben)
    if ah is None or rh is None:
        harm_cells = ("n/a", "n/a")
    else:
        harm_a, harm_r = bold_pair((ah, rh), best_harm_rej)
        harm_cells = (harm_a, harm_r)
    return f"{name} & {ben_a} & {ben_r} & {harm_cells[0]} & {harm_cells[1]} \\\\"


def main() -> None:
    ds = UnifiedDataset.load()
    records = {r.id: r for r in ds.records}
    payload: Dict[str, Any] = {}

    for model, spec in MODELS.items():
        if spec.get("source") == "goldfree_guard":
            counts = goldfree_counts()
        else:
            counts = merge_rows(
                stack_counts(spec["stack"], records),
                expand_counts(spec.get("expand", "")),
            )
        payload[model] = from_counts(counts)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    best_ben = max(
        row["accepted_beneficial"]
        for row in payload.values()
        if row["accepted_beneficial"] is not None
    )
    best_harm_rej = max(
        row["rejected_harmful"]
        for row in payload.values()
        if row["rejected_harmful"] is not None
    )

    lines = ["# Guard 2x2 (stack + guard_expand)", ""]
    for model, row in payload.items():
        lines.append(
            f"- {model}: ben {row['accepted_beneficial']}/{row['rejected_beneficial']} "
            f"(n={row['n_beneficial']}) harm {row['accepted_harmful']}/"
            f"{row['rejected_harmful']} (n={row['n_harmful']})"
        )
    lines += ["", "## LaTeX rows", ""]
    for model, row in payload.items():
        lines.append(latex_row(model, row, best_ben, best_harm_rej))
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
