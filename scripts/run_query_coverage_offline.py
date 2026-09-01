#!/usr/bin/env python3
"""
Offline query-coverage / error-propagation study (no LLM).

Scores Direct (A), Externalize (F), and deployable FEV (F_Q2) graphs from
each gold-free stack that retained draft JSON. GPT-5.5 A/F drafts are the
cached fact-preserving cells used in the published pin; F_Q2 is the gold-free
stack output.

Usage::
    cd Research/Codes
    python3 -u run_query_coverage_offline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.query_coverage import score_query_coverage
from eer.pipeline import canonicalize_and_validate

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
SCALE_CELLS = (
    PILOT / "scale_afgi_cs_layman_openai_gpt-5.3-chat" / "cells" / "human_case_studies"
)
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "query_coverage"

# Display name -> stack directory prefix (cells/*.json with predicted graphs).
# Exxact runs append `_{model}` (colons kept), so we resolve the prefix glob.
STACK_SPECS: List[Tuple[str, str, bool]] = [
    # use_scale_af: GPT goldfree cells keep only F_Q2; A/F come from the pin cache.
    ("GPT-5.5", "stack_f_q2_goldfree_openai_gpt-5.5", True),
    ("Qwen", "stack_f_q2_goldfree_ollama_qwen3.5_35b", False),
    ("Llama", "stack_f_q2_goldfree_ollama_llama3.1_8b", False),
    ("Gemini", "stack_f_q2_goldfree_gemini3_cs16_google_gemini-3-flash-preview", False),
    ("Claude", "stack_f_q2_goldfree_claude_cs16_anthropic_claude-sonnet-4.5", False),
    ("Gemma", "stack_f_q2_goldfree_ollama_gemma3_27b_cs16", False),
]


def resolve_stack_dir(prefix: str) -> Optional[Path]:
    """Return the stack dir, including Exxact `{prefix}_{model}` names."""
    exact = PILOT / prefix
    if (exact / "per_cell.json").exists():
        return exact
    matches = sorted(
        p
        for p in PILOT.glob(prefix + "*")
        if p.is_dir() and (p / "per_cell.json").exists()
    )
    return matches[0] if matches else None


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def graph_from(payload: Any):
    if not payload:
        return None
    return canonicalize_and_validate(payload).graph


def mean_of(rows: List[Dict[str, float]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        xs = [float(r[k]) for r in rows if k in r and r[k] is not None]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    return out


def load_arm_graphs(stack_dir: Path, rid: str, use_scale_af: bool) -> Dict[str, Any]:
    """Return {A, F, F_Q2} graphs when the corresponding JSON is on disk."""
    cell = load_json(stack_dir / "cells" / f"{rid}.json")
    graphs: Dict[str, Any] = {}
    if cell:
        for arm, key in (
            ("A", "predicted_json_A"),
            ("F", "predicted_json_F"),
            ("F_Q2", "predicted_json_F_Q2"),
        ):
            g = graph_from(cell.get(key))
            if g is not None:
                graphs[arm] = g
    if use_scale_af:
        a_cell = load_json(SCALE_CELLS / rid / "A_raw.json")
        f_cell = load_json(SCALE_CELLS / rid / "F_fact_direct.json")
        if a_cell and "A" not in graphs:
            g = graph_from(a_cell.get("predicted_json"))
            if g is not None:
                graphs["A"] = g
        if f_cell and "F" not in graphs:
            g = graph_from(f_cell.get("predicted_json"))
            if g is not None:
                graphs["F"] = g
    return graphs


def score_stack(
    name: str,
    stack_dir: Path,
    use_scale_af: bool,
    by_id: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    per_cell_path = stack_dir / "per_cell.json"
    if not per_cell_path.exists():
        return None
    index = json.loads(per_cell_path.read_text(encoding="utf-8"))
    ids = [r["id"] for r in index if r.get("ok")]
    keys = [
        "answerability",
        "semantic_support",
        "omission_rate",
        "procedural_corrupt_rate",
    ]
    per_cell: List[Dict[str, Any]] = []
    for rid in ids:
        rec = by_id.get(rid)
        if not rec:
            continue
        gold = rec.to_graph()
        graphs = load_arm_graphs(stack_dir, rid, use_scale_af)
        if not graphs:
            continue
        row: Dict[str, Any] = {"id": rid}
        for arm, g in graphs.items():
            sc = score_query_coverage(gold, g)
            row[arm] = sc
        if any(a in row for a in ("A", "F", "F_Q2")):
            per_cell.append(row)

    if not per_cell:
        return None

    means: Dict[str, Any] = {}
    for arm in ("A", "F", "F_Q2"):
        rows = [r[arm] for r in per_cell if arm in r]
        if not rows:
            continue
        means[arm] = mean_of(rows, keys)
        means[arm]["mean_n_queries"] = round(
            sum(r["n_queries"] for r in rows) / len(rows), 2
        )
        means[arm]["ddl_fk_path"] = round(
            sum(r["ddl"]["fk_path"] for r in rows) / len(rows), 4
        )
    return {"model": name, "means": means, "per_cell": per_cell}


def main() -> None:
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    by_model: Dict[str, Any] = {}
    for name, prefix, use_scale_af in STACK_SPECS:
        stack_dir = resolve_stack_dir(prefix)
        if stack_dir is None:
            print(f"[skip] {name}: no stack dir for {prefix}", flush=True)
            continue
        print(f"[stack] {name} -> {stack_dir.name}", flush=True)
        result = score_stack(name, stack_dir, use_scale_af, by_id)
        if result is None:
            print(f"[skip] {name}: no retained draft graphs", flush=True)
            continue
        by_model[name] = {
            "means": result["means"],
            "n_scored": len(result["per_cell"]),
            "arms": sorted(result["means"].keys()),
        }
        print(f"[ok] {name} arms={by_model[name]['arms']}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps({"by_model": by_model}, indent=2), encoding="utf-8"
    )
    lines = [
        "# Query coverage after conceptual errors (offline)",
        "",
        "| Model | Arm | Answerable | Sem. supp. | Omit | Corrupt | DDL FK |",
        "|-------|-----|-----------:|-----------:|-----:|--------:|-------:|",
    ]
    for name, block in by_model.items():
        for arm in ("A", "F", "F_Q2"):
            m = (block.get("means") or {}).get(arm)
            if not m:
                continue
            lines.append(
                f"| {name} | {arm} | {m['answerability']:.3f} | "
                f"{m['semantic_support']:.3f} | {m['omission_rate']:.3f} | "
                f"{m['procedural_corrupt_rate']:.3f} | {m['ddl_fk_path']:.3f} |"
            )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
