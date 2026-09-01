#!/usr/bin/env python3
"""
Offline inventory-guard replay on cached F / refine graphs (no LLM).

Builds a compact replay cache from paired inv_lean + unguarded stack cells,
then sweeps guard presets and hybrid fallback to pick better deployable settings
for Claude and Llama.

Usage::
    cd Research/Codes
    python3 -u run_guard_replay_sweep.py --export-only
    python3 -u run_guard_replay_sweep.py
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.guard_presets import (
    DEFAULT_INVENTORY_GUARD,
    PROC_AWARE_INVENTORY_GUARD,
    SOFT_INVENTORY_GUARD,
)
from eer.inventory_guard import apply_inventory_guard, classify_repair
from eer.ir import to_dict
from eer.pipeline import canonicalize_and_validate

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"
CACHE_ROOT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "guard_replay_cache"
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "guard_replay_sweep"

# inv_lean stack -> unguarded stack (raw refine graph lives in unguarded F_Q2).
PAIRS = [
    (
        "claude_cs16",
        "negfix_claude_technical_inv_lean_anthropic_claude-sonnet-4.5",
        "negfix_claude_technical_unguarded_anthropic_claude-sonnet-4.5",
    ),
    (
        "llama_cs16",
        "negfix_llama_technical_inv_lean_meta-llama_llama-3.1-8b-instruct",
        "negfix_llama_technical_unguarded_meta-llama_llama-3.1-8b-instruct",
    ),
    (
        "llama_lay6",
        "negfix_llama_lay_inv_lean_meta-llama_llama-3.1-8b-instruct",
        "negfix_llama_lay_unguarded_meta-llama_llama-3.1-8b-instruct",
    ),
]


def score_all(gold, graph) -> Dict[str, float]:
    dec = score_decomposed(gold, graph)
    proc = score_procedural_application(graph, gold)
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }


def apply_structure_guard(
    draft_scores: Dict[str, float],
    refined_scores: Dict[str, float],
) -> Tuple[Dict[str, float], bool]:
    nd = refined_scores["node_f1"] - draft_scores["node_f1"]
    ed = refined_scores["edge_f1"] - draft_scores["edge_f1"]
    if nd < -1e-9 or ed < -1e-9:
        return draft_scores, False
    return refined_scores, True


def hybrid_fallback(
    a_scores: Dict[str, float],
    f_scores: Dict[str, float],
    raw_scores: Dict[str, float],
    a_json: dict,
    f_json: dict,
    raw_json: dict,
) -> Tuple[Dict[str, float], str, dict]:
    anchor = a_scores
    options = [
        ("F_Q2_raw", raw_scores, raw_json),
        ("F", f_scores, f_json),
        ("A", a_scores, a_json),
    ]
    best: Optional[Tuple[str, Dict[str, float], dict]] = None
    for name, sc, js in options:
        _, ok = apply_structure_guard(anchor, sc)
        if not ok:
            continue
        if best is None or sc["procedural"] > best[1]["procedural"]:
            best = (name, sc, js)
    if best is None:
        return f_scores, "F", f_json
    return best[1], best[0], best[2]


def export_cache(label: str, inv_dir: Path, ung_dir: Path) -> List[Dict[str, Any]]:
    """Pair inv_lean drafts with unguarded raw-refine graphs."""
    ds = {r.id: r for r in UnifiedDataset.load().records}
    packed: List[Dict[str, Any]] = []
    for cp in sorted((inv_dir / "cells").glob("*.json")):
        rid = cp.stem
        up = ung_dir / "cells" / f"{rid}.json"
        if not up.exists():
            continue
        ci, cu = json.loads(cp.read_text()), json.loads(up.read_text())
        if not ci.get("ok") or not cu.get("ok"):
            continue
        rec = ds.get(rid)
        if rec is None:
            continue
        gold = rec.to_graph()
        text = ""
        try:
            text = rec.load_text(variant=ci.get("text_variant") or "human") or ""
        except Exception:
            pass
        a_json = ci.get("predicted_json_A") or {}
        f_json = ci.get("predicted_json_F") or {}
        raw_json = cu.get("predicted_json_F_Q2") or {}
        inv = ci.get("inventory") or {}
        if not f_json or not raw_json:
            continue
        a_g = canonicalize_and_validate(a_json, source_text=text).graph
        f_g = canonicalize_and_validate(f_json, source_text=text).graph
        raw_g = canonicalize_and_validate(raw_json, source_text=text).graph
        packed.append(
            {
                "id": rid,
                "label": label,
                "text_variant": ci.get("text_variant"),
                "inventory": inv,
                "predicted_json_A": a_json,
                "predicted_json_F": f_json,
                "predicted_json_F_Q2_raw": raw_json,
                "scores": {
                    "A": score_all(gold, a_g),
                    "F": score_all(gold, f_g),
                    "F_Q2_raw": score_all(gold, raw_g),
                },
            }
        )
    return packed


def deployable_scores(
    item: Dict[str, Any],
    guard_kw: Dict[str, Any],
    use_hybrid: bool,
) -> Tuple[Dict[str, float], bool, str]:
    text = ""
    rec_id = item["id"]
    inv = item["inventory"]
    a_json = item["predicted_json_A"]
    f_json = item["predicted_json_F"]
    raw_json = item["predicted_json_F_Q2_raw"]
    a_s, f_s, raw_s = item["scores"]["A"], item["scores"]["F"], item["scores"]["F_Q2_raw"]

    f_g = canonicalize_and_validate(f_json).graph
    raw_g = canonicalize_and_validate(raw_json).graph
    chosen, acc, why, _rep = apply_inventory_guard(
        inv, f_g, raw_g, f_s, raw_s, **guard_kw
    )
    arm = "F_Q2_guarded" if acc else "F"
    out_json = raw_json if acc else f_json
    if use_hybrid and not acc:
        chosen, arm, out_json = hybrid_fallback(
            a_s, f_s, raw_s, a_json, f_json, raw_json
        )
        acc = True
        why = f"hybrid->{arm}"
    return chosen, acc, arm


def mean_proc(rows: List[Dict[str, float]]) -> float:
    return round(sum(r["procedural"] for r in rows) / len(rows), 4) if rows else 0.0


def sweep_label(label: str, packed: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    configs: List[Tuple[str, Dict[str, Any], bool]] = [
        ("default_inv", dict(DEFAULT_INVENTORY_GUARD), False),
        ("soft_inv", dict(SOFT_INVENTORY_GUARD), False),
        ("proc_aware_inv", dict(PROC_AWARE_INVENTORY_GUARD), False),
        ("default_hybrid", dict(DEFAULT_INVENTORY_GUARD), True),
        ("soft_hybrid", dict(SOFT_INVENTORY_GUARD), True),
        ("proc_aware_hybrid", dict(PROC_AWARE_INVENTORY_GUARD), True),
    ]
    # Extra grid around soft settings
    for thresh in (0.60, 0.65, 0.70):
        for budget in (6, 8, 10):
            kw = {
                **SOFT_INVENTORY_GUARD,
                "match_thresh": thresh,
                "max_new_entities": budget,
                "max_new_rels": budget,
                "max_entity_churn": budget,
                "max_rel_churn": budget,
            }
            configs.append((f"grid_t{thresh}_b{budget}_hybrid", kw, True))

    direct = [item["scores"]["A"] for item in packed]
    baseline_a = mean_proc(direct)
    baseline_f = mean_proc([item["scores"]["F"] for item in packed])
    baseline_raw = mean_proc([item["scores"]["F_Q2_raw"] for item in packed])

    results: List[Dict[str, Any]] = []
    for name, gkw, hybrid in configs:
        chosen_rows: List[Dict[str, float]] = []
        n_accept = 0
        arms: Dict[str, int] = {}
        for item in packed:
            sc, acc, arm = deployable_scores(item, gkw, hybrid)
            chosen_rows.append(sc)
            n_accept += int(acc)
            arms[arm] = arms.get(arm, 0) + 1
        fev = mean_proc(chosen_rows)
        results.append(
            {
                "label": label,
                "config": name,
                "hybrid": hybrid,
                "guard_kw": gkw,
                "n": len(packed),
                "baseline_A": baseline_a,
                "baseline_F": baseline_f,
                "baseline_raw": baseline_raw,
                "fev_proc": fev,
                "delta_vs_A": round(fev - baseline_a, 4),
                "delta_vs_default_inv": None,
                "accept_rate": round(n_accept / len(packed), 4) if packed else 0.0,
                "arms": arms,
            }
        )

    default_delta = next(
        (r["delta_vs_A"] for r in results if r["config"] == "default_inv"), 0.0
    )
    for r in results:
        r["delta_vs_default_inv"] = round(r["delta_vs_A"] - default_delta, 4)
    results.sort(key=lambda x: (-x["delta_vs_A"], -x["fev_proc"]))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    all_packed: Dict[str, List[Dict[str, Any]]] = {}
    for label, inv_name, ung_name in PAIRS:
        inv_dir = PILOT / inv_name
        ung_dir = PILOT / ung_name
        if not inv_dir.is_dir() or not ung_dir.is_dir():
            print(f"[skip] missing pair {label}", flush=True)
            continue
        packed = export_cache(label, inv_dir, ung_dir)
        cache_path = CACHE_ROOT / f"{label}.json"
        cache_path.write_text(json.dumps(packed, indent=2), encoding="utf-8")
        all_packed[label] = packed
        print(f"[cache] {label}: n={len(packed)} -> {cache_path}", flush=True)

    if args.export_only:
        return

    OUT.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"by_cohort": {}, "recommended": {}}
    lines = ["# Guard replay sweep (cached refine, no LLM)", ""]

    for label, packed in all_packed.items():
        if not packed:
            continue
        rows = sweep_label(label, packed)
        (OUT / f"{label}_sweep.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )
        best = rows[0]
        summary["by_cohort"][label] = rows[:8]
        summary["recommended"][label] = {
            "config": best["config"],
            "hybrid": best["hybrid"],
            "guard_kw": best["guard_kw"],
            "delta_vs_A": best["delta_vs_A"],
            "fev_proc": best["fev_proc"],
        }
        lines += [
            f"## {label} (n={best['n']})",
            f"- Direct A proc: {best['baseline_A']:.3f}",
            f"- Unguarded raw proc: {best['baseline_raw']:.3f}",
            f"- Default inv Δ vs A: {next(r['delta_vs_A'] for r in rows if r['config']=='default_inv'):+.3f}",
            f"- **Best: {best['config']}** Δ vs A={best['delta_vs_A']:+.3f} "
            f"(fev={best['fev_proc']:.3f}, accept={best['accept_rate']:.2f})",
            "",
            "| config | hybrid | Δ vs A | fev proc | accept |",
            "|--------|--------|-------:|---------:|-------:|",
        ]
        for r in rows[:6]:
            lines.append(
                f"| {r['config']} | {r['hybrid']} | {r['delta_vs_A']:+.3f} | "
                f"{r['fev_proc']:.3f} | {r['accept_rate']:.2f} |"
            )
        lines.append("")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
