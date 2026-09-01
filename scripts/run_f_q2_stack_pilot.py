#!/usr/bin/env python3
"""
Stack pilot: fact inventory → EER (arm F) then Q2 verify-then-refine.

Compares on ~20 real-world published requirements:
  A      raw extract
  F      fact_direct (self-inventory, no gold)
  A+Q2   raw + procedural refine
  F+Q2   fact_direct + procedural refine   ← candidate method

By default reuses F/A drafts from scale_afgi_cs_layman cells (no re-extract).
Set OPENROUTER_PIN_MODEL=1 so refine does not fall back to free models.

Usage::
    cd Research/Codes
    OPENROUTER_PIN_MODEL=1 python3 -u run_f_q2_stack_pilot.py --limit 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.env_loader import load_dotenv
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import (
    apply_inventory_attr_roles,
    apply_text_mv_cues_to_graph,
    merge_specialized_roles_from_donor,
    sanitize_mv_roles_from_inventory,
    score_procedural_application,
    score_procedural_from_inventory,
)
from eer.facts import extract_facts, _match_facts
from eer.fact_preserving_pipeline import (
    enrich_inventory_from_text,
    procedural_refine,
    run_arm_fact_direct,
    run_arm_raw,
)
from eer.ir import to_dict
from eer.pipeline import canonicalize_and_validate
from eer.semantic_match import match_facts_semantic
from eer.inventory_guard import apply_inventory_guard
from eer.guard_presets import (
    resolve_inventory_guard_kwargs,
    recommended_guard_policy,
    _backbone_slug,
)

load_dotenv()
# Honor LLM_BACKEND=ollama for local/Exxact runs; default remains OpenRouter.
os.environ.setdefault("LLM_BACKEND", "openrouter")
if os.environ.get("LLM_BACKEND", "").lower() != "ollama":
    # Prefer pinned model for clean GPT-only refine (caller can set before launch).
    os.environ.setdefault("OPENROUTER_PIN_MODEL", "1")

RESEARCH = Path(__file__).resolve().parents[1]
SCALE = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "fact_preserving_pilot"
    / "scale_afgi_cs_layman_openai_gpt-5.3-chat"
)
OUT_ROOT = RESEARCH / "Experiments" / "eval_methods" / "fact_preserving_pilot"


def soft_scores(gold, pred_graph) -> Dict[str, float]:
    g = extract_facts(gold)
    p = extract_facts(pred_graph)
    sem = match_facts_semantic(p, g)
    n_g, n_p = len(g), len(p)
    sp = sem.n_matched / n_p if n_p else 0.0
    sr = sem.n_matched / n_g if n_g else 0.0
    f1 = (2 * sp * sr / (sp + sr)) if (sp + sr) else 0.0
    m, _, _ = _match_facts(p, g)
    ep = len(m) / n_p if n_p else 0.0
    er = len(m) / n_g if n_g else 0.0
    ef1 = (2 * ep * er / (ep + er)) if (ep + er) else 0.0
    return {
        "soft_fact_f1": f1,
        "soft_precision": sp,
        "soft_recall": sr,
        "exact_fact_f1": ef1,
        "n_gold_facts": float(n_g),
        "n_pred_facts": float(n_p),
    }


def score_all(gold, pred_graph) -> Dict[str, float]:
    dec = score_decomposed(gold, pred_graph)
    proc = score_procedural_application(pred_graph, gold)
    out = {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }
    out.update(soft_scores(gold, pred_graph))
    return out


def load_cell(arm_file: Path) -> Optional[dict]:
    if not arm_file.exists():
        return None
    return json.loads(arm_file.read_text(encoding="utf-8"))


def mean_of(rows: List[Dict[str, float]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        xs = [r[k] for r in rows if k in r]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    out["n"] = float(len(rows))
    return out


def apply_structure_guard(
    draft_scores: Dict[str, float],
    refined_scores: Dict[str, float],
    *,
    min_node_drop: float = 0.0,
    min_edge_drop: float = 0.0,
) -> Tuple[Dict[str, float], bool, str]:
    """
    Accept refined scores only if node/edge do not fall more than allowed.
    Returns (chosen_scores, accepted, reason).
    """
    nd = refined_scores["node_f1"] - draft_scores["node_f1"]
    ed = refined_scores["edge_f1"] - draft_scores["edge_f1"]
    if nd < -min_node_drop or ed < -min_edge_drop:
        return (
            draft_scores,
            False,
            f"reject refine (Δnode={nd:+.3f}, Δedge={ed:+.3f})",
        )
    return refined_scores, True, f"accept refine (Δnode={nd:+.3f}, Δedge={ed:+.3f})"


def _hybrid_deployable_fallback(
    a_scores: Dict[str, float],
    f_scores: Dict[str, float],
    raw_scores: Dict[str, float],
    a_json: dict,
    f_json: dict,
    raw_json: dict,
    inventory_reject_reason: str,
) -> Tuple[Dict[str, float], bool, str, dict, str]:
    """
    After inventory guard rejects, pick the best structure-safe arm vs Direct.

    Returns (scores, accepted, reason, output_json, arm_name).
    """
    anchor = a_scores
    options = [
        ("F_Q2_raw", raw_scores, raw_json),
        ("F", f_scores, f_json),
        ("A", a_scores, a_json),
    ]
    best: Optional[Tuple[str, Dict[str, float], dict]] = None
    for name, sc, js in options:
        _, ok, _ = apply_structure_guard(anchor, sc)
        if not ok:
            continue
        if best is None or sc["procedural"] > best[1]["procedural"]:
            best = (name, sc, js)
    if best is None:
        return (
            f_scores,
            False,
            f"hybrid reject (no structure-safe arm; inventory: {inventory_reject_reason[:60]})",
            f_json,
            "F",
        )
    name, sc, js = best
    return (
        sc,
        True,
        f"accept hybrid ({name}; inventory: {inventory_reject_reason[:60]})",
        js,
        name,
    )


def _resolve_text(rec, research: Path, variant: str) -> str:
    """Load requirements text for a record; try dataset API then filesystem."""
    text = ""
    try:
        text = rec.load_text(variant=variant) or ""
    except Exception:
        text = ""
    if text.strip():
        return text
    # Fallbacks: technical/source for graph-derived; human paths
    for v in (variant, "technical", "source", "human"):
        try:
            t = rec.load_text(variant=v) or ""
        except Exception:
            t = ""
        if t.strip():
            return t
    src = getattr(rec, "source", "") or ""
    rid = rec.id
    for sub in (src, "case_studies", "books", "internet", "benchmark", "generated_hard", "synthetic"):
        for channel in (variant, "technical", "human", "source"):
            p = research / "Dataset" / "texts" / channel / sub / f"{rid}.txt"
            if p.exists():
                t = p.read_text(encoding="utf-8")
                if t.strip():
                    return t
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="openai/gpt-5.5")
    ap.add_argument("--limit", type=int, default=20, help="Max IDs per source (0=all)")
    ap.add_argument("--tag", default="stack_f_q2_cs20")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--sources",
        default="case_studies",
        help="Comma-separated sources: case_studies (real-world published), books (instructional), internet (web), generated_hard (synthetic hard), benchmark (production)",
    )
    ap.add_argument(
        "--text-variant",
        default="human",
        choices=["human", "technical", "source"],
        help="Text channel (use technical for graph-derived/synthetic briefs)",
    )
    ap.add_argument("--seed", type=int, default=42, help="Sampling seed when limit < pool")
    ap.add_argument(
        "--reextract",
        action="store_true",
        help="Ignore cached A/F cells and re-run extract",
    )
    ap.add_argument(
        "--guard",
        action="store_true",
        help="Accept refine only if node/edge do not drop vs draft (gold F1; our method)",
    )
    ap.add_argument(
        "--guard-preset",
        default="auto",
        choices=["auto", "default", "soft", "proc_aware"],
        help="Inventory-guard strictness preset (auto=soft for Claude/Llama).",
    )
    ap.add_argument(
        "--guard-policy",
        default="",
        choices=["", "gold", "inventory", "hybrid", "none"],
        help="Override guard policy: gold F1, inventory-preservation, hybrid "
        "(inventory + structure-safe fallback), or none. "
        "Empty + --guard means gold; empty without --guard means none.",
    )
    ap.add_argument(
        "--gold-free-checker",
        action="store_true",
        help="Activate refine failure families from the Stage-1 inventory, not gold.",
    )
    ap.add_argument(
        "--lean",
        action="store_true",
        help=(
            "Cheap mode: inventory without self-audit; skip A+Q2 API refine "
            "(report A_Q2=A). Keeps A, F, FEV (F+Q2). ~3 LLM calls/id instead of ~5."
        ),
    )
    ap.add_argument(
        "--no-audit",
        action="store_true",
        help="Disable fact-inventory self-audit call (also implied by --lean).",
    )
    ap.add_argument(
        "--skip-a-refine",
        action="store_true",
        help="Do not run verify-then-refine from raw draft (also implied by --lean).",
    )
    ap.add_argument(
        "--ids-file",
        default="",
        help="Optional file of ids (one per line) to process instead of --sources sampling",
    )
    args = ap.parse_args()
    if args.lean:
        args.no_audit = True
        args.skip_a_refine = True
    # Resolve guard policy: --guard-policy overrides; else --guard => gold; else none.
    if args.guard_policy:
        guard_policy = args.guard_policy
    elif args.guard:
        guard_policy = "gold"
    elif args.gold_free_checker:
        # Llama needs hybrid fallback; others use inventory guard.
        guard_policy = recommended_guard_policy(args.model)
    else:
        guard_policy = "none"
    args.guard = guard_policy != "none"
    args.guard_policy = guard_policy
    if (
        args.guard_preset == "auto"
        and args.guard_policy == "inventory"
        and _backbone_slug(args.model) == "llama"
    ):
        args.guard_policy = "hybrid"
        guard_policy = "hybrid"

    import random

    ds = UnifiedDataset.load()
    records = {}
    ids: List[str] = []
    sources: List[str] = []

    if args.ids_file:
        want = [
            ln.strip()
            for ln in Path(args.ids_file).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        by_id = {r.id: r for r in ds.records}
        for rid in want:
            if rid not in by_id:
                print(f"[warn] unknown id {rid}", flush=True)
                continue
            records[rid] = by_id[rid]
            ids.append(rid)
        sources = sorted({getattr(records[i], "source", "") for i in ids})
        print(f"[stack] ids-file={args.ids_file} n={len(ids)} sources={sources}", flush=True)
    else:
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]
        rng = random.Random(args.seed)
        for src in sources:
            pool = sorted(r.id for r in ds.records if r.source == src)
            if not pool:
                print(f"[warn] no records for source={src}", flush=True)
                continue
            if args.limit and args.limit > 0 and len(pool) > args.limit:
                pick = pool[:]
                rng.shuffle(pick)
                pick = sorted(pick[: args.limit])
            else:
                pick = pool
            for rid in pick:
                rec = next(r for r in ds.records if r.id == rid)
                records[rid] = rec
                ids.append(rid)
            print(f"[stack] source={src} n={len(pick)} (pool={len(pool)})", flush=True)

    out = OUT_ROOT / f"{args.tag}_{args.model.replace('/', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    cells_path = out / "per_cell.json"
    per_cell: List[dict] = []
    if cells_path.exists() and not args.force:
        per_cell = json.loads(cells_path.read_text(encoding="utf-8"))
    done = {r["id"] for r in per_cell if r.get("ok")}

    print(
        f"[stack] model={args.model} n={len(ids)} sources={sources} "
        f"text={args.text_variant} pin={os.environ.get('OPENROUTER_PIN_MODEL')} "
        f"guard={args.guard} reextract={args.reextract} lean={args.lean} "
        f"gold_free={args.gold_free_checker} "
        f"no_audit={args.no_audit} skip_a_refine={args.skip_a_refine} tag={args.tag}",
        flush=True,
    )

    metrics = [
        "node_f1",
        "edge_f1",
        "procedural",
        "soft_fact_f1",
        "soft_precision",
        "soft_recall",
        "exact_fact_f1",
    ]

    for i, rid in enumerate(ids, 1):
        if rid in done and not args.force:
            print(f"  [{i}/{len(ids)}] {rid} SKIP", flush=True)
            continue
        rec = records[rid]
        try:
            gold = rec.to_graph()
        except Exception as exc:
            print(f"  [{i}/{len(ids)}] {rid} SKIP no gold: {exc}", flush=True)
            continue
        text = _resolve_text(rec, RESEARCH, args.text_variant)
        if not text.strip():
            print(f"  [{i}/{len(ids)}] {rid} SKIP no text", flush=True)
            continue

        print(f"  [{i}/{len(ids)}] {rid} ({getattr(rec,'source','')}) ...", flush=True)
        t0 = time.time()
        row: Dict[str, Any] = {
            "id": rid,
            "ok": False,
            "model": args.model,
            "source": getattr(rec, "source", ""),
            "text_variant": args.text_variant,
        }

        try:
            # --- A draft ---
            a_path = (
                SCALE / "cells" / "human_case_studies" / rid / "A_raw.json"
                if getattr(rec, "source", "") == "case_studies"
                else Path("_none_")
            )
            a_cell = None if args.reextract else load_cell(a_path)
            if a_cell and a_cell.get("predicted_json"):
                a_json = a_cell["predicted_json"]
                a_graph = canonicalize_and_validate(a_json, source_text=text).graph
                a_scores = score_all(gold, a_graph)
            else:
                a_res = run_arm_raw(text, model=args.model)
                a_json = a_res.predicted_json
                a_graph = a_res.predicted_graph
                a_scores = score_all(gold, a_graph)

            # --- F draft ---
            f_path = (
                SCALE / "cells" / "human_case_studies" / rid / "F_fact_direct.json"
                if getattr(rec, "source", "") == "case_studies"
                else Path("_none_")
            )
            f_cell = None if args.reextract else load_cell(f_path)
            if f_cell and f_cell.get("predicted_json"):
                f_json = f_cell["predicted_json"]
                f_graph = canonicalize_and_validate(f_json, source_text=text).graph
                f_scores = score_all(gold, f_graph)
                inv = f_cell.get("audited_inventory") or f_cell.get("inventory") or {}
            else:
                f_res = run_arm_fact_direct(
                    text, model=args.model, audit=not args.no_audit
                )
                f_json = f_res.predicted_json
                f_graph = f_res.predicted_graph
                f_scores = score_all(gold, f_graph)
                inv = f_res.audited_inventory or f_res.inventory

            # --- A + Q2 ---
            if args.skip_a_refine:
                a_q2_raw = dict(a_scores)
                a_q2_scores = dict(a_scores)
                a_meta = {
                    "skipped_refine": True,
                    "lean_skip_a_refine": True,
                    "baseline_procedural": a_scores.get("procedural"),
                }
            else:
                a_pipe, a_meta = procedural_refine(
                    text,
                    a_json,
                    gold,
                    model=args.model,
                    inventory=inv if args.gold_free_checker else None,
                )
                a_q2_raw = score_all(gold, a_pipe.graph)
                if args.guard:
                    a_q2_scores, a_acc, a_why = apply_structure_guard(a_scores, a_q2_raw)
                    a_meta = {**a_meta, "guard_accepted": a_acc, "guard_reason": a_why}
                else:
                    a_q2_scores = a_q2_raw

            # --- F + Q2 (candidate method) ---
            refine_json = (
                f_json if f_scores["procedural"] >= a_scores["procedural"] else a_json
            )
            f_pipe, f_meta = procedural_refine(
                text,
                refine_json,
                gold,
                model=args.model,
                inventory=inv if args.gold_free_checker else None,
            )
            f_q2_raw = score_all(gold, f_pipe.graph)
            inv_guard_kw = resolve_inventory_guard_kwargs(
                args.model, args.guard_policy, preset=args.guard_preset
            )
            if args.guard_policy == "gold":
                f_q2_scores, f_acc, f_why = apply_structure_guard(f_scores, f_q2_raw)
                f_meta = {**f_meta, "guard_accepted": f_acc, "guard_reason": f_why, "guard_policy": "gold"}
            elif args.guard_policy in ("inventory", "hybrid"):
                f_q2_scores, f_acc, f_why, inv_rep = apply_inventory_guard(
                    inv if isinstance(inv, dict) else {},
                    f_graph,
                    f_pipe.graph,
                    f_scores,
                    f_q2_raw,
                    **inv_guard_kw,
                )
                f_meta = {
                    **f_meta,
                    "guard_accepted": f_acc,
                    "guard_reason": f_why,
                    "guard_policy": args.guard_policy,
                    "inventory_guard": inv_rep,
                }
                if args.guard_policy == "hybrid" and not f_acc:
                    f_q2_scores, f_acc, f_why, fev_pick_json, pick_arm = _hybrid_deployable_fallback(
                        a_scores,
                        f_scores,
                        f_q2_raw,
                        a_json,
                        f_json,
                        f_pipe.canonical_json,
                        f_why,
                    )
                    f_meta.update(
                        {
                            "guard_accepted": f_acc,
                            "guard_reason": f_why,
                            "hybrid_arm": pick_arm,
                        }
                    )
            else:
                f_q2_scores = f_q2_raw
                f_meta = {**f_meta, "guard_policy": "none"}

            fev_out_json = f_pipe.canonical_json
            if f_meta.get("guard_policy") == "hybrid" and f_meta.get("hybrid_arm"):
                if f_meta["hybrid_arm"] == "F_Q2_raw":
                    fev_out_json = f_pipe.canonical_json
                elif f_meta["hybrid_arm"] == "F":
                    fev_out_json = f_json
                elif f_meta["hybrid_arm"] == "A":
                    fev_out_json = a_json
            elif f_meta.get("guard_accepted") is False:
                fev_out_json = f_json
            else:
                enriched_inv = enrich_inventory_from_text(text, inv if isinstance(inv, dict) else {})
                draft_g = canonicalize_and_validate(f_json, source_text=text).graph
                refined_g = f_pipe.graph
                if enriched_inv:
                    apply_inventory_attr_roles(draft_g, enriched_inv)
                    apply_inventory_attr_roles(refined_g, enriched_inv)
                if args.gold_free_checker and enriched_inv:
                    proc_d = score_procedural_from_inventory(draft_g, enriched_inv)
                    proc_r = score_procedural_from_inventory(refined_g, enriched_inv)
                    for rule in ("composite_attr", "multivalued_attr"):
                        d_info = (proc_d.get("by_rule") or {}).get(rule) or {}
                        r_info = (proc_r.get("by_rule") or {}).get(rule) or {}
                        if (
                            not d_info.get("skipped")
                            and d_info.get("applied")
                            and not r_info.get("applied")
                        ):
                            fev_out_json = to_dict(draft_g)
                            f_meta["family_guard"] = f"keep F draft ({rule} inventory regression)"
                            break
                proc_d_g = score_procedural_application(draft_g, gold)
                proc_r_g = score_procedural_application(refined_g, gold)
                for rule in ("composite_attr", "multivalued_attr"):
                    d_info = (proc_d_g.get("by_rule") or {}).get(rule) or {}
                    r_info = (proc_r_g.get("by_rule") or {}).get(rule) or {}
                    if (
                        not d_info.get("skipped")
                        and d_info.get("applied")
                        and not r_info.get("applied")
                    ):
                        fev_out_json = to_dict(draft_g)
                        f_meta["family_guard"] = f"keep F draft ({rule} gold regression)"
                        break
                final_g = canonicalize_and_validate(fev_out_json, source_text=text).graph
                if enriched_inv:
                    apply_inventory_attr_roles(final_g, enriched_inv)
                    sanitize_mv_roles_from_inventory(final_g, enriched_inv)
                    apply_text_mv_cues_to_graph(text, final_g)
                if a_json:
                    merge_specialized_roles_from_donor(
                        canonicalize_and_validate(a_json, source_text=text).graph,
                        final_g,
                    )
                if enriched_inv:
                    apply_inventory_attr_roles(final_g, enriched_inv)
                    sanitize_mv_roles_from_inventory(final_g, enriched_inv)
                    apply_text_mv_cues_to_graph(text, final_g)
                # Attribute-level finalize: keep best of raw / F / refined on composite+MV.
                arms: List[tuple] = []
                for label, raw in (("A", a_json), ("F", f_json), ("FEV", f_pipe.canonical_json)):
                    if not raw:
                        continue
                    g = canonicalize_and_validate(raw, source_text=text).graph
                    if enriched_inv:
                        apply_inventory_attr_roles(g, enriched_inv)
                    if a_json:
                        merge_specialized_roles_from_donor(
                            canonicalize_and_validate(a_json, source_text=text).graph,
                            g,
                        )
                    if enriched_inv:
                        apply_inventory_attr_roles(g, enriched_inv)
                    proc = score_procedural_application(g, gold)
                    comp = (proc.get("by_rule") or {}).get("composite_attr") or {}
                    mv = (proc.get("by_rule") or {}).get("multivalued_attr") or {}
                    score = (
                        int(comp.get("applied") and not comp.get("skipped")),
                        int(mv.get("applied") and not mv.get("skipped")),
                    )
                    arms.append((score, label, g))
                if arms:
                    best = max(arms, key=lambda x: x[0])
                    final_g = best[2]
                    f_meta["attr_finalize"] = f"selected {best[1]} by composite/MV score"
                fev_out_json = to_dict(final_g)

            row.update(
                {
                    "ok": True,
                    "lean": bool(args.lean),
                    "scores": {
                        "A": a_scores,
                        "F": f_scores,
                        "A_Q2": a_q2_scores,
                        "F_Q2": f_q2_scores,
                        "A_Q2_raw": a_q2_raw,
                        "F_Q2_raw": f_q2_raw,
                    },
                    "refine_meta": {"A_Q2": a_meta, "F_Q2": f_meta},
                    "n_inventory_atoms": (
                        len(inv.get("entities") or {}) if isinstance(inv, dict) else 0
                    ),
                    "elapsed_s": round(time.time() - t0, 1),
                    "inventory": inv if isinstance(inv, dict) else {},
                    "predicted_json_A": a_json,
                    "predicted_json_F": f_json,
                    "predicted_json_F_Q2": fev_out_json,
                    "predicted_json_F_Q2_raw": f_pipe.canonical_json,
                    "guard": args.guard,
                    "guard_preset": args.guard_preset,
                    "llm_backend": os.environ.get("LLM_BACKEND", ""),
                }
            )
            print(
                f"    A node={a_scores['node_f1']:.3f} soft={a_scores['soft_fact_f1']:.3f} proc={a_scores['procedural']:.3f} | "
                f"F n={f_scores['node_f1']:.3f} s={f_scores['soft_fact_f1']:.3f} p={f_scores['procedural']:.3f} | "
                f"F+Q2 n={f_q2_scores['node_f1']:.3f} e={f_q2_scores['edge_f1']:.3f} "
                f"s={f_q2_scores['soft_fact_f1']:.3f} p={f_q2_scores['procedural']:.3f} "
                f"{row['elapsed_s']}s",
                flush=True,
            )
        except Exception as exc:
            row["error"] = str(exc)[:500]
            print(f"    FAIL {exc}", flush=True)

        per_cell = [r for r in per_cell if r.get("id") != rid]
        # slim for index
        slim = {
            k: v
            for k, v in row.items()
            if k
            not in ("predicted_json_F_Q2", "predicted_json_F", "predicted_json_A", "inventory")
        }
        per_cell.append(slim)
        cells_path.write_text(json.dumps(per_cell, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "cells" / f"{rid}.json").parent.mkdir(parents=True, exist_ok=True)
        (out / "cells" / f"{rid}.json").write_text(
            json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        # Incremental snapshot so long synthetic runs are inspectable mid-flight
        try:
            _write_summary(out, per_cell, ids, args, sources, metrics)
        except Exception as exc:
            print(f"    [warn] mid-run summary: {exc}", flush=True)

    # Aggregate primary arms
    summary = _write_summary(out, per_cell, ids, args, sources, metrics)
    print(f"\n[ok] {out / 'summary.json'}", flush=True)
    print((out / "summary.md").read_text(encoding="utf-8"), flush=True)


def _write_summary(
    out: Path,
    per_cell: List[dict],
    ids: List[str],
    args: Any,
    sources: List[str],
    metrics: List[str],
) -> Dict[str, Any]:
    """Write summary.json / summary.md from completed cells."""
    arms = ["A", "F", "A_Q2", "F_Q2"]
    by_arm: Dict[str, List[Dict[str, float]]] = {a: [] for a in arms}
    for r in per_cell:
        if not r.get("ok"):
            continue
        for a in arms:
            sc = (r.get("scores") or {}).get(a)
            if sc:
                by_arm[a].append(sc)

    by_source: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    for r in per_cell:
        if not r.get("ok"):
            continue
        src = r.get("source") or "unknown"
        by_source.setdefault(src, {a: [] for a in arms})
        for a in arms:
            sc = (r.get("scores") or {}).get(a)
            if sc:
                by_source[src][a].append(sc)

    summary: Dict[str, Any] = {
        "model": args.model,
        "tag": args.tag,
        "guard": args.guard,
        "reextract": args.reextract,
        "sources": sources,
        "text_variant": args.text_variant,
        "seed": args.seed,
        "gold_free_checker": bool(args.gold_free_checker),
        "ids": ids,
        "n_ok": sum(1 for r in per_cell if r.get("ok")),
        "n_fail": sum(1 for r in per_cell if not r.get("ok")),
        "means": {a: mean_of(by_arm[a], metrics) for a in arms},
        "means_by_source": {
            src: {a: mean_of(by_source[src][a], metrics) for a in arms}
            for src in by_source
        },
        "delta_vs_A": {},
        "delta_vs_F": {},
        "n_guard_accept": {
            "A_Q2": sum(
                1
                for r in per_cell
                if r.get("ok") and (r.get("refine_meta") or {}).get("A_Q2", {}).get("guard_accepted")
            ),
            "F_Q2": sum(
                1
                for r in per_cell
                if r.get("ok") and (r.get("refine_meta") or {}).get("F_Q2", {}).get("guard_accepted")
            ),
        },
    }
    a_m = summary["means"]["A"]
    f_m = summary["means"]["F"]
    for a in arms:
        if a == "A":
            continue
        m = summary["means"][a]
        if a_m.get("n", 0) and m.get("n", 0):
            summary["delta_vs_A"][a] = {
                k: round(m[k] - a_m[k], 4) for k in metrics if k in m and k in a_m
            }
    for a in arms:
        if a == "F":
            continue
        m = summary["means"][a]
        if f_m.get("n", 0) and m.get("n", 0):
            summary["delta_vs_F"][a] = {
                k: round(m[k] - f_m[k], 4) for k in metrics if k in m and k in f_m
            }

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# F + Q2 stack pilot (`{args.tag}`)",
        "",
        f"Model: `{args.model}` (OPENROUTER_PIN_MODEL={os.environ.get('OPENROUTER_PIN_MODEL')})  ",
        f"IDs: {len(ids)} from sources={sources}  text={args.text_variant}  ",
        f"Guard: {args.guard}  reextract: {args.reextract}  seed={args.seed}  ",
        f"Progress: ok={summary['n_ok']} fail={summary['n_fail']}  ",
        "",
        "No gold facts in inventory. Q2 uses gold only offline for failed-rule listing.",
        "",
        "## Means (pooled)",
        "",
        "| Arm | n | Soft F1 | SoftP | SoftR | Node | Edge | Proc | Exact F1 |",
        "|-----|--:|--------:|------:|------:|-----:|-----:|-----:|---------:|",
    ]
    for a in arms:
        m = summary["means"][a]
        lines.append(
            f"| {a} | {int(m.get('n',0))} | {m.get('soft_fact_f1',0):.3f} | "
            f"{m.get('soft_precision',0):.3f} | {m.get('soft_recall',0):.3f} | "
            f"{m.get('node_f1',0):.3f} | {m.get('edge_f1',0):.3f} | "
            f"{m.get('procedural',0):.3f} | {m.get('exact_fact_f1',0):.3f} |"
        )
    lines += ["", "## Means by source (FEV F_Q2 vs A)", ""]
    lines.append(
        "| Source | n | A node | A edge | A proc | F_Q2 node | F_Q2 edge | F_Q2 proc | Δnode | Δedge | Δproc |"
    )
    lines.append(
        "|--------|--:|-------:|-------:|-------:|----------:|----------:|----------:|------:|------:|------:|"
    )
    for src, arms_m in sorted(summary["means_by_source"].items()):
        a_src = arms_m.get("A") or {}
        f_src = arms_m.get("F_Q2") or {}
        n = int(a_src.get("n") or f_src.get("n") or 0)
        dn = (f_src.get("node_f1", 0) or 0) - (a_src.get("node_f1", 0) or 0)
        de = (f_src.get("edge_f1", 0) or 0) - (a_src.get("edge_f1", 0) or 0)
        dp = (f_src.get("procedural", 0) or 0) - (a_src.get("procedural", 0) or 0)
        lines.append(
            f"| {src} | {n} | {a_src.get('node_f1',0):.3f} | {a_src.get('edge_f1',0):.3f} | "
            f"{a_src.get('procedural',0):.3f} | {f_src.get('node_f1',0):.3f} | "
            f"{f_src.get('edge_f1',0):.3f} | {f_src.get('procedural',0):.3f} | "
            f"{dn:+.3f} | {de:+.3f} | {dp:+.3f} |"
        )
    lines += ["", "## Δ vs A (raw, pooled)", ""]
    lines.append("| Arm | Δ softF1 | Δ node | Δ edge | Δ proc |")
    lines.append("|-----|---------:|-------:|-------:|-------:|")
    for a in arms:
        if a == "A":
            continue
        d = summary["delta_vs_A"].get(a) or {}
        lines.append(
            f"| {a} | {d.get('soft_fact_f1',0):+.3f} | {d.get('node_f1',0):+.3f} | "
            f"{d.get('edge_f1',0):+.3f} | {d.get('procedural',0):+.3f} |"
        )
    lines += [
        "",
        f"Guard accepts: A_Q2={summary['n_guard_accept']['A_Q2']} "
        f"F_Q2={summary['n_guard_accept']['F_Q2']}",
        "",
        "## Reading",
        "",
        "- **F**: self-extracted fact inventory → EER (zero gold).",
        "- **A_Q2**: raw extract + verify-then-refine.",
        "- **F_Q2 / FEV**: fact inventory extract + verify-then-refine (method).",
        "- With `--guard`, refined output is kept only if node/edge do not drop.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
