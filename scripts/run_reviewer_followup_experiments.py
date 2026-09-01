#!/usr/bin/env python3
"""
Reviewer follow-up on the n=54 published pin (same GPT as FEV).

Phases
  sc       Three independent extracts (temp>0) + majority-vote graph.
  rewrite  Zero-gold technical rewrite then extract, vs cached Arm F.
  pareto   Combine SC / rewrite with cached Raw / F / V-T-R / FEV / SchemaAgent.

Usage::
    OPENROUTER_PIN_MODEL=1 python3 -u run_reviewer_followup_experiments.py --phase sc
    OPENROUTER_PIN_MODEL=1 python3 -u run_reviewer_followup_experiments.py --phase rewrite
    python3 -u run_reviewer_followup_experiments.py --phase pareto
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict, to_dict
from eer.env_loader import load_dotenv
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.self_consistency import (
    collect_reconstructions_via_extractor,
    majority_vote_graph,
)
from eer.extractor import extract_from_text, save_extractor_output
from eer.fact_preserving_pipeline import run_arm_naive_rewrite
from eer.ir import EERGraph
from eer.pipeline import canonicalize_and_validate
from eer.usage_meter import pop_meter, reset_meter

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup"
GUARD = OUT / "guard_and_rules" / "per_cell.json"
SCHEMAAGENT = OUT / "schemaagent" / "schemaagent_cs54_openai_gpt-5.5" / "summary.json"
COST = OUT / "cost_latency" / "summary.json"
SC_DIR = OUT / "self_consistency_cs54"
RW_DIR = OUT / "prose_rewrite_cs54"


def score_graph(gold: EERGraph, pred: EERGraph) -> Dict[str, float]:
    """Node/edge F1 plus procedural accuracy against gold."""
    dec = score_decomposed(pred, gold)
    proc = score_procedural_application(pred, gold)
    return {
        "node_f1": float(dec.get("node_f1") or 0.0),
        "edge_f1": float(dec.get("edge_f1") or 0.0),
        "procedural": float(proc.get("procedural_accuracy") or 0.0),
    }


def mean_of(rows: Sequence[Dict[str, float]], keys: Sequence[str]) -> Dict[str, float]:
    """Average selected numeric keys; skip missing values."""
    out: Dict[str, float] = {}
    for k in keys:
        xs = [r[k] for r in rows if k in r and r[k] is not None]
        out[k] = round(sum(xs) / len(xs), 4) if xs else 0.0
    out["n"] = float(len(rows))
    return out


def resolve_published_text(rec, research: Path) -> str:
    """Load the verbatim published narrative for a case-study record."""
    for variant in ("human", "source", "technical"):
        try:
            text = rec.load_text(variant=variant) or ""
        except Exception:
            text = ""
        if text.strip():
            return text
    rid = rec.id
    for channel in ("human", "source", "technical"):
        for sub in ("case_studies",):
            p = research / "Dataset" / "texts" / channel / sub / f"{rid}.txt"
            if p.exists():
                t = p.read_text(encoding="utf-8")
                if t.strip():
                    return t
    return ""


def published_records(limit: int = 0) -> List:
    """Case-study records with gold, in catalog order."""
    ds = UnifiedDataset.load()
    recs = [r for r in ds.with_gold() if r.source == "case_studies"]
    recs.sort(key=lambda r: r.id)
    return recs[:limit] if limit else recs


def load_json(path: Path, default: Any) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _upsert_cell(per_cell: List[dict], row: dict) -> None:
    """Replace an existing row with the same id, or append."""
    rid = row.get("id")
    for i, old in enumerate(per_cell):
        if old.get("id") == rid:
            per_cell[i] = row
            return
    per_cell.append(row)


def _extract_once(text: str, model: str, temperature: float) -> Tuple[EERGraph, Dict[str, Any]]:
    """One temperature>0 extract plus canonicalization; return graph and raw JSON."""
    result = extract_from_text(text, model=model, temperature=temperature)
    pipe = canonicalize_and_validate(result.raw_json, source_text=text)
    return pipe.graph, result.raw_json


def phase_sc(model: str, temperature: float, n_samples: int, limit: int, force: bool) -> None:
    """Sample n independent extracts and score mean / best / majority-vote graphs."""
    recs = published_records(limit)
    cells_path = SC_DIR / "per_cell.json"
    per_cell: List[dict] = [] if force else load_json(cells_path, [])
    done = {r["id"] for r in per_cell if r.get("ok")}
    print(f"[sc] {len(recs)} records, {len(done)} cached, model={model} T={temperature}", flush=True)

    for i, rec in enumerate(recs, 1):
        if rec.id in done:
            print(f"  [{i}/{len(recs)}] {rec.id} SKIP", flush=True)
            continue
        text = resolve_published_text(rec, RESEARCH)
        gold = rec.to_graph()
        if not text.strip() or not gold.entities:
            _upsert_cell(per_cell, {"id": rec.id, "ok": False, "error": "missing text or gold"})
            dump_json(cells_path, per_cell)
            continue
        rec_dir = SC_DIR / "cells" / rec.id
        rec_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [{i}/{len(recs)}] {rec.id} sampling x{n_samples}...", flush=True)
        reset_meter()
        t0 = time.time()
        graphs: List[EERGraph] = []
        raws: List[Dict[str, Any]] = []
        sample_scores: List[Dict[str, float]] = []
        try:
            for s in range(n_samples):
                g, raw = _extract_once(text, model, temperature)
                graphs.append(g)
                raws.append(raw)
                sc = score_graph(gold, g)
                sample_scores.append(sc)
                dump_json(rec_dir / f"sample_{s}.json", {"graph": to_dict(g), "scores": sc})
            vote = majority_vote_graph(graphs, min_votes=max(2, (n_samples + 1) // 2))
            vote_scores = score_graph(gold, vote)
            dump_json(rec_dir / "vote.json", {"graph": to_dict(vote), "scores": vote_scores})
            best = max(sample_scores, key=lambda d: d["node_f1"] + d["edge_f1"])
            usage = pop_meter()
            row = {
                "id": rec.id,
                "ok": True,
                "elapsed_s": round(time.time() - t0, 2),
                "samples": sample_scores,
                "sc_mean": mean_of(sample_scores, ["node_f1", "edge_f1", "procedural"]),
                "sc_best": best,
                "sc_vote": vote_scores,
                "usage": usage,
            }
            _upsert_cell(per_cell, row)
            print(
                f"    vote node={vote_scores['node_f1']:.3f} "
                f"best={best['node_f1']:.3f} ${usage.get('cost_usd', 0):.4f}",
                flush=True,
            )
        except Exception as exc:
            pop_meter()
            _upsert_cell(per_cell, {"id": rec.id, "ok": False, "error": str(exc)[:400]})
            print(f"    FAIL: {exc}", flush=True)
        dump_json(cells_path, per_cell)

    ok_rows = [r for r in per_cell if r.get("ok")]
    summary = {
        "n": len(ok_rows),
        "model": model,
        "temperature": temperature,
        "n_samples": n_samples,
        "sc_mean": mean_of([r["sc_mean"] for r in ok_rows], ["node_f1", "edge_f1", "procedural"]),
        "sc_best": mean_of([r["sc_best"] for r in ok_rows], ["node_f1", "edge_f1", "procedural"]),
        "sc_vote": mean_of([r["sc_vote"] for r in ok_rows], ["node_f1", "edge_f1", "procedural"]),
        "mean_cost_usd": round(
            sum(r.get("usage", {}).get("cost_usd", 0.0) for r in ok_rows) / len(ok_rows), 6
        )
        if ok_rows
        else 0.0,
        "mean_calls": round(
            sum(r.get("usage", {}).get("n_calls", 0) for r in ok_rows) / len(ok_rows), 3
        )
        if ok_rows
        else 0.0,
    }
    dump_json(SC_DIR / "summary.json", summary)
    print("[sc] summary", json.dumps(summary, indent=2), flush=True)


def phase_rewrite(model: str, limit: int, force: bool) -> None:
    """Zero-gold strict rewrite then extract on the same 54 published texts."""
    recs = published_records(limit)
    cells_path = RW_DIR / "per_cell.json"
    raw_cells: List[dict] = [] if force else load_json(cells_path, [])
    # Keep only successful rows so failed attempts are retried in place.
    best: Dict[str, dict] = {}
    for r in raw_cells:
        rid = r.get("id")
        if rid and r.get("ok") and rid not in best:
            best[rid] = r
    per_cell: List[dict] = list(best.values())
    done = set(best)
    print(f"[rewrite] {len(recs)} records, {len(done)} cached, model={model}", flush=True)

    for i, rec in enumerate(recs, 1):
        if rec.id in done:
            print(f"  [{i}/{len(recs)}] {rec.id} SKIP", flush=True)
            continue
        text = resolve_published_text(rec, RESEARCH)
        gold = rec.to_graph()
        if not text.strip() or not gold.entities:
            per_cell.append({"id": rec.id, "ok": False, "error": "missing text or gold"})
            dump_json(cells_path, per_cell)
            continue
        rec_dir = RW_DIR / "cells" / rec.id
        rec_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [{i}/{len(recs)}] {rec.id} zero-gold rewrite...", flush=True)
        reset_meter()
        t0 = time.time()
        try:
            result = run_arm_naive_rewrite(text, gold, model=model)
            pred = result.predicted_graph
            scores = score_graph(gold, pred)
            usage = pop_meter()
            dump_json(
                rec_dir / "result.json",
                {
                    "rewrite_text": result.rewrite_text,
                    "rewrite_meta": result.rewrite_meta,
                    "graph": to_dict(pred) if pred is not None else {},
                    "scores": scores,
                },
            )
            per_cell.append(
                {
                    "id": rec.id,
                    "ok": True,
                    "elapsed_s": round(time.time() - t0, 2),
                    "scores": scores,
                    "rewrite_meta": result.rewrite_meta,
                    "usage": usage,
                }
            )
            print(
                f"    node={scores['node_f1']:.3f} edge={scores['edge_f1']:.3f} "
                f"${usage.get('cost_usd', 0):.4f}",
                flush=True,
            )
        except Exception as exc:
            pop_meter()
            per_cell.append({"id": rec.id, "ok": False, "error": str(exc)[:400]})
            print(f"    FAIL: {exc}", flush=True)
        dump_json(cells_path, per_cell)

    ok_rows = [r for r in per_cell if r.get("ok")]
    summary = {
        "n": len(ok_rows),
        "model": model,
        "prose_rewrite": mean_of(
            [r["scores"] for r in ok_rows], ["node_f1", "edge_f1", "procedural"]
        ),
        "mean_cost_usd": round(
            sum(r.get("usage", {}).get("cost_usd", 0.0) for r in ok_rows) / len(ok_rows), 6
        )
        if ok_rows
        else 0.0,
        "mean_calls": round(
            sum(r.get("usage", {}).get("n_calls", 0) for r in ok_rows) / len(ok_rows), 3
        )
        if ok_rows
        else 0.0,
    }
    dump_json(RW_DIR / "summary.json", summary)
    print("[rewrite] summary", json.dumps(summary, indent=2), flush=True)


def _arm_means_from_guard() -> Dict[str, Dict[str, float]]:
    """Cached published-stack means (expanded procedural checklist)."""
    rows = load_json(GUARD, [])
    ok = [r for r in rows if r.get("ok") and "scores" in r]
    mapping = {
        "Raw": "A",
        "F": "F",
        "Raw+VTR": "A_Q2_cached",
        "FEV-inventory": "guard_inventory",
        "FEV-oracle": "guard_gold",
        "FEV-unguarded": "guard_none",
    }
    out: Dict[str, Dict[str, float]] = {}
    for label, key in mapping.items():
        scores = []
        for r in ok:
            sc = r["scores"].get(key)
            if sc:
                scores.append(sc)
        if scores:
            out[label] = mean_of(scores, ["node_f1", "edge_f1", "procedural"])
    return out


def phase_pareto() -> None:
    """One method × quality × cost table for the paper."""
    keys = ["node_f1", "edge_f1", "procedural"]
    methods: Dict[str, Dict[str, Any]] = {}
    methods.update(_arm_means_from_guard())

    sa = load_json(SCHEMAAGENT, {})
    sa_block = (sa.get("means") or {}).get("SchemaAgent") or {}
    if sa_block:
        methods["SchemaAgent"] = {
            "node_f1": round(float(sa_block.get("node_f1") or 0), 4),
            "edge_f1": round(float(sa_block.get("edge_f1") or 0), 4),
            "procedural": round(float(sa_block.get("procedural") or 0), 4),
            "mean_cost_usd": (sa.get("usage") or {}).get("mean_cost_usd"),
        }

    sc = load_json(SC_DIR / "summary.json", {})
    sc_n = int(sc.get("n") or 0)
    for name, key in (("SC@3-mean", "sc_mean"), ("SC@3-best", "sc_best"), ("SC@3-vote", "sc_vote")):
        if key in sc:
            methods[name] = {k: sc[key].get(k, 0) for k in keys}
            methods[name]["mean_cost_usd"] = sc.get("mean_cost_usd")
            methods[name]["mean_calls"] = sc.get("mean_calls")
            methods[name]["n"] = sc_n

    matched_path = SC_DIR / "matched_n25.json"
    matched = load_json(matched_path, {})
    if matched and "SC@3-vote" in methods:
        methods["SC@3-vote"].setdefault("n", matched.get("n"))

    # Matched-ID comparison: same published cases as completed SC cells.
    sc_cells = load_json(SC_DIR / "per_cell.json", [])
    sc_ok = [r for r in sc_cells if r.get("ok")]
    sc_ids = {r["id"] for r in sc_ok}
    guard_rows = load_json(GUARD, [])
    guard_by_id = {r["id"]: r.get("scores") or {} for r in guard_rows if r.get("ok")}
    matched_arms: Dict[str, Dict[str, float]] = {}
    arm_map = {
        "Raw": "A",
        "F": "F",
        "FEV-inventory": "guard_inventory",
        "FEV-oracle": "guard_gold",
    }
    for label, key in arm_map.items():
        scores = [guard_by_id[i][key] for i in sc_ids if i in guard_by_id and key in guard_by_id[i]]
        if scores:
            matched_arms[label] = mean_of(scores, keys)
    if sc_ok:
        matched_arms["SC@3-vote"] = mean_of([r["sc_vote"] for r in sc_ok], keys)
        matched_arms["SC@3-best"] = mean_of([r["sc_best"] for r in sc_ok], keys)
        matched_arms["SC@3-mean"] = mean_of([r["sc_mean"] for r in sc_ok], keys)
    dump_json(SC_DIR / "matched_guard.json", {"n": len(sc_ok), "ids": sorted(sc_ids), "arms": matched_arms})

    rw = load_json(RW_DIR / "summary.json", {})
    if "prose_rewrite" in rw:
        methods["Prose-rewrite"] = {k: rw["prose_rewrite"].get(k, 0) for k in keys}
        methods["Prose-rewrite"]["mean_cost_usd"] = rw.get("mean_cost_usd")
        methods["Prose-rewrite"]["mean_calls"] = rw.get("mean_calls")

    cost = load_json(COST, {}).get("arms") or {}
    cost_map = {
        "Raw": "Raw",
        "Raw+VTR": "VTR",
        "FEV-inventory": "FEV",
        "FEV-oracle": "FEV",
    }
    for label, arm in cost_map.items():
        if label in methods and arm in cost:
            methods[label]["mean_cost_usd"] = cost[arm].get("mean_cost_usd")
            methods[label]["mean_calls"] = None

    # SchemaAgent / F calls are not re-metered here; leave cost blank.
    payload = {
        "n_published": 54,
        "sc_n": sc_n,
        "matched_sc_ids": matched_arms,
        "methods": methods,
        "notes": [
            "FEV-oracle peeks at gold F1 to accept/reject refine; not deployable.",
            "SC@3-best picks the best of 3 using gold F1; SC@3-vote is gold-free.",
            "Procedural scores from the guard cache use the expanded checklist.",
            "SC cells stopped at n=25 after OpenRouter GPT credits exhausted; matched_sc_ids compares the same 25 IDs.",
            "Prose-rewrite uses the free OpenRouter pool when the GPT pin is unavailable.",
        ],
    }
    dump_json(OUT / "pareto_summary.json", payload)
    print("[pareto]", json.dumps(payload, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all", choices=["sc", "rewrite", "pareto", "all"])
    ap.add_argument("--model", default="openai/gpt-5.5")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--n-samples", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    is_gpt = "gpt-5" in args.model or args.model.startswith("openai/gpt-5")
    if args.phase in ("sc", "all") and is_gpt:
        os.environ["OPENROUTER_PIN_MODEL"] = "1"
    if args.phase == "rewrite" and not is_gpt:
        os.environ.pop("OPENROUTER_PIN_MODEL", None)

    if args.phase in ("sc", "all"):
        phase_sc(args.model, args.temperature, args.n_samples, args.limit, args.force)
    if args.phase in ("rewrite", "all"):
        phase_rewrite(args.model, args.limit, args.force)
    if args.phase in ("pareto", "all"):
        phase_pareto()


if __name__ == "__main__":
    main()
