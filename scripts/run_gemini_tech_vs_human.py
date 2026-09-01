#!/usr/bin/env python3
"""
Gemini tech-vs-human on hard∩pilot overlap (13 IDs).

Usage::
    python3 run_gemini_tech_vs_human.py --phase all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.env_loader import load_dotenv
from eer.eval_methods.suite import DEFAULT_METHODS, EvalContext, run_all_methods
from eer.extractor import save_extractor_output
from eer.pipeline import run_full_pipeline

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "tech_vs_human_gemini"
MODEL = "google/gemini-3-flash-preview"
PIPE_DIR = RESEARCH / "Experiments" / "text-to-eerd" / "google_gemini-3-flash-preview" / "human_hard_pilot13"
TECH_EVAL = EVAL / "strong_pilot" / "google_gemini-3-flash-preview" / "per_record.json"


def overlap_ids() -> List[str]:
    sample = set(json.loads((EVAL / "strong_pilot" / "sample_ids.json").read_text())["ids"])
    hard = json.loads((EVAL / "hard_text_gen" / "summary.json").read_text())
    hard_ok = {
        r["id"]
        for r in hard.get("records") or []
        if r.get("hard") and r.get("tech") == "ok" and r.get("human") == "ok"
    }
    return sorted(sample & hard_ok)


def has_pipe(rid: str) -> bool:
    p = PIPE_DIR / rid / "pipeline.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text())
    return bool(d.get("extractor_model"))


def phase_extract(records) -> None:
    ids = set(overlap_ids())
    subset = [r for r in records if r.id in ids]
    PIPE_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    print(f"[extract] gemini human n={len(subset)}", flush=True)
    for i, rec in enumerate(subset, 1):
        if has_pipe(rec.id):
            print(f"  [{i}/{len(subset)}] {rec.id} SKIP", flush=True)
            results.append({"id": rec.id, "ok": True, "skipped": True})
            continue
        text = rec.load_text(variant="human") or ""
        print(f"  [{i}/{len(subset)}] {rec.id}...", flush=True)
        t0 = time.time()
        try:
            full = run_full_pipeline(text, model=MODEL)
            d = PIPE_DIR / rec.id
            d.mkdir(parents=True, exist_ok=True)
            (d / "pipeline.json").write_text(json.dumps(full.to_dict(), indent=2, ensure_ascii=False))
            save_extractor_output(full.extractor, str(d / "extractor_raw.json"))
            results.append({"id": rec.id, "ok": True, "elapsed_s": round(time.time() - t0, 1)})
            print(f"    → ok elapsed={results[-1]['elapsed_s']}s", flush=True)
        except Exception as exc:
            results.append({"id": rec.id, "ok": False, "error": str(exc)[:300]})
            print(f"    → FAIL {exc}", flush=True)
        (OUT / "extract_summary.json").write_text(json.dumps({"results": results}, indent=2))


def phase_eval(records) -> None:
    ids = set(overlap_ids())
    subset = [r for r in records if r.id in ids]
    results = []
    for i, rec in enumerate(subset, 1):
        if not has_pipe(rec.id):
            continue
        data = json.loads((PIPE_DIR / rec.id / "pipeline.json").read_text())
        pred = from_dict(data["canonical"])
        text = rec.load_text(variant="human") or ""
        print(f"  [{i}/{len(subset)}] eval {rec.id}", flush=True)
        ctx = EvalContext(
            gold=rec.to_graph(),
            text=text,
            predicted=pred,
            reconstructions=[],  # cycle will skip; prediction_fidelity used
            use_llm=False,
            use_nli=False,
        )
        # Prefer methods that don't need recon; still run DEFAULT but cycle will skip
        methods = run_all_methods(ctx, methods=DEFAULT_METHODS)
        results.append({"id": rec.id, "methods": methods, "text_variant": "human"})
        (OUT / "per_record.json").write_text(json.dumps(results, indent=2))
    (OUT / "summary.json").write_text(json.dumps({"n": len(results)}, indent=2))


def phase_compare() -> None:
    human = {r["id"]: r for r in json.loads((OUT / "per_record.json").read_text())}
    tech = {r["id"]: r for r in json.loads(TECH_EVAL.read_text())}
    metrics = [
        ("decomposed_scoring", "node_f1"),
        ("decomposed_scoring", "edge_f1"),
        ("execution_match", "execution_score"),
        ("declarative_procedural", "procedural.procedural_accuracy"),
        ("prediction_fidelity", "cycle_score"),
        ("cycle_consistency", "cycle_score"),
    ]

    def get(methods, method, key):
        m = methods.get(method) or {}
        if "." in key:
            cur = m
            for p in key.split("."):
                cur = cur.get(p) if isinstance(cur, dict) else None
            return cur if isinstance(cur, (int, float)) else None
        # fallback: old suite used cycle_consistency for pred fidelity
        v = m.get(key)
        return v if isinstance(v, (int, float)) else None

    pairs = []
    for rid in overlap_ids():
        h, t = human.get(rid), tech.get(rid)
        if not h or not t:
            continue
        deltas = {}
        for method, key in metrics:
            hv = get(h.get("methods") or {}, method, key)
            tv = get(t.get("methods") or {}, method, key)
            # tech pilot may only have cycle_consistency as old pred fidelity
            if tv is None and method == "prediction_fidelity":
                tv = get(t.get("methods") or {}, "cycle_consistency", "cycle_score")
            if hv is None and method == "prediction_fidelity":
                hv = get(h.get("methods") or {}, "cycle_consistency", "cycle_score")
            if hv is None or tv is None:
                continue
            label = f"{method}.{key}"
            deltas[label] = {
                "tech": round(tv, 4),
                "human": round(hv, 4),
                "delta_human_minus_tech": round(hv - tv, 4),
            }
        pairs.append({"id": rid, "deltas": deltas})

    overall = {"n_paired": len(pairs)}
    for method, key in metrics:
        label = f"{method}.{key}"
        ds = [p["deltas"][label]["delta_human_minus_tech"] for p in pairs if label in p["deltas"]]
        if ds:
            overall[label] = {
                "mean_delta": round(sum(ds) / len(ds), 4),
                "n": len(ds),
            }
    out = {
        "extractor": MODEL,
        "n_overlap_ids": len(overlap_ids()),
        "overall": overall,
        "pairs": pairs,
        "note": "Gemini human vs Gemini tech on hard∩pilot IDs only.",
    }
    (OUT / "paired_deltas.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(overall, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "extract", "eval", "compare"])
    args = ap.parse_args()
    ds = UnifiedDataset.load()
    records = list(ds.records)
    print(f"[*] overlap={overlap_ids()}", flush=True)
    if args.phase in ("all", "extract"):
        phase_extract(records)
    if args.phase in ("all", "eval"):
        phase_eval(records)
    if args.phase in ("all", "compare"):
        phase_compare()


if __name__ == "__main__":
    main()
