#!/usr/bin/env python3
"""
Strong-model 1/3 pilot: Gemini Flash + Qwen 3.7+ on a stratified subset.

Reuse existing tech texts (no regeneration). Hold texts fixed; vary extractors only.

Phases:
  sample  — stratified 20 small / 16 medium / 13 large → sample_ids.json
  extract — run each model on the locked sample (no Llama fallback)
  eval    — local DEFAULT_METHODS suite (use_llm=False)
  compare — Gemini / Qwen vs free 20B + Llama-8B sliced to the same IDs
  all     — sample → extract → eval → compare

Usage::
    python3 run_strong_pilot.py --phase all
    python3 run_strong_pilot.py --phase sample
    python3 run_strong_pilot.py --phase extract
    python3 run_strong_pilot.py --phase eval
    python3 run_strong_pilot.py --phase compare
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.env_loader import load_dotenv
from eer.eval_methods.suite import DEFAULT_METHODS, EvalContext, aggregate_method_reports, run_all_methods
from eer.extractor import save_extractor_output
from eer.pipeline import run_full_pipeline

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
PILOT_ROOT = RESEARCH / "Experiments" / "eval_methods" / "strong_pilot"
SAMPLE_PATH = PILOT_ROOT / "sample_ids.json"
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"
EVAL_SCALED = RESEARCH / "Experiments" / "eval_methods" / "scaled_free"

# Pilot extractors (no cross-fallback between them)
MODELS: List[str] = [
    "google/gemini-3-flash-preview",
    "qwen/qwen3.7-plus",
]

# Stratified 1/3 targets
BAND_QUOTAS = {"small": 20, "medium": 16, "large": 13}
SAMPLE_SEED = 42

# Baselines already evaluated on full ready set
FREE_SLUG = "openai_gpt-oss-20b-free"
LLAMA_SLUG = "meta-llama_llama-3.1-8b-instruct"
FREE_DIR = PIPE_ROOT / FREE_SLUG / "all_ready"
LLAMA_DIR = PIPE_ROOT / LLAMA_SLUG / "all_ready"

INTEREST_METRICS = [
    ("cycle_consistency", "cycle_score"),
    ("execution_match", "execution_score"),
    ("decomposed_scoring", "node_f1"),
    ("decomposed_scoring", "edge_f1"),
    ("decoupled_metrics", "combined_mean"),
    ("declarative_procedural", "procedural.procedural_accuracy"),
    ("ged_smatch", "ged_metrics.ged_normalized"),
    ("downstream_queries", "query_support_rate"),
]


def band(size: int) -> str:
    if size <= 8:
        return "small"
    if size <= 14:
        return "medium"
    return "large"


def size_of(rec) -> int:
    g = rec.to_graph()
    return len(g.entities) + len(g.relationships)


def model_slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "-")


def pipe_dir(model: str) -> Path:
    return PIPE_ROOT / model_slug(model) / "pilot_49"


def eval_dir(model: str) -> Path:
    return PILOT_ROOT / model_slug(model)


def ready_records(dataset: UnifiedDataset, sources=("books", "internet")):
    """Books/internet records with gold graph + text (same filter as follow-up)."""
    out = []
    for r in dataset.records:
        if r.source not in sources:
            continue
        try:
            g = r.to_graph()
            if not g.entities:
                continue
        except Exception:
            continue
        text = r.generated_text or r.instruction or r.load_text()
        if not text:
            continue
        out.append(r)
    return out


def has_real_pipeline(out_dir: Path, rid: str) -> bool:
    p = out_dir / rid / "pipeline.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (d.get("extractor_model") or "").lower() not in ("mock", "")


def verify_openrouter_model(model: str) -> None:
    """Fail fast if the model id is unknown on OpenRouter."""
    key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        print(f"[warn] no API key set; skipping model verify for {model}", flush=True)
        return
    url = "https://openrouter.ai/api/v1/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[warn] could not list OpenRouter models: {exc}", flush=True)
        return
    ids = {m.get("id") for m in (payload.get("data") or []) if isinstance(m, dict)}
    if model not in ids:
        raise SystemExit(
            f"OpenRouter does not list model id {model!r}. "
            f"Check the slug before spending extract compute."
        )
    print(f"[ok] OpenRouter lists {model}", flush=True)


def phase_sample(records: Sequence, seed: int = SAMPLE_SEED) -> Dict[str, Any]:
    """Stratified sample: 20 small / 16 medium / 13 large, locked to disk."""
    PILOT_ROOT.mkdir(parents=True, exist_ok=True)
    by_band: Dict[str, List] = {"small": [], "medium": [], "large": []}
    for rec in records:
        by_band[band(size_of(rec))].append(rec)

    rng = random.Random(seed)
    chosen: List[Dict[str, Any]] = []
    for b, quota in BAND_QUOTAS.items():
        pool = list(by_band[b])
        if len(pool) < quota:
            raise SystemExit(
                f"Not enough {b} records: have {len(pool)}, need {quota}"
            )
        rng.shuffle(pool)
        for rec in pool[:quota]:
            chosen.append(
                {
                    "id": rec.id,
                    "source": rec.source,
                    "size": size_of(rec),
                    "difficulty": b,
                }
            )

    chosen.sort(key=lambda r: (-r["size"], r["id"]))
    payload = {
        "seed": seed,
        "quotas": BAND_QUOTAS,
        "n": len(chosen),
        "by_band": {b: sum(1 for r in chosen if r["difficulty"] == b) for b in BAND_QUOTAS},
        "ids": [r["id"] for r in chosen],
        "records": chosen,
        "notes": (
            "Stratified 1/3 of ready books/internet for Gemini+Qwen pilot. "
            "Texts held fixed; extractors vary."
        ),
    }
    SAMPLE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[sample] n={payload['n']} by_band={payload['by_band']} → {SAMPLE_PATH}", flush=True)
    return payload


def load_sample() -> Dict[str, Any]:
    if not SAMPLE_PATH.exists():
        raise SystemExit(f"Missing sample file {SAMPLE_PATH}; run --phase sample first")
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def extract_one(rec, model: str, out_dir: Path) -> Dict[str, Any]:
    """Extract with a single fixed model (no fallback)."""
    text = rec.generated_text or rec.instruction or rec.load_text() or ""
    info = {
        "id": rec.id,
        "size": size_of(rec),
        "difficulty": band(size_of(rec)),
        "source": rec.source,
        "model": model,
    }
    t0 = time.time()
    try:
        full = run_full_pipeline(text, model=model)
        rec_dir = out_dir / rec.id
        rec_dir.mkdir(parents=True, exist_ok=True)
        with open(rec_dir / "pipeline.json", "w", encoding="utf-8") as f:
            json.dump(full.to_dict(), f, indent=2, ensure_ascii=False)
        save_extractor_output(full.extractor, str(rec_dir / "extractor_raw.json"))
        return {
            **info,
            "ok": True,
            "model_used": full.extractor.model,
            "n_pred_entities": len(full.pipeline.graph.entities),
            "elapsed_s": round(time.time() - t0, 1),
        }
    except Exception as exc:
        return {
            **info,
            "ok": False,
            "error": str(exc)[:400],
            "elapsed_s": round(time.time() - t0, 1),
        }


def phase_extract(records: Sequence, models: Sequence[str]) -> Dict[str, Any]:
    sample = load_sample()
    id_set = set(sample["ids"])
    subset = [r for r in records if r.id in id_set]
    # Preserve sample difficulty ordering (large-first)
    order = {rid: i for i, rid in enumerate(sample["ids"])}
    subset.sort(key=lambda r: order.get(r.id, 10_000))

    for model in models:
        verify_openrouter_model(model)

    summaries: Dict[str, Any] = {}
    for model in models:
        out_dir = pipe_dir(model)
        out_dir.mkdir(parents=True, exist_ok=True)
        results: List[Dict[str, Any]] = []
        print(f"\n===== EXTRACT {model} (n={len(subset)}) =====", flush=True)
        for i, rec in enumerate(subset, 1):
            if has_real_pipeline(out_dir, rec.id):
                print(f"  [{i}/{len(subset)}] {rec.id} SKIP", flush=True)
                results.append(
                    {
                        "id": rec.id,
                        "skipped": True,
                        "ok": True,
                        "difficulty": band(size_of(rec)),
                    }
                )
                continue
            print(
                f"  [{i}/{len(subset)}] {rec.id} extract ({band(size_of(rec))})...",
                flush=True,
            )
            row = extract_one(rec, model, out_dir)
            print(
                f"    → ok={row.get('ok')} elapsed={row.get('elapsed_s')}s "
                f"{(row.get('error') or '')[:80]}",
                flush=True,
            )
            results.append(row)
            summary_path = PILOT_ROOT / f"extract_{model_slug(model)}.json"
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump({"model": model, "results": results}, f, indent=2)

        summary = {
            "model": model,
            "n_attempted": len(results),
            "n_ok": sum(1 for r in results if r.get("ok") or r.get("skipped")),
            "n_new_ok": sum(1 for r in results if r.get("ok") and not r.get("skipped")),
            "n_fail": sum(1 for r in results if r.get("ok") is False),
            "n_skip": sum(1 for r in results if r.get("skipped")),
            "pipe_dir": str(out_dir),
        }
        with open(PILOT_ROOT / f"extract_{model_slug(model)}.json", "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)
        summaries[model] = summary
        print(f"[extract] {model}: {summary}", flush=True)
    return summaries


def _metric_from_methods(methods: Dict[str, Any], method: str, key: str) -> Optional[float]:
    m = methods.get(method) or {}
    if key.startswith("ged_metrics."):
        v = (m.get("ged_metrics") or {}).get(key.split(".", 1)[1])
    elif "." in key:
        cur: Any = m
        for part in key.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        v = cur
    else:
        v = m.get(key)
    return float(v) if isinstance(v, (int, float)) else None


def _agg_by_difficulty(results: List[dict]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for b in ("small", "medium", "large"):
        rows = [r for r in results if r.get("difficulty") == b]
        if not rows:
            continue
        means: Dict[str, Any] = {"n": len(rows)}
        for method, metric in INTEREST_METRICS:
            vals = []
            for r in rows:
                v = _metric_from_methods(r.get("methods") or {}, method, metric)
                if v is not None:
                    vals.append(v)
            if vals:
                means[f"{method}.{metric}"] = round(sum(vals) / len(vals), 4)
        out[b] = means
    return out


def phase_eval(records: Sequence, model: str) -> Dict[str, Any]:
    sample = load_sample()
    id_set = set(sample["ids"])
    subset = [r for r in records if r.id in id_set]
    order = {rid: i for i, rid in enumerate(sample["ids"])}
    subset.sort(key=lambda r: order.get(r.id, 10_000))

    pdir = pipe_dir(model)
    out_dir = eval_dir(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    print(f"\n===== EVAL {model} =====", flush=True)
    for i, rec in enumerate(subset, 1):
        if not has_real_pipeline(pdir, rec.id):
            print(f"  [{i}/{len(subset)}] {rec.id} SKIP (no pipeline)", flush=True)
            continue
        data = json.loads((pdir / rec.id / "pipeline.json").read_text(encoding="utf-8"))
        pred = from_dict(data["canonical"])
        gold = rec.to_graph()
        text = rec.generated_text or rec.instruction or rec.load_text() or ""
        print(f"  [{i}/{len(subset)}] eval {rec.id} ({band(size_of(rec))})...", flush=True)
        ctx = EvalContext(
            gold=gold,
            text=text,
            predicted=pred,
            reconstructions=[pred],
            use_llm=False,
            use_nli=False,
            model=None,
            declarative_cache=None,
        )
        results.append(
            {
                "id": rec.id,
                "size": size_of(rec),
                "difficulty": band(size_of(rec)),
                "source": rec.source,
                "extractor_model": data.get("extractor_model"),
                "methods": run_all_methods(ctx, methods=DEFAULT_METHODS),
            }
        )
        with open(out_dir / "per_record.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    summary = aggregate_method_reports(results)
    summary["model_label"] = model_slug(model)
    summary["model"] = model
    summary["by_difficulty"] = _agg_by_difficulty(results)
    summary["n_evaluated"] = len(results)
    summary["cycle_note"] = (
        "PROVISIONAL: cycle uses suite default reconstructor; "
        "cross-model cycle rankings not conclusive until independent reconstructor."
    )
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval] {model} n={len(results)} → {out_dir}", flush=True)
    return summary


def highlights_from_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    h: Dict[str, Any] = {"n": summary.get("n_evaluated") or summary.get("n_records")}
    for method, key in INTEREST_METRICS:
        m = (summary.get("methods") or {}).get(method, {}).get("means", {})
        if key in m:
            h[f"{method}.{key}"] = m[key]
        elif key.startswith("ged_metrics."):
            # flat key in means for ged
            flat = f"ged_metrics.{key.split('.', 1)[1]}"
            if flat in m:
                h[f"{method}.{key}"] = m[flat]
            elif key in m:
                h[f"{method}.{key}"] = m[key]
        elif "." in key:
            # nested procedural key often flattened
            if key in m:
                h[f"{method}.{key}"] = m[key]
            else:
                # try last segment
                leaf = key.split(".")[-1]
                if leaf in m:
                    h[f"{method}.{key}"] = m[leaf]
    h["by_difficulty"] = summary.get("by_difficulty")
    return h


def highlights_from_per_record(rows: List[dict], id_set: set) -> Dict[str, Any]:
    """Slice an existing full-set per_record.json to the pilot IDs."""
    subset = [r for r in rows if r.get("id") in id_set]
    if not subset:
        return {"n": 0}
    means: Dict[str, Any] = {"n": len(subset)}
    for method, metric in INTEREST_METRICS:
        vals = []
        for r in subset:
            v = _metric_from_methods(r.get("methods") or {}, method, metric)
            if v is not None:
                vals.append(v)
        if vals:
            means[f"{method}.{metric}"] = round(sum(vals) / len(vals), 4)
    means["by_difficulty"] = _agg_by_difficulty(subset)
    return means


def phase_compare(pilot_summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    sample = load_sample()
    id_set = set(sample["ids"])

    compare: Dict[str, Any] = {
        "sample": {
            "n": sample["n"],
            "seed": sample["seed"],
            "by_band": sample["by_band"],
            "ids": sample["ids"],
        },
        "cycle_note": (
            "PROVISIONAL for cross-model cycle comparisons "
            "(reconstructor confound until independent model)."
        ),
        "texts_held_fixed": True,
        "conditions": {},
    }

    # Baselines from scaled_free per_record if available
    for label, slug in (("free", FREE_SLUG), ("llama_8b", LLAMA_SLUG)):
        per = EVAL_SCALED / slug / "per_record.json"
        if per.exists():
            rows = json.loads(per.read_text(encoding="utf-8"))
            compare["conditions"][label] = highlights_from_per_record(rows, id_set)
            compare["conditions"][label]["source"] = str(per)
        else:
            compare["conditions"][label] = {"n": 0, "error": f"missing {per}"}

    for model, summary in pilot_summaries.items():
        compare["conditions"][model_slug(model)] = highlights_from_summary(summary)
        compare["conditions"][model_slug(model)]["model"] = model

    out = PILOT_ROOT / "compare.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(compare, f, indent=2)
    print(f"[compare] → {out}", flush=True)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_difficulty"}
                      if isinstance(v, dict) else v
                      for k, v in compare["conditions"].items()}, indent=2))
    return compare


def main() -> None:
    parser = argparse.ArgumentParser(description="Strong-model 1/3 pilot (Gemini + Qwen)")
    parser.add_argument(
        "--phase",
        default="all",
        choices=["all", "sample", "extract", "eval", "compare"],
    )
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument(
        "--models",
        nargs="*",
        default=MODELS,
        help="Extractor model IDs (OpenRouter)",
    )
    args = parser.parse_args()

    PILOT_ROOT.mkdir(parents=True, exist_ok=True)
    dataset = UnifiedDataset.load()
    records = ready_records(dataset)
    print(f"[*] ready books/internet={len(records)} pilot_root={PILOT_ROOT}", flush=True)

    if args.phase in ("all", "sample"):
        print("\n===== SAMPLE =====", flush=True)
        phase_sample(records, seed=args.seed)

    if args.phase in ("all", "extract"):
        print("\n===== EXTRACT =====", flush=True)
        phase_extract(records, args.models)

    pilot_summaries: Dict[str, Dict[str, Any]] = {}
    if args.phase in ("all", "eval"):
        print("\n===== EVAL =====", flush=True)
        for model in args.models:
            pilot_summaries[model] = phase_eval(records, model)

    if args.phase in ("all", "compare"):
        print("\n===== COMPARE =====", flush=True)
        if not pilot_summaries:
            for model in args.models:
                sp = eval_dir(model) / "summary.json"
                if sp.exists():
                    pilot_summaries[model] = json.loads(sp.read_text(encoding="utf-8"))
        phase_compare(pilot_summaries)

    print(f"\n[*] Strong pilot artifacts → {PILOT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
