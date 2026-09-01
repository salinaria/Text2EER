#!/usr/bin/env python3
"""
Scaled free-model experiments on ALL ready (gold + text) records.

Phases:
  A) Real text→diagram extraction (no mock) with OpenRouter free pool
  B) Full eval-method suite on those predictions
  C) Self-consistency (N reconstructions) for ambiguity vs cycle trust

Unlike the invalidated 19-record mock pilot, this refuses extractor_model=mock
outputs and regenerates them.

Usage::
    python3 run_scaled_free_experiments.py --phase all
    python3 run_scaled_free_experiments.py --phase extract --limit 20
    python3 run_scaled_free_experiments.py --phase eval
    python3 run_scaled_free_experiments.py --phase selfcons --selfcons-n 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.env_loader import load_dotenv
from eer.eval_methods.cycle_consistency import score_cycle_consistency
from eer.eval_methods.declarative_procedural import run_declarative_probes
from eer.eval_methods.self_consistency import score_self_consistency
from eer.eval_methods.suite import (
    DEFAULT_METHODS,
    EvalContext,
    aggregate_method_reports,
    run_all_methods,
)
from eer.extractor import extract_from_text, save_extractor_output
from eer.openrouter_models import FREE_EXTRACTOR_MODELS, get_model_for_task
from eer.pipeline import canonicalize_and_validate, run_full_pipeline
from eer.baseline import BaselineResult, run_baseline, save_baseline_output

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"
EVAL_ROOT = RESEARCH / "Experiments" / "eval_methods" / "scaled_free"
SELF_ROOT = EVAL_ROOT / "self_consistency"


def difficulty_band(n_entities: int, n_rels: int) -> str:
    """Small / Medium / Large by entity+relationship count."""
    s = n_entities + n_rels
    if s <= 8:
        return "small"
    if s <= 14:
        return "medium"
    return "large"


def ready_records(dataset: UnifiedDataset) -> List:
    """All records with loadable gold graph + NL text (any split)."""
    out = []
    for r in dataset.records:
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


def _is_mock_pipeline(path: Path) -> bool:
    if not path.exists():
        return True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return True
    model = (data.get("extractor_model") or data.get("model") or "").lower()
    return model in ("mock", "")


def size_info(rec) -> Dict[str, Any]:
    g = rec.to_graph()
    n_e, n_r = len(g.entities), len(g.relationships)
    return {
        "n_entities": n_e,
        "n_relationships": n_r,
        "size": n_e + n_r,
        "difficulty": difficulty_band(n_e, n_r),
        "source": rec.source,
        "text_tier": getattr(rec, "text_tier", ""),
    }


def phase_extract(
    records: List,
    model: str,
    out_dir: Path,
    skip_existing: bool = True,
    do_baseline: bool = False,
) -> Dict[str, Any]:
    """Real extraction for every ready record."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for i, rec in enumerate(records, 1):
        rec_dir = out_dir / rec.id
        pipe_path = rec_dir / "pipeline.json"
        if skip_existing and pipe_path.exists() and not _is_mock_pipeline(pipe_path):
            print(f"  [{i}/{len(records)}] {rec.id} SKIP (real pipeline exists)", flush=True)
            summaries.append({"id": rec.id, "skipped": True})
            continue

        text = rec.generated_text or rec.instruction or rec.load_text() or ""
        info = size_info(rec)
        print(
            f"  [{i}/{len(records)}] {rec.id} extract "
            f"({info['difficulty']}, size={info['size']})...",
            flush=True,
        )
        t0 = time.time()
        try:
            full = run_full_pipeline(text, model=model)
            rec_dir.mkdir(parents=True, exist_ok=True)
            with open(pipe_path, "w", encoding="utf-8") as f:
                json.dump(full.to_dict(), f, indent=2, ensure_ascii=False)
            save_extractor_output(full.extractor, str(rec_dir / "extractor_raw.json"))
            if do_baseline:
                baseline = run_baseline(text, model=model)
                save_baseline_output(baseline, str(rec_dir / "baseline.json"))
            summaries.append(
                {
                    "id": rec.id,
                    **info,
                    "ok": True,
                    "elapsed_s": round(time.time() - t0, 1),
                    "n_pred_entities": len(full.pipeline.graph.entities),
                    "extractor_model": full.extractor.model,
                }
            )
            print(
                f"    ok pred_ents={len(full.pipeline.graph.entities)} "
                f"in {summaries[-1]['elapsed_s']}s model={full.extractor.model}",
                flush=True,
            )
        except Exception as exc:
            summaries.append({"id": rec.id, **info, "ok": False, "error": str(exc)[:300]})
            print(f"    FAIL: {exc}", flush=True)

        with open(out_dir / "extract_summary.json", "w", encoding="utf-8") as f:
            json.dump({"model": model, "records": summaries}, f, indent=2)

    return {"model": model, "n": len(summaries), "ok": sum(1 for s in summaries if s.get("ok") or s.get("skipped"))}


def phase_eval(
    records: List,
    pipe_dir: Path,
    model_label: str,
    use_llm_judge: bool = False,
    judge_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all eval methods on real (non-mock) pipelines."""
    out_dir = EVAL_ROOT / model_label
    out_dir.mkdir(parents=True, exist_ok=True)

    decl = None
    if use_llm_judge:
        decl = run_declarative_probes(use_llm=True, model=judge_model or model_label)

    results = []
    for i, rec in enumerate(records, 1):
        pipe_path = pipe_dir / rec.id / "pipeline.json"
        if _is_mock_pipeline(pipe_path):
            print(f"  [{i}/{len(records)}] {rec.id} SKIP (missing/mock)", flush=True)
            continue
        gold = rec.to_graph()
        text = rec.generated_text or rec.instruction or rec.load_text() or ""
        data = json.loads(pipe_path.read_text(encoding="utf-8"))
        pred = from_dict(data["canonical"])
        info = size_info(rec)
        print(f"  [{i}/{len(records)}] {rec.id} eval ({info['difficulty']})...", flush=True)
        ctx = EvalContext(
            gold=gold,
            text=text,
            predicted=pred,
            reconstructions=[pred],
            use_llm=use_llm_judge,
            use_nli=False,
            model=judge_model,
            declarative_cache=decl,
        )
        row = {
            "id": rec.id,
            **info,
            "extractor_model": data.get("extractor_model"),
            "methods": run_all_methods(ctx, methods=DEFAULT_METHODS),
        }
        results.append(row)
        with open(out_dir / "per_record.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    summary = aggregate_method_reports(results)
    summary["model_label"] = model_label
    summary["by_difficulty"] = _aggregate_by_difficulty(results)
    summary["by_source"] = _aggregate_by_key(results, "source")
    if decl:
        summary["declarative_probes"] = {
            "declarative_accuracy": decl.get("declarative_accuracy"),
            "backend": decl.get("backend"),
        }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[*] Eval → {out_dir} (n={len(results)})")
    return summary


def _scalar_from_methods(row: dict, method: str, key: str):
    m = row.get("methods", {}).get(method) or {}
    if key in m and isinstance(m[key], (int, float)):
        return float(m[key])
    # nested e.g. procedural.procedural_accuracy
    if "." in key:
        cur = m
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        if isinstance(cur, (int, float)):
            return float(cur)
    return None


def _aggregate_by_difficulty(results: List[dict]) -> Dict[str, Any]:
    return _aggregate_by_key(results, "difficulty")


def _aggregate_by_key(results: List[dict], key: str) -> Dict[str, Any]:
    buckets: Dict[str, List[dict]] = {}
    for r in results:
        buckets.setdefault(str(r.get(key, "?")), []).append(r)

    interest = [
        ("cycle_consistency", "cycle_score"),
        ("execution_match", "execution_score"),
        ("decomposed_scoring", "node_f1"),
        ("decomposed_scoring", "edge_f1"),
        ("decoupled_metrics", "combined_mean"),
        ("declarative_procedural", "procedural.procedural_accuracy"),
        ("gricean_quantity", "quantity_score"),
        ("triple_extraction", "core_triple_recall"),
        ("ged_smatch", "ged_metrics.ged_normalized"),
    ]
    out = {}
    for band, rows in sorted(buckets.items()):
        means = {"n": len(rows)}
        for method, metric in interest:
            vals = []
            for r in rows:
                # ged nested
                m = r.get("methods", {}).get(method) or {}
                if metric.startswith("ged_metrics."):
                    v = (m.get("ged_metrics") or {}).get(metric.split(".", 1)[1])
                elif metric.startswith("procedural."):
                    v = _scalar_from_methods(r, method, metric)
                else:
                    v = m.get(metric) if isinstance(m.get(metric), (int, float)) else None
                    if v is None:
                        v = _scalar_from_methods(r, method, metric)
                if isinstance(v, (int, float)):
                    vals.append(float(v))
            if vals:
                means[f"{method}.{metric}"] = round(sum(vals) / len(vals), 4)
        out[band] = means
    return out


def phase_selfcons(
    records: List,
    model: str,
    n: int = 3,
    temperature: float = 0.7,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Live self-consistency on all ready records."""
    SELF_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = SELF_ROOT / "per_record.json"
    done = {}
    if skip_existing and out_path.exists():
        for row in json.loads(out_path.read_text(encoding="utf-8")):
            if row.get("n_ok", 0) >= 2 and not row.get("error"):
                done[row["id"]] = row
        print(f"[*] Self-cons resume: {len(done)} done")

    results = list(done.values())
    for i, rec in enumerate(records, 1):
        if rec.id in done:
            print(f"  [{i}/{len(records)}] {rec.id} SKIP", flush=True)
            continue
        gold = rec.to_graph()
        text = rec.generated_text or rec.instruction or rec.load_text() or ""
        info = size_info(rec)
        print(
            f"  [{i}/{len(records)}] {rec.id} selfcons x{n} "
            f"({info['difficulty']})...",
            flush=True,
        )
        reconstructions = []
        errors = []
        t0 = time.time()
        for k in range(n):
            try:
                ext = extract_from_text(text, model=model, temperature=temperature)
                pipe = canonicalize_and_validate(ext.raw_json, source_text=text)
                reconstructions.append(pipe.graph)
                print(f"    sample {k+1}/{n} ok ({len(pipe.graph.entities)} ents)", flush=True)
            except Exception as exc:
                errors.append(str(exc)[:200])
                print(f"    sample {k+1}/{n} FAIL: {exc}", flush=True)

        row: Dict[str, Any] = {
            "id": rec.id,
            **info,
            "model": model,
            "n_requested": n,
            "n_ok": len(reconstructions),
            "extract_errors": errors,
            "elapsed_s": round(time.time() - t0, 1),
        }
        if len(reconstructions) >= 1:
            cycles = [score_cycle_consistency(gold, g, text) for g in reconstructions]
            selfc = score_self_consistency(gold, reconstructions, text)
            row["cycle_scores"] = [c["cycle_score"] for c in cycles]
            row["mean_cycle_score"] = round(
                sum(c["cycle_score"] for c in cycles) / len(cycles), 4
            )
            row["self_consistency"] = selfc
            print(
                f"    mean_cycle={row['mean_cycle_score']} "
                f"ambig={selfc.get('ambiguity_score')} "
                f"mean_f1={selfc.get('mean_f1_vs_gold')}",
                flush=True,
            )
        else:
            row["error"] = "all extractions failed"
        results.append(row)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    ok = [r for r in results if "self_consistency" in r]
    summary: Dict[str, Any] = {
        "n_records": len(results),
        "n_ok": len(ok),
        "model": model,
        "n_samples": n,
        "means": {},
        "by_difficulty": {},
    }
    if ok:
        for name, fn in [
            ("mean_cycle_score", lambda r: r.get("mean_cycle_score")),
            ("ambiguity_score", lambda r: r["self_consistency"].get("ambiguity_score")),
            ("mean_f1_vs_gold", lambda r: r["self_consistency"].get("mean_f1_vs_gold")),
            ("mean_ged_vs_gold", lambda r: r["self_consistency"].get("mean_ged_vs_gold")),
        ]:
            vals = [fn(r) for r in ok if fn(r) is not None]
            if vals:
                summary["means"][name] = round(sum(vals) / len(vals), 4)

        for band in ("small", "medium", "large"):
            rows = [r for r in ok if r.get("difficulty") == band]
            if not rows:
                continue
            summary["by_difficulty"][band] = {
                "n": len(rows),
                "mean_cycle_score": round(
                    sum(r["mean_cycle_score"] for r in rows) / len(rows), 4
                ),
                "mean_ambiguity": round(
                    sum(
                        r["self_consistency"].get("ambiguity_score") or 0
                        for r in rows
                    )
                    / len(rows),
                    4,
                ),
                "mean_f1": round(
                    sum(r["self_consistency"].get("mean_f1_vs_gold") or 0 for r in rows)
                    / len(rows),
                    4,
                ),
            }

    with open(SELF_ROOT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[*] Self-cons → {SELF_ROOT}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        default="all",
        choices=["all", "extract", "eval", "selfcons"],
    )
    parser.add_argument(
        "--model",
        default="",
        help="Primary free extractor model (default: first FREE_EXTRACTOR)",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-skip", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--selfcons-n", type=int, default=3)
    parser.add_argument("--use-llm-judge", action="store_true")
    parser.add_argument(
        "--sources",
        default="books,internet",
        help="Comma sources to include (default books,internet — gold on disk)",
    )
    parser.add_argument(
        "--stratify-print",
        action="store_true",
        help="Only print ready-record stratification and exit",
    )
    args = parser.parse_args()

    model = args.model or get_model_for_task("extractor")
    # Prefer pool head for free rotation when empty
    if not args.model:
        model = FREE_EXTRACTOR_MODELS[0]

    dataset = UnifiedDataset.load()
    sources = {s.strip() for s in args.sources.split(",") if s.strip()}
    records = [r for r in ready_records(dataset) if r.source in sources]
    records.sort(key=lambda r: (size_info(r)["difficulty"], r.id))
    if args.limit:
        records = records[: args.limit]

    bands = Counter(size_info(r)["difficulty"] for r in records)
    srcs = Counter(r.source for r in records)
    print(f"[*] Ready records: {len(records)} | sources={dict(srcs)} | bands={dict(bands)}")
    print(f"[*] Primary model: {model}")
    print(f"[*] Free extractor pool size: {len(FREE_EXTRACTOR_MODELS)}")
    if args.stratify_print:
        return

    model_slug = model.replace("/", "_").replace(":", "-")
    # Store all-split outputs under one folder (not mock test/)
    pipe_dir = PIPE_ROOT / model_slug / "all_ready"
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)

    meta = {
        "n_records": len(records),
        "sources": dict(srcs),
        "difficulty_bands": dict(bands),
        "model": model,
        "free_pool": FREE_EXTRACTOR_MODELS,
        "note": "Benchmark/synthetic gold files missing on disk — excluded",
    }
    with open(EVAL_ROOT / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if args.phase in ("all", "extract"):
        print("\n===== PHASE A: EXTRACT =====", flush=True)
        phase_extract(
            records,
            model=model,
            out_dir=pipe_dir,
            skip_existing=not args.no_skip,
            do_baseline=args.baseline,
        )

    if args.phase in ("all", "eval"):
        print("\n===== PHASE B: EVAL =====", flush=True)
        phase_eval(
            records,
            pipe_dir=pipe_dir,
            model_label=model_slug,
            use_llm_judge=args.use_llm_judge,
            judge_model="meta-llama/llama-3.1-8b-instruct" if args.use_llm_judge else None,
        )

    if args.phase in ("all", "selfcons"):
        print("\n===== PHASE C: SELF-CONSISTENCY =====", flush=True)
        phase_selfcons(
            records,
            model=model,
            n=args.selfcons_n,
            skip_existing=not args.no_skip,
        )

    print(f"\n[*] Done. Artifacts under {EVAL_ROOT} and {pipe_dir}")


if __name__ == "__main__":
    main()
