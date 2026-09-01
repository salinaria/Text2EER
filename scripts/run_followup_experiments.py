#!/usr/bin/env python3
"""
Follow-up experiments after scaled free pilot:

  1. Retry missing/failed extracts, LARGE band first
  2. Self-consistency re-run (N samples) on all ready texts
  3. Stronger non-free extractor on the same record set
  4. Re-eval both conditions (+ optional Llama judge)

Usage::
    python3 run_followup_experiments.py --phase all
    python3 run_followup_experiments.py --phase retry
    python3 run_followup_experiments.py --phase selfcons
    python3 run_followup_experiments.py --phase strong
    python3 run_followup_experiments.py --phase eval
    python3 run_followup_experiments.py --phase judge
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.env_loader import load_dotenv
from eer.eval_methods.cycle_consistency import score_cycle_consistency
from eer.eval_methods.declarative_procedural import run_declarative_probes
from eer.eval_methods.self_consistency import score_self_consistency
from eer.eval_methods.suite import DEFAULT_METHODS, EvalContext, aggregate_method_reports, run_all_methods
from eer.extractor import extract_from_text, save_extractor_output
from eer.pipeline import canonicalize_and_validate, run_full_pipeline

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
FREE_SLUG = "openai_gpt-oss-20b-free"
FREE_DIR = RESEARCH / "Experiments" / "text-to-eerd" / FREE_SLUG / "all_ready"
# Modest paid / stronger second condition
STRONG_MODEL = "meta-llama/llama-3.1-8b-instruct"
STRONG_SLUG = STRONG_MODEL.replace("/", "_").replace(":", "-")
STRONG_DIR = RESEARCH / "Experiments" / "text-to-eerd" / STRONG_SLUG / "all_ready"
EVAL_ROOT = RESEARCH / "Experiments" / "eval_methods" / "scaled_free"
FOLLOW_ROOT = RESEARCH / "Experiments" / "eval_methods" / "followup"
SELF_ROOT = EVAL_ROOT / "self_consistency"
# Prefer stronger paid model as retry fallback — free models often emit non-JSON on large schemas
RETRY_FALLBACK = "meta-llama/llama-3.1-8b-instruct"


def band(size: int) -> str:
    if size <= 8:
        return "small"
    if size <= 14:
        return "medium"
    return "large"


def size_of(rec) -> int:
    g = rec.to_graph()
    return len(g.entities) + len(g.relationships)


def ready_records(dataset: UnifiedDataset, sources=("books", "internet")):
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


def has_real_pipeline(pipe_dir: Path, rid: str) -> bool:
    p = pipe_dir / rid / "pipeline.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (d.get("extractor_model") or "").lower() not in ("mock", "")


def extract_one(rec, model: str, out_dir: Path, fallback: Optional[str] = None) -> Dict[str, Any]:
    text = rec.generated_text or rec.instruction or rec.load_text() or ""
    info = {
        "id": rec.id,
        "size": size_of(rec),
        "difficulty": band(size_of(rec)),
        "source": rec.source,
    }
    t0 = time.time()
    models_try = [model] + ([fallback] if fallback and fallback != model else [])
    last_err = ""
    for m in models_try:
        try:
            full = run_full_pipeline(text, model=m)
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
            last_err = str(exc)[:300]
            print(f"    fail model={m}: {last_err[:120]}", flush=True)
    return {**info, "ok": False, "error": last_err, "elapsed_s": round(time.time() - t0, 1)}


def phase_retry(records: List, free_model: str) -> Dict[str, Any]:
    """Retry missing pipelines: large → medium → small.

    Large schemas use the stronger paid model first (free models often emit
    non-JSON on hard diagrams); medium/small try free then strong fallback.
    """
    missing = [r for r in records if not has_real_pipeline(FREE_DIR, r.id)]
    missing.sort(key=lambda r: (-size_of(r), r.id))
    print(f"[retry] missing={len(missing)} (large-first)", flush=True)
    results = []
    for i, rec in enumerate(missing, 1):
        sz = size_of(rec)
        b = band(sz)
        if sz >= 15:
            primary, fallback = STRONG_MODEL, free_model
        else:
            primary, fallback = free_model, RETRY_FALLBACK
        print(
            f"  [{i}/{len(missing)}] {rec.id} size={sz} band={b} "
            f"primary={primary}...",
            flush=True,
        )
        row = extract_one(rec, primary, FREE_DIR, fallback=fallback)
        print(f"    → ok={row.get('ok')} model={row.get('model_used')}", flush=True)
        results.append(row)
        FOLLOW_ROOT.mkdir(parents=True, exist_ok=True)
        with open(FOLLOW_ROOT / "retry_summary.json", "w", encoding="utf-8") as f:
            json.dump({"results": results}, f, indent=2)
    by_band: Dict[str, Dict[str, int]] = {}
    for r in results:
        b = r["difficulty"]
        by_band.setdefault(b, {"ok": 0, "fail": 0})
        by_band[b]["ok" if r.get("ok") else "fail"] += 1
    summary = {
        "n_attempted": len(results),
        "n_ok": sum(1 for r in results if r.get("ok")),
        "by_band": by_band,
    }
    with open(FOLLOW_ROOT / "retry_summary.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    return summary


def phase_selfcons(records: List, model: str, n: int = 3) -> Dict[str, Any]:
    SELF_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = SELF_ROOT / "per_record.json"
    done = {}
    if out_path.exists():
        for row in json.loads(out_path.read_text(encoding="utf-8")):
            # Accept rows with >=2 successful reconstructions
            if row.get("n_ok", 0) >= 2 and "self_consistency" in row:
                # Skip rows that only failed GED previously without scores
                sc = row["self_consistency"]
                if sc.get("error") and "unhashable" in str(sc.get("error")):
                    continue
                if row.get("mean_cycle_score") is not None:
                    done[row["id"]] = row
        print(f"[selfcons] resume {len(done)} done", flush=True)

    results = list(done.values())
    for i, rec in enumerate(records, 1):
        if rec.id in done:
            print(f"  [{i}/{len(records)}] {rec.id} SKIP", flush=True)
            continue
        gold = rec.to_graph()
        text = rec.generated_text or rec.instruction or rec.load_text() or ""
        print(
            f"  [{i}/{len(records)}] {rec.id} selfcons x{n} "
            f"({band(size_of(rec))})...",
            flush=True,
        )
        reconstructions = []
        errors = []
        t0 = time.time()
        for k in range(n):
            try:
                ext = extract_from_text(text, model=model, temperature=0.7)
                pipe = canonicalize_and_validate(ext.raw_json, source_text=text)
                reconstructions.append(pipe.graph)
                print(f"    sample {k+1}/{n} ok ({len(pipe.graph.entities)} ents)", flush=True)
            except Exception as exc:
                errors.append(str(exc)[:200])
                print(f"    sample {k+1}/{n} FAIL: {exc}", flush=True)
        row: Dict[str, Any] = {
            "id": rec.id,
            "size": size_of(rec),
            "difficulty": band(size_of(rec)),
            "source": rec.source,
            "model": model,
            "n_requested": n,
            "n_ok": len(reconstructions),
            "extract_errors": errors,
            "elapsed_s": round(time.time() - t0, 1),
        }
        if reconstructions:
            try:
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
            except Exception as exc:
                row["error"] = str(exc)[:300]
                print(f"    score FAIL: {exc}", flush=True)
        else:
            row["error"] = "all extractions failed"
        results.append(row)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    ok = [r for r in results if r.get("mean_cycle_score") is not None]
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
            ("mean_cycle_score", lambda r: r["mean_cycle_score"]),
            ("ambiguity_score", lambda r: r["self_consistency"].get("ambiguity_score")),
            ("mean_f1_vs_gold", lambda r: r["self_consistency"].get("mean_f1_vs_gold")),
            ("mean_ged_vs_gold", lambda r: r["self_consistency"].get("mean_ged_vs_gold")),
            (
                "mean_pairwise_entity_jaccard",
                lambda r: r["self_consistency"].get("mean_pairwise_entity_jaccard"),
            ),
        ]:
            vals = [fn(r) for r in ok if fn(r) is not None]
            if vals:
                summary["means"][name] = round(sum(vals) / len(vals), 4)
        for b in ("small", "medium", "large"):
            rows = [r for r in ok if r.get("difficulty") == b]
            if not rows:
                continue
            summary["by_difficulty"][b] = {
                "n": len(rows),
                "mean_cycle_score": round(
                    sum(r["mean_cycle_score"] for r in rows) / len(rows), 4
                ),
                "mean_ambiguity": round(
                    sum((r["self_consistency"].get("ambiguity_score") or 0) for r in rows)
                    / len(rows),
                    4,
                ),
                "mean_f1": round(
                    sum((r["self_consistency"].get("mean_f1_vs_gold") or 0) for r in rows)
                    / len(rows),
                    4,
                ),
            }
    with open(SELF_ROOT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[selfcons] → {SELF_ROOT} n_ok={summary['n_ok']}", flush=True)
    return summary


def phase_strong(records: List) -> Dict[str, Any]:
    STRONG_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for i, rec in enumerate(records, 1):
        if has_real_pipeline(STRONG_DIR, rec.id):
            print(f"  [{i}/{len(records)}] {rec.id} SKIP strong", flush=True)
            results.append({"id": rec.id, "skipped": True})
            continue
        print(
            f"  [{i}/{len(records)}] {rec.id} strong extract "
            f"({band(size_of(rec))})...",
            flush=True,
        )
        row = extract_one(rec, STRONG_MODEL, STRONG_DIR, fallback=RETRY_FALLBACK)
        print(f"    → ok={row.get('ok')} model={row.get('model_used')}", flush=True)
        results.append(row)
        with open(FOLLOW_ROOT / "strong_extract_summary.json", "w", encoding="utf-8") as f:
            json.dump({"model": STRONG_MODEL, "results": results}, f, indent=2)
    summary = {
        "model": STRONG_MODEL,
        "n_ok": sum(1 for r in results if r.get("ok") or r.get("skipped")),
        "n_new_ok": sum(1 for r in results if r.get("ok")),
        "n_fail": sum(1 for r in results if r.get("ok") is False),
    }
    with open(FOLLOW_ROOT / "strong_extract_summary.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    return summary


def _agg_by_difficulty(results: List[dict]) -> Dict[str, Any]:
    interest = [
        ("cycle_consistency", "cycle_score"),
        ("execution_match", "execution_score"),
        ("decomposed_scoring", "node_f1"),
        ("decomposed_scoring", "edge_f1"),
        ("decoupled_metrics", "combined_mean"),
        ("declarative_procedural", "procedural.procedural_accuracy"),
        ("ged_smatch", "ged_metrics.ged_normalized"),
        ("downstream_queries", "query_support_rate"),
    ]
    out = {}
    for b in ("small", "medium", "large"):
        rows = [r for r in results if r.get("difficulty") == b]
        if not rows:
            continue
        means: Dict[str, Any] = {"n": len(rows)}
        for method, metric in interest:
            vals = []
            for r in rows:
                m = r.get("methods", {}).get(method) or {}
                if metric.startswith("ged_metrics."):
                    v = (m.get("ged_metrics") or {}).get(metric.split(".", 1)[1])
                elif "." in metric:
                    cur = m
                    for part in metric.split("."):
                        cur = cur.get(part) if isinstance(cur, dict) else None
                    v = cur
                else:
                    v = m.get(metric)
                if isinstance(v, (int, float)):
                    vals.append(float(v))
            if vals:
                means[f"{method}.{metric}"] = round(sum(vals) / len(vals), 4)
        out[b] = means
    return out


def phase_eval(
    records: List,
    pipe_dir: Path,
    label: str,
    use_llm_judge: bool = False,
    judge_model: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir = EVAL_ROOT / label
    out_dir.mkdir(parents=True, exist_ok=True)
    decl = None
    if use_llm_judge:
        decl = run_declarative_probes(use_llm=True, model=judge_model)

    results = []
    for i, rec in enumerate(records, 1):
        if not has_real_pipeline(pipe_dir, rec.id):
            continue
        data = json.loads((pipe_dir / rec.id / "pipeline.json").read_text(encoding="utf-8"))
        pred = from_dict(data["canonical"])
        gold = rec.to_graph()
        text = rec.generated_text or rec.instruction or rec.load_text() or ""
        print(f"  [{i}/{len(records)}] eval {rec.id} ({band(size_of(rec))})...", flush=True)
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
    summary["model_label"] = label
    summary["by_difficulty"] = _agg_by_difficulty(results)
    summary["n_evaluated"] = len(results)
    if decl:
        summary["declarative_probes"] = {
            "declarative_accuracy": decl.get("declarative_accuracy"),
            "backend": decl.get("backend"),
        }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval] {label} n={len(results)} → {out_dir}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        default="all",
        choices=["all", "retry", "selfcons", "strong", "eval", "judge", "compare"],
    )
    parser.add_argument("--selfcons-n", type=int, default=3)
    parser.add_argument(
        "--selfcons-model",
        default=RETRY_FALLBACK,
        help="Reconstructor for self-consistency (default: ling-2.6-flash)",
    )
    parser.add_argument(
        "--free-model",
        default="openai/gpt-oss-20b:free",
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    FOLLOW_ROOT.mkdir(parents=True, exist_ok=True)
    dataset = UnifiedDataset.load()
    records = ready_records(dataset)
    records.sort(key=lambda r: (-size_of(r), r.id))
    if args.limit:
        records = records[: args.limit]
    print(f"[*] ready={len(records)} free_dir={FREE_DIR} strong={STRONG_MODEL}")

    if args.phase in ("all", "retry"):
        print("\n===== RETRY FAILS (large-first) =====", flush=True)
        print(json.dumps(phase_retry(records, args.free_model), indent=2))

    if args.phase in ("all", "selfcons"):
        print("\n===== SELF-CONSISTENCY =====", flush=True)
        print(json.dumps(phase_selfcons(records, args.selfcons_model, args.selfcons_n), indent=2))

    if args.phase in ("all", "strong"):
        print("\n===== STRONG EXTRACTOR =====", flush=True)
        print(json.dumps(phase_strong(records), indent=2))

    if args.phase in ("all", "eval", "compare"):
        print("\n===== EVAL FREE (post-retry) =====", flush=True)
        free_sum = phase_eval(records, FREE_DIR, FREE_SLUG, use_llm_judge=False)
        print("\n===== EVAL STRONG =====", flush=True)
        strong_sum = phase_eval(records, STRONG_DIR, STRONG_SLUG, use_llm_judge=False)

        def highlights(summary: Dict[str, Any]) -> Dict[str, Any]:
            h: Dict[str, Any] = {
                "n": summary.get("n_evaluated") or summary.get("n_records")
            }
            for method, key in [
                ("cycle_consistency", "cycle_score"),
                ("execution_match", "execution_score"),
                ("decomposed_scoring", "node_f1"),
                ("decomposed_scoring", "edge_f1"),
                ("decoupled_metrics", "combined_mean"),
                ("declarative_procedural", "procedural.procedural_accuracy"),
            ]:
                m = (summary.get("methods") or {}).get(method, {}).get("means", {})
                if key in m:
                    h[f"{method}.{key}"] = m[key]
            h["by_difficulty"] = summary.get("by_difficulty")
            return h

        compare = {
            "free": highlights(free_sum),
            "strong": highlights(strong_sum),
            "strong_model": STRONG_MODEL,
            "free_model": args.free_model,
        }
        with open(FOLLOW_ROOT / "free_vs_strong.json", "w", encoding="utf-8") as f:
            json.dump(compare, f, indent=2)
        print(json.dumps(compare, indent=2))

    if args.phase in ("all", "judge"):
        print("\n===== LLAMA JUDGE (real LLM) =====", flush=True)
        # Judge the free condition settled sample
        judge_sum = phase_eval(
            records,
            FREE_DIR,
            f"{FREE_SLUG}_llama_judge",
            use_llm_judge=True,
            judge_model="meta-llama/llama-3.1-8b-instruct",
        )
        with open(FOLLOW_ROOT / "llama_judge_summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n": judge_sum.get("n_evaluated"),
                    "by_difficulty": judge_sum.get("by_difficulty"),
                    "llm_judge_means": (judge_sum.get("methods") or {})
                    .get("llm_judge", {})
                    .get("means"),
                    "declarative": judge_sum.get("declarative_probes"),
                },
                f,
                indent=2,
            )

    print(f"\n[*] Follow-up artifacts → {FOLLOW_ROOT}")


if __name__ == "__main__":
    main()
