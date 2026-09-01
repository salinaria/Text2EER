#!/usr/bin/env python3
"""
Scale-up sequence after benchmark gold restore.

Recommended order (do not run everything at once):

  1. analyze_bands   — size distribution; lock 4-band scheme (xlarge ≥ 30)
  2. baseline_extract — free 20B + Llama 8B on **benchmark** only (~178)
  3. baseline_eval    — local suite on those pipes
  4. strong_extract   — Gemini + Qwen + GPT-5.3-chat on **full 326** (books+internet+benchmark)
  5. strong_eval      — local suite on strong pipes
  6. structural       — re-run structural difficulty on expanded gold set

Human-channel benchmark is intentionally deferred (2nd-priority stress test).

Usage::
    python3 run_scale_sequence.py --phase analyze_bands
    python3 run_scale_sequence.py --phase baseline_extract
    python3 run_scale_sequence.py --phase baseline_eval
    python3 run_scale_sequence.py --phase strong_extract --models gemini,qwen,gpt
    python3 run_scale_sequence.py --phase strong_eval --models gemini,qwen,gpt
    python3 run_scale_sequence.py --phase structural
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.env_loader import load_dotenv
from eer.eval_methods.suite import DEFAULT_METHODS, EvalContext, aggregate_method_reports, run_all_methods
from eer.extractor import save_extractor_output
from eer.ir import BinaryRelationship, ISARelationship
from eer.pipeline import run_full_pipeline

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"
SCALE_ROOT = RESEARCH / "Experiments" / "eval_methods" / "scale_up"
BANDS_PATH = SCALE_ROOT / "difficulty_bands.json"
PLAN_PATH = SCALE_ROOT / "SCALE_SEQUENCE.md"

FREE_MODEL = "openai/gpt-oss-20b:free"
FREE_SLUG = "openai_gpt-oss-20b-free"
LLAMA_MODEL = "meta-llama/llama-3.1-8b-instruct"
LLAMA_SLUG = "meta-llama_llama-3.1-8b-instruct"

# Paid / strong full-corpus extractors
STRONG_MODELS = {
    "gemini": "google/gemini-3-flash-preview",
    "qwen": "qwen/qwen3.7-plus",
    "gpt": "openai/gpt-5.5",
}

# Free may emit non-JSON on huge schemas; allow Llama fill-in but record actual model.
FREE_FALLBACK = LLAMA_MODEL


def band(size: int) -> str:
    """4-band scheme locked for expanded corpus (size = #entities + #relationships)."""
    if size <= 8:
        return "small"
    if size <= 14:
        return "medium"
    if size <= 29:
        return "large"
    return "xlarge"


def band3(size: int) -> str:
    """Legacy 3-band (large = size ≥ 15) for comparison tables."""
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


def ready_records(
    dataset: UnifiedDataset,
    sources: Sequence[str],
) -> List:
    """Records with loadable gold + technical text."""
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


def extract_one(
    rec,
    model: str,
    out_dir: Path,
    fallback: Optional[str] = None,
) -> Dict[str, Any]:
    """Run extract→canonicalize; write pipeline.json. Large-first callers should pre-sort."""
    text = rec.generated_text or rec.instruction or rec.load_text() or ""
    sz = size_of(rec)
    info: Dict[str, Any] = {
        "id": rec.id,
        "size": sz,
        "difficulty": band(sz),
        "difficulty_legacy3": band3(sz),
        "source": rec.source,
    }
    models_try = [model] + ([fallback] if fallback and fallback != model else [])
    last_err = ""
    t0 = time.time()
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
                "extractor_model": m,
                "used_fallback": m != model,
                "elapsed_s": round(time.time() - t0, 2),
            }
        except Exception as e:
            last_err = str(e)
            print(f"    ! {rec.id} fail on {m}: {last_err[:180]}", flush=True)
    return {
        **info,
        "ok": False,
        "error": last_err[:500],
        "elapsed_s": round(time.time() - t0, 2),
    }


def write_plan() -> None:
    SCALE_ROOT.mkdir(parents=True, exist_ok=True)
    PLAN_PATH.write_text(
        """# Scale-up sequence (post benchmark-gold restore)

## Why this order

1. **Cheap baselines on new data first** — free + Llama on benchmark (~178) establish whether difficulty patterns hold when size reaches 157.
2. **Lock difficulty bands** before expensive full runs — adopt **xlarge = size ≥ 30** (14 schemas; 12 benchmark).
3. **One clean strong run on full 326** — Gemini + Qwen + `openai/gpt-5.5` on books∪internet∪benchmark (tech texts). Avoid a books+internet-only strong run that must later be reconciled.
4. **Human-channel benchmark deferred** — stress test, not primary extractor comparison.
5. **Re-run structural difficulty** on expanded gold — prior “size beats structural features” may change with real high-end variance.

## Commands

```bash
cd Research/Codes
python3 run_scale_sequence.py --phase analyze_bands
python3 run_scale_sequence.py --phase baseline_extract   # free + Llama × benchmark
python3 run_scale_sequence.py --phase baseline_eval
python3 run_scale_sequence.py --phase strong_extract --models gemini,qwen,gpt
python3 run_scale_sequence.py --phase strong_eval --models gemini,qwen,gpt
python3 run_scale_sequence.py --phase structural
```

## Bands (locked)

| Band | size = #E + #R |
|------|----------------|
| small | ≤ 8 |
| medium | 9–14 |
| large | 15–29 |
| **xlarge** | **≥ 30** |

## Outputs

- `eval_methods/scale_up/difficulty_bands.json`
- pipes: `text-to-eerd/<slug>/benchmark_178/` (baseline) and `.../all_ready_326/` (strong)
- evals: `eval_methods/scale_up/<label>/`
""",
        encoding="utf-8",
    )


def phase_analyze_bands(dataset: UnifiedDataset) -> Dict[str, Any]:
    """Write size distribution and lock 4-band scheme before expensive runs."""
    records = ready_records(dataset, ("books", "internet", "benchmark"))
    rows = []
    for r in records:
        sz = size_of(r)
        rows.append(
            {
                "id": r.id,
                "source": r.source,
                "size": sz,
                "band4": band(sz),
                "band3_legacy": band3(sz),
            }
        )
    vals = [r["size"] for r in rows]
    vals_sorted = sorted(vals)
    payload = {
        "n_gold_tech": len(rows),
        "by_source": dict(Counter(r["source"] for r in rows)),
        "size_min": min(vals),
        "size_median": vals_sorted[len(vals_sorted) // 2],
        "size_p90": vals_sorted[int(0.9 * len(vals_sorted))],
        "size_max": max(vals),
        "band4_counts": dict(Counter(r["band4"] for r in rows)),
        "band3_legacy_counts": dict(Counter(r["band3_legacy"] for r in rows)),
        "band4_definition": {
            "small": "size <= 8",
            "medium": "9-14",
            "large": "15-29",
            "xlarge": "size >= 30",
        },
        "xlarge_ids": sorted(
            [{"id": r["id"], "source": r["source"], "size": r["size"]} for r in rows if r["band4"] == "xlarge"],
            key=lambda x: -x["size"],
        ),
        "benchmark_band4": dict(
            Counter(r["band4"] for r in rows if r["source"] == "benchmark")
        ),
        "note": "Lock band4 before Gemini/Qwen/GPT full-326 runs. Legacy band3 collapses xlarge into large.",
    }
    SCALE_ROOT.mkdir(parents=True, exist_ok=True)
    BANDS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_plan()
    print(json.dumps(payload, indent=2))
    print(f"[bands] → {BANDS_PATH}", flush=True)
    return payload


def phase_extract(
    records: List,
    model: str,
    out_subdir: str,
    fallback: Optional[str] = None,
    skip_existing: bool = True,
    limit: int = 0,
    order: str = "small-first",
    max_size: int = 0,
    min_size: int = 0,
) -> Dict[str, Any]:
    """Extract into text-to-eerd/<slug>/<out_subdir>/ (default small-first for throughput)."""
    out_dir = PIPE_ROOT / model_slug(model) / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = SCALE_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    if max_size > 0:
        records = [r for r in records if size_of(r) <= max_size]
    if min_size > 0:
        records = [r for r in records if size_of(r) >= min_size]
    if order == "large-first":
        records = sorted(records, key=lambda r: (-size_of(r), r.id))
    else:
        records = sorted(records, key=lambda r: (size_of(r), r.id))
    if limit:
        records = records[:limit]

    results: List[Dict[str, Any]] = []
    n_skip = n_ok = n_fail = 0
    for i, rec in enumerate(records, 1):
        if skip_existing and has_real_pipeline(out_dir, rec.id):
            n_skip += 1
            results.append(
                {
                    "id": rec.id,
                    "ok": True,
                    "skipped": True,
                    "size": size_of(rec),
                    "difficulty": band(size_of(rec)),
                    "source": rec.source,
                }
            )
            print(f"  [{i}/{len(records)}] skip {rec.id}", flush=True)
            continue
        print(
            f"  [{i}/{len(records)}] extract {rec.id} "
            f"(size={size_of(rec)} {band(size_of(rec))}) with {model}...",
            flush=True,
        )
        row = extract_one(rec, model, out_dir, fallback=fallback)
        results.append(row)
        if row.get("ok"):
            n_ok += 1
        else:
            n_fail += 1
        with open(log_dir / f"extract_{model_slug(model)}_{out_subdir}.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": model,
                    "out_dir": str(out_dir),
                    "n_ok": n_ok,
                    "n_fail": n_fail,
                    "n_skip": n_skip,
                    "results": results,
                },
                f,
                indent=2,
            )

    summary = {
        "model": model,
        "out_dir": str(out_dir),
        "n_attempted": len(records) - n_skip,
        "n_ok": n_ok,
        "n_fail": n_fail,
        "n_skip": n_skip,
        "by_difficulty_ok": dict(
            Counter(r["difficulty"] for r in results if r.get("ok") and not r.get("skipped"))
        ),
        "fallback_used": sum(1 for r in results if r.get("used_fallback")),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def phase_eval(
    records: List,
    pipe_dir: Path,
    label: str,
) -> Dict[str, Any]:
    """Local DEFAULT_METHODS eval (heuristic judge; no extra LLM)."""
    out_dir = SCALE_ROOT / label
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for i, rec in enumerate(records, 1):
        if not has_real_pipeline(pipe_dir, rec.id):
            continue
        data = json.loads((pipe_dir / rec.id / "pipeline.json").read_text(encoding="utf-8"))
        pred = from_dict(data["canonical"])
        gold = rec.to_graph()
        text = rec.generated_text or rec.instruction or rec.load_text() or ""
        sz = size_of(rec)
        print(f"  [{i}/{len(records)}] eval {rec.id} ({band(sz)})...", flush=True)
        ctx = EvalContext(
            gold=gold,
            text=text,
            predicted=pred,
            reconstructions=[pred],
            use_llm=False,
            use_nli=False,
        )
        results.append(
            {
                "id": rec.id,
                "size": sz,
                "difficulty": band(sz),
                "difficulty_legacy3": band3(sz),
                "source": rec.source,
                "extractor_model": data.get("extractor_model"),
                "methods": run_all_methods(ctx, methods=DEFAULT_METHODS),
            }
        )
        with open(out_dir / "per_record.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    summary = aggregate_method_reports(results)
    summary["model_label"] = label
    summary["n_evaluated"] = len(results)
    summary["band4_counts"] = dict(Counter(r["difficulty"] for r in results))
    # Per-band means for key metrics
    by_band: Dict[str, Any] = {}
    for b in ("small", "medium", "large", "xlarge"):
        rows = [r for r in results if r["difficulty"] == b]
        if not rows:
            continue
        means = {}
        for method, key in [
            ("prediction_fidelity", "cycle_score"),
            ("cycle_consistency", "cycle_score"),
            ("execution_match", "execution_score"),
            ("decomposed_scoring", "node_f1"),
            ("decomposed_scoring", "edge_f1"),
            ("decoupled_metrics", "combined_mean"),
            ("declarative_procedural", "procedural.procedural_accuracy"),
            ("downstream_queries", "query_support_rate"),
        ]:
            vals = []
            for r in rows:
                m = (r.get("methods") or {}).get(method) or {}
                v = m.get(key)
                if v is None and "." in key:
                    cur: Any = m
                    for part in key.split("."):
                        cur = cur.get(part) if isinstance(cur, dict) else None
                    v = cur
                if isinstance(v, (int, float)):
                    vals.append(float(v))
            if vals:
                means[f"{method}.{key}"] = round(sum(vals) / len(vals), 4)
        by_band[b] = {"n": len(rows), "means": means}
    summary["by_difficulty"] = by_band
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval] {label} n={len(results)} → {out_dir}", flush=True)
    return summary


def phase_structural(dataset: UnifiedDataset) -> Dict[str, Any]:
    """Structural features on books+internet+benchmark gold (no extract required)."""
    records = ready_records(dataset, ("books", "internet", "benchmark"))
    feats = []
    for r in records:
        g = r.to_graph()
        n_e = len(g.entities)
        n_r = len(g.relationships)
        size = n_e + n_r
        isa = sum(1 for rel in g.relationships if isinstance(rel, ISARelationship))
        mn = 0
        for rel in g.relationships:
            if isinstance(rel, BinaryRelationship) and rel.cardinality:
                cards = [c.lower() for c in rel.cardinality]
                if len(cards) >= 2 and cards[0] not in ("1", "0..1") and cards[1] not in ("1", "0..1"):
                    mn += 1
        weak = sum(1 for e in g.entities.values() if e.weak)
        n_attr = sum(len(e.attributes) for e in g.entities.values())
        composite = sum(
            1
            for e in g.entities.values()
            for a in e.attributes
            if (a.role or "") == "composite"
        )
        structural = size + 2 * isa + 2 * mn + weak + composite
        feats.append(
            {
                "id": r.id,
                "source": r.source,
                "size": size,
                "size_band": band(size),
                "n_entities": n_e,
                "n_relationships": n_r,
                "n_isa": isa,
                "n_mn_like": mn,
                "n_weak": weak,
                "n_attributes": n_attr,
                "n_composite_attrs": composite,
                "structural_score": structural,
                "attr_density": round(n_attr / max(n_e, 1), 3),
            }
        )

    by_band = {
        b: {
            "n": sum(1 for f in feats if f["size_band"] == b),
            "mean_size": round(
                sum(f["size"] for f in feats if f["size_band"] == b)
                / max(sum(1 for f in feats if f["size_band"] == b), 1),
                2,
            ),
            "mean_structural": round(
                sum(f["structural_score"] for f in feats if f["size_band"] == b)
                / max(sum(1 for f in feats if f["size_band"] == b), 1),
                2,
            ),
        }
        for b in ("small", "medium", "large", "xlarge")
    }
    out = {
        "n": len(feats),
        "band4_definition": {
            "small": "<=8",
            "medium": "9-14",
            "large": "15-29",
            "xlarge": ">=30",
        },
        "by_band": by_band,
        "records": feats,
        "note": "Correlate vs extractor metrics after baseline_eval / strong_eval land.",
    }
    path = SCALE_ROOT / "structural_difficulty_expanded.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    # Also refresh mining copy with band4 labels
    mining = RESEARCH / "Experiments" / "eval_methods" / "mining" / "structural_difficulty_expanded.json"
    mining.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[structural] n={len(feats)} → {path}", flush=True)
    print(json.dumps({"n": len(feats), "by_band": by_band}, indent=2))
    return out


def resolve_models(csv: str) -> List[Tuple[str, str]]:
    names = [x.strip() for x in csv.split(",") if x.strip()]
    out = []
    for n in names:
        if n not in STRONG_MODELS:
            raise SystemExit(f"Unknown model key {n!r}; choose from {list(STRONG_MODELS)}")
        out.append((n, STRONG_MODELS[n]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "analyze_bands",
            "baseline_extract",
            "baseline_eval",
            "strong_extract",
            "strong_eval",
            "structural",
            "write_plan",
            "extract_worker",
        ],
    )
    parser.add_argument(
        "--models",
        default="gemini,qwen,gpt",
        help="For strong_*: comma list of keys gemini,qwen,gpt",
    )
    parser.add_argument(
        "--model",
        default="",
        help="For extract_worker: full OpenRouter model id OR key free|llama|gemini|qwen|gpt",
    )
    parser.add_argument(
        "--sources",
        default="benchmark",
        help="Comma sources: books (instructional), internet (web), benchmark (production)",
    )
    parser.add_argument(
        "--subdir",
        default="",
        help="Pipe subdir under model slug (default: benchmark_178 or all_ready_326)",
    )
    parser.add_argument(
        "--order",
        default="small-first",
        choices=["small-first", "large-first"],
    )
    parser.add_argument("--max-size", type=int, default=0, help="Skip schemas larger than this")
    parser.add_argument("--min-size", type=int, default=0, help="Skip schemas smaller than this")
    parser.add_argument("--limit", type=int, default=0, help="Debug cap on records")
    parser.add_argument("--no-skip", action="store_true", help="Re-extract even if pipe exists")
    parser.add_argument(
        "--fallback",
        default="",
        help="Optional fallback model id (empty = none)",
    )
    args = parser.parse_args()

    SCALE_ROOT.mkdir(parents=True, exist_ok=True)
    if args.phase == "write_plan":
        write_plan()
        print(f"Wrote {PLAN_PATH}")
        return

    dataset = UnifiedDataset.load()

    if args.phase == "extract_worker":
        aliases = {
            "free": FREE_MODEL,
            "llama": LLAMA_MODEL,
            **STRONG_MODELS,
        }
        raw = (args.model or "").strip()
        if not raw:
            raise SystemExit("--model required for extract_worker")
        model = aliases.get(raw, raw)
        sources = tuple(s.strip() for s in args.sources.split(",") if s.strip())
        records = ready_records(dataset, sources)
        if "benchmark" in sources and set(sources) == {"benchmark"}:
            subdir = args.subdir or "benchmark_178"
        elif set(sources) >= {"books", "internet", "benchmark"} or set(sources) == {
            "books",
            "internet",
            "benchmark",
        }:
            subdir = args.subdir or "all_ready_326"
        else:
            subdir = args.subdir or "extract_run"
        fb = args.fallback.strip() or None
        print(
            f"[worker] model={model} sources={sources} n={len(records)} "
            f"subdir={subdir} order={args.order} max_size={args.max_size}",
            flush=True,
        )
        phase_extract(
            records,
            model,
            subdir,
            fallback=fb,
            skip_existing=not args.no_skip,
            limit=args.limit,
            order=args.order,
            max_size=args.max_size,
            min_size=args.min_size,
        )
        return

    if args.phase == "analyze_bands":
        phase_analyze_bands(dataset)
        return

    if args.phase == "structural":
        phase_structural(dataset)
        return

    if args.phase == "baseline_extract":
        write_plan()
        if not BANDS_PATH.exists():
            phase_analyze_bands(dataset)
        bench = ready_records(dataset, ("benchmark",))
        print(f"[*] benchmark ready={len(bench)}", flush=True)
        print("\n===== FREE on benchmark =====", flush=True)
        phase_extract(
            bench,
            FREE_MODEL,
            "benchmark_178",
            fallback=FREE_FALLBACK,
            skip_existing=not args.no_skip,
            limit=args.limit,
        )
        print("\n===== LLAMA on benchmark =====", flush=True)
        phase_extract(
            bench,
            LLAMA_MODEL,
            "benchmark_178",
            fallback=None,
            skip_existing=not args.no_skip,
            limit=args.limit,
        )
        return

    if args.phase == "baseline_eval":
        bench = ready_records(dataset, ("benchmark",))
        print("\n===== EVAL FREE benchmark =====", flush=True)
        phase_eval(bench, PIPE_ROOT / FREE_SLUG / "benchmark_178", f"{FREE_SLUG}_benchmark")
        print("\n===== EVAL LLAMA benchmark =====", flush=True)
        phase_eval(bench, PIPE_ROOT / LLAMA_SLUG / "benchmark_178", f"{LLAMA_SLUG}_benchmark")
        return

    if args.phase == "strong_extract":
        write_plan()
        if not BANDS_PATH.exists():
            phase_analyze_bands(dataset)
        full = ready_records(dataset, ("books", "internet", "benchmark"))
        print(f"[*] full gold+tech ready={len(full)}", flush=True)
        for key, model in resolve_models(args.models):
            print(f"\n===== STRONG EXTRACT {key} ({model}) on full 326 =====", flush=True)
            phase_extract(
                full,
                model,
                "all_ready_326",
                fallback=None,
                skip_existing=not args.no_skip,
                limit=args.limit,
            )
        return

    if args.phase == "strong_eval":
        full = ready_records(dataset, ("books", "internet", "benchmark"))
        for key, model in resolve_models(args.models):
            slug = model_slug(model)
            print(f"\n===== EVAL {key} =====", flush=True)
            phase_eval(full, PIPE_ROOT / slug / "all_ready_326", f"{slug}_326")
        return


if __name__ == "__main__":
    main()
