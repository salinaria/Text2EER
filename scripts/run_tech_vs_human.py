#!/usr/bin/env python3
"""
Tech vs human paired comparison on hard schemas (Phase D pairs).

Uses free extractor only; compares human-text extracts against existing
tech-text eval rows for the same IDs.

Phases:
  extract — free extract on human texts for 38 hard pairs
  eval    — local DEFAULT_METHODS suite
  compare — paired deltas vs existing free tech per_record
  all     — extract → eval → compare

Usage::
    python3 run_tech_vs_human.py --phase all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "tech_vs_human"
HARD_SUMMARY = EVAL / "hard_text_gen" / "summary.json"
# Free pool failed on long human texts (empty content / non-JSON). Use Llama 8B
# so the human condition pairs cleanly against existing Llama tech evals.
HUMAN_MODEL = "meta-llama/llama-3.1-8b-instruct"
HUMAN_SLUG = "meta-llama_llama-3.1-8b-instruct"
PIPE_DIR = RESEARCH / "Experiments" / "text-to-eerd" / HUMAN_SLUG / "human_hard_38"
TECH_EVAL = EVAL / "scaled_free" / HUMAN_SLUG / "per_record.json"
DELTA_METRICS = [
    ("cycle_consistency", "cycle_score"),
    ("execution_match", "execution_score"),
    ("decomposed_scoring", "node_f1"),
    ("decomposed_scoring", "edge_f1"),
    ("decoupled_metrics", "combined_mean"),
    ("declarative_procedural", "procedural.procedural_accuracy"),
    ("gricean_quantity", "quantity_score"),
    ("gricean_quantity", "over_description"),
    ("gricean_quantity", "under_description"),
    ("downstream_queries", "query_support_rate"),
]


def dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def metric_from_methods(methods: dict, method: str, key: str) -> Optional[float]:
    m = methods.get(method) or {}
    v = dig(m, key) if "." in key else m.get(key)
    return float(v) if isinstance(v, (int, float)) else None


def band(size: int) -> str:
    if size <= 8:
        return "small"
    if size <= 14:
        return "medium"
    return "large"


def size_of(rec) -> int:
    g = rec.to_graph()
    return len(g.entities) + len(g.relationships)


def hard_pair_ids() -> List[str]:
    hs = json.loads(HARD_SUMMARY.read_text(encoding="utf-8"))
    ids = [
        r["id"]
        for r in hs.get("records") or []
        if r.get("hard") and r.get("tech") == "ok" and r.get("human") == "ok"
    ]
    return sorted(ids)


def has_real_pipeline(out_dir: Path, rid: str) -> bool:
    p = out_dir / rid / "pipeline.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (d.get("extractor_model") or "").lower() not in ("mock", "")


def extract_one(rec, model: str, out_dir: Path, text: str) -> Dict[str, Any]:
    info = {
        "id": rec.id,
        "size": size_of(rec),
        "difficulty": band(size_of(rec)),
        "source": rec.source,
        "text_variant": "human",
        "model": model,
    }
    t0 = time.time()
    # No cross-model fallback — keep human condition free-only for paired compare.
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


def phase_extract(records: Sequence) -> Dict[str, Any]:
    ids = set(hard_pair_ids())
    subset = [r for r in records if r.id in ids]
    subset.sort(key=lambda r: (-size_of(r), r.id))
    PIPE_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    print(f"[extract] hard human pairs n={len(subset)} model={HUMAN_MODEL}", flush=True)
    for i, rec in enumerate(subset, 1):
        if has_real_pipeline(PIPE_DIR, rec.id):
            print(f"  [{i}/{len(subset)}] {rec.id} SKIP", flush=True)
            results.append({"id": rec.id, "skipped": True, "ok": True, "difficulty": band(size_of(rec))})
            continue
        text = rec.load_text(variant="human") or ""
        if not text:
            print(f"  [{i}/{len(subset)}] {rec.id} FAIL no human text", flush=True)
            results.append({"id": rec.id, "ok": False, "error": "missing human text"})
            continue
        print(f"  [{i}/{len(subset)}] {rec.id} human extract ({band(size_of(rec))})...", flush=True)
        row = extract_one(rec, HUMAN_MODEL, PIPE_DIR, text)
        print(f"    → ok={row.get('ok')} model={row.get('model_used')} elapsed={row.get('elapsed_s')}s", flush=True)
        results.append(row)
        with open(OUT / "extract_summary.json", "w", encoding="utf-8") as f:
            json.dump({"results": results}, f, indent=2)

    summary = {
        "model": HUMAN_MODEL,
        "n_attempted": len(results),
        "n_ok": sum(1 for r in results if r.get("ok") or r.get("skipped")),
        "n_fail": sum(1 for r in results if r.get("ok") is False),
        "pipe_dir": str(PIPE_DIR),
        "note": (
            "Human-side extractor is Llama 3.1 8B (not free 20B): free pool "
            "failed on long layperson texts (empty content / non-JSON). "
            "Paired against Llama tech evals for the same hard IDs."
        ),
    }
    with open(OUT / "extract_summary.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"[extract] {summary}", flush=True)
    return summary


def phase_eval(records: Sequence) -> Dict[str, Any]:
    ids = set(hard_pair_ids())
    subset = [r for r in records if r.id in ids]
    subset.sort(key=lambda r: (-size_of(r), r.id))
    OUT.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    print(f"[eval] human extracts n={len(subset)}", flush=True)
    for i, rec in enumerate(subset, 1):
        if not has_real_pipeline(PIPE_DIR, rec.id):
            print(f"  [{i}/{len(subset)}] {rec.id} SKIP (no pipeline)", flush=True)
            continue
        data = json.loads((PIPE_DIR / rec.id / "pipeline.json").read_text(encoding="utf-8"))
        pred = from_dict(data["canonical"])
        gold = rec.to_graph()
        text = rec.load_text(variant="human") or ""
        print(f"  [{i}/{len(subset)}] eval {rec.id}...", flush=True)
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
                "text_variant": "human",
                "extractor_model": data.get("extractor_model"),
                "methods": run_all_methods(ctx, methods=DEFAULT_METHODS),
            }
        )
        with open(OUT / "per_record.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    summary = aggregate_method_reports(results)
    summary["n_evaluated"] = len(results)
    summary["text_variant"] = "human"
    summary["model_label"] = HUMAN_SLUG
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval] n={len(results)} → {OUT}", flush=True)
    return summary


def phase_compare() -> Dict[str, Any]:
    human_rows = {
        r["id"]: r
        for r in json.loads((OUT / "per_record.json").read_text(encoding="utf-8"))
    }
    tech_all = json.loads(TECH_EVAL.read_text(encoding="utf-8"))
    tech_rows = {r["id"]: r for r in tech_all}

    pairs: List[Dict[str, Any]] = []
    for rid in hard_pair_ids():
        h = human_rows.get(rid)
        t = tech_rows.get(rid)
        if not h or not t:
            continue
        deltas: Dict[str, Any] = {}
        for method, key in DELTA_METRICS:
            hv = metric_from_methods(h.get("methods") or {}, method, key)
            tv = metric_from_methods(t.get("methods") or {}, method, key)
            label = f"{method}.{key}"
            if hv is not None and tv is not None:
                deltas[label] = {
                    "tech": round(tv, 4),
                    "human": round(hv, 4),
                    "delta_human_minus_tech": round(hv - tv, 4),
                }
        pairs.append(
            {
                "id": rid,
                "difficulty": h.get("difficulty") or t.get("difficulty"),
                "source": h.get("source") or t.get("source"),
                "deltas": deltas,
            }
        )

    def mean_delta(metric: str) -> Optional[float]:
        vals = [
            p["deltas"][metric]["delta_human_minus_tech"]
            for p in pairs
            if metric in p.get("deltas", {})
        ]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 4)

    def mean_side(metric: str, side: str) -> Optional[float]:
        vals = [p["deltas"][metric][side] for p in pairs if metric in p.get("deltas", {})]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 4)

    overall: Dict[str, Any] = {"n_paired": len(pairs)}
    for method, key in DELTA_METRICS:
        label = f"{method}.{key}"
        overall[label] = {
            "tech_mean": mean_side(label, "tech"),
            "human_mean": mean_side(label, "human"),
            "mean_delta_human_minus_tech": mean_delta(label),
        }

    # win counts: human better / worse on node_f1 and procedural
    def wins(metric: str) -> Dict[str, int]:
        better = worse = tie = 0
        for p in pairs:
            d = (p.get("deltas") or {}).get(metric)
            if not d:
                continue
            delta = d["delta_human_minus_tech"]
            if abs(delta) < 1e-6:
                tie += 1
            elif delta > 0:
                better += 1
            else:
                worse += 1
        return {"human_better": better, "tech_better": worse, "tie": tie}

    compare = {
        "note": (
            "Paired comparison: Llama 3.1 8B on human/layperson texts vs same "
            "extractor on technical texts for hard schemas (size≥15). "
            "Free 20B was attempted first but failed on long human texts; "
            "switched to Llama for a clean same-model paired design. "
            "Positive delta ⇒ human voice scored higher."
        ),
        "extractor": HUMAN_MODEL,
        "n_hard_pairs_available": len(hard_pair_ids()),
        "n_paired_evaluated": len(pairs),
        "overall": overall,
        "wins": {
            "node_f1": wins("decomposed_scoring.node_f1"),
            "edge_f1": wins("decomposed_scoring.edge_f1"),
            "procedural": wins("declarative_procedural.procedural.procedural_accuracy"),
            "cycle": wins("cycle_consistency.cycle_score"),
            "execution": wins("execution_match.execution_score"),
        },
        "pairs": pairs,
    }
    with open(OUT / "paired_deltas.json", "w", encoding="utf-8") as f:
        json.dump(compare, f, indent=2)
    print(f"[compare] n={len(pairs)} → {OUT / 'paired_deltas.json'}", flush=True)
    print(json.dumps({"overall": overall, "wins": compare["wins"]}, indent=2))
    return compare


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        default="all",
        choices=["all", "extract", "eval", "compare"],
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    dataset = UnifiedDataset.load()
    records = list(dataset.records)
    print(f"[*] hard pairs={len(hard_pair_ids())} out={OUT}", flush=True)

    if args.phase in ("all", "extract"):
        print("\n===== EXTRACT HUMAN =====", flush=True)
        phase_extract(records)
    if args.phase in ("all", "eval"):
        print("\n===== EVAL HUMAN =====", flush=True)
        phase_eval(records)
    if args.phase in ("all", "compare"):
        print("\n===== COMPARE TECH VS HUMAN =====", flush=True)
        phase_compare()
    print(f"\n[*] Tech-vs-human artifacts → {OUT}", flush=True)


if __name__ == "__main__":
    main()
