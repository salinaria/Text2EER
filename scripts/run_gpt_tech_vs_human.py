#!/usr/bin/env python3
"""
GPT-5.3-chat tech-vs-human on hard books+internet pairs.

Uses the same hard dual-text IDs as the Llama tech_vs_human run, paired against
existing technical extracts in scale_up/openai_gpt-5.3-chat_326.

Usage::
    python3 run_gpt_tech_vs_human.py --phase all
    python3 run_gpt_tech_vs_human.py --phase extract --limit 3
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
from eer.eval_methods.suite import DEFAULT_METHODS, EvalContext, run_all_methods
from eer.extractor import save_extractor_output
from eer.pipeline import run_full_pipeline

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "tech_vs_human_gpt"
MODEL = "openai/gpt-5.5"
PIPE_DIR = RESEARCH / "Experiments" / "text-to-eerd" / "openai_gpt-5.3-chat" / "human_hard"
TECH_EVAL = EVAL / "scale_up" / "openai_gpt-5.3-chat_326" / "per_record.json"
HARD_SUMMARY = EVAL / "hard_text_gen" / "summary.json"

DELTA_METRICS = [
    ("decomposed_scoring", "node_f1"),
    ("decomposed_scoring", "edge_f1"),
    ("execution_match", "execution_score"),
    ("declarative_procedural", "procedural.procedural_accuracy"),
    ("prediction_fidelity", "cycle_score"),
    ("downstream_queries", "query_support_rate"),
    ("gricean_quantity", "under_description"),
    ("gricean_quantity", "quantity_score"),
]


def dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def get_metric(methods: dict, method: str, key: str) -> Optional[float]:
    """Pull a scalar from methods; fall back for renamed prediction fidelity."""
    m = methods.get(method) or {}
    if "." in key:
        v = dig(m, key)
    else:
        v = m.get(key)
    if isinstance(v, (int, float)):
        return float(v)
    if method == "prediction_fidelity":
        v2 = (methods.get("cycle_consistency") or {}).get("cycle_score")
        if isinstance(v2, (int, float)):
            return float(v2)
    return None


def hard_pair_ids() -> List[str]:
    """Hard dual-text IDs that also have GPT technical eval rows."""
    hs = json.loads(HARD_SUMMARY.read_text(encoding="utf-8"))
    hard = {
        r["id"]
        for r in hs.get("records") or []
        if r.get("hard") and r.get("tech") == "ok" and r.get("human") == "ok"
    }
    tech_ids = {r["id"] for r in json.loads(TECH_EVAL.read_text(encoding="utf-8"))}
    return sorted(hard & tech_ids)


def source_of(rid: str) -> str:
    if rid.startswith("books-"):
        return "books"
    if rid.startswith("internet-"):
        return "internet"
    return "other"


def has_pipe(rid: str) -> bool:
    p = PIPE_DIR / rid / "pipeline.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(d.get("extractor_model")) and bool(d.get("canonical"))


def phase_extract(records, limit: int = 0) -> None:
    """Extract diagrams from human-channel texts with GPT."""
    ids = set(hard_pair_ids())
    subset = [r for r in records if r.id in ids]
    if limit and limit > 0:
        subset = subset[:limit]
    PIPE_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    results: List[dict] = []
    print(f"[extract] gpt human hard n={len(subset)} model={MODEL}", flush=True)
    for i, rec in enumerate(subset, 1):
        if has_pipe(rec.id):
            print(f"  [{i}/{len(subset)}] {rec.id} SKIP", flush=True)
            results.append({"id": rec.id, "ok": True, "skipped": True})
            continue
        text = rec.load_text(variant="human") or ""
        if not text.strip():
            results.append({"id": rec.id, "ok": False, "error": "empty human text"})
            print(f"  [{i}/{len(subset)}] {rec.id} FAIL empty text", flush=True)
            continue
        print(f"  [{i}/{len(subset)}] {rec.id}...", flush=True)
        t0 = time.time()
        try:
            full = run_full_pipeline(text, model=MODEL)
            d = PIPE_DIR / rec.id
            d.mkdir(parents=True, exist_ok=True)
            (d / "pipeline.json").write_text(
                json.dumps(full.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            save_extractor_output(full.extractor, str(d / "extractor_raw.json"))
            results.append(
                {"id": rec.id, "ok": True, "elapsed_s": round(time.time() - t0, 1)}
            )
            print(f"    → ok elapsed={results[-1]['elapsed_s']}s", flush=True)
        except Exception as exc:
            results.append({"id": rec.id, "ok": False, "error": str(exc)[:300]})
            print(f"    → FAIL {exc}", flush=True)
        (OUT / "extract_summary.json").write_text(
            json.dumps({"model": MODEL, "results": results}, indent=2), encoding="utf-8"
        )


def phase_eval(records) -> None:
    """Local DEFAULT_METHODS on human-channel GPT extracts."""
    ids = set(hard_pair_ids())
    subset = [r for r in records if r.id in ids]
    results: List[dict] = []
    OUT.mkdir(parents=True, exist_ok=True)
    for i, rec in enumerate(subset, 1):
        if not has_pipe(rec.id):
            print(f"  [{i}/{len(subset)}] SKIP no pipe {rec.id}", flush=True)
            continue
        data = json.loads((PIPE_DIR / rec.id / "pipeline.json").read_text(encoding="utf-8"))
        pred = from_dict(data["canonical"])
        text = rec.load_text(variant="human") or ""
        print(f"  [{i}/{len(subset)}] eval {rec.id}", flush=True)
        ctx = EvalContext(
            gold=rec.to_graph(),
            text=text,
            predicted=pred,
            reconstructions=[],
            use_llm=False,
            use_nli=False,
        )
        methods = run_all_methods(ctx, methods=DEFAULT_METHODS)
        results.append(
            {
                "id": rec.id,
                "source": source_of(rec.id),
                "methods": methods,
                "text_variant": "human",
                "extractor_model": MODEL,
            }
        )
        (OUT / "per_record.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(
        json.dumps({"n": len(results), "model": MODEL, "text_variant": "human"}, indent=2),
        encoding="utf-8",
    )
    print(f"[eval] n={len(results)}", flush=True)


def phase_compare() -> None:
    """Paired human vs technical means/deltas for GPT."""
    human_rows = json.loads((OUT / "per_record.json").read_text(encoding="utf-8"))
    human = {r["id"]: r for r in human_rows}
    tech = {r["id"]: r for r in json.loads(TECH_EVAL.read_text(encoding="utf-8"))}

    pairs = []
    for rid in hard_pair_ids():
        h, t = human.get(rid), tech.get(rid)
        if not h or not t:
            continue
        deltas = {}
        for method, key in DELTA_METRICS:
            hv = get_metric(h.get("methods") or {}, method, key)
            tv = get_metric(t.get("methods") or {}, method, key)
            if hv is None or tv is None:
                continue
            label = f"{method}.{key}"
            deltas[label] = {
                "tech": round(tv, 4),
                "human": round(hv, 4),
                "delta_human_minus_tech": round(hv - tv, 4),
            }
        if not deltas:
            continue
        pairs.append({"id": rid, "source": source_of(rid), "deltas": deltas})

    overall: Dict[str, Any] = {"n_paired": len(pairs)}
    for method, key in DELTA_METRICS:
        label = f"{method}.{key}"
        tech_vals = [p["deltas"][label]["tech"] for p in pairs if label in p["deltas"]]
        human_vals = [p["deltas"][label]["human"] for p in pairs if label in p["deltas"]]
        ds = [p["deltas"][label]["delta_human_minus_tech"] for p in pairs if label in p["deltas"]]
        if ds:
            overall[label] = {
                "tech_mean": round(sum(tech_vals) / len(tech_vals), 4),
                "human_mean": round(sum(human_vals) / len(human_vals), 4),
                "mean_delta_human_minus_tech": round(sum(ds) / len(ds), 4),
                "n": len(ds),
            }

    by_source: Dict[str, Any] = {}
    for src in ("books", "internet"):
        sp = [p for p in pairs if p.get("source") == src]
        block: Dict[str, Any] = {"n": len(sp)}
        for method, key in DELTA_METRICS:
            label = f"{method}.{key}"
            tech_vals = [p["deltas"][label]["tech"] for p in sp if label in p["deltas"]]
            human_vals = [p["deltas"][label]["human"] for p in sp if label in p["deltas"]]
            if tech_vals and human_vals:
                block[label] = {
                    "tech_mean": round(sum(tech_vals) / len(tech_vals), 4),
                    "human_mean": round(sum(human_vals) / len(human_vals), 4),
                    "mean_delta_human_minus_tech": round(
                        sum(h - t for h, t in zip(human_vals, tech_vals)) / len(tech_vals), 4
                    ),
                    "n": len(tech_vals),
                }
        by_source[src] = block

    out = {
        "extractor": MODEL,
        "n_hard_ids": len(hard_pair_ids()),
        "n_paired": len(pairs),
        "overall": overall,
        "by_source": by_source,
        "pairs": pairs,
        "note": (
            "GPT-5.3-chat human vs GPT technical on hard books+internet dual-text IDs "
            "(same hard band as Llama tech_vs_human)."
        ),
    }
    (OUT / "paired_deltas.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"overall": overall, "by_source": by_source}, indent=2))
    print(f"[ok] → {OUT / 'paired_deltas.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all", choices=["all", "extract", "eval", "compare"])
    ap.add_argument("--limit", type=int, default=0, help="Limit extract count (0=all)")
    args = ap.parse_args()

    ids = hard_pair_ids()
    print(f"[*] hard∩gpt-tech n={len(ids)}", flush=True)
    ds = UnifiedDataset.load()
    records = list(ds.records)
    if args.phase in ("all", "extract"):
        phase_extract(records, limit=args.limit)
    if args.phase in ("all", "eval"):
        phase_eval(records)
    if args.phase in ("all", "compare"):
        phase_compare()


if __name__ == "__main__":
    main()
