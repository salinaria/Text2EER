#!/usr/bin/env python3
"""
Re-extract tech↔human on paraphrase_of_tech_v1 human texts.

Uses the exact paired cohort IDs from the pre-paraphrase baselines
(Llama n=34, GPT n=37, Gemini n=13; union=38). Deletes/overwrites prior
human pipes under human_hard_paraphrase_v1/.

Usage::
    python3 run_tech_vs_human_paraphrase_v1.py --model all
    python3 run_tech_vs_human_paraphrase_v1.py --model gemini --phase extract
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
from eer.eval_methods.suite import DEFAULT_METHODS, EvalContext, run_all_methods
from eer.extractor import save_extractor_output
from eer.pipeline import run_full_pipeline

load_dotenv()
os.environ["LLM_BACKEND"] = "openrouter"

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
ROOT = EVAL / "tech_vs_human_paraphrase_v1"
COHORTS = ROOT / "cohorts.json"

# Core deltas for the report inconsistency check.
CORE_METRICS = [
    ("decomposed_scoring", "node_f1"),
    ("decomposed_scoring", "edge_f1"),
    ("declarative_procedural", "procedural.procedural_accuracy"),
]

EXTRA_METRICS = [
    ("execution_match", "execution_score"),
    ("prediction_fidelity", "cycle_score"),
    ("cycle_consistency", "cycle_score"),
    ("downstream_queries", "query_support_rate"),
    ("gricean_quantity", "under_description"),
    ("gricean_quantity", "quantity_score"),
]

MODELS: Dict[str, Dict[str, Any]] = {
    "llama": {
        "cohort": "llama",
        "model": "meta-llama/llama-3.1-8b-instruct",
        "slug": "meta-llama_llama-3.1-8b-instruct",
        "pipe_subdir": "human_hard_paraphrase_v1",
        "tech_eval": EVAL / "scaled_free" / "meta-llama_llama-3.1-8b-instruct" / "per_record.json",
        "out": ROOT / "llama",
    },
    "gemini": {
        "cohort": "gemini",
        "model": "google/gemini-3-flash-preview",
        "slug": "google_gemini-3-flash-preview",
        "pipe_subdir": "human_hard_paraphrase_v1",
        "tech_eval": EVAL / "strong_pilot" / "google_gemini-3-flash-preview" / "per_record.json",
        "out": ROOT / "gemini",
    },
    "gpt": {
        "cohort": "gpt",
        "model": "openai/gpt-5.5",
        "slug": "openai_gpt-5.3-chat",
        "pipe_subdir": "human_hard_paraphrase_v1",
        "tech_eval": EVAL / "scale_up" / "openai_gpt-5.3-chat_326" / "per_record.json",
        "out": ROOT / "gpt",
    },
}


def dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def get_metric(methods: dict, method: str, key: str) -> Optional[float]:
    m = methods.get(method) or {}
    v = dig(m, key) if "." in key else m.get(key)
    if isinstance(v, (int, float)):
        return float(v)
    if method == "prediction_fidelity":
        v2 = (methods.get("cycle_consistency") or {}).get("cycle_score")
        if isinstance(v2, (int, float)):
            return float(v2)
    if method == "cycle_consistency":
        v2 = (methods.get("prediction_fidelity") or {}).get("cycle_score")
        if isinstance(v2, (int, float)):
            return float(v2)
    return None


def source_of(rid: str) -> str:
    if rid.startswith("books-"):
        return "books"
    if rid.startswith("internet-"):
        return "internet"
    return "other"


def load_cohort_ids(name: str) -> List[str]:
    data = json.loads(COHORTS.read_text(encoding="utf-8"))
    return list(data["cohorts"][name]["ids"])


def pipe_dir(cfg: dict) -> Path:
    return RESEARCH / "Experiments" / "text-to-eerd" / cfg["slug"] / cfg["pipe_subdir"]


def has_pipe(cfg: dict, rid: str) -> bool:
    p = pipe_dir(cfg) / rid / "pipeline.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(d.get("extractor_model")) and bool(d.get("canonical"))


def phase_extract(cfg: dict, records: Sequence, ids: List[str], force: bool) -> None:
    """Extract EER graphs from paraphrase-v1 human texts for the cohort IDs."""
    idset = set(ids)
    subset = [r for r in records if r.id in idset]
    subset.sort(key=lambda r: r.id)
    out = pipe_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    cfg["out"].mkdir(parents=True, exist_ok=True)
    results: List[dict] = []
    model = cfg["model"]
    print(f"[extract] {cfg['cohort']} model={model} n={len(subset)} → {out}", flush=True)
    for i, rec in enumerate(subset, 1):
        if has_pipe(cfg, rec.id) and not force:
            print(f"  [{i}/{len(subset)}] {rec.id} SKIP", flush=True)
            results.append({"id": rec.id, "ok": True, "skipped": True})
            continue
        text = rec.load_text(variant="human") or ""
        if not text.strip():
            results.append({"id": rec.id, "ok": False, "error": "empty human text"})
            print(f"  [{i}/{len(subset)}] {rec.id} FAIL empty text", flush=True)
            continue
        print(f"  [{i}/{len(subset)}] {rec.id} ({len(text.split())}w)...", flush=True)
        t0 = time.time()
        try:
            full = run_full_pipeline(text, model=model)
            d = out / rec.id
            d.mkdir(parents=True, exist_ok=True)
            (d / "pipeline.json").write_text(
                json.dumps(full.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            save_extractor_output(full.extractor, str(d / "extractor_raw.json"))
            results.append(
                {"id": rec.id, "ok": True, "elapsed_s": round(time.time() - t0, 1)}
            )
            print(f"    → ok {results[-1]['elapsed_s']}s", flush=True)
        except Exception as exc:
            results.append({"id": rec.id, "ok": False, "error": str(exc)[:400]})
            print(f"    → FAIL {exc}", flush=True)
        (cfg["out"] / "extract_summary.json").write_text(
            json.dumps(
                {
                    "model": model,
                    "text_variant": "human",
                    "generation_method_human": "paraphrase_of_tech_v1",
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def phase_eval(cfg: dict, records: Sequence, ids: List[str]) -> None:
    """Score human-channel extracts with DEFAULT_METHODS (offline)."""
    idset = set(ids)
    subset = [r for r in records if r.id in idset]
    results: List[dict] = []
    cfg["out"].mkdir(parents=True, exist_ok=True)
    for i, rec in enumerate(subset, 1):
        if not has_pipe(cfg, rec.id):
            print(f"  [{i}/{len(subset)}] SKIP no pipe {rec.id}", flush=True)
            continue
        data = json.loads((pipe_dir(cfg) / rec.id / "pipeline.json").read_text(encoding="utf-8"))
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
                "generation_method_human": "paraphrase_of_tech_v1",
                "extractor_model": cfg["model"],
            }
        )
        (cfg["out"] / "per_record.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
    (cfg["out"] / "summary.json").write_text(
        json.dumps(
            {
                "n": len(results),
                "model": cfg["model"],
                "text_variant": "human",
                "generation_method_human": "paraphrase_of_tech_v1",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[eval] {cfg['cohort']} n={len(results)}", flush=True)


def phase_compare(cfg: dict, ids: List[str]) -> None:
    """Paired Δ = human − tech on the exact cohort IDs."""
    human_path = cfg["out"] / "per_record.json"
    tech_path = cfg["tech_eval"]
    human = {r["id"]: r for r in json.loads(human_path.read_text(encoding="utf-8"))}
    tech = {r["id"]: r for r in json.loads(tech_path.read_text(encoding="utf-8"))}
    metrics = CORE_METRICS + EXTRA_METRICS

    pairs = []
    for rid in ids:
        h, t = human.get(rid), tech.get(rid)
        if not h or not t:
            continue
        deltas = {}
        for method, key in metrics:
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
    for method, key in metrics:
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

    out = {
        "extractor": cfg["model"],
        "generation_method_human": "paraphrase_of_tech_v1",
        "n_cohort": len(ids),
        "n_paired": len(pairs),
        "overall": overall,
        "pairs": pairs,
        "note": "Human extracts on paraphrase_of_tech_v1 texts vs existing technical baselines.",
    }
    (cfg["out"] / "paired_deltas.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Compact core printout for the report.
    core = {}
    for method, key in CORE_METRICS:
        label = f"{method}.{key}"
        if label in overall:
            core[key.split(".")[-1]] = overall[label]["mean_delta_human_minus_tech"]
    print(json.dumps({"model": cfg["cohort"], "n": overall["n_paired"], "delta": core}, indent=2))
    print(f"[ok] → {cfg['out'] / 'paired_deltas.json'}", flush=True)


def write_compare_table() -> None:
    """Write before/after Δ table across models."""
    cohorts = json.loads(COHORTS.read_text(encoding="utf-8"))
    pre = cohorts.get("pre_paraphrase_overall") or {}
    rows = []
    for name, cfg in MODELS.items():
        path = cfg["out"] / "paired_deltas.json"
        if not path.exists():
            continue
        cur = json.loads(path.read_text(encoding="utf-8"))
        overall = cur.get("overall") or {}

        def delta(label: str) -> Optional[float]:
            block = overall.get(label) or {}
            return block.get("mean_delta_human_minus_tech")

        def pre_delta(label: str) -> Optional[float]:
            block = (pre.get(name) or {}).get(label) or {}
            if "mean_delta_human_minus_tech" in block:
                return block["mean_delta_human_minus_tech"]
            return block.get("mean_delta")

        rows.append(
            {
                "model": name,
                "n": overall.get("n_paired"),
                "post_v1": {
                    "delta_node": delta("decomposed_scoring.node_f1"),
                    "delta_edge": delta("decomposed_scoring.edge_f1"),
                    "delta_procedural": delta(
                        "declarative_procedural.procedural.procedural_accuracy"
                    ),
                },
                "pre_v1": {
                    "delta_node": pre_delta("decomposed_scoring.node_f1"),
                    "delta_edge": pre_delta("decomposed_scoring.edge_f1"),
                    "delta_procedural": pre_delta(
                        "declarative_procedural.procedural.procedural_accuracy"
                    ),
                },
            }
        )
    table = {
        "generation_method_human": "paraphrase_of_tech_v1",
        "rows": rows,
    }
    (ROOT / "compare_pre_vs_post.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print("\n=== pre vs post paraphrase-v1 ===", flush=True)
    print(json.dumps(table, indent=2), flush=True)


def run_one(name: str, phase: str, force: bool) -> None:
    cfg = MODELS[name]
    ids = load_cohort_ids(cfg["cohort"])
    print(f"\n===== {name} n={len(ids)} phase={phase} =====", flush=True)
    ds = UnifiedDataset.load()
    records = list(ds.records)
    if phase in ("all", "extract"):
        phase_extract(cfg, records, ids, force=force)
    if phase in ("all", "eval"):
        phase_eval(cfg, records, ids)
    if phase in ("all", "compare"):
        phase_compare(cfg, ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        default="all",
        choices=["all", "llama", "gemini", "gpt"],
    )
    ap.add_argument(
        "--phase",
        default="all",
        choices=["all", "extract", "eval", "compare"],
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Re-extract even if pipeline.json already exists",
    )
    args = ap.parse_args()

    names = list(MODELS) if args.model == "all" else [args.model]
    # Fastest first for early signal.
    order = {"gemini": 0, "llama": 1, "gpt": 2}
    names.sort(key=lambda n: order.get(n, 9))

    for name in names:
        run_one(name, args.phase, force=args.force)

    if args.phase in ("all", "compare"):
        write_compare_table()


if __name__ == "__main__":
    main()
