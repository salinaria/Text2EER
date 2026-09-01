#!/usr/bin/env python3
"""
Statistical tests for eval comparisons: bootstrap CIs + paired Wilcoxon.

Outputs:
  - Experiments/eval_methods/stats/comparison_tests.json      (foundation / pilot)
  - Experiments/eval_methods/stats/comparison_tests_326.json  (full gold+tech scale-up)

Usage::
    python3 stats_eval_comparisons.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "stats"

METRIC_SPECS = [
    # Prefer prediction_fidelity (suite semantics); fall back to cycle_consistency for older runs.
    ("cycle", "prediction_fidelity", "cycle_score"),
    ("node_f1", "decomposed_scoring", "node_f1"),
    ("edge_f1", "decomposed_scoring", "edge_f1"),
    ("execution", "execution_match", "execution_score"),
    ("procedural", "declarative_procedural", "procedural.procedural_accuracy"),
    ("decoupled", "decoupled_metrics", "combined_mean"),
    ("query", "downstream_queries", "query_support_rate"),
]


def dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def mget(row: dict, method: str, key: str) -> Optional[float]:
    methods = row.get("methods") or {}
    m = methods.get(method) or {}
    v = dig(m, key) if "." in key else m.get(key)
    if v is None and method == "prediction_fidelity":
        # Older evals only stored cycle_consistency (often pred↔gold).
        m2 = methods.get("cycle_consistency") or {}
        v = dig(m2, key) if "." in key else m2.get(key)
    return float(v) if isinstance(v, (int, float)) else None


def load_rows(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["id"]: r for r in data if isinstance(r, dict) and "id" in r}


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(
    xs: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 42
) -> Dict[str, float]:
    if not xs:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = random.Random(seed)
    n = len(xs)
    boots = []
    for _ in range(n_boot):
        sample = [xs[rng.randrange(n)] for _ in range(n)]
        boots.append(mean(sample))
    boots.sort()
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[int((1 - alpha / 2) * n_boot) - 1]
    return {
        "mean": round(mean(xs), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n": n,
    }


def wilcoxon_signed_rank(diff: Sequence[float]) -> Dict[str, Any]:
    """Two-sided Wilcoxon signed-rank with normal approx (no scipy required)."""
    # Drop zeros
    d = [x for x in diff if abs(x) > 1e-12]
    n = len(d)
    if n < 5:
        return {"n": n, "W": None, "z": None, "p": None, "note": "n<5"}
    # Rank abs values
    indexed = sorted(enumerate(d), key=lambda t: abs(t[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1]) == abs(indexed[i][1]):
            j += 1
        avg_rank = (i + j + 2) / 2.0  # 1-based ranks
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    w_pos = sum(ranks[i] for i in range(n) if d[i] > 0)
    w_neg = sum(ranks[i] for i in range(n) if d[i] < 0)
    w = min(w_pos, w_neg)
    # Normal approximation with tie correction omitted (simple)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    if var_w <= 0:
        return {"n": n, "W": w, "z": None, "p": None}
    z = (w - mean_w) / math.sqrt(var_w)
    # two-sided from normal CDF approx via erfc
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "n": n,
        "W": round(w, 4),
        "W_pos": round(w_pos, 4),
        "W_neg": round(w_neg, 4),
        "mean_delta": round(mean(d), 4),
        "z": round(z, 4),
        "p": round(p, 6),
        "significant_0.05": bool(p < 0.05),
    }


def paired_compare(
    a_rows: Dict[str, dict],
    b_rows: Dict[str, dict],
    label_a: str,
    label_b: str,
) -> Dict[str, Any]:
    shared = sorted(set(a_rows) & set(b_rows))
    out: Dict[str, Any] = {
        "condition_a": label_a,
        "condition_b": label_b,
        "n_shared": len(shared),
        "metrics": {},
    }
    for mlabel, method, key in METRIC_SPECS:
        xa, xb, deltas = [], [], []
        for rid in shared:
            va = mget(a_rows[rid], method, key)
            vb = mget(b_rows[rid], method, key)
            if va is None or vb is None:
                continue
            xa.append(va)
            xb.append(vb)
            deltas.append(vb - va)  # b - a
        if not xa:
            continue
        out["metrics"][mlabel] = {
            f"{label_a}_ci": bootstrap_ci(xa),
            f"{label_b}_ci": bootstrap_ci(xb),
            "delta_b_minus_a": {
                "mean": round(mean(deltas), 4),
                "ci": bootstrap_ci(deltas),
            },
            "wilcoxon": wilcoxon_signed_rank(deltas),
        }
    return out


def condition_cis(rows: Dict[str, dict], label: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"condition": label, "n": len(rows), "metrics": {}}
    for mlabel, method, key in METRIC_SPECS:
        vals = [v for r in rows.values() if (v := mget(r, method, key)) is not None]
        out["metrics"][mlabel] = bootstrap_ci(vals)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    free = load_rows(EVAL / "scaled_free" / "openai_gpt-oss-20b-free" / "per_record.json")
    llama = load_rows(EVAL / "scaled_free" / "meta-llama_llama-3.1-8b-instruct" / "per_record.json")
    gemini = load_rows(EVAL / "strong_pilot" / "google_gemini-3-flash-preview" / "per_record.json")
    qwen = load_rows(EVAL / "strong_pilot" / "qwen_qwen3.7-plus" / "per_record.json")

    pilot_ids = set()
    sp = EVAL / "strong_pilot" / "sample_ids.json"
    if sp.exists():
        pilot_ids = set(json.loads(sp.read_text())["ids"])

    # Slice free/llama to pilot for four-way
    free_p = {k: v for k, v in free.items() if k in pilot_ids}
    llama_p = {k: v for k, v in llama.items() if k in pilot_ids}

    # Tech vs human
    human_rows = {}
    tvh = EVAL / "tech_vs_human" / "per_record.json"
    if tvh.exists():
        human_rows = load_rows(tvh)
    # Tech side: llama tech for same IDs
    tech_tvh = {k: llama[k] for k in human_rows if k in llama}

    result = {
        "note": (
            "Bootstrap 95% CIs (1000 resamples) and paired Wilcoxon signed-rank "
            "(normal approx). Delta is condition_b - condition_a. "
            "'cycle' metric uses prediction_fidelity when present."
        ),
        "overall_cis": {
            "free": condition_cis(free, "free"),
            "llama_8b": condition_cis(llama, "llama_8b"),
            "gemini_pilot": condition_cis(gemini, "gemini"),
            "qwen_pilot": condition_cis(qwen, "qwen"),
        },
        "paired": {
            "free_vs_llama_full": paired_compare(free, llama, "free", "llama"),
            "pilot_free_vs_gemini": paired_compare(free_p, gemini, "free", "gemini"),
            "pilot_free_vs_qwen": paired_compare(free_p, qwen, "free", "qwen"),
            "pilot_llama_vs_gemini": paired_compare(llama_p, gemini, "llama", "gemini"),
            "pilot_llama_vs_qwen": paired_compare(llama_p, qwen, "llama", "qwen"),
            "pilot_gemini_vs_qwen": paired_compare(gemini, qwen, "gemini", "qwen"),
            "tech_vs_human_llama": paired_compare(tech_tvh, human_rows, "tech", "human"),
        },
    }
    out_path = OUT / "comparison_tests.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[ok] → {out_path}")
    for name, blk in result["paired"].items():
        node = (blk.get("metrics") or {}).get("node_f1", {})
        w = node.get("wilcoxon") or {}
        print(
            f"  {name} node_f1 Δ={w.get('mean_delta')} p={w.get('p')} "
            f"sig={w.get('significant_0.05')}"
        )

    # ---- Full-326 scale-up comparisons ----
    scale = EVAL / "scale_up"
    gem326 = load_rows(scale / "google_gemini-3-flash-preview_326" / "per_record.json")
    qwen326 = load_rows(scale / "qwen_qwen3.7-plus_326" / "per_record.json")
    gpt326 = load_rows(scale / "openai_gpt-5.3-chat_326" / "per_record.json")
    free_b = load_rows(scale / "openai_gpt-oss-20b-free_benchmark" / "per_record.json")
    llama_b = load_rows(scale / "meta-llama_llama-3.1-8b-instruct_benchmark" / "per_record.json")

    # Merge books+internet (foundation) with benchmark evals for free/llama ≈326 coverage.
    free_326 = {**free, **free_b}
    llama_326 = {**llama, **llama_b}

    def slice_source(rows: Dict[str, dict], sources: set) -> Dict[str, dict]:
        out = {}
        for rid, r in rows.items():
            src = r.get("source")
            if src is None:
                # infer from id prefix
                if rid.startswith("books-"):
                    src = "books"
                elif rid.startswith("internet-"):
                    src = "internet"
                elif rid.startswith("benchmark-"):
                    src = "benchmark"
            if src in sources:
                out[rid] = r
        return out

    bi = {"books", "internet"}
    bench = {"benchmark"}

    result_326 = {
        "note": (
            "Full gold+tech scale-up (n≈326). Bootstrap 95% CIs + paired Wilcoxon. "
            "Delta = condition_b - condition_a. 'cycle' = prediction_fidelity. "
            "Free/Llama full merges scaled_free books+internet with scale_up benchmark evals."
        ),
        "overall_cis": {
            "gemini_326": condition_cis(gem326, "gemini"),
            "qwen_326": condition_cis(qwen326, "qwen"),
            "gpt_326": condition_cis(gpt326, "gpt"),
            "free_merged_326": condition_cis(free_326, "free"),
            "llama_merged_326": condition_cis(llama_326, "llama"),
            "free_benchmark": condition_cis(free_b, "free_benchmark"),
            "llama_benchmark": condition_cis(llama_b, "llama_benchmark"),
        },
        "paired": {
            # Primary strong three-way on shared IDs
            "gemini_vs_qwen_326": paired_compare(gem326, qwen326, "gemini", "qwen"),
            "gemini_vs_gpt_326": paired_compare(gem326, gpt326, "gemini", "gpt"),
            "qwen_vs_gpt_326": paired_compare(qwen326, gpt326, "qwen", "gpt"),
            # Strong vs merged free/llama baselines
            "free_vs_gemini_326": paired_compare(free_326, gem326, "free", "gemini"),
            "free_vs_qwen_326": paired_compare(free_326, qwen326, "free", "qwen"),
            "free_vs_gpt_326": paired_compare(free_326, gpt326, "free", "gpt"),
            "llama_vs_gemini_326": paired_compare(llama_326, gem326, "llama", "gemini"),
            "llama_vs_qwen_326": paired_compare(llama_326, qwen326, "llama", "qwen"),
            "llama_vs_gpt_326": paired_compare(llama_326, gpt326, "llama", "gpt"),
            # Benchmark-only baselines
            "bench_free_vs_llama": paired_compare(free_b, llama_b, "free", "llama"),
            "bench_free_vs_gemini": paired_compare(
                free_b, slice_source(gem326, bench), "free", "gemini"
            ),
            "bench_llama_vs_gemini": paired_compare(
                llama_b, slice_source(gem326, bench), "llama", "gemini"
            ),
            # Books+internet slice of strong 326 (fair vs foundation n=148)
            "bi_gemini_vs_qwen": paired_compare(
                slice_source(gem326, bi), slice_source(qwen326, bi), "gemini", "qwen"
            ),
            "bi_gemini_vs_gpt": paired_compare(
                slice_source(gem326, bi), slice_source(gpt326, bi), "gemini", "gpt"
            ),
            "bi_qwen_vs_gpt": paired_compare(
                slice_source(qwen326, bi), slice_source(gpt326, bi), "qwen", "gpt"
            ),
        },
    }
    out_326 = OUT / "comparison_tests_326.json"
    out_326.write_text(json.dumps(result_326, indent=2), encoding="utf-8")
    print(f"[ok] → {out_326}")
    for name, blk in result_326["paired"].items():
        node = (blk.get("metrics") or {}).get("node_f1", {})
        w = node.get("wilcoxon") or {}
        n = blk.get("n_shared")
        print(
            f"  {name} (n={n}) node_f1 Δ={w.get('mean_delta')} p={w.get('p')} "
            f"sig={w.get('significant_0.05')}"
        )


if __name__ == "__main__":
    main()
