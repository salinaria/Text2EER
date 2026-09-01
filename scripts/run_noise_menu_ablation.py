#!/usr/bin/env python3
"""
Noise-menu ablation: single-factor register transforms with soft-coverage gate.

Usage::
    # GPT pilot (n=12 × T1–T6) — already done
    python3 run_noise_menu_ablation.py --phase all --pilot --model gpt

    # Confirm: GPT hard cohort n=37 × T2/T4/T5
    python3 run_noise_menu_ablation.py --phase all --full-gpt --model gpt \\
        --conditions T2_distribution T4_vocab T5_reordering --tag confirm_gpt37

    # Cross-model on pilot n=12 (reuse ablation texts)
    python3 run_noise_menu_ablation.py --phase extract,eval,compare --pilot --model llama \\
        --conditions T2_distribution T4_vocab T5_reordering --tag cross_llama12
    python3 run_noise_menu_ablation.py --phase extract,eval,compare --pilot --model gemini \\
        --conditions T2_distribution T4_vocab T5_reordering --tag cross_gemini12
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
from eer.eval_methods.triple_extraction import score_triple_extraction
from eer.extractor import save_extractor_output
from eer.facts import extract_facts, _match_facts
from eer.human_paraphrase import NOISE_TRANSFORMS, generate_human_paraphrase
from eer.pipeline import run_full_pipeline
from eer.semantic_match import match_facts_semantic

load_dotenv()
os.environ.setdefault("LLM_BACKEND", "openrouter")

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT_ROOT = EVAL / "noise_menu_ablation"
COHORTS = EVAL / "tech_vs_human_paraphrase_v1" / "cohorts.json"
TEXT_ROOT = RESEARCH / "Dataset" / "texts" / "human_ablation"
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"

MODELS: Dict[str, Dict[str, str]] = {
    "gpt": {
        "model": "openai/gpt-5.5",
        "slug": "openai_gpt-5.3-chat",
        "tech_pipe": "openai_gpt-5.3-chat/all_ready_326",
    },
    "gemini": {
        "model": "google/gemini-3-flash-preview",
        "slug": "google_gemini-3-flash-preview",
        "tech_pipe": "google_gemini-3-flash-preview/all_ready_326",
    },
    "llama": {
        "model": "meta-llama/llama-3.1-8b-instruct",
        "slug": "meta-llama_llama-3.1-8b-instruct",
        "tech_pipe": "meta-llama_llama-3.1-8b-instruct/all_ready",
    },
}

# Condition → noise keys (T0 = technical baseline, no generation)
CONDITIONS: Dict[str, List[str]] = {
    "T1_indirection": ["indirection"],
    "T2_distribution": ["distribution"],
    "T3_implicitness": ["implicitness"],
    "T4_vocab": ["nontechnical_vocab"],
    "T5_reordering": ["reordering"],
    "T6_all": list(NOISE_TRANSFORMS.keys()),
}

CORE_METRICS = [
    ("decomposed_scoring", "node_f1"),
    ("decomposed_scoring", "edge_f1"),
    ("declarative_procedural", "procedural.procedural_accuracy"),
    ("execution_match", "execution_score"),
]

# Mutable run context set in main()
MODEL = MODELS["gpt"]["model"]
MODEL_SLUG = MODELS["gpt"]["slug"]
TECH_PIPE = PIPE_ROOT / MODELS["gpt"]["tech_pipe"]
OUT = OUT_ROOT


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
    return None


def pilot_ids() -> List[str]:
    """4 books + 8 internet from GPT hard cohort (deterministic sort)."""
    data = json.loads(COHORTS.read_text(encoding="utf-8"))
    gpt = data["cohorts"]["gpt"]["ids"]
    books = sorted(i for i in gpt if i.startswith("books-"))[:4]
    internet = sorted(i for i in gpt if i.startswith("internet-"))[:8]
    return books + internet


def full_gpt_ids() -> List[str]:
    data = json.loads(COHORTS.read_text(encoding="utf-8"))
    return list(data["cohorts"]["gpt"]["ids"])


def text_path(cond: str, rid: str) -> Path:
    return TEXT_ROOT / cond / f"{rid}.txt"


def pipe_dir(cond: str) -> Path:
    return PIPE_ROOT / MODEL_SLUG / f"noise_ablation_{cond}"


def has_pipe(cond: str, rid: str) -> bool:
    p = pipe_dir(cond) / rid / "pipeline.json"
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(d.get("extractor_model")) and bool(d.get("canonical"))


def phase_generate(records, ids: List[str], conditions: Sequence[str], force: bool) -> None:
    """Generate soft-gated single-factor (or all) human texts."""
    idset = set(ids)
    subset = [r for r in records if r.id in idset]
    OUT.mkdir(parents=True, exist_ok=True)
    meta: List[dict] = []
    meta_path = OUT / "texts_meta.json"
    if meta_path.exists() and not force:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = []
    print(f"[generate] n_ids={len(subset)} conditions={list(conditions)}", flush=True)
    for cond in conditions:
        keys = CONDITIONS[cond]
        dest = TEXT_ROOT / cond
        dest.mkdir(parents=True, exist_ok=True)
        for i, rec in enumerate(subset, 1):
            out_txt = text_path(cond, rec.id)
            if out_txt.exists() and not force:
                print(f"  [{cond}] [{i}/{len(subset)}] {rec.id} SKIP", flush=True)
                meta.append({"id": rec.id, "condition": cond, "skipped": True})
                continue
            tech = rec.load_text(variant="technical") or ""
            if not tech.strip():
                meta.append({"id": rec.id, "condition": cond, "ok": False, "error": "no tech"})
                continue
            print(
                f"  [{cond}] [{i}/{len(subset)}] {rec.id} keys={keys}...",
                flush=True,
            )
            t0 = time.time()
            try:
                os.environ.setdefault("OPENROUTER_USE_CHEAP_TEXT", "1")
                result = generate_human_paraphrase(
                    rec.to_graph(),
                    tech,
                    rec.id,
                    noise_keys=keys,
                    generation=f"noise_ablation_v1:{cond}",
                    max_attempts=3,
                )
                out_txt.write_text(result.text + "\n", encoding="utf-8")
                row = {
                    "id": rec.id,
                    "condition": cond,
                    "ok": True,
                    "elapsed_s": round(time.time() - t0, 1),
                    **{k: v for k, v in result.to_dict().items() if k != "text"},
                    "n_words": len(result.text.split()),
                }
                meta.append(row)
                status = "PASS" if result.accepted else "best_effort"
                print(
                    f"    → {status} soft={result.human_soft_recall:.3f} "
                    f"(tech={result.tech_soft_recall:.3f}) {row['elapsed_s']}s",
                    flush=True,
                )
            except Exception as exc:
                meta.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "ok": False,
                        "error": str(exc)[:400],
                    }
                )
                print(f"    → FAIL {exc}", flush=True)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (OUT / "run_ids.json").write_text(
        json.dumps(
            {
                "ids": ids,
                "conditions": list(conditions),
                "model": MODEL,
                "tag": OUT.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def phase_extract(records, ids: List[str], conditions: Sequence[str], force: bool) -> None:
    """Extract diagrams from ablation texts with the selected model."""
    idset = set(ids)
    subset = [r for r in records if r.id in idset]
    results: List[dict] = []
    print(f"[extract] model={MODEL} n={len(subset)}×{len(conditions)}", flush=True)
    for cond in conditions:
        out = pipe_dir(cond)
        out.mkdir(parents=True, exist_ok=True)
        for i, rec in enumerate(subset, 1):
            if has_pipe(cond, rec.id) and not force:
                print(f"  [{cond}] [{i}/{len(subset)}] {rec.id} SKIP", flush=True)
                results.append({"id": rec.id, "condition": cond, "ok": True, "skipped": True})
                continue
            tp = text_path(cond, rec.id)
            if not tp.exists():
                results.append(
                    {"id": rec.id, "condition": cond, "ok": False, "error": "no text"}
                )
                print(f"  [{cond}] [{i}/{len(subset)}] {rec.id} FAIL no text", flush=True)
                continue
            text = tp.read_text(encoding="utf-8")
            print(f"  [{cond}] [{i}/{len(subset)}] {rec.id}...", flush=True)
            t0 = time.time()
            try:
                full = run_full_pipeline(text, model=MODEL)
                d = out / rec.id
                d.mkdir(parents=True, exist_ok=True)
                (d / "pipeline.json").write_text(
                    json.dumps(full.to_dict(), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                save_extractor_output(full.extractor, str(d / "extractor_raw.json"))
                results.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "ok": True,
                        "elapsed_s": round(time.time() - t0, 1),
                    }
                )
                print(f"    → ok {results[-1]['elapsed_s']}s", flush=True)
            except Exception as exc:
                results.append(
                    {
                        "id": rec.id,
                        "condition": cond,
                        "ok": False,
                        "error": str(exc)[:400],
                    }
                )
                print(f"    → FAIL {exc}", flush=True)
            (OUT / "extract_summary.json").write_text(
                json.dumps({"model": MODEL, "results": results}, indent=2),
                encoding="utf-8",
            )


def _fact_scores(gold, pred) -> Dict[str, float]:
    g = extract_facts(gold)
    p = extract_facts(pred)
    exact_m, _, _ = _match_facts(p, g)
    sem = match_facts_semantic(p, g)
    n_g, n_p = len(g), len(p)
    ep = len(exact_m) / n_p if n_p else 0.0
    er = len(exact_m) / n_g if n_g else 0.0
    ef = (2 * ep * er / (ep + er)) if (ep + er) else 0.0
    sp = sem.n_matched / n_p if n_p else 0.0
    sr = sem.n_matched / n_g if n_g else 0.0
    sf = (2 * sp * sr / (sp + sr)) if (sp + sr) else 0.0
    return {
        "exact_f1": round(ef, 4),
        "soft_f1": round(sf, 4),
        "exact_matched": len(exact_m),
        "soft_matched": sem.n_matched,
    }


def phase_eval(records, ids: List[str], conditions: Sequence[str]) -> None:
    """Offline suite + exact/soft fact F1 for each condition."""
    idset = set(ids)
    subset = [r for r in records if r.id in idset]
    print(f"[eval] n={len(subset)} conditions={list(conditions)}+T0_tech", flush=True)
    print(f"    tech_pipe={TECH_PIPE}", flush=True)
    tech_rows: List[dict] = []
    for i, rec in enumerate(subset, 1):
        gold = rec.to_graph()
        tech_p = TECH_PIPE / rec.id / "pipeline.json"
        if tech_p.exists():
            pred = from_dict(json.loads(tech_p.read_text(encoding="utf-8"))["canonical"])
            tech_text = rec.load_text(variant="technical") or ""
            ctx = EvalContext(
                gold=gold,
                text=tech_text,
                predicted=pred,
                reconstructions=[],
                use_llm=False,
                use_nli=False,
            )
            methods = run_all_methods(ctx, methods=DEFAULT_METHODS)
            soft_txt = score_triple_extraction(gold, tech_text, mode="soft")
            tech_rows.append(
                {
                    "id": rec.id,
                    "condition": "T0_tech",
                    "methods": methods,
                    "fact": _fact_scores(gold, pred),
                    "text_soft_recall": float(
                        soft_txt.get("core_triple_recall_soft") or 0.0
                    ),
                    "text_literal_recall": float(soft_txt.get("core_triple_recall") or 0.0),
                }
            )
        print(f"  [T0_tech] [{i}/{len(subset)}] {rec.id}", flush=True)

    (OUT / "T0_tech").mkdir(parents=True, exist_ok=True)
    (OUT / "T0_tech" / "per_record.json").write_text(
        json.dumps(tech_rows, indent=2), encoding="utf-8"
    )

    for cond in conditions:
        rows: List[dict] = []
        for i, rec in enumerate(subset, 1):
            if not has_pipe(cond, rec.id):
                print(f"  [{cond}] [{i}/{len(subset)}] SKIP no pipe {rec.id}", flush=True)
                continue
            data = json.loads(
                (pipe_dir(cond) / rec.id / "pipeline.json").read_text(encoding="utf-8")
            )
            pred = from_dict(data["canonical"])
            text = text_path(cond, rec.id).read_text(encoding="utf-8")
            print(f"  [{cond}] [{i}/{len(subset)}] eval {rec.id}", flush=True)
            gold = rec.to_graph()
            ctx = EvalContext(
                gold=gold,
                text=text,
                predicted=pred,
                reconstructions=[],
                use_llm=False,
                use_nli=False,
            )
            methods = run_all_methods(ctx, methods=DEFAULT_METHODS)
            soft_txt = score_triple_extraction(gold, text, mode="soft")
            rows.append(
                {
                    "id": rec.id,
                    "condition": cond,
                    "methods": methods,
                    "fact": _fact_scores(gold, pred),
                    "text_soft_recall": float(
                        soft_txt.get("core_triple_recall_soft") or 0.0
                    ),
                    "text_literal_recall": float(soft_txt.get("core_triple_recall") or 0.0),
                }
            )
            (OUT / cond).mkdir(parents=True, exist_ok=True)
            (OUT / cond / "per_record.json").write_text(
                json.dumps(rows, indent=2), encoding="utf-8"
            )
        print(f"[eval] {cond} n={len(rows)}", flush=True)


def phase_compare(ids: List[str], conditions: Sequence[str]) -> None:
    """Δ = condition − T0_tech on shared IDs."""
    tech = {
        r["id"]: r
        for r in json.loads((OUT / "T0_tech" / "per_record.json").read_text(encoding="utf-8"))
    }
    summary: Dict[str, Any] = {
        "model": MODEL,
        "model_slug": MODEL_SLUG,
        "n_ids": len(ids),
        "ids": ids,
        "tag": OUT.name if OUT != OUT_ROOT else "root",
        "conditions": {},
        "ranking_by_abs_delta_node": [],
        "mechanism_note": (
            "If multiple unrelated transforms converge on similar Δ node while "
            "soft text Δ≈0, damage tracks distance-from-canonical-form, not a "
            "single adversarial pattern. T5_reordering is the negative control "
            "(position only; phrasing untouched)."
        ),
    }

    # Prefer run-local texts_meta; fall back to pilot root meta for gate stats
    meta_all: List[dict] = []
    for candidate in (OUT / "texts_meta.json", OUT_ROOT / "texts_meta.json"):
        if candidate.exists():
            try:
                meta_all.extend(json.loads(candidate.read_text(encoding="utf-8")))
            except Exception:
                pass

    for cond in conditions:
        path = OUT / cond / "per_record.json"
        if not path.exists():
            continue
        human = {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
        pairs = []
        for rid in ids:
            t, h = tech.get(rid), human.get(rid)
            if not t or not h:
                continue
            deltas = {}
            for method, key in CORE_METRICS:
                tv = get_metric(t.get("methods") or {}, method, key)
                hv = get_metric(h.get("methods") or {}, method, key)
                if tv is None or hv is None:
                    continue
                label = f"{method}.{key}"
                deltas[label] = {
                    "tech": round(tv, 4),
                    "cond": round(hv, 4),
                    "delta": round(hv - tv, 4),
                }
            deltas["fact.exact_f1"] = {
                "tech": t["fact"]["exact_f1"],
                "cond": h["fact"]["exact_f1"],
                "delta": round(h["fact"]["exact_f1"] - t["fact"]["exact_f1"], 4),
            }
            deltas["fact.soft_f1"] = {
                "tech": t["fact"]["soft_f1"],
                "cond": h["fact"]["soft_f1"],
                "delta": round(h["fact"]["soft_f1"] - t["fact"]["soft_f1"], 4),
            }
            deltas["text_soft_recall"] = {
                "tech": round(t["text_soft_recall"], 4),
                "cond": round(h["text_soft_recall"], 4),
                "delta": round(h["text_soft_recall"] - t["text_soft_recall"], 4),
            }
            pairs.append({"id": rid, "deltas": deltas})

        overall: Dict[str, Any] = {"n_paired": len(pairs)}
        keys = [
            "decomposed_scoring.node_f1",
            "decomposed_scoring.edge_f1",
            "declarative_procedural.procedural.procedural_accuracy",
            "execution_match.execution_score",
            "fact.exact_f1",
            "fact.soft_f1",
            "text_soft_recall",
        ]
        for label in keys:
            vals = [p["deltas"][label] for p in pairs if label in p["deltas"]]
            if not vals:
                continue
            overall[label] = {
                "tech_mean": round(sum(v["tech"] for v in vals) / len(vals), 4),
                "cond_mean": round(sum(v["cond"] for v in vals) / len(vals), 4),
                "mean_delta": round(sum(v["delta"] for v in vals) / len(vals), 4),
                "n": len(vals),
            }
        meta = [
            m
            for m in meta_all
            if m.get("condition") == cond and m.get("ok") and m.get("id") in set(ids)
        ]
        # Deduplicate by id (later write wins)
        by_id = {m["id"]: m for m in meta}
        meta = list(by_id.values())
        n_pass = sum(1 for m in meta if m.get("accepted"))
        overall["gate_pass"] = n_pass
        overall["gate_n"] = len(meta)
        overall["gate_pass_rate"] = round(n_pass / len(meta), 4) if meta else None

        summary["conditions"][cond] = {"overall": overall, "pairs": pairs}
        node_d = (overall.get("decomposed_scoring.node_f1") or {}).get("mean_delta")
        print(
            f"[{cond}] n={overall['n_paired']} Δnode={node_d} "
            f"Δedge={(overall.get('decomposed_scoring.edge_f1') or {}).get('mean_delta')} "
            f"Δsoft_fact={(overall.get('fact.soft_f1') or {}).get('mean_delta')} "
            f"gate={overall.get('gate_pass_rate')}",
            flush=True,
        )

    ranking = sorted(
        (
            (
                c,
                abs(
                    (summary["conditions"][c]["overall"].get("decomposed_scoring.node_f1") or {}).get(
                        "mean_delta"
                    )
                    or 0.0
                ),
                (summary["conditions"][c]["overall"].get("decomposed_scoring.node_f1") or {}).get(
                    "mean_delta"
                ),
            )
            for c in summary["conditions"]
        ),
        key=lambda t: -t[1],
    )
    summary["ranking_by_abs_delta_node"] = [
        {"condition": c, "abs_delta_node": round(a, 4), "mean_delta_node": d}
        for c, a, d in ranking
    ]
    (OUT / "compare.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# Noise-menu ablation — {OUT.name}",
        "",
        f"Model: `{MODEL}` · n={len(ids)} · Δ = condition − technical",
        "",
        "**Negative control:** T5_reordering (position only; phrasing untouched).",
        "",
        "| Condition | n | Δ node | Δ edge | Δ proc | Δ exact F1 | Δ soft F1 | Soft text Δ | Gate PASS |",
        "|-----------|--:|-------:|-------:|-------:|-----------:|----------:|------------:|----------:|",
    ]
    for cond in conditions:
        o = summary["conditions"].get(cond, {}).get("overall") or {}
        if not o:
            continue

        def g(k: str) -> str:
            b = o.get(k) or {}
            v = b.get("mean_delta")
            return f"{v:+.3f}" if v is not None else "—"

        gate = o.get("gate_pass_rate")
        gate_s = f"{gate:.0%}" if gate is not None else "—"
        lines.append(
            f"| {cond} | {o.get('n_paired')} | {g('decomposed_scoring.node_f1')} | "
            f"{g('decomposed_scoring.edge_f1')} | "
            f"{g('declarative_procedural.procedural.procedural_accuracy')} | "
            f"{g('fact.exact_f1')} | {g('fact.soft_f1')} | {g('text_soft_recall')} | {gate_s} |"
        )
    lines.append("")
    lines.append("## Ranking by |Δ node|")
    for row in summary["ranking_by_abs_delta_node"]:
        lines.append(
            f"- **{row['condition']}**: Δ node = {row['mean_delta_node']:+.3f}"
        )
    lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] → {OUT / 'compare.json'}", flush=True)
    print((OUT / "summary.md").read_text(encoding="utf-8"), flush=True)


def parse_phases(raw: str) -> List[str]:
    """Accept 'all' or comma-separated phase names."""
    raw = raw.strip()
    if raw == "all":
        return ["generate", "extract", "eval", "compare"]
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    allowed = {"generate", "extract", "eval", "compare"}
    bad = [p for p in parts if p not in allowed]
    if bad:
        raise SystemExit(f"Unknown phases: {bad}")
    return parts


def main() -> None:
    global MODEL, MODEL_SLUG, TECH_PIPE, OUT

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        default="all",
        help="all | generate | extract | eval | compare | comma-list",
    )
    ap.add_argument("--pilot", action="store_true", help="Use 12 stratified GPT hard IDs")
    ap.add_argument("--full-gpt", action="store_true", help="Use full GPT hard cohort n=37")
    ap.add_argument(
        "--model",
        default="gpt",
        choices=list(MODELS),
        help="Extractor model (texts are shared across models)",
    )
    ap.add_argument(
        "--tag",
        default="",
        help="Output subdirectory under noise_menu_ablation/ (default from flags)",
    )
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=list(CONDITIONS.keys()),
        choices=list(CONDITIONS.keys()),
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ids", nargs="*", default=None, help="Override ID list")
    args = ap.parse_args()

    cfg = MODELS[args.model]
    MODEL = cfg["model"]
    MODEL_SLUG = cfg["slug"]
    TECH_PIPE = PIPE_ROOT / cfg["tech_pipe"]

    if args.ids:
        ids = list(args.ids)
        default_tag = f"custom_{args.model}_{len(ids)}"
    elif args.full_gpt:
        ids = full_gpt_ids()
        default_tag = f"confirm_{args.model}{len(ids)}"
    else:
        ids = pilot_ids()
        default_tag = f"pilot_{args.model}{len(ids)}"

    tag = args.tag or default_tag
    OUT = OUT_ROOT / tag
    OUT.mkdir(parents=True, exist_ok=True)

    phases = parse_phases(args.phase)
    print(
        f"[*] model={MODEL} tag={tag} ids={len(ids)} conditions={args.conditions}",
        flush=True,
    )
    print(f"    phases={phases}", flush=True)
    print(f"    out={OUT}", flush=True)
    print(f"    {ids}", flush=True)

    ds = UnifiedDataset.load()
    records = list(ds.records)

    if "generate" in phases:
        phase_generate(records, ids, args.conditions, force=args.force)
    if "extract" in phases:
        phase_extract(records, ids, args.conditions, force=args.force)
    if "eval" in phases:
        phase_eval(records, ids, args.conditions)
    if "compare" in phases:
        phase_compare(ids, args.conditions)


if __name__ == "__main__":
    main()
