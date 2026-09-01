#!/usr/bin/env python3
"""
Re-evaluate gold↔pred with semantic fact matching; compare to exact match.

Writes:
  - mining/gold_pred_semantic_comparison.json
  - Reports/ERROR_CATEGORIES_SEMANTIC_REPORT.md
  - Reports/dumps/gold_pred_errors_semantic.txt

Usage::
    python3 analyze_gold_pred_semantic.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from eer import UnifiedDataset, from_dict
from eer.facts import Fact, extract_facts, _match_facts
from eer.semantic_match import match_facts_semantic, THRESH

RESEARCH = Path(__file__).resolve().parents[1]
REPO = RESEARCH.parent
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"
OUT_DIR = RESEARCH / "Experiments" / "eval_methods" / "mining"
OUT_JSON = OUT_DIR / "gold_pred_semantic_comparison.json"
OUT_MD = REPO / "Reports" / "ERROR_CATEGORIES_SEMANTIC_REPORT.md"
OUT_TXT = REPO / "Reports" / "dumps" / "gold_pred_errors_semantic.txt"
OUT_TXT_ROOT = OUT_TXT  # single canonical location

CONDITIONS = [
    ("free_148", "openai_gpt-oss-20b-free", "all_ready", ("books", "internet")),
    ("gemini_326", "google_gemini-3-flash-preview", "all_ready_326", ("books", "internet", "benchmark")),
    ("qwen_326", "qwen_qwen3.7-plus", "all_ready_326", ("books", "internet", "benchmark")),
    ("gpt_326", "openai_gpt-5.3-chat", "all_ready_326", ("books", "internet", "benchmark")),
]

Canon = Tuple[str, Tuple[str, ...]]
KIND_ORDER = [
    "entity", "attribute", "key", "relationship", "cardinality", "participation",
    "isa", "isa_disjoint", "isa_total", "weak", "weak_relationship", "attribute_role",
]


def _fmt_fact(kind: str, payload: Tuple[str, ...]) -> str:
    if kind == "entity":
        return f"entity: {payload[0]}"
    if kind == "attribute":
        return f"attribute: {payload[0]}.{payload[1]}"
    if kind == "key":
        return f"key: {payload[0]}.{payload[1]}"
    if kind == "attribute_role":
        return f"attribute_role: {payload[0]}.{payload[1]}={payload[2]}"
    if kind == "relationship":
        return f"relationship: {payload[0]} ({' — '.join(payload[1:])})"
    if kind == "cardinality":
        return f"cardinality: {payload[0]} / {payload[1]} = {payload[2]}"
    if kind == "participation":
        return f"participation: {payload[0]} / {payload[1]} = {payload[2]}"
    if kind == "isa":
        return f"isa: {payload[1]} ISA {payload[0]}"
    if kind == "weak":
        return f"weak_entity: {payload[0]}"
    if kind == "weak_relationship":
        return f"weak_relationship: {payload[0]}"
    return f"{kind}: {'.'.join(payload)}"


def _disp(canon: Canon, fmap: Dict[Canon, Fact]) -> str:
    f = fmap.get(canon)
    return _fmt_fact(f.kind, f.payload) if f else _fmt_fact(canon[0], canon[1])


def _count_kinds(canons: Set[Canon]) -> Counter:
    return Counter(c[0] for c in canons)


def analyze_condition(
    label: str,
    model_slug: str,
    subdir: str,
    sources: Tuple[str, ...],
    dataset: UnifiedDataset,
    txt_out,
) -> Dict[str, Any]:
    pipe_dir = PIPE_ROOT / model_slug / subdir
    records = [r for r in dataset.records if r.source in sources]

    exact_miss = Counter()
    exact_extra = Counter()
    sem_miss = Counter()
    sem_extra = Counter()
    soft_by_reason = Counter()
    soft_by_kind = Counter()

    sum_exact = {
        "gold": 0, "pred": 0, "matched": 0, "missing": 0, "extra": 0,
        "p": 0.0, "r": 0.0, "f1": 0.0,
    }
    sum_sem = {
        "matched": 0, "soft": 0, "exact_part": 0, "missing": 0, "extra": 0,
        "p": 0.0, "r": 0.0, "f1": 0.0,
    }
    n_ok = 0
    recovered_examples: List[str] = []

    txt_out.write(f"\n{'=' * 72}\n")
    txt_out.write(f"CONDITION: {label}  |  pipes: {model_slug}/{subdir}\n")
    txt_out.write(f"{'=' * 72}\n")

    for rec in records:
        ppath = pipe_dir / rec.id / "pipeline.json"
        if not ppath.exists():
            continue
        try:
            data = json.loads(ppath.read_text(encoding="utf-8"))
            pred = from_dict(data["canonical"])
            gold = rec.to_graph()
        except Exception as exc:
            txt_out.write(f"\n--- {rec.id}  SKIP ({exc}) ---\n")
            continue

        g_facts = extract_facts(gold)
        p_facts = extract_facts(pred)
        g_map = {f.canonical(): f for f in g_facts}
        p_map = {f.canonical(): f for f in p_facts}

        exact_m, exact_missed, exact_extras = _match_facts(p_facts, g_facts)
        sem = match_facts_semantic(p_facts, g_facts)

        n_ok += 1
        n_g, n_p = len(g_facts), len(p_facts)
        e_p = len(exact_m) / n_p if n_p else 0.0
        e_r = len(exact_m) / n_g if n_g else 0.0
        e_f = 2 * e_p * e_r / (e_p + e_r) if (e_p + e_r) else 0.0
        s_p = sem.n_matched / n_p if n_p else 0.0
        s_r = sem.n_matched / n_g if n_g else 0.0
        s_f = 2 * s_p * s_r / (s_p + s_r) if (s_p + s_r) else 0.0

        sum_exact["gold"] += n_g
        sum_exact["pred"] += n_p
        sum_exact["matched"] += len(exact_m)
        sum_exact["missing"] += len(exact_missed)
        sum_exact["extra"] += len(exact_extras)
        sum_exact["p"] += e_p
        sum_exact["r"] += e_r
        sum_exact["f1"] += e_f

        sum_sem["matched"] += sem.n_matched
        sum_sem["soft"] += sem.n_soft
        sum_sem["exact_part"] += sem.n_exact
        sum_sem["missing"] += len(sem.missed)
        sum_sem["extra"] += len(sem.extras)
        sum_sem["p"] += s_p
        sum_sem["r"] += s_r
        sum_sem["f1"] += s_f

        for c in exact_missed:
            exact_miss[c[0]] += 1
        for c in exact_extras:
            exact_extra[c[0]] += 1
        for c in sem.missed:
            sem_miss[c[0]] += 1
        for c in sem.extras:
            sem_extra[c[0]] += 1
        for gc, pc, sc, reason in sem.soft_matched:
            soft_by_reason[reason] += 1
            soft_by_kind[gc[0]] += 1
            if len(recovered_examples) < 40:
                recovered_examples.append(
                    f"{rec.id}: {_disp(gc, g_map)}  ↔  {_disp(pc, p_map)}  "
                    f"(score={sc}, {reason})"
                )

        # TXT: remaining errors after semantic + recovered soft matches
        if sem.soft_matched or sem.missed or sem.extras:
            txt_out.write(f"\n--- {rec.id}  (source={rec.source}) ---\n")
            txt_out.write(
                f"exact: matched={len(exact_m)} miss={len(exact_missed)} extra={len(exact_extras)}  "
                f"F1={e_f:.3f}\n"
            )
            txt_out.write(
                f"semantic: matched={sem.n_matched} (exact={sem.n_exact}+soft={sem.n_soft}) "
                f"miss={len(sem.missed)} extra={len(sem.extras)}  F1={s_f:.3f}\n"
            )
            if sem.soft_matched:
                txt_out.write("SEMANTIC_MATCH (recovered vs exact):\n")
                for gc, pc, sc, reason in sorted(
                    sem.soft_matched, key=lambda t: (-t[2], t[0])
                ):
                    txt_out.write(
                        f"  MATCH  {_disp(gc, g_map)}  ↔  {_disp(pc, p_map)}  "
                        f"[{sc:.2f} {reason}]\n"
                    )
            # remaining missing/extra by kind
            miss_by: Dict[str, List[Canon]] = defaultdict(list)
            extra_by: Dict[str, List[Canon]] = defaultdict(list)
            for c in sem.missed:
                miss_by[c[0]].append(c)
            for c in sem.extras:
                extra_by[c[0]].append(c)
            kinds = sorted(
                set(miss_by) | set(extra_by),
                key=lambda k: KIND_ORDER.index(k) if k in KIND_ORDER else 99,
            )
            for kind in kinds:
                for c in sorted(miss_by.get(kind, []), key=lambda x: x[1]):
                    txt_out.write(f"MISSING  {_disp(c, g_map)}\n")
                for c in sorted(extra_by.get(kind, []), key=lambda x: x[1]):
                    txt_out.write(f"EXTRA    {_disp(c, p_map)}\n")

    def _micro_prf(matched: int, gold: int, pred: int) -> Dict[str, float]:
        p = matched / pred if pred else 0.0
        r = matched / gold if gold else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    exact_micro = _micro_prf(sum_exact["matched"], sum_exact["gold"], sum_exact["pred"])
    sem_micro = _micro_prf(sum_sem["matched"], sum_exact["gold"], sum_exact["pred"])

    def _share(counter: Counter, total: int) -> Dict[str, float]:
        return {k: round(v / total, 4) for k, v in counter.most_common()} if total else {}

    err_exact = sum_exact["missing"] + sum_exact["extra"]
    err_sem = sum_sem["missing"] + sum_sem["extra"]

    # category share for remaining semantic errors
    all_sem_err: Counter = Counter()
    for k, v in sem_miss.items():
        all_sem_err[f"missing_{k}"] += v
    for k, v in sem_extra.items():
        all_sem_err[f"extra_{k}"] += v

    all_exact_err: Counter = Counter()
    for k, v in exact_miss.items():
        all_exact_err[f"missing_{k}"] += v
    for k, v in exact_extra.items():
        all_exact_err[f"extra_{k}"] += v

    txt_out.write(f"\n[{label}] records={n_ok} soft_matches={sum_sem['soft']}\n")

    return {
        "label": label,
        "model_slug": model_slug,
        "n_ok": n_ok,
        "thresholds": THRESH,
        "exact": {
            "micro": exact_micro,
            "macro_mean_f1": round(sum_exact["f1"] / n_ok, 4) if n_ok else 0.0,
            "macro_mean_p": round(sum_exact["p"] / n_ok, 4) if n_ok else 0.0,
            "macro_mean_r": round(sum_exact["r"] / n_ok, 4) if n_ok else 0.0,
            "totals": {
                "gold_facts": sum_exact["gold"],
                "pred_facts": sum_exact["pred"],
                "matched": sum_exact["matched"],
                "missing": sum_exact["missing"],
                "extra": sum_exact["extra"],
                "error_facts": err_exact,
            },
            "missing_by_kind": dict(exact_miss.most_common()),
            "extra_by_kind": dict(exact_extra.most_common()),
            "top_error_categories": [
                (k, round(v / err_exact, 4)) for k, v in all_exact_err.most_common(10)
            ] if err_exact else [],
        },
        "semantic": {
            "micro": sem_micro,
            "macro_mean_f1": round(sum_sem["f1"] / n_ok, 4) if n_ok else 0.0,
            "macro_mean_p": round(sum_sem["p"] / n_ok, 4) if n_ok else 0.0,
            "macro_mean_r": round(sum_sem["r"] / n_ok, 4) if n_ok else 0.0,
            "totals": {
                "matched": sum_sem["matched"],
                "exact_part": sum_sem["exact_part"],
                "soft_part": sum_sem["soft"],
                "missing": sum_sem["missing"],
                "extra": sum_sem["extra"],
                "error_facts": err_sem,
            },
            "soft_by_kind": dict(soft_by_kind.most_common()),
            "soft_by_reason": dict(soft_by_reason.most_common()),
            "missing_by_kind": dict(sem_miss.most_common()),
            "extra_by_kind": dict(sem_extra.most_common()),
            "top_error_categories": [
                (k, round(v / err_sem, 4)) for k, v in all_sem_err.most_common(10)
            ] if err_sem else [],
        },
        "delta": {
            "f1_micro": round(sem_micro["f1"] - exact_micro["f1"], 4),
            "f1_macro": round(
                (sum_sem["f1"] / n_ok if n_ok else 0) - (sum_exact["f1"] / n_ok if n_ok else 0),
                4,
            ),
            "errors_removed": err_exact - err_sem,
            "error_reduction_pct": round(
                (err_exact - err_sem) / err_exact, 4
            ) if err_exact else 0.0,
            "soft_matches": sum_sem["soft"],
        },
        "recovered_examples": recovered_examples[:25],
    }


def write_markdown(payload: Dict[str, Any]) -> None:
    lines: List[str] = []
    lines.append("# Gold vs Predicted — Exact vs Semantic Matching")
    lines.append("")
    lines.append(
        "Exact match uses canonicalized string equality (case/underscore). "
        "**Semantic** match additionally pairs remaining same-kind facts via "
        "label similarity (token overlap, edit ratio, acronyms like "
        "`SSN`↔`social_security_number`), entity alignment, and cardinality "
        f"normalization (`one`↔`1`, `many`↔`N`). Thresholds: `{THRESH}`."
    )
    lines.append("")
    lines.append(
        f"Artifacts: `{OUT_JSON.relative_to(RESEARCH)}`, "
        f"`{OUT_TXT.relative_to(RESEARCH)}`, "
        f"repo-root `gold_pred_errors_semantic.txt`."
    )
    lines.append("")
    lines.append("## Headline comparison")
    lines.append("")
    lines.append(
        "| Condition | n | Exact F1 (micro) | Semantic F1 | Δ F1 | "
        "Soft matches | Errors removed | Error ↓ |"
    )
    lines.append(
        "|-----------|--:|-----------------:|------------:|-----:|"
        "-------------:|---------------:|--------:|"
    )
    for label, blk in payload["conditions"].items():
        lines.append(
            f"| {label} | {blk['n_ok']} | {blk['exact']['micro']['f1']:.3f} | "
            f"**{blk['semantic']['micro']['f1']:.3f}** | "
            f"+{blk['delta']['f1_micro']:.3f} | {blk['delta']['soft_matches']} | "
            f"{blk['delta']['errors_removed']} | "
            f"{blk['delta']['error_reduction_pct']:.1%} |"
        )
    lines.append("")

    for label, blk in payload["conditions"].items():
        lines.append(f"## {label}")
        lines.append("")
        ex, sm = blk["exact"], blk["semantic"]
        lines.append(
            f"n=**{blk['n_ok']}**. Exact micro P/R/F1 = "
            f"{ex['micro']['precision']:.3f} / {ex['micro']['recall']:.3f} / "
            f"**{ex['micro']['f1']:.3f}**. Semantic = "
            f"{sm['micro']['precision']:.3f} / {sm['micro']['recall']:.3f} / "
            f"**{sm['micro']['f1']:.3f}** "
            f"(+{blk['delta']['f1_micro']:.3f}). "
            f"Macro-mean F1 exact→sem: {ex['macro_mean_f1']:.3f}→{sm['macro_mean_f1']:.3f}."
        )
        lines.append("")
        lines.append(
            f"Soft recoveries: **{sm['totals']['soft_part']}** "
            f"(by kind: `{sm['soft_by_kind']}`)."
        )
        lines.append("")
        lines.append("### Soft match reasons")
        lines.append("")
        lines.append("| Reason | Count |")
        lines.append("|--------|------:|")
        for reason, n in sm["soft_by_reason"].items():
            lines.append(f"| `{reason}` | {n} |")
        lines.append("")
        lines.append("### Top remaining error categories (after semantic)")
        lines.append("")
        lines.append("| Rank | Category | Share |")
        lines.append("|-----:|----------|------:|")
        for i, (cat, share) in enumerate(sm["top_error_categories"][:10], 1):
            lines.append(f"| {i} | `{cat}` | {share:.1%} |")
        lines.append("")
        lines.append("### Exact vs semantic missing/extra by kind")
        lines.append("")
        lines.append(
            "| Kind | Exact miss | Exact extra | Sem miss | Sem extra | Soft recovered |"
        )
        lines.append(
            "|------|-----------:|------------:|---------:|----------:|---------------:|"
        )
        kinds = sorted(
            set(ex["missing_by_kind"])
            | set(ex["extra_by_kind"])
            | set(sm["missing_by_kind"])
            | set(sm["extra_by_kind"])
            | set(sm["soft_by_kind"]),
            key=lambda k: KIND_ORDER.index(k) if k in KIND_ORDER else 99,
        )
        for k in kinds:
            lines.append(
                f"| `{k}` | {ex['missing_by_kind'].get(k, 0)} | "
                f"{ex['extra_by_kind'].get(k, 0)} | "
                f"{sm['missing_by_kind'].get(k, 0)} | "
                f"{sm['extra_by_kind'].get(k, 0)} | "
                f"{sm['soft_by_kind'].get(k, 0)} |"
            )
        lines.append("")
        if blk.get("recovered_examples"):
            lines.append("### Example semantic recoveries")
            lines.append("")
            for ex_line in blk["recovered_examples"][:12]:
                lines.append(f"- `{ex_line}`")
            lines.append("")

    lines.append("## Reading")
    lines.append("")
    lines.append(payload.get("reading", ""))
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    dataset = UnifiedDataset.load()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conditions: Dict[str, Any] = {}

    with OUT_TXT.open("w", encoding="utf-8") as txt:
        txt.write("Gold vs predicted EER — errors AFTER semantic matching\n")
        txt.write("SEMANTIC_MATCH = pairs recovered vs exact string match\n")
        txt.write("MISSING / EXTRA = still unmatched after semantic scoring\n")
        txt.write(f"Thresholds: {THRESH}\n")
        txt.write(
            "Similarity = max(edit ratio, token Jaccard, acronym, containment).\n"
        )
        txt.write("Cardinality: one↔1, many↔N, etc.\n")

        for label, slug, sub, sources in CONDITIONS:
            print(f"[*] {label} …", flush=True)
            conditions[label] = analyze_condition(
                label, slug, sub, sources, dataset, txt
            )
            d = conditions[label]["delta"]
            print(
                f"    exact_f1={conditions[label]['exact']['micro']['f1']:.3f} "
                f"sem_f1={conditions[label]['semantic']['micro']['f1']:.3f} "
                f"Δ=+{d['f1_micro']:.3f} soft={d['soft_matches']} "
                f"err↓={d['error_reduction_pct']:.1%}",
                flush=True,
            )

    # Auto reading
    gem = conditions.get("gemini_326") or next(iter(conditions.values()))
    reading = (
        f"Semantic matching recovers many rename-style diffs "
        f"(+{gem['delta']['soft_matches']} soft pairs on {gem['label']}; "
        f"micro F1 {gem['exact']['micro']['f1']:.3f}→{gem['semantic']['micro']['f1']:.3f}, "
        f"error facts ↓{gem['delta']['error_reduction_pct']:.0%}). "
        "Remaining errors are mostly true omissions/hallucinations "
        "(attributes and constraints without a near-name counterpart), "
        "not spelling variants. Soft recoveries concentrate in "
        f"`{gem['semantic']['soft_by_kind']}`."
    )

    payload = {
        "note": "Exact vs semantic fact matching comparison across extract conditions.",
        "thresholds": THRESH,
        "conditions": conditions,
        "reading": reading,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(payload)

    print(f"[ok] → {OUT_JSON}")
    print(f"[ok] → {OUT_MD}")
    print(f"[ok] → {OUT_TXT} ({OUT_TXT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
