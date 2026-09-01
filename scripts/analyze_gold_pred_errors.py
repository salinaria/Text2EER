#!/usr/bin/env python3
"""
Gold vs predicted EER error-category analysis.

For each extract condition, compare gold ↔ pipeline canonical graphs via the
shared fact vocabulary (entity, attribute, relationship, cardinality, isa, …)
and aggregate:

  - missing facts (in gold, not in pred) by kind  → recall failures
  - extra facts   (in pred, not in gold) by kind  → precision / hallucination
  - per-record rates and top error categories

Usage::
    python3 analyze_gold_pred_errors.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from eer import UnifiedDataset, from_dict
from eer.facts import Fact, extract_facts, _match_facts
from eer.ir import BinaryRelationship, ISARelationship

RESEARCH = Path(__file__).resolve().parents[1]
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"
OUT_DIR = RESEARCH / "Experiments" / "eval_methods" / "mining"
OUT_JSON = OUT_DIR / "gold_pred_error_categories.json"
OUT_MD = RESEARCH.parent / "Reports" / "ERROR_CATEGORIES_REPORT.md"

# (label, pipe subdirectory under model slug)
CONDITIONS = [
    ("free_148", "openai_gpt-oss-20b-free", "all_ready", ("books", "internet")),
    ("gemini_326", "google_gemini-3-flash-preview", "all_ready_326", ("books", "internet", "benchmark")),
    ("qwen_326", "qwen_qwen3.7-plus", "all_ready_326", ("books", "internet", "benchmark")),
    ("gpt_326", "openai_gpt-5.3-chat", "all_ready_326", ("books", "internet", "benchmark")),
]

# Human-readable category buckets (fact kinds + derived)
KIND_ORDER = [
    "entity",
    "attribute",
    "key",
    "relationship",
    "cardinality",
    "participation",
    "isa",
    "isa_disjoint",
    "isa_total",
    "weak",
    "weak_relationship",
    "attribute_role",
]


def _canon_set(facts: Set[Fact]) -> Dict[Tuple[str, Tuple[str, ...]], Fact]:
    return {f.canonical(): f for f in facts}


def classify_record(gold, pred) -> Dict[str, Any]:
    """Per-record missing/extra counts by fact kind + graph-level entity/edge sets."""
    g_facts = extract_facts(gold)
    p_facts = extract_facts(pred)
    # _match_facts(pred, gold): missed = gold−pred, extras = pred−gold
    matched, missed, extras = _match_facts(p_facts, g_facts)

    g_map = _canon_set(g_facts)
    p_map = _canon_set(p_facts)

    miss_by: Counter = Counter()
    extra_by: Counter = Counter()
    for c in missed:
        miss_by[c[0]] += 1
    for c in extras:
        extra_by[c[0]] += 1

    # Entity / relationship set views (normalized via facts)
    g_ent = {c for c in g_map if c[0] == "entity"}
    p_ent = {c for c in p_map if c[0] == "entity"}
    g_rel = {c for c in g_map if c[0] == "relationship"}
    p_rel = {c for c in p_map if c[0] == "relationship"}
    g_card = {c for c in g_map if c[0] == "cardinality"}
    p_card = {c for c in p_map if c[0] == "cardinality"}
    g_isa = {c for c in g_map if c[0] == "isa"}
    p_isa = {c for c in p_map if c[0] == "isa"}

    n_gold = len(g_facts)
    n_pred = len(p_facts)
    return {
        "n_gold_facts": n_gold,
        "n_pred_facts": n_pred,
        "n_matched": len(matched),
        "n_missing": len(missed),
        "n_extra": len(extras),
        "missing_by_kind": dict(miss_by),
        "extra_by_kind": dict(extra_by),
        "entity_missing": len(g_ent - p_ent),
        "entity_extra": len(p_ent - g_ent),
        "relationship_missing": len(g_rel - p_rel),
        "relationship_extra": len(p_rel - g_rel),
        "cardinality_missing": len(g_card - p_card),
        "cardinality_extra": len(p_card - g_card),
        "isa_missing": len(g_isa - p_isa),
        "isa_extra": len(p_isa - g_isa),
        "missing_rate": round(len(missed) / n_gold, 4) if n_gold else 0.0,
        "extra_rate": round(len(extras) / n_pred, 4) if n_pred else 0.0,
    }


def analyze_condition(
    label: str,
    model_slug: str,
    subdir: str,
    sources: Tuple[str, ...],
    dataset: UnifiedDataset,
) -> Dict[str, Any]:
    pipe_dir = PIPE_ROOT / model_slug / subdir
    records = [r for r in dataset.records if r.source in sources]
    per_record = []
    miss_tot: Counter = Counter()
    extra_tot: Counter = Counter()
    n_ok = n_skip = 0
    sum_missing = sum_extra = sum_gold = sum_pred = 0

    # Dominant error category per record (by count among missing+extra)
    dominant: Counter = Counter()

    for rec in records:
        ppath = pipe_dir / rec.id / "pipeline.json"
        if not ppath.exists():
            n_skip += 1
            continue
        try:
            data = json.loads(ppath.read_text(encoding="utf-8"))
            pred = from_dict(data["canonical"])
            gold = rec.to_graph()
        except Exception:
            n_skip += 1
            continue

        row = classify_record(gold, pred)
        row["id"] = rec.id
        row["source"] = rec.source
        row["size"] = len(gold.entities) + len(gold.relationships)
        per_record.append(row)
        n_ok += 1

        for k, v in row["missing_by_kind"].items():
            miss_tot[k] += v
        for k, v in row["extra_by_kind"].items():
            extra_tot[k] += v
        sum_missing += row["n_missing"]
        sum_extra += row["n_extra"]
        sum_gold += row["n_gold_facts"]
        sum_pred += row["n_pred_facts"]

        # Dominant category this record
        combined = Counter(row["missing_by_kind"])
        for k, v in row["extra_by_kind"].items():
            combined[k] += v
        if combined:
            top_kind, top_n = combined.most_common(1)[0]
            # Prefer labeling as miss_X vs extra_X by which side had more
            miss_n = row["missing_by_kind"].get(top_kind, 0)
            extra_n = row["extra_by_kind"].get(top_kind, 0)
            tag = f"missing_{top_kind}" if miss_n >= extra_n else f"extra_{top_kind}"
            dominant[tag] += 1

    total_err = sum_missing + sum_extra
    miss_share = {
        k: round(v / sum_missing, 4) if sum_missing else 0.0 for k, v in miss_tot.items()
    }
    extra_share = {
        k: round(v / sum_extra, 4) if sum_extra else 0.0 for k, v in extra_tot.items()
    }
    # Combined share of all error facts
    all_err: Counter = Counter()
    for k, v in miss_tot.items():
        all_err[f"missing_{k}"] += v
    for k, v in extra_tot.items():
        all_err[f"extra_{k}"] += v
    all_share = {
        k: round(v / total_err, 4) if total_err else 0.0 for k, v in all_err.items()
    }

    ranked = sorted(all_share.items(), key=lambda t: -t[1])

    return {
        "label": label,
        "model_slug": model_slug,
        "pipe_dir": str(pipe_dir),
        "n_ok": n_ok,
        "n_skip": n_skip,
        "totals": {
            "gold_facts": sum_gold,
            "pred_facts": sum_pred,
            "matched_approx": sum_gold - sum_missing,  # not exact global matched
            "missing_facts": sum_missing,
            "extra_facts": sum_extra,
            "missing_rate_vs_gold": round(sum_missing / sum_gold, 4) if sum_gold else 0.0,
            "extra_rate_vs_pred": round(sum_extra / sum_pred, 4) if sum_pred else 0.0,
        },
        "missing_by_kind_counts": dict(miss_tot.most_common()),
        "extra_by_kind_counts": dict(extra_tot.most_common()),
        "missing_by_kind_share": dict(sorted(miss_share.items(), key=lambda t: -t[1])),
        "extra_by_kind_share": dict(sorted(extra_share.items(), key=lambda t: -t[1])),
        "error_category_share": dict(ranked),
        "top_error_categories": ranked[:12],
        "dominant_category_per_record": dict(dominant.most_common()),
        "mean_per_record": {
            "missing_facts": round(sum_missing / n_ok, 2) if n_ok else 0.0,
            "extra_facts": round(sum_extra / n_ok, 2) if n_ok else 0.0,
            "entity_missing": round(sum(r["entity_missing"] for r in per_record) / n_ok, 2) if n_ok else 0.0,
            "entity_extra": round(sum(r["entity_extra"] for r in per_record) / n_ok, 2) if n_ok else 0.0,
            "relationship_missing": round(sum(r["relationship_missing"] for r in per_record) / n_ok, 2) if n_ok else 0.0,
            "relationship_extra": round(sum(r["relationship_extra"] for r in per_record) / n_ok, 2) if n_ok else 0.0,
            "cardinality_missing": round(sum(r["cardinality_missing"] for r in per_record) / n_ok, 2) if n_ok else 0.0,
            "isa_missing": round(sum(r["isa_missing"] for r in per_record) / n_ok, 2) if n_ok else 0.0,
        },
        # Keep per-record compact for mining (optional large); store summary only ids of worst
        "worst_records_by_missing_rate": sorted(
            (
                {
                    "id": r["id"],
                    "source": r["source"],
                    "missing_rate": r["missing_rate"],
                    "extra_rate": r["extra_rate"],
                    "n_missing": r["n_missing"],
                    "n_extra": r["n_extra"],
                }
                for r in per_record
            ),
            key=lambda x: -x["missing_rate"],
        )[:20],
    }


def write_markdown(payload: Dict[str, Any]) -> None:
    lines: List[str] = []
    lines.append("# Gold vs Predicted — Error Category Report")
    lines.append("")
    lines.append(
        "Compares gold EER graphs to model `pipeline.json` canonical predictions "
        "using the shared fact vocabulary (`entity`, `attribute`, `relationship`, "
        "`cardinality`, `isa`, …). **Missing** = in gold not pred (recall). "
        "**Extra** = in pred not gold (precision / hallucination)."
    )
    lines.append("")
    lines.append(f"Artifact: `{OUT_JSON.relative_to(RESEARCH)}`")
    lines.append("")

    for label, blk in (payload.get("conditions") or {}).items():
        lines.append(f"## {label}")
        lines.append("")
        t = blk["totals"]
        lines.append(
            f"n_ok=**{blk['n_ok']}** (skip={blk['n_skip']}). "
            f"Missing rate vs gold facts: **{t['missing_rate_vs_gold']:.1%}**; "
            f"extra rate vs pred facts: **{t['extra_rate_vs_pred']:.1%}**."
        )
        lines.append("")
        lines.append("### Top error categories (% of all mismatched facts)")
        lines.append("")
        lines.append("| Rank | Category | Share | Count |")
        lines.append("|-----:|----------|------:|------:|")
        # need counts from all_err
        miss_c = blk["missing_by_kind_counts"]
        extra_c = blk["extra_by_kind_counts"]
        for i, (cat, share) in enumerate(blk["top_error_categories"][:10], 1):
            if cat.startswith("missing_"):
                cnt = miss_c.get(cat.replace("missing_", ""), 0)
            else:
                cnt = extra_c.get(cat.replace("extra_", ""), 0)
            lines.append(f"| {i} | `{cat}` | {share:.1%} | {cnt} |")
        lines.append("")
        lines.append("### Missing vs extra by kind (counts)")
        lines.append("")
        lines.append("| Kind | Missing (gold only) | Extra (pred only) |")
        lines.append("|------|--------------------:|------------------:|")
        kinds = sorted(set(miss_c) | set(extra_c), key=lambda k: -(miss_c.get(k, 0) + extra_c.get(k, 0)))
        for k in kinds:
            lines.append(f"| `{k}` | {miss_c.get(k, 0)} | {extra_c.get(k, 0)} |")
        lines.append("")
        m = blk["mean_per_record"]
        lines.append("### Mean errors per record")
        lines.append("")
        lines.append(
            f"- Missing facts: **{m['missing_facts']}**; extras: **{m['extra_facts']}**  \n"
            f"- Entity miss/extra: {m['entity_missing']} / {m['entity_extra']}  \n"
            f"- Relationship miss/extra: {m['relationship_missing']} / {m['relationship_extra']}  \n"
            f"- Cardinality missing: {m['cardinality_missing']}; ISA missing: {m['isa_missing']}"
        )
        lines.append("")
        lines.append("### Dominant category per record (mode)")
        lines.append("")
        lines.append("| Category | # records |")
        lines.append("|----------|----------:|")
        for cat, n in list(blk["dominant_category_per_record"].items())[:8]:
            lines.append(f"| `{cat}` | {n} |")
        lines.append("")

    # Cross-model comparison table
    lines.append("## Cross-model comparison (error mix)")
    lines.append("")
    lines.append(
        "| Condition | n | Miss rate | Extra rate | #1 category | #2 | #3 |"
    )
    lines.append("|-----------|--:|----------:|-----------:|-------------|----|----|")
    for label, blk in (payload.get("conditions") or {}).items():
        top = blk["top_error_categories"]
        t1 = f"{top[0][0]} ({top[0][1]:.0%})" if len(top) > 0 else "—"
        t2 = f"{top[1][0]} ({top[1][1]:.0%})" if len(top) > 1 else "—"
        t3 = f"{top[2][0]} ({top[2][1]:.0%})" if len(top) > 2 else "—"
        lines.append(
            f"| {label} | {blk['n_ok']} | {blk['totals']['missing_rate_vs_gold']:.1%} | "
            f"{blk['totals']['extra_rate_vs_pred']:.1%} | {t1} | {t2} | {t3} |"
        )
    lines.append("")
    lines.append("## Reading")
    lines.append("")
    lines.append(payload.get("reading", ""))
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    dataset = UnifiedDataset.load()
    conditions = {}
    for label, slug, sub, sources in CONDITIONS:
        print(f"[*] {label} …", flush=True)
        conditions[label] = analyze_condition(label, slug, sub, sources, dataset)
        top = conditions[label]["top_error_categories"][:5]
        print(f"    n={conditions[label]['n_ok']} top={top}", flush=True)

    # Auto reading
    free_top = (conditions.get("free_148") or {}).get("top_error_categories") or []
    gem_top = (conditions.get("gemini_326") or {}).get("top_error_categories") or []
    reading_parts = [
        "Across conditions, mismatches concentrate in a few fact kinds.",
    ]
    if free_top:
        reading_parts.append(
            f"On free n=148, the largest share of mismatched facts is `{free_top[0][0]}` "
            f"({free_top[0][1]:.0%}), then `{free_top[1][0]}` ({free_top[1][1]:.0%})."
            if len(free_top) > 1
            else f"On free n=148, top category is `{free_top[0][0]}` ({free_top[0][1]:.0%})."
        )
    if gem_top:
        reading_parts.append(
            f"On Gemini×326, top is `{gem_top[0][0]}` ({gem_top[0][1]:.0%})."
        )
    reading_parts.append(
        "Missing_* categories are gold structure the model omitted; "
        "extra_* are predicted structure not in gold (naming variants can inflate extras)."
    )

    payload = {
        "note": (
            "Fact-level gold↔pred diffs using eer.facts.extract_facts + canonical match. "
            "Labels normalized (case/underscore)."
        ),
        "conditions": conditions,
        "reading": " ".join(reading_parts),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(payload)
    print(f"[ok] → {OUT_JSON}")
    print(f"[ok] → {OUT_MD}")


if __name__ == "__main__":
    main()
