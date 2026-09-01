#!/usr/bin/env python3
"""
Residual miss audit: raw vs no-gold rewrite methods.

For each id × noise condition, load gold and each arm's predicted EER graph,
diff gold facts (exact canonical match), then store:

  - per-arm missing / extra facts
  - fixed by rewrite (raw misses, method hits)
  - regression (raw hits, method misses)
  - residual shared (raw and ALL listed rewrites miss)  → hard unsolved problems
  - never fixed by any rewrite (raw misses and no rewrite recovers)

Outputs under Experiments/eval_methods/canonicalize_rewrite/residual_misses/.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.eval_methods.triple_extraction import missing_soft_facts, score_triple_extraction
from eer.facts import Fact, extract_facts, _match_facts

RESEARCH = Path(__file__).resolve().parents[1]
PIPE = RESEARCH / "Experiments" / "text-to-eerd" / "openai_gpt-5.3-chat"
TEXT_ABLATION = RESEARCH / "Dataset" / "texts" / "human_ablation"
TEXT_CANON = RESEARCH / "Dataset" / "texts" / "canonicalized" / "noise_pilot"
OUT = (
    RESEARCH
    / "Experiments"
    / "eval_methods"
    / "canonicalize_rewrite"
    / "residual_misses"
)

# Arm name → pipeline subdirectory under model slug.
# raw uses noise_ablation_* ; rewrites use canon_rewrite_*.
DEFAULT_ARMS = {
    "raw": "noise_ablation_{cond}",
    "nogold_default": "canon_rewrite_noise_pilot_{cond}_nogold",
    "strict": "canon_rewrite_noise_pilot_{cond}_strict",
    "twostep": "canon_rewrite_noise_pilot_{cond}_twostep",
    "twostep_strict": "canon_rewrite_noise_pilot_{cond}_twostep_strict",
}

# Where rewritten / source texts live (for text soft-miss side channel).
TEXT_ARM = {
    "raw": None,  # TEXT_ABLATION / cond
    "nogold_default": TEXT_CANON / "nogold",
    "strict": TEXT_CANON / "strict",
    "twostep": TEXT_CANON / "twostep",
    "twostep_strict": TEXT_CANON / "twostep_strict",
}


Canon = Tuple[str, Tuple[str, ...]]  # (kind, normalized payload)


def fact_label(kind: str, payload: Tuple[str, ...]) -> str:
    """Human-readable fact string."""
    return f"{kind}({', '.join(payload)})"


def load_pred(pipe_dir: Path, rid: str):
    """Load canonical predicted graph from a pipeline.json if present."""
    p = pipe_dir / rid / "pipeline.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    can = data.get("canonical")
    if not can:
        return None
    return from_dict(can)


def fact_sets(gold, pred) -> Dict[str, Any]:
    """Exact fact match: matched / missed / extra as labeled strings + by kind."""
    g = extract_facts(gold)
    p = extract_facts(pred)
    matched, missed, extras = _match_facts(p, g)
    gmap = {f.canonical(): f for f in g}
    pmap = {f.canonical(): f for f in p}

    def labels(canons: Set[Canon], src) -> List[str]:
        out = []
        for c in sorted(canons, key=lambda x: (x[0], x[1])):
            f = src.get(c)
            if f:
                out.append(fact_label(f.kind, f.payload))
            else:
                out.append(fact_label(c[0], c[1]))
        return out

    miss_by: Counter = Counter(c[0] for c in missed)
    extra_by: Counter = Counter(c[0] for c in extras)
    return {
        "n_gold": len(g),
        "n_pred": len(p),
        "n_matched": len(matched),
        "n_missing": len(missed),
        "n_extra": len(extras),
        "missing": labels(missed, gmap),
        "extra": labels(extras, pmap),
        "missing_canons": [list(c) for c in sorted(missed)],
        "matched_canons": [list(c) for c in sorted(matched)],
        "extra_canons": [list(c) for c in sorted(extras)],
        "missing_by_kind": dict(miss_by),
        "extra_by_kind": dict(extra_by),
        "_missed_set": missed,
        "_matched_set": matched,
    }


def text_path(arm: str, cond: str, rid: str) -> Optional[Path]:
    """Resolve rewritten or raw noisy source text path."""
    if arm == "raw":
        p = TEXT_ABLATION / cond / f"{rid}.txt"
        return p if p.exists() else None
    root = TEXT_ARM.get(arm)
    if root is None:
        return None
    p = root / cond / f"{rid}.txt"
    return p if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=["T1_indirection", "T6_all"],
    )
    ap.add_argument(
        "--ids",
        nargs="+",
        default=None,
        help="Default: internet ids shared by strict + raw",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=OUT,
    )
    args = ap.parse_args()

    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}

    # Default cohort: internet pilot intersection with strict pipes on T1.
    default_ids = [
        "internet-2",
        "internet-12",
        "internet-14",
        "internet-27",
        "internet-33",
        "internet-37",
    ]
    ids = args.ids or default_ids
    arms = list(DEFAULT_ARMS.keys())
    rewrite_arms = [a for a in arms if a != "raw"]

    report: Dict[str, Any] = {
        "ids": ids,
        "conditions": args.conditions,
        "arms": arms,
        "pipe_templates": DEFAULT_ARMS,
        "per_record": [],
        "aggregates": {},
    }

    # Global residuals: which gold facts remain unsolved across (id,cond) cells.
    residual_all_including_raw: Counter = Counter()
    residual_all_rewrites: Counter = Counter()
    residual_kind: Counter = Counter()
    residual_kind_rewrites: Counter = Counter()
    fixed_by_method: Dict[str, Counter] = {a: Counter() for a in rewrite_arms}
    regression_by_method: Dict[str, Counter] = {a: Counter() for a in rewrite_arms}
    never_fixed: Counter = Counter()  # raw misses and no rewrite recovers
    miss_count_by_arm_kind: Dict[str, Counter] = {a: Counter() for a in arms}

    for cond in args.conditions:
        for rid in ids:
            if rid not in by_id:
                continue
            gold = by_id[rid].to_graph()
            arm_detail: Dict[str, Any] = {}
            miss_sets: Dict[str, Set[Canon]] = {}
            match_sets: Dict[str, Set[Canon]] = {}

            for arm, tmpl in DEFAULT_ARMS.items():
                pipe_dir = PIPE / tmpl.format(cond=cond)
                pred = load_pred(pipe_dir, rid)
                if pred is None:
                    arm_detail[arm] = {"ok": False, "error": "no_pipeline"}
                    continue
                fs = fact_sets(gold, pred)
                miss_sets[arm] = fs.pop("_missed_set")
                match_sets[arm] = fs.pop("_matched_set")
                # Soft text gap vs gold (coverage of schema in the rewrite text).
                tp = text_path(arm, cond, rid)
                text_side = None
                if tp is not None:
                    text = tp.read_text(encoding="utf-8")
                    soft = score_triple_extraction(gold, text, mode="soft")
                    text_side = {
                        "soft_recall": float(soft.get("core_triple_recall_soft") or 0.0),
                        "literal_recall": float(soft.get("core_triple_recall") or 0.0),
                        "missing_soft_sample": missing_soft_facts(gold, text, limit=20),
                    }
                for kind, n in fs["missing_by_kind"].items():
                    miss_count_by_arm_kind[arm][kind] += n
                arm_detail[arm] = {
                    "ok": True,
                    "n_missing": fs["n_missing"],
                    "n_extra": fs["n_extra"],
                    "n_matched": fs["n_matched"],
                    "n_gold": fs["n_gold"],
                    "missing": fs["missing"],
                    "extra": fs["extra"][:40],  # cap extras dump
                    "missing_by_kind": fs["missing_by_kind"],
                    "extra_by_kind": fs["extra_by_kind"],
                    "text": text_side,
                }

            if "raw" not in miss_sets:
                continue

            raw_miss = miss_sets["raw"]
            raw_hit = match_sets["raw"]
            present_rewrites = [a for a in rewrite_arms if a in miss_sets]
            if not present_rewrites:
                continue

            # Cross-arm residual fact labels (use gold fact payloads).
            gmap = {f.canonical(): f for f in extract_facts(gold)}

            def lab(c: Canon) -> str:
                f = gmap.get(c)
                return fact_label(f.kind, f.payload) if f else fact_label(c[0], c[1])

            residual_raw_and_all_rewrites = set(raw_miss)
            for a in present_rewrites:
                residual_raw_and_all_rewrites &= miss_sets[a]

            residual_all_rew_only = set(miss_sets[present_rewrites[0]])
            for a in present_rewrites[1:]:
                residual_all_rew_only &= miss_sets[a]

            never_fixed_here = set(raw_miss)
            for a in present_rewrites:
                never_fixed_here -= match_sets[a]

            per_method_fixed: Dict[str, List[str]] = {}
            per_method_regress: Dict[str, List[str]] = {}
            for a in present_rewrites:
                fixed = raw_miss & match_sets[a]
                regress = raw_hit & miss_sets[a]
                per_method_fixed[a] = sorted(lab(c) for c in fixed)
                per_method_regress[a] = sorted(lab(c) for c in regress)
                for c in fixed:
                    fixed_by_method[a][lab(c)] += 1
                for c in regress:
                    regression_by_method[a][lab(c)] += 1

            residual_shared_labs = [lab(c) for c in residual_raw_and_all_rewrites]
            residual_rew_labs = [lab(c) for c in residual_all_rew_only]
            never_labs = [lab(c) for c in never_fixed_here]

            for c in residual_raw_and_all_rewrites:
                residual_all_including_raw[lab(c)] += 1
                residual_kind[c[0]] += 1
            for c in residual_all_rew_only:
                residual_all_rewrites[lab(c)] += 1
                residual_kind_rewrites[c[0]] += 1
            for c in never_fixed_here:
                never_fixed[lab(c)] += 1

            # Facts raw misses but at least one rewrite recovers
            recovered_by_any = set()
            for a in present_rewrites:
                recovered_by_any |= raw_miss & match_sets[a]

            row = {
                "id": rid,
                "condition": cond,
                "arms_present": ["raw"] + present_rewrites,
                "arms": {a: {k: v for k, v in arm_detail[a].items()} for a in arm_detail},
                "deltas_vs_raw": {
                    a: {
                        "fixed": per_method_fixed[a],
                        "n_fixed": len(per_method_fixed[a]),
                        "regression": per_method_regress[a],
                        "n_regression": len(per_method_regress[a]),
                    }
                    for a in present_rewrites
                },
                "residual_shared_raw_and_all_rewrites": sorted(residual_shared_labs),
                "n_residual_shared": len(residual_shared_labs),
                "residual_all_rewrites_miss": sorted(residual_rew_labs),
                "never_fixed_by_any_rewrite": sorted(never_labs),
                "n_never_fixed": len(never_labs),
                "n_raw_miss": len(raw_miss),
                "n_recovered_by_any_rewrite": len(recovered_by_any),
            }
            report["per_record"].append(row)

    # Aggregates
    def top(counter: Counter, n: int = 40) -> List[Dict[str, Any]]:
        return [{"fact": k, "count": v} for k, v in counter.most_common(n)]

    report["aggregates"] = {
        "n_cells": len(report["per_record"]),
        "missing_count_by_arm_and_kind": {
            a: dict(c) for a, c in miss_count_by_arm_kind.items()
        },
        "residual_kind_raw_and_all_rewrites": dict(residual_kind.most_common()),
        "residual_kind_all_rewrites": dict(residual_kind_rewrites.most_common()),
        "top_residual_raw_and_all_rewrites": top(residual_all_including_raw, 50),
        "top_residual_all_rewrites": top(residual_all_rewrites, 50),
        "top_never_fixed_by_any_rewrite": top(never_fixed, 50),
        "top_fixed_by_method": {a: top(c, 25) for a, c in fixed_by_method.items()},
        "top_regression_by_method": {
            a: top(c, 25) for a, c in regression_by_method.items()
        },
        "mean_n_residual_shared": (
            round(
                sum(r["n_residual_shared"] for r in report["per_record"])
                / max(1, len(report["per_record"])),
                2,
            )
        ),
        "mean_n_never_fixed": (
            round(
                sum(r["n_never_fixed"] for r in report["per_record"])
                / max(1, len(report["per_record"])),
                2,
            )
        ),
    }

    # Compact problem diagnosis
    kind_share = residual_kind
    total_res = sum(kind_share.values()) or 1
    report["problem_diagnosis"] = {
        "headline": (
            "Facts still missing from BOTH raw and every no-gold rewrite are the "
            "core unsolved register/extraction problems; regressions show where "
            "rewrites drop facts raw already recovered."
        ),
        "residual_share_by_kind": {
            k: round(v / total_res, 4) for k, v in kind_share.most_common()
        },
        "notes": [
            "cardinality/participation/weak often residual → procedural structure, not just vocab.",
            "entity/attribute residual after rewrite → source noise or extract invent/drop, not only register.",
            "If regression dominates a method, that method is lossy vs the noisy text extractor.",
        ],
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "residual_misses.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # Also write per-method flat miss lists for easy grep.
    methods_dir = args.out / "by_arm"
    methods_dir.mkdir(exist_ok=True)
    for arm in arms:
        rows = []
        for rec in report["per_record"]:
            a = rec["arms"].get(arm) or {}
            if not a.get("ok"):
                continue
            rows.append(
                {
                    "id": rec["id"],
                    "condition": rec["condition"],
                    "missing": a.get("missing") or [],
                    "extra": a.get("extra") or [],
                    "missing_by_kind": a.get("missing_by_kind") or {},
                    "text_missing_soft_sample": (a.get("text") or {}).get(
                        "missing_soft_sample"
                    ),
                }
            )
        (methods_dir / f"{arm}_misses.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )

    # Markdown brief
    agg = report["aggregates"]
    lines = [
        "# Residual misses: raw vs no-gold rewrite methods",
        "",
        f"Cells (id×condition): **{agg['n_cells']}**",
        f"IDs: {', '.join(ids)}",
        f"Conditions: {', '.join(args.conditions)}",
        f"Arms: {', '.join(arms)}",
        "",
        "## What we cannot solve (yet)",
        "",
        "Shared residual = gold facts **missed by raw AND by every rewrite arm present**.",
        f"Mean shared residual facts per cell: **{agg['mean_n_residual_shared']}**",
        f"Mean facts never fixed by any rewrite (raw missed, nobody recovered): "
        f"**{agg['mean_n_never_fixed']}**",
        "",
        "### Residual kind mix (raw ∩ all rewrites miss)",
        "",
        "| Kind | Share of residual fact-instances |",
        "|------|---------------------------------:|",
    ]
    for k, frac in report["problem_diagnosis"]["residual_share_by_kind"].items():
        lines.append(f"| {k} | {frac:.1%} |")
    lines.extend(
        [
            "",
            "### Top shared residual facts (label counts across cells)",
            "",
        ]
    )
    for item in agg["top_residual_raw_and_all_rewrites"][:25]:
        lines.append(f"- `{item['fact']}` ×{item['count']}")

    lines.extend(
        [
            "",
            "### Top never-fixed (raw miss; no rewrite recovers)",
            "",
        ]
    )
    for item in agg["top_never_fixed_by_any_rewrite"][:25]:
        lines.append(f"- `{item['fact']}` ×{item['count']}")

    kind_set: Set[str] = set()
    for a, c in miss_count_by_arm_kind.items():
        kind_set |= set(c.keys())
    kinds = sorted(kind_set)
    header = "| Kind | " + " | ".join(arms) + " |"
    sep = "|------|" + "|".join(["------:" for _ in arms]) + "|"
    lines.extend(
        [
            "",
            "## Missing-by-kind totals (summed over cells)",
            "",
            header,
            sep,
        ]
    )
    for kind in kinds:
        cells = [str(miss_count_by_arm_kind[a].get(kind, 0)) for a in arms]
        lines.append(f"| {kind} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Per-method fix vs regression (fact-instance sums)", ""])
    for a in rewrite_arms:
        nf = sum(fixed_by_method[a].values())
        nr = sum(regression_by_method[a].values())
        lines.append(f"- **{a}**: fixed {nf} · regressions {nr}")
        top_reg = regression_by_method[a].most_common(8)
        if top_reg:
            lines.append("  - top regressions: " + "; ".join(
                f"`{k}`×{v}" for k, v in top_reg
            ))

    lines.extend(
        [
            "",
            "## Per-record residual shared (unsolved by everyone)",
            "",
        ]
    )
    for rec in report["per_record"]:
        lines.append(
            f"### `{rec['id']}` · `{rec['condition']}` "
            f"(shared residual n={rec['n_residual_shared']}; "
            f"never-fixed n={rec['n_never_fixed']}; raw miss n={rec['n_raw_miss']})"
        )
        # Short per-arm miss counts
        counts = []
        for a in rec["arms_present"]:
            ad = rec["arms"].get(a) or {}
            if ad.get("ok"):
                counts.append(f"{a}:{ad.get('n_missing')}")
        lines.append(f"Miss counts — {', '.join(counts)}")
        if rec["residual_shared_raw_and_all_rewrites"]:
            for f in rec["residual_shared_raw_and_all_rewrites"][:30]:
                lines.append(f"- {f}")
            if len(rec["residual_shared_raw_and_all_rewrites"]) > 30:
                lines.append(
                    f"- … +{len(rec['residual_shared_raw_and_all_rewrites']) - 30} more"
                )
        else:
            lines.append(
                "- _(no fact missed by raw and every rewrite — residual is empty)_"
            )
        # regressions snapshot
        for a, d in rec["deltas_vs_raw"].items():
            if d["n_regression"]:
                lines.append(
                    f"  - {a} regressions ({d['n_regression']}): "
                    + ", ".join(d["regression"][:8])
                    + ("…" if d["n_regression"] > 8 else "")
                )
        lines.append("")

    lines.extend(
        [
            "## Files",
            "",
            "- `residual_misses.json` — full dump (per-record misses/extras/deltas)",
            "- `by_arm/<arm>_misses.json` — flat miss lists per method",
            "",
        ]
    )

    (args.out / "residual_misses.md").write_text("\n".join(lines), encoding="utf-8")
    print((args.out / "residual_misses.md").read_text(encoding="utf-8")[:8000])
    print(f"\n[wrote] {args.out / 'residual_misses.md'}")
    print(f"[wrote] {args.out / 'residual_misses.json'}")
    print(f"[wrote] {methods_dir}/")


if __name__ == "__main__":
    main()
