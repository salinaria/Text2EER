#!/usr/bin/env python3
"""
Dump concrete gold↔pred fact errors to a plain text file.

For each record: MISSING / EXTRA lines by kind, plus possible rename pairs
(e.g. Employee.SSN missing + Employee.ID extra → ID vs SSN).

Usage::
    python3 dump_gold_pred_errors.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from eer import UnifiedDataset, from_dict
from eer.facts import Fact, extract_facts, _match_facts

RESEARCH = Path(__file__).resolve().parents[1]
REPO = RESEARCH.parent
PIPE_ROOT = RESEARCH / "Experiments" / "text-to-eerd"
OUT_TXT = REPO / "Reports" / "dumps" / "gold_pred_errors.txt"

CONDITIONS = [
    ("free_148", "openai_gpt-oss-20b-free", "all_ready", ("books", "internet")),
    ("gemini_326", "google_gemini-3-flash-preview", "all_ready_326", ("books", "internet", "benchmark")),
    ("qwen_326", "qwen_qwen3.7-plus", "all_ready_326", ("books", "internet", "benchmark")),
    ("gpt_326", "openai_gpt-5.3-chat", "all_ready_326", ("books", "internet", "benchmark")),
]

Canon = Tuple[str, Tuple[str, ...]]


def _fmt_fact(kind: str, payload: Tuple[str, ...]) -> str:
    """Human-readable one-line fact."""
    if kind == "entity":
        return f"entity: {payload[0]}"
    if kind == "attribute":
        return f"attribute: {payload[0]}.{payload[1]}"
    if kind == "key":
        return f"key: {payload[0]}.{payload[1]}"
    if kind == "attribute_role":
        return f"attribute_role: {payload[0]}.{payload[1]}={payload[2]}"
    if kind == "relationship":
        ents = " — ".join(payload[1:])
        return f"relationship: {payload[0]} ({ents})"
    if kind == "cardinality":
        return f"cardinality: {payload[0]} / {payload[1]} = {payload[2]}"
    if kind == "participation":
        return f"participation: {payload[0]} / {payload[1]} = {payload[2]}"
    if kind == "isa":
        return f"isa: {payload[1]} ISA {payload[0]}"
    if kind == "isa_disjoint":
        return f"isa_disjoint: {payload[0]}={payload[1]}"
    if kind == "isa_total":
        return f"isa_total: {payload[0]}={payload[1]}"
    if kind == "weak":
        return f"weak_entity: {payload[0]}"
    if kind == "weak_relationship":
        return f"weak_relationship: {payload[0]}"
    return f"{kind}: {'.'.join(payload)}"


def _display_from_maps(
    canon: Canon,
    g_map: Dict[Canon, Fact],
    p_map: Dict[Canon, Fact],
) -> str:
    """Prefer original (non-normalized) labels from gold or pred Fact."""
    f = g_map.get(canon) or p_map.get(canon)
    if f is None:
        return _fmt_fact(canon[0], canon[1])
    return _fmt_fact(f.kind, f.payload)


def _possible_renames(
    missed: Set[Canon],
    extras: Set[Canon],
    g_map: Dict[Canon, Fact],
    p_map: Dict[Canon, Fact],
) -> List[str]:
    """
    Heuristic rename candidates: same entity, missing attr name vs extra
    attr name (e.g. SSN vs ID). Uses attribute facts only (keys often duplicate).
    """
    miss_attrs: Dict[str, Dict[str, str]] = defaultdict(dict)  # ent_norm -> name_norm -> display
    extra_attrs: Dict[str, Dict[str, str]] = defaultdict(dict)
    ent_display: Dict[str, str] = {}

    for c in missed:
        if c[0] != "attribute" or len(c[1]) < 2:
            continue
        f = g_map.get(c)
        ent = f.payload[0] if f else c[1][0]
        name = f.payload[1] if f else c[1][1]
        ent_display[ent.lower()] = ent
        miss_attrs[ent.lower()][name.lower()] = name
    for c in extras:
        if c[0] != "attribute" or len(c[1]) < 2:
            continue
        f = p_map.get(c)
        ent = f.payload[0] if f else c[1][0]
        name = f.payload[1] if f else c[1][1]
        ent_display[ent.lower()] = ent_display.get(ent.lower(), ent)
        extra_attrs[ent.lower()][name.lower()] = name

    lines: List[str] = []
    seen: Set[Tuple[str, str, str]] = set()
    for ent_key in sorted(set(miss_attrs) & set(extra_attrs)):
        miss_names = list(miss_attrs[ent_key].values())
        extra_names = list(extra_attrs[ent_key].values())
        ent_disp = ent_display.get(ent_key, ent_key)
        if len(miss_names) * len(extra_names) > 12:
            m = ", ".join(miss_names[:6])
            e = ", ".join(extra_names[:6])
            lines.append(
                f"  possible rename on {ent_disp}: gold has [{m}] vs pred has [{e}]"
            )
        else:
            for m_name in miss_names:
                for e_name in extra_names:
                    key = (ent_key, m_name.lower(), e_name.lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    lines.append(
                        f"  possible rename: {ent_disp}.{m_name} (gold) vs "
                        f"{ent_disp}.{e_name} (pred)"
                    )
    return lines


def dump_condition(
    label: str,
    model_slug: str,
    subdir: str,
    sources: Tuple[str, ...],
    dataset: UnifiedDataset,
    out,
) -> int:
    pipe_dir = PIPE_ROOT / model_slug / subdir
    records = [r for r in dataset.records if r.source in sources]
    n = 0
    out.write(f"\n{'=' * 72}\n")
    out.write(f"CONDITION: {label}  |  pipes: {model_slug}/{subdir}\n")
    out.write(f"{'=' * 72}\n")

    for rec in records:
        ppath = pipe_dir / rec.id / "pipeline.json"
        if not ppath.exists():
            continue
        try:
            data = json.loads(ppath.read_text(encoding="utf-8"))
            pred = from_dict(data["canonical"])
            gold = rec.to_graph()
        except Exception as exc:
            out.write(f"\n--- {rec.id}  SKIP ({exc}) ---\n")
            continue

        g_facts = extract_facts(gold)
        p_facts = extract_facts(pred)
        matched, missed, extras = _match_facts(p_facts, g_facts)
        g_map = {f.canonical(): f for f in g_facts}
        p_map = {f.canonical(): f for f in p_facts}

        if not missed and not extras:
            continue

        n += 1
        out.write(f"\n--- {rec.id}  (source={rec.source}) ---\n")
        out.write(
            f"matched={len(matched)}  missing={len(missed)}  extra={len(extras)}\n"
        )

        # Group by kind for readability
        miss_by: Dict[str, List[Canon]] = defaultdict(list)
        extra_by: Dict[str, List[Canon]] = defaultdict(list)
        for c in missed:
            miss_by[c[0]].append(c)
        for c in extras:
            extra_by[c[0]].append(c)

        kind_order = [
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
        kinds = sorted(
            set(miss_by) | set(extra_by),
            key=lambda k: kind_order.index(k) if k in kind_order else 99,
        )

        for kind in kinds:
            for c in sorted(miss_by.get(kind, []), key=lambda x: x[1]):
                out.write(f"MISSING  {_display_from_maps(c, g_map, p_map)}\n")
            for c in sorted(extra_by.get(kind, []), key=lambda x: x[1]):
                out.write(f"EXTRA    {_display_from_maps(c, g_map, p_map)}\n")

        renames = _possible_renames(missed, extras, g_map, p_map)
        if renames:
            out.write("RENAMES (heuristic — same entity, different attr/key names):\n")
            for line in renames:
                out.write(line + "\n")

    out.write(f"\n[{label}] records_with_errors={n}\n")
    return n


def main() -> None:
    dataset = UnifiedDataset.load()
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TXT.open("w", encoding="utf-8") as out:
        out.write("Gold vs predicted EER — concrete fact errors\n")
        out.write("MISSING = in gold, not in prediction\n")
        out.write("EXTRA   = in prediction, not in gold\n")
        out.write(
            "RENAMES = heuristic pairs on the same entity "
            "(e.g. SSN vs ID when one is missing and the other is extra)\n"
        )
        out.write("Labels compared after case/underscore normalization.\n")
        total = 0
        for label, slug, sub, sources in CONDITIONS:
            print(f"[*] {label} …", flush=True)
            total += dump_condition(label, slug, sub, sources, dataset, out)
        out.write(f"\nDONE. Total record-sections with ≥1 error: {total}\n")
    print(f"[ok] → {OUT_TXT}  ({OUT_TXT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
