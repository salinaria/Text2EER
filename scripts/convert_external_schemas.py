#!/usr/bin/env python3
"""
Build table-as-entity TTD IR packs from RSchema, Menezes, and ScribbleDB gold.

Writes JSONL packs plus conversion_stats.json. Self-scores gold vs gold so a
broken projection cannot silently enter an extractor pin.

Usage::
    cd Research/Codes
    python3 convert_external_schemas.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer.eval_methods.decomposed import score_decomposed
from eer.eval_methods.declarative_procedural import score_procedural_application
from eer.eval_methods.external_schema_ir import (
    EXTERNAL,
    load_jsonl,
    menezes_json_to_pack,
    rschema_record_to_pack,
    scribbledb_record_to_pack,
)
from eer.ir import from_dict

OUT = EXTERNAL / "converted_ttd_ir"


def _mean(xs: List[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def _summarize(packs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Self-score each converted gold graph and report projection coverage."""
    node, edge, proc = [], [], []
    empty_text = 0
    empty_ent = 0
    notes = 0
    n_ent, n_rel = [], []
    for rec in packs:
        gold = from_dict(rec["gold"])
        if not (rec.get("text") or "").strip():
            empty_text += 1
        if not gold.entities:
            empty_ent += 1
        notes += len(rec.get("conversion_notes") or [])
        n_ent.append(len(gold.entities))
        n_rel.append(len(gold.relationships))
        d = score_decomposed(gold, gold, apply_whitelist=False)
        p = score_procedural_application(gold, gold)
        node.append(float(d["node_f1"]))
        edge.append(float(d["edge_f1"]))
        proc.append(float(p.get("procedural_accuracy", p.get("accuracy", 0.0))))
    return {
        "n": len(packs),
        "empty_text": empty_text,
        "empty_entities": empty_ent,
        "conversion_notes": notes,
        "mean_entities": _mean([float(x) for x in n_ent]),
        "mean_relationships": _mean([float(x) for x in n_rel]),
        "self_node_f1": _mean(node),
        "self_edge_f1": _mean(edge),
        "self_procedure": _mean(proc),
        "fair_metrics": ["node_f1", "edge_f1"],
        "unfair_without_caveat": ["procedural_accuracy", "constraint_accuracy"],
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def convert_rschema() -> List[Dict[str, Any]]:
    src = EXTERNAL / "RSchema" / "annotation.jsonl"
    return [rschema_record_to_pack(row) for row in load_jsonl(src)]


def convert_menezes() -> List[Dict[str, Any]]:
    packs: List[Dict[str, Any]] = []
    root = EXTERNAL / "menezes_txt_erd"
    splits = [
        ("paper", root / "txt_examples", root / "json_examples"),
        ("new", root / "txt_new_examples", root / "json_examples_new_examples"),
    ]
    for split, txt_dir, json_dir in splits:
        if not txt_dir.is_dir():
            continue
        for txt in sorted(txt_dir.glob("*.txt")):
            gold_path = json_dir / f"{txt.stem}.json"
            if not gold_path.is_file() or gold_path.stat().st_size == 0:
                continue
            text = txt.read_text(encoding="utf-8")
            raw = json.loads(gold_path.read_text(encoding="utf-8"))
            packs.append(
                menezes_json_to_pack(raw, text=text, case_id=txt.stem, split=split)
            )
    return packs


def convert_scribbledb() -> List[Dict[str, Any]]:
    packs: List[Dict[str, Any]] = []
    bench = EXTERNAL / "scribbledb" / "benchmark"
    for corpus_dir in sorted(bench.iterdir()):
        gt = corpus_dir / "ground_truth.jsonl"
        if not gt.is_file():
            continue
        for row in load_jsonl(gt):
            packs.append(scribbledb_record_to_pack(row, corpus=corpus_dir.name))
    hc = EXTERNAL / "scribbledb" / "handcrafted" / "cases.jsonl"
    if hc.is_file():
        for row in load_jsonl(hc):
            packs.append(scribbledb_record_to_pack(row, corpus="handcrafted"))
    return packs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bundles = {
        "rschema": convert_rschema(),
        "menezes": convert_menezes(),
        "scribbledb": convert_scribbledb(),
    }
    stats: Dict[str, Any] = {
        "projection": "tables_as_entities_fks_as_binary_N1",
        "keep_junction_tables": True,
        "do_not_merge_into_ttd54": True,
        "sources": {},
    }
    for name, packs in bundles.items():
        _write_jsonl(OUT / f"{name}.jsonl", packs)
        stats["sources"][name] = _summarize(packs)
        # Extra Menezes paper-split count (01–20 with gold, excluding missing 12).
        if name == "menezes":
            paper = [p for p in packs if p.get("split") == "paper"]
            stats["sources"][name]["n_paper_split"] = len(paper)
            stats["sources"][name]["paper_ids"] = [p["id"] for p in paper]
        if name == "scribbledb":
            by = defaultdict(int)
            for p in packs:
                by[p.get("corpus") or ""] += 1
            stats["sources"][name]["by_corpus"] = dict(by)
    (OUT / "conversion_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    (OUT / "README.md").write_text(
        "\n".join(
            [
                "# Converted TTD IR (external projections)",
                "",
                "Table-as-entity projection of RSchema (3NF), Menezes (ERDot),",
                "and ScribbleDB (physical catalogs). Self-score of gold vs gold",
                "must be 1.0 on node/edge. **Not** TTD published gold. Do not",
                "merge into the 54-case pin or 917 wording control.",
                "",
                "Fair metrics: node F1, edge F1.",
                "Unfair without a caveat: procedure (PK-dominated), cardinality",
                "(inferred N:1 / ERDot names).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
