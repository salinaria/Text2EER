#!/usr/bin/env python3
"""
Whitelist / Gricean validation pack (25 stratified) + LLM-proxy agreement.

Usage::
    python3 validate_whitelist_gricean.py --phase pack
    python3 validate_whitelist_gricean.py --phase proxy
    python3 validate_whitelist_gricean.py --phase all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset, from_dict
from eer.env_loader import load_dotenv
from eer.eval_methods.gricean import score_gricean
from eer.eval_methods.whitelist import count_whitelisted_additions, is_whitelisted_fact
from eer.facts import extract_facts


def predicted_only_facts(predicted, gold):
    pred = extract_facts(predicted)
    gold_f = extract_facts(gold)
    gold_c = {f.canonical() for f in gold_f}
    return [f for f in pred if f.canonical() not in gold_c]

load_dotenv()

RESEARCH = Path(__file__).resolve().parents[1]
EVAL = RESEARCH / "Experiments" / "eval_methods"
OUT = EVAL / "validation"
PIPE = RESEARCH / "Experiments" / "text-to-eerd" / "openai_gpt-oss-20b-free" / "all_ready"
PROXY_MODEL = "meta-llama/llama-3.1-8b-instruct"


def stratified_sample(ids_by_band: Dict[str, List[str]], n: int = 25, seed: int = 42) -> List[str]:
    rng = random.Random(seed)
    # ~ proportional: small 10, medium 8, large 7
    quotas = {"small": 10, "medium": 8, "large": 7}
    chosen = []
    for b, q in quotas.items():
        pool = list(ids_by_band.get(b) or [])
        rng.shuffle(pool)
        chosen.extend(pool[:q])
    return chosen[:n]


def phase_pack() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    free = json.loads(
        (EVAL / "scaled_free" / "openai_gpt-oss-20b-free" / "per_record.json").read_text()
    )
    by_band: Dict[str, List[str]] = {"small": [], "medium": [], "large": []}
    for r in free:
        by_band.setdefault(r.get("difficulty", "small"), []).append(r["id"])
    sample = stratified_sample(by_band)
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}

    rows_csv = []
    auto_labels = []
    for rid in sample:
        rec = by_id[rid]
        gold = rec.to_graph()
        text = rec.load_text() or ""
        pipe = PIPE / rid / "pipeline.json"
        if not pipe.exists():
            continue
        pred = from_dict(json.loads(pipe.read_text())["canonical"])
        wl = count_whitelisted_additions(pred, gold)
        gr = score_gricean(gold, text)
        # sample up to 3 extras for human labeling
        extras = list(predicted_only_facts(pred, gold))[:3]
        for i, fact in enumerate(extras):
            auto_wl = is_whitelisted_fact(fact, pred, gold)
            rows_csv.append(
                {
                    "record_id": rid,
                    "item_type": "whitelist_extra",
                    "item_id": f"{rid}::extra::{i}",
                    "fact_kind": fact.kind,
                    "fact_payload": str(list(fact.payload)),
                    "auto_label": "Y" if auto_wl else "N",
                    "human_label": "",
                    "notes": "Is this extra a valid PK/FK/junction inference? Y/N",
                }
            )
            auto_labels.append({"id": f"{rid}::extra::{i}", "auto": auto_wl, "kind": "whitelist"})
        # sample up to 2 under-missed
        for i, miss in enumerate((gr.get("under_missed_sample") or gr.get("under_missed") or [])[:2]):
            rows_csv.append(
                {
                    "record_id": rid,
                    "item_type": "gricean_under",
                    "item_id": f"{rid}::under::{i}",
                    "fact_kind": miss.get("kind") if isinstance(miss, dict) else "",
                    "fact_payload": str(miss.get("payload") if isinstance(miss, dict) else miss),
                    "auto_label": "Y",  # auto says under-described
                    "human_label": "",
                    "notes": "Is this gold fact truly missing from the text? Y=missing N=present",
                }
            )
            auto_labels.append({"id": f"{rid}::under::{i}", "auto": True, "kind": "gricean_under"})

    csv_path = OUT / "annotation_pack.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "record_id",
                "item_type",
                "item_id",
                "fact_kind",
                "fact_payload",
                "auto_label",
                "human_label",
                "notes",
            ],
        )
        w.writeheader()
        w.writerows(rows_csv)
    (OUT / "auto_labels.json").write_text(json.dumps({"sample_ids": sample, "labels": auto_labels}, indent=2))
    (OUT / "README.md").write_text(
        "# Whitelist / Gricean annotation pack\n\n"
        "Fill `human_label` (Y/N) in annotation_pack.csv. "
        "Human IAA preferred; `llm_proxy_agreement.json` is an interim proxy.\n"
    )
    print(f"[pack] n_items={len(rows_csv)} sample={len(sample)} → {csv_path}")


def phase_proxy() -> None:
    """LLM proxy labels vs automatic tags (interim agreement)."""
    os.environ["LLM_BACKEND"] = "openrouter"
    from eer.llm_client import call_llm

    pack = list(csv.DictReader(open(OUT / "annotation_pack.csv", encoding="utf-8")))
    results = []
    agree = 0
    n = 0
    for row in pack[:40]:  # cap API cost
        prompt = (
            f"Item type: {row['item_type']}\n"
            f"Fact kind: {row['fact_kind']}\n"
            f"Payload: {row['fact_payload']}\n"
            f"Question: {row['notes']}\n"
            "Answer with JSON only: {\"label\": \"Y\" or \"N\", \"reason\": \"...\"}"
        )
        try:
            raw = call_llm(
                [{"role": "user", "content": prompt}],
                model=PROXY_MODEL,
                task="judge",
                temperature=0.0,
            )
            from eer.llm_client import extract_json

            data = extract_json(raw) if isinstance(raw, str) else raw
            if not isinstance(data, dict):
                # try parse
                data = json.loads(raw) if isinstance(raw, str) and raw.strip().startswith("{") else {}
            proxy = str(data.get("label", "")).upper()[:1]
        except Exception as exc:
            proxy = "?"
            data = {"error": str(exc)[:120]}
        auto = row["auto_label"].upper()[:1]
        match = proxy == auto
        if proxy in ("Y", "N"):
            n += 1
            agree += int(match)
        results.append(
            {
                "item_id": row["item_id"],
                "item_type": row["item_type"],
                "auto": auto,
                "proxy": proxy,
                "agree": match if proxy in ("Y", "N") else None,
            }
        )
        print(f"  {row['item_id']}: auto={auto} proxy={proxy}", flush=True)

    out = {
        "model": PROXY_MODEL,
        "n_scored": n,
        "agreement_rate": round(agree / n, 4) if n else None,
        "note": "Interim LLM-proxy vs automatic tags; human IAA still preferred.",
        "results": results,
    }
    (OUT / "llm_proxy_agreement.json").write_text(json.dumps(out, indent=2))
    print(f"[proxy] agreement={out['agreement_rate']} n={n} → {OUT / 'llm_proxy_agreement.json'}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", default="all", choices=["all", "pack", "proxy"])
    args = p.parse_args()
    if args.phase in ("all", "pack"):
        phase_pack()
    if args.phase in ("all", "proxy"):
        phase_proxy()


if __name__ == "__main__":
    main()
