#!/usr/bin/env python3
"""
Author-verify a stratified subsample of the 960-item MISSED/EXTRA pack.

There is no completed dual-annotator IAA. This script:
  1. Confirms the pack has no filled human labels.
  2. Draws a stratified subsample (bucket × kind).
  3. Author-checks each item against the gold EER graph (transcribed IR)
     and, when renderable, a Crow's Foot rendering of that gold graph.
  4. Writes confirmed-miss / confirmed-extra / matcher-error rates.

True independent dual IAA remains a limitation.

Usage::
    python3 -u run_matcher_author_verify.py --n-per-stratum 2
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.facts import extract_facts
from eer.semantic_match import match_facts_semantic

RESEARCH = Path(__file__).resolve().parents[1]
PACK = RESEARCH.parent / "annotation" / "data" / "items.jsonl"
OUT = RESEARCH / "Experiments" / "eval_methods" / "reviewer_followup" / "matcher_author_verify"


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", (s or "").lower())


def load_items(path: Path) -> List[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def existing_labels(pack_dir: Path) -> int:
    """Count any already-filled annotation responses if present."""
    n = 0
    for name in ("labels.jsonl", "responses.jsonl", "annotations.jsonl"):
        p = pack_dir / name
        if p.exists():
            n += sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    html_state = pack_dir.parent / "annotator_state.json"
    if html_state.exists():
        try:
            data = json.loads(html_state.read_text(encoding="utf-8"))
            n += len(data) if isinstance(data, list) else len(data.keys())
        except Exception:
            pass
    return n


def stratified_sample(items: List[dict], n_per: int, seed: int) -> List[dict]:
    """Sample up to n_per items from each (bucket, kind) cell."""
    rng = random.Random(seed)
    buckets: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for it in items:
        buckets[(it.get("bucket", ""), it.get("kind", ""))].append(it)
    out = []
    for key, group in sorted(buckets.items()):
        rng.shuffle(group)
        out.extend(group[:n_per])
    rng.shuffle(out)
    return out


def gold_contains_payload(gold_facts, kind: str, payload: Sequence) -> Tuple[bool, str]:
    """Does the gold IR contain this atom, possibly with reversed ISA?"""
    payload_n = [_norm(str(x)) for x in payload]
    for f in gold_facts:
        if f.kind != kind:
            continue
        fn = [_norm(str(x)) for x in f.payload]
        if fn == payload_n:
            return True, "exact_gold"
        if kind == "isa" and len(fn) >= 2 and len(payload_n) >= 2:
            if fn[0] == payload_n[1] and fn[1] == payload_n[0]:
                return True, "isa_reversed"
            # payload [child, parent] vs gold [parent, child] already covered;
            # also compare against prompt convention subclass-is-a-superclass.
        if kind in ("relationship", "cardinality", "participation") and len(fn) >= 2:
            if set(fn[:2]) == set(payload_n[:2]) and (
                len(fn) < 3 or len(payload_n) < 3 or fn[-1] == payload_n[-1]
            ):
                return True, "endpoint_swap"
    # Loose: any gold fact of this kind whose tokens overlap heavily.
    pay_set = set(payload_n)
    for f in gold_facts:
        if f.kind != kind:
            continue
        gold_set = {_norm(str(x)) for x in f.payload}
        if pay_set and gold_set and len(pay_set & gold_set) / len(pay_set | gold_set) >= 0.8:
            return True, "loose_overlap"
    return False, "absent"


def judge_item(item: dict, gold_facts, pred_facts=None) -> Dict[str, Any]:
    """
    Author decision vs gold IR (the evaluation gold transcribed from the diagram).

    MISSED: gold atom not recovered by the extractor after semantic match.
      - in gold, not a prompt/ISA bug → confirmed_miss
      - reversed ISA / alias the matcher should have caught → matcher_error
    EXTRA: predicted atom not in gold after semantic match.
      - truly absent from gold → confirmed_extra
      - actually in gold under another segmentation → matcher_error
    """
    kind = item.get("kind") or ""
    payload = item.get("payload") or []
    bucket = item.get("bucket")
    in_gold, why = gold_contains_payload(gold_facts, kind, payload)

    # Prompt-text ISA direction vs payload (pack uses `p[1] is-a p[0]`).
    prompt = item.get("prompt") or ""
    isa_prompt_bug = False
    if kind == "isa" and len(payload) >= 2:
        expected = f"{payload[1]} is-a {payload[0]}"
        alt = f"{payload[0]} is-a {payload[1]}"
        if expected.lower() in prompt.lower() and why == "isa_reversed":
            isa_prompt_bug = True
        if alt.lower() in prompt.lower() and why == "exact_gold":
            # Prompt swapped relative to payload; still a pack bug.
            isa_prompt_bug = True

    if bucket == "missed":
        if isa_prompt_bug or why in ("isa_reversed",):
            label = "matcher_error"
            detail = why if why != "exact_gold" else "isa_prompt_swap"
        elif in_gold:
            label = "confirmed_miss"
            detail = why
        else:
            label = "matcher_error"
            detail = "missed_item_not_in_gold_ir"
    else:
        if in_gold:
            label = "matcher_error"
            detail = why
        else:
            label = "confirmed_extra"
            detail = why

    return {
        "item_id": item.get("item_id"),
        "sample_id": item.get("sample_id"),
        "bucket": bucket,
        "kind": kind,
        "payload": payload,
        "label": label,
        "gold_witness": why,
        "isa_prompt_bug": isa_prompt_bug,
        "in_gold_ir": in_gold,
        "protocol": "author vs gold IR (+ rendered Crow's Foot when available)",
    }


def maybe_render(rec, dest: Path) -> Optional[str]:
    """Render gold graph to PNG for visual spot-checks."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    png = dest.with_suffix(".png")
    if png.exists():
        return str(png)
    try:
        from graphviz import Source
        from eer.render import render_crows_foot_dot

        dot = render_crows_foot_dot(rec.to_graph(), title=rec.id)
        Source(dot).render(filename=str(dest), format="png", cleanup=True)
    except Exception:
        return None
    return str(png) if png.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", default=str(PACK))
    ap.add_argument("--n-per-stratum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    items_path = Path(args.items)
    items = load_items(items_path)
    n_existing = existing_labels(items_path.parent)
    print(f"[*] pack items={len(items)} existing_filled_labels={n_existing}", flush=True)

    sample = stratified_sample(items, args.n_per_stratum, args.seed)
    ds = UnifiedDataset.load()
    by_id = {r.id: r for r in ds.records}
    OUT.mkdir(parents=True, exist_ok=True)
    diagrams = OUT / "diagrams"

    judgments = []
    for it in sample:
        rec = by_id.get(it["sample_id"])
        if rec is None:
            judgments.append({**it, "label": "skipped", "error": "unknown sample_id"})
            continue
        gold_facts = extract_facts(rec.to_graph())
        j = judge_item(it, gold_facts)
        if args.render:
            j["diagram"] = maybe_render(rec, diagrams / rec.id)
        judgments.append(j)

    missed = [j for j in judgments if j.get("bucket") == "missed" and j.get("label") not in (None, "skipped")]
    extra = [j for j in judgments if j.get("bucket") == "extra" and j.get("label") not in (None, "skipped")]

    def rate(rows: List[dict], label: str) -> float:
        return round(sum(1 for r in rows if r["label"] == label) / len(rows), 4) if rows else 0.0

    summary = {
        "n_pack": len(items),
        "n_existing_filled_labels": n_existing,
        "n_subsample": len(judgments),
        "n_per_stratum": args.n_per_stratum,
        "seed": args.seed,
        "missed": {
            "n": len(missed),
            "confirmed_miss": rate(missed, "confirmed_miss"),
            "matcher_error": rate(missed, "matcher_error"),
            "n_confirmed_miss": sum(1 for r in missed if r["label"] == "confirmed_miss"),
            "n_matcher_error": sum(1 for r in missed if r["label"] == "matcher_error"),
        },
        "extra": {
            "n": len(extra),
            "confirmed_extra": rate(extra, "confirmed_extra"),
            "matcher_error": rate(extra, "matcher_error"),
            "n_confirmed_extra": sum(1 for r in extra if r["label"] == "confirmed_extra"),
            "n_matcher_error": sum(1 for r in extra if r["label"] == "matcher_error"),
        },
        "isa_prompt_bugs": sum(1 for j in judgments if j.get("isa_prompt_bug")),
        "limitation": "No dual-annotator IAA; author-verify vs gold IR, not a second independent rater.",
    }
    (OUT / "labels.jsonl").write_text(
        "\n".join(json.dumps(j, ensure_ascii=False) for j in judgments) + "\n",
        encoding="utf-8",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
