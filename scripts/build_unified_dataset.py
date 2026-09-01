#!/usr/bin/env python3
"""
Build unified Text-to-EERD dataset (v2 noisy-channel).

Pipeline:
  1. Audit real-world 827 for existing human paired text
  2. Load gold graphs (books, internet, benchmark, synthetic)
  3. Generate text *pools* per graph (no pre-assigned noise tier)
  4. Measure channel θ on each candidate (explicitness, lexical, scatter)
  5. Fit P(G) structural prior + splits + discriminator

Usage::

    python3 build_unified_dataset.py
    python3 build_unified_dataset.py --no-nl          # graphs only; run generate_dataset_texts.py first
    python3 build_unified_dataset.py --legacy-templates  # deprecated template path (offline only)
    python3 build_unified_dataset.py --pool-size 4 --use-nli
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eer import UnifiedDataset
from eer.audit import audit_corpus, save_audit
from eer.discriminator import HumanStyleDiscriminator
from eer.prior import SchemaPrior
from eer.splits import build_splits, save_splits


def compute_corpus_stats(dataset: UnifiedDataset) -> dict:
    """Aggregate corpus + channel statistics."""
    gold = dataset.with_gold()
    source_counts = Counter(r.source for r in dataset)

    expl_rates = []
    lex_dist = []
    scatter = []

    for rec in gold:
        cp = rec.channel_params or {}
        if cp.get("explicitness_rate") is not None:
            expl_rates.append(cp["explicitness_rate"])
        if cp.get("lexical_distance") is not None:
            lex_dist.append(cp["lexical_distance"])
        if cp.get("discourse_scatter") is not None:
            scatter.append(cp["discourse_scatter"])

    n = len(gold) or 1
    return {
        "version": "2.0",
        "framework": "noisy_channel",
        "total_records": len(dataset),
        "records_with_gold": len(gold),
        "text_tiers": {
            "human_text": len(dataset.human_text_tier()),
            "synthetic_on_real_graph": len(dataset.synthetic_on_real_graph_tier()),
            "benchmark_synthetic": len(dataset.benchmark_synthetic_tier()),
            "synthetic_only": len([r for r in dataset if r.text_tier == "synthetic_only"]),
        },
        "source_counts": dict(source_counts),
        "channel_stats": {
            "mean_explicitness_rate": round(sum(expl_rates) / len(expl_rates), 4) if expl_rates else 0,
            "mean_lexical_distance": round(sum(lex_dist) / len(lex_dist), 4) if lex_dist else 0,
            "mean_discourse_scatter": round(sum(scatter) / len(scatter), 4) if scatter else 0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v2 noisy-channel dataset")
    parser.add_argument("--no-nl", action="store_true", help="Skip text pool generation")
    parser.add_argument("--legacy-templates", action="store_true",
                        help="Use deprecated template text gen (not LLM+RAG)")
    parser.add_argument("--stats-only", action="store_true")
    parser.add_argument("--pool-size", type=int, default=6, help="Candidates per graph pool")
    parser.add_argument("--use-nli", action="store_true", help="Use NLI model for explicitness (slow)")
    args = parser.parse_args()

    print("[1/6] Auditing corpus for human paired text...")
    audit = audit_corpus()
    audit_path = save_audit(audit)
    print(f"      Human-text tier: {audit.with_human_text} records")
    print(f"      Synthetic-on-real-graph: {len(audit.synthetic_on_real_graph_ids)}")
    print(f"      → {audit_path}")

    print("[2/6] Building unified dataset with text pools...")
    dataset = UnifiedDataset.build(
        generate_nl=not args.no_nl,
        pool_size=args.pool_size,
        use_nli=args.use_nli,
        use_llm_rag=not args.legacy_templates,
        load_pools=True,
        legacy_templates=args.legacy_templates,
    )

    stats = compute_corpus_stats(dataset)
    print(f"\n{'='*60}")
    print("NOISY-CHANNEL DATASET SUMMARY")
    print(f"{'='*60}")
    print(json.dumps(stats, indent=2))

    if args.stats_only:
        return

    index_path = dataset.save()
    stats_path = index_path.parent / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"\n[*] Wrote index → {index_path}")
    print(f"[*] Wrote stats → {stats_path}")

    print("[3/6] Building splits...")
    splits = build_splits(dataset)
    splits_path = save_splits(splits)
    print(f"[*] Wrote splits → {splits_path}")

    print("[4/6] Fitting P(G) structural prior...")
    human_graphs = [r.to_graph() for r in dataset.filter("books") + dataset.filter("internet")]
    prior = SchemaPrior().fit(human_graphs)
    prior_path = index_path.parent / "schema_prior.pkl"
    prior.save(prior_path)
    prior.save_report(index_path.parent / "schema_prior_report.json")
    print(f"[*] Wrote schema prior → {prior_path}")

    print("[5/6] Training human-style discriminator...")
    canon = dataset.fit_canonicalizer()
    generated = [r.to_graph() for r in dataset.filter("benchmark")]
    disc = HumanStyleDiscriminator().fit(human_graphs, generated, canonicalizer=canon)
    disc.save(index_path.parent / "discriminator.pkl")
    disc.save_report_json(index_path.parent / "discriminator_report.json")

    print("[6/6] Saving label corpus...")
    with open(index_path.parent / "label_corpus.json", "w", encoding="utf-8") as f:
        json.dump(
            {"entity_labels": dict(canon.entity_labels.most_common(200)),
             "relationship_labels": dict(canon.relationship_labels.most_common(200))},
            f, indent=2,
        )
    print("[*] Done.")


if __name__ == "__main__":
    main()
