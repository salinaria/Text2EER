"""
Self-consistency variance as an ambiguity signal.

Run reconstruction N times (or compare N provided reconstructions). High
variance ⇒ underspecified / ambiguous text; low variance ⇒ determinate text.
Separates ambiguity from hallucination when paired with faithfulness metrics.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Sequence

from ..evaluator import graph_edit_distance
from ..facts import extract_facts, fact_precision_recall_f1
from ..ir import EERGraph


def _entity_jaccard(a: EERGraph, b: EERGraph) -> float:
    sa = {n.lower() for n in a.entities}
    sb = {n.lower() for n in b.entities}
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def score_self_consistency(
    gold: EERGraph,
    reconstructions: Sequence[EERGraph],
    text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Measure variance across multiple reconstructions of the same text.

    Parameters
    ----------
    reconstructions :
        At least 2 predicted graphs from the same text (different seeds / temps).
        If only one is available, returns a degraded single-sample report.
    """
    n = len(reconstructions)
    if n == 0:
        return {
            "method": "self_consistency",
            "n_samples": 0,
            "ambiguity_score": None,
            "error": "no reconstructions provided",
        }

    f1s = [fact_precision_recall_f1(r, gold)["f1"] for r in reconstructions]
    geds = [graph_edit_distance(r, gold)["ged_normalized"] for r in reconstructions]

    pairwise_j = []
    for i in range(n):
        for j in range(i + 1, n):
            pairwise_j.append(_entity_jaccard(reconstructions[i], reconstructions[j]))

    if n == 1:
        return {
            "method": "self_consistency",
            "n_samples": 1,
            "mean_f1_vs_gold": round(f1s[0], 4),
            "mean_ged_vs_gold": round(geds[0], 4),
            "ambiguity_score": None,
            "note": "need n>=2 reconstructions to estimate ambiguity variance",
            "text_length": len(text) if text else None,
        }

    f1_std = statistics.pstdev(f1s)
    ged_std = statistics.pstdev(geds)
    mean_pairwise = statistics.mean(pairwise_j) if pairwise_j else 1.0
    # Ambiguity: high F1/GED variance OR low pairwise agreement
    ambiguity = round(0.5 * (f1_std + ged_std) + 0.5 * (1.0 - mean_pairwise), 4)

    # Consensus facts: facts present in >= half of reconstructions
    fact_sets = [extract_facts(r) for r in reconstructions]
    all_canon = {}
    for fs in fact_sets:
        for f in fs:
            c = f.canonical()
            all_canon[c] = all_canon.get(c, 0) + 1
    threshold = max(1, (n + 1) // 2)
    consensus = {c for c, cnt in all_canon.items() if cnt >= threshold}
    gold_canon = {f.canonical() for f in extract_facts(gold)}
    cons_p = len(consensus & gold_canon) / len(consensus) if consensus else 0.0
    cons_r = len(consensus & gold_canon) / len(gold_canon) if gold_canon else 0.0

    return {
        "method": "self_consistency",
        "n_samples": n,
        "mean_f1_vs_gold": round(statistics.mean(f1s), 4),
        "std_f1_vs_gold": round(f1_std, 4),
        "mean_ged_vs_gold": round(statistics.mean(geds), 4),
        "std_ged_vs_gold": round(ged_std, 4),
        "mean_pairwise_entity_jaccard": round(mean_pairwise, 4),
        "ambiguity_score": ambiguity,
        "consensus_precision": round(cons_p, 4),
        "consensus_recall": round(cons_r, 4),
        "interpretation": (
            "high ambiguity_score ⇒ text underspecified; "
            "pair with faithfulness to separate ambiguity from hallucination"
        ),
        "text_length": len(text) if text else None,
    }


def majority_vote_graph(
    reconstructions: Sequence[EERGraph],
    min_votes: Optional[int] = None,
) -> EERGraph:
    """
    Gold-free consensus graph: keep entities and edges present in at least
    ``min_votes`` independent reconstructions (default: majority, i.e. 2 of 3).
    """
    import re
    from collections import Counter, defaultdict

    from ..ir import (
        Attribute,
        BinaryRelationship,
        Entity,
        ISARelationship,
    )

    n = len(reconstructions)
    if n == 0:
        return EERGraph()
    k = min_votes if min_votes is not None else max(1, (n + 1) // 2)

    def norm(s: str) -> str:
        return re.sub(r"[_\- .]", "", (s or "").lower())

    ent_votes: Counter = Counter()
    ent_obj: Dict[str, Entity] = {}
    attr_votes: Counter = Counter()
    attr_obj: Dict[tuple, Attribute] = {}
    pk_votes: Counter = Counter()
    weak_votes: Counter = Counter()
    bin_votes: Counter = Counter()
    bin_meta: Dict[tuple, list] = defaultdict(list)
    isa_votes: Counter = Counter()
    isa_super: Dict[tuple, str] = {}

    for g in reconstructions:
        seen_e = set()
        for name, ent in g.entities.items():
            key = norm(name)
            if not key or key in seen_e:
                continue
            seen_e.add(key)
            ent_votes[key] += 1
            if key not in ent_obj or len(ent.attributes) > len(ent_obj[key].attributes):
                ent_obj[key] = ent
            if ent.weak:
                weak_votes[key] += 1
            seen_a = set()
            for attr in ent.attributes:
                ak = (key, norm(attr.name))
                if not attr.name or ak[1] in seen_a:
                    continue
                seen_a.add(ak[1])
                attr_votes[ak] += 1
                attr_obj[ak] = attr
            for pk in ent.primary_keys:
                pk_votes[(key, norm(pk))] += 1
        seen_b = set()
        for rel in g.relationships:
            if isinstance(rel, BinaryRelationship):
                ents = tuple(sorted(norm(e) for e in rel.entities if e))
                if len(ents) < 2 or ents in seen_b:
                    continue
                seen_b.add(ents)
                bin_votes[ents] += 1
                bin_meta[ents].append(rel)
            elif isinstance(rel, ISARelationship):
                super_k = norm(rel.superclass)
                for sub in rel.subclasses:
                    pair = (super_k, norm(sub))
                    if not pair[0] or not pair[1]:
                        continue
                    isa_votes[pair] += 1
                    isa_super[pair] = rel.superclass

    keep = {ek for ek, c in ent_votes.items() if c >= k}
    out = EERGraph()
    for ek in keep:
        src = ent_obj[ek]
        attrs = [
            Attribute(
                name=attr_obj[ak].name,
                role=attr_obj[ak].role,
                composite_of=attr_obj[ak].composite_of,
                data_type=attr_obj[ak].data_type,
            )
            for ak, c in attr_votes.items()
            if ak[0] == ek and c >= k
        ]
        pks = [pk for (e, pk), c in pk_votes.items() if e == ek and c >= k]
        # Recover original PK names from the representative entity when possible.
        pk_names = []
        src_pk_norm = {norm(p): p for p in src.primary_keys}
        for pk in pks:
            pk_names.append(src_pk_norm.get(pk, pk))
        out.entities[src.name] = Entity(
            name=src.name,
            attributes=attrs or list(src.attributes),
            primary_keys=pk_names or list(src.primary_keys),
            weak=weak_votes[ek] >= k,
        )

    name_of = {norm(n): n for n in out.entities}
    for ents, c in bin_votes.items():
        if c < k or any(e not in name_of for e in ents):
            continue
        samples = bin_meta[ents]
        names = Counter(r.name for r in samples)
        rel0 = samples[0]
        out.relationships.append(
            BinaryRelationship(
                name=names.most_common(1)[0][0],
                entities=[name_of[e] for e in ents],
                cardinality=list(rel0.cardinality),
                participation=list(rel0.participation),
                attributes=list(rel0.attributes),
                weak=sum(1 for r in samples if r.weak) >= k,
            )
        )
    isa_groups: Dict[str, List[str]] = defaultdict(list)
    for (sup, sub), c in isa_votes.items():
        if c >= k and sup in name_of and sub in name_of:
            isa_groups[sup].append(name_of[sub])
    for sup, subs in isa_groups.items():
        out.relationships.append(
            ISARelationship(
                superclass=name_of[sup],
                subclasses=sorted(set(subs)),
            )
        )
    out.compute_metrics()
    return out


def collect_reconstructions_via_extractor(
    text: str,
    n: int = 3,
    temperature: float = 0.7,
    model: Optional[str] = None,
) -> List[EERGraph]:
    """
    Optional live sampling: call the extractor N times with temperature > 0.

    Expensive; used only when --live-self-consistency is passed to the runner.
    """
    from ..extractor import extract_from_text
    from ..pipeline import canonicalize_and_validate

    graphs: List[EERGraph] = []
    for _ in range(n):
        result = extract_from_text(text, model=model, temperature=temperature)
        pipe = canonicalize_and_validate(result.raw_json, source_text=text)
        graphs.append(pipe.graph)
    return graphs
