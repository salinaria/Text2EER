"""
Challenge 2 — Downstream query capability.

Generate plausible analytical questions for the domain and check whether the
predicted schema structurally supports the JOINs those queries would need
(entities present + relationship path / FK-linkable).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Set, Tuple

from ..ir import BinaryRelationship, EERGraph, ISARelationship


def _adjacency(graph: EERGraph) -> Dict[str, Set[str]]:
    """Undirected entity adjacency from relationships + ISA."""
    adj: Dict[str, Set[str]] = {n: set() for n in graph.entities}
    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            ents = [e for e in rel.entities if e in adj]
            for a, b in combinations(ents, 2):
                adj[a].add(b)
                adj[b].add(a)
        elif isinstance(rel, ISARelationship):
            if rel.superclass in adj:
                for sub in rel.subclasses:
                    if sub in adj:
                        adj[rel.superclass].add(sub)
                        adj[sub].add(rel.superclass)
    return adj


def _connected(adj: Dict[str, Set[str]], a: str, b: str) -> bool:
    if a not in adj or b not in adj:
        return False
    if a == b:
        return True
    seen = {a}
    stack = [a]
    while stack:
        cur = stack.pop()
        for nxt in adj[cur]:
            if nxt == b:
                return True
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def _gold_query_pairs(gold: EERGraph) -> List[Tuple[str, str]]:
    """Derive 1-hop query pairs from gold relationships."""
    pairs: List[Tuple[str, str]] = []
    for rel in gold.relationships:
        if isinstance(rel, BinaryRelationship) and len(rel.entities) >= 2:
            pairs.append((rel.entities[0], rel.entities[1]))
        elif isinstance(rel, ISARelationship):
            for sub in rel.subclasses:
                pairs.append((rel.superclass, sub))
    uniq = []
    seen = set()
    for a, b in pairs:
        key = tuple(sorted((a.lower(), b.lower())))
        if key not in seen:
            seen.add(key)
            uniq.append((a, b))
    return uniq


def _gold_two_hop_pairs(gold: EERGraph, limit: int = 12) -> List[Tuple[str, str, str]]:
    """
    2-hop query triples (A-B-C): harder multi-join analytical questions.
    Returns (a, mid, c) entity names.
    """
    adj = _adjacency(gold)
    hops: List[Tuple[str, str, str]] = []
    seen = set()
    for mid, nbrs in adj.items():
        nbr_list = sorted(nbrs)
        for i, a in enumerate(nbr_list):
            for c in nbr_list[i + 1 :]:
                key = tuple(sorted((a.lower(), mid.lower(), c.lower())))
                if key in seen:
                    continue
                seen.add(key)
                hops.append((a, mid, c))
    # Prefer diverse endpoints
    hops.sort(key=lambda t: (t[0].lower(), t[2].lower(), t[1].lower()))
    return hops[:limit]


def _entity_has_pk(graph: EERGraph, name: str) -> bool:
    ent = graph.entities.get(name)
    return bool(ent and ent.primary_keys)


def _resolve_name(name: str, graph: EERGraph) -> str | None:
    """Fuzzy resolve entity name into predicted graph."""
    import re

    def n(s: str) -> str:
        return re.sub(r"[_\- .]", "", s.lower())

    target = n(name)
    for ent in graph.entities:
        if n(ent) == target:
            return ent
    for ent in graph.entities:
        if target in n(ent) or n(ent) in target:
            return ent
    return None


def score_downstream_queries(
    predicted: EERGraph,
    gold: EERGraph,
    include_two_hop: bool = True,
    require_pk: bool = True,
) -> Dict[str, Any]:
    """
    For each gold relationship pair (and optional 2-hop paths), check whether
    the predicted schema supports the JOIN.

    Hardened mode (default):
      - entities present
      - explicit path OR FK-link
      - PK ready on join endpoints (require_pk)
      - 2-hop queries included (include_two_hop)
    """
    pairs = _gold_query_pairs(gold)
    two_hops = _gold_two_hop_pairs(gold) if include_two_hop else []

    if not pairs and not two_hops:
        return {
            "method": "downstream_queries",
            "query_support_rate": 1.0,
            "query_support_rate_1hop": 1.0,
            "query_support_rate_1hop_strict": 1.0,
            "query_support_rate_2hop": 1.0,
            "query_support_rate_2hop_strict": 1.0,
            "query_support_rate_loose": 1.0,
            "query_support_rate_strict": 1.0,
            "n_queries": 0,
            "n_queries_1hop": 0,
            "n_queries_2hop": 0,
            "n_supported": 0,
            "details": [],
            "hardened": True,
            "pk_ready_rate": 1.0,
        }

    adj = _adjacency(predicted)
    details: List[Dict[str, Any]] = []
    supported_1 = 0
    supported_1_strict = 0

    for a, b in pairs:
        ra = _resolve_name(a, predicted)
        rb = _resolve_name(b, predicted)
        entities_ok = ra is not None and rb is not None
        path_ok = entities_ok and _connected(adj, ra, rb)  # type: ignore[arg-type]
        pk_link = False
        if entities_ok and not path_ok:
            ea, eb = predicted.entities[ra], predicted.entities[rb]  # type: ignore[index]
            a_attrs = {x.name.lower() for x in ea.attributes} | {p.lower() for p in ea.primary_keys}
            b_attrs = {x.name.lower() for x in eb.attributes} | {p.lower() for p in eb.primary_keys}
            if any(f"{rb.lower()}_" in attr or attr.endswith("_id") for attr in a_attrs):
                pk_link = True
            if any(f"{ra.lower()}_" in attr or attr.endswith("_id") for attr in b_attrs):
                pk_link = True
        path_or_fk = bool(path_ok or pk_link)
        pk_ok = (
            (not require_pk)
            or (
                entities_ok
                and _entity_has_pk(predicted, ra)  # type: ignore[arg-type]
                and _entity_has_pk(predicted, rb)  # type: ignore[arg-type]
            )
        )
        ok_loose = path_or_fk
        ok_strict = bool(path_or_fk and pk_ok)
        supported_1 += int(ok_loose)
        supported_1_strict += int(ok_strict)
        details.append(
            {
                "query": f"JOIN {a} with {b}",
                "hop": 1,
                "resolved": [ra, rb],
                "entities_present": entities_ok,
                "path_or_fk": path_or_fk,
                "pk_ready": pk_ok,
                "supported_loose": ok_loose,
                "supported_strict": ok_strict,
            }
        )

    supported_2 = 0
    supported_2_strict = 0
    for a, mid, c in two_hops:
        ra = _resolve_name(a, predicted)
        rm = _resolve_name(mid, predicted)
        rc = _resolve_name(c, predicted)
        entities_ok = ra is not None and rm is not None and rc is not None
        path_ok = (
            entities_ok
            and _connected(adj, ra, rm)  # type: ignore[arg-type]
            and _connected(adj, rm, rc)  # type: ignore[arg-type]
        )
        pk_ok = (
            (not require_pk)
            or (
                entities_ok
                and _entity_has_pk(predicted, ra)  # type: ignore[arg-type]
                and _entity_has_pk(predicted, rm)  # type: ignore[arg-type]
                and _entity_has_pk(predicted, rc)  # type: ignore[arg-type]
            )
        )
        ok_loose = bool(path_ok)
        ok_strict = bool(path_ok and pk_ok)
        supported_2 += int(ok_loose)
        supported_2_strict += int(ok_strict)
        details.append(
            {
                "query": f"JOIN {a}-{mid}-{c} (2-hop)",
                "hop": 2,
                "resolved": [ra, rm, rc],
                "entities_present": entities_ok,
                "path_or_fk": path_ok,
                "pk_ready": pk_ok,
                "supported_loose": ok_loose,
                "supported_strict": ok_strict,
            }
        )

    n1, n2 = len(pairs), len(two_hops)
    n_all = n1 + n2
    supported_all_loose = supported_1 + supported_2
    supported_all_strict = supported_1_strict + supported_2_strict

    # Legacy-compatible primary rate: hardened strict (discriminative)
    primary_rate = (
        round(supported_all_strict / n_all, 4) if n_all else 1.0
    )

    join_entities = set()
    for a, b in pairs:
        ra, rb = _resolve_name(a, predicted), _resolve_name(b, predicted)
        if ra:
            join_entities.add(ra)
        if rb:
            join_entities.add(rb)
    pk_ready = sum(1 for e in join_entities if predicted.entities[e].primary_keys)
    pk_rate = pk_ready / len(join_entities) if join_entities else 1.0

    return {
        "method": "downstream_queries",
        "query_support_rate": primary_rate,
        "query_support_rate_1hop": round(supported_1 / n1, 4) if n1 else 1.0,
        "query_support_rate_1hop_strict": round(supported_1_strict / n1, 4) if n1 else 1.0,
        "query_support_rate_2hop": round(supported_2 / n2, 4) if n2 else 1.0,
        "query_support_rate_2hop_strict": round(supported_2_strict / n2, 4) if n2 else 1.0,
        "query_support_rate_loose": round(supported_all_loose / n_all, 4) if n_all else 1.0,
        "query_support_rate_strict": primary_rate,
        "pk_ready_rate": round(pk_rate, 4),
        "n_queries": n_all,
        "n_queries_1hop": n1,
        "n_queries_2hop": n2,
        "n_supported": supported_all_strict,
        "hardened": True,
        "details": details,
    }
