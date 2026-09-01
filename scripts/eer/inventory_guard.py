"""
Gold-free inventory-preservation accept guard for verify-then-refine.

Rejects a refined graph G' relative to draft G and fact inventory I when the
refinement deletes inventory-supported entities/relationships, invents ones
unsupported by I, or exceeds a conservative edit budget.

This is the classroom analogue of the offline gold node/edge F1 guard.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .ir import BinaryRelationship, EERGraph, ISARelationship
from .semantic_match import label_similarity
from .eval_methods.declarative_procedural import _pred_has_attr_role, inventory_as_activation_graph


def _norm(s: str) -> str:
    return re.sub(r"[_\- .]", "", (s or "").lower())


# Prose fragments that often appear as spurious inventory entities on lay paraphrases.
_JUNK_TOKENS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "then",
        "there",
        "this",
        "that",
        "these",
        "those",
        "with",
        "from",
        "into",
        "also",
        "each",
        "they",
        "them",
        "their",
        "it",
        "its",
        "we",
        "you",
        "are",
        "is",
        "was",
        "were",
        "be",
        "been",
        "have",
        "has",
        "had",
    }
)


def _is_junk_inventory_entity(name: str) -> bool:
    """Heuristic filter for lay-text inventory noise (stopwords / fragments)."""
    raw = (name or "").strip()
    if not raw:
        return True
    if len(_norm(raw)) <= 3:
        return True
    tokens = [t for t in re.split(r"[_\s]+", raw.lower()) if t]
    if not tokens:
        return True
    if all(t in _JUNK_TOKENS or len(t) <= 2 for t in tokens):
        return True
    if len(tokens) == 1 and tokens[0] in _JUNK_TOKENS:
        return True
    return False


def _filter_junk_entities(labels: Set[str]) -> Set[str]:
    return {x for x in labels if not _is_junk_inventory_entity(x)}


def _entity_labels_from_inventory(inventory: Dict[str, Any]) -> Set[str]:
    ents = inventory.get("entities") or {}
    if isinstance(ents, dict):
        return {str(k) for k in ents.keys()}
    if isinstance(ents, list):
        out = set()
        for e in ents:
            if isinstance(e, dict):
                name = e.get("name") or e.get("entity")
                if name:
                    out.add(str(name))
            elif e:
                out.add(str(e))
        return out
    return set()


def _rel_labels_from_inventory(inventory: Dict[str, Any]) -> Set[str]:
    rels = inventory.get("relationships") or []
    out: Set[str] = set()
    if isinstance(rels, dict):
        for k, v in rels.items():
            out.add(str(k))
            if isinstance(v, dict) and v.get("name"):
                out.add(str(v["name"]))
        return out
    for r in rels:
        if isinstance(r, dict):
            name = r.get("name") or r.get("relationship")
            if name:
                out.add(str(name))
        elif r:
            out.add(str(r))
    # ISA often stored separately
    for key in ("isa", "specializations", "generalizations"):
        block = inventory.get(key) or []
        if isinstance(block, list):
            for item in block:
                if isinstance(item, dict):
                    out.add("isa")
                    if item.get("superclass"):
                        out.add(str(item["superclass"]))
                    for sub in item.get("subclasses") or []:
                        out.add(str(sub))
    return out


def _graph_entity_labels(graph: EERGraph) -> Set[str]:
    return set(graph.entities.keys())


def _graph_rel_labels(graph: EERGraph) -> Set[str]:
    out: Set[str] = set()
    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            out.add(rel.name)
        elif isinstance(rel, ISARelationship):
            out.add(rel.rel_name or "IsA")
    return out


def _soft_cover(
    required: Set[str],
    present: Set[str],
    thresh: float = 0.75,
) -> Tuple[Set[str], Set[str]]:
    """
    Soft-align required labels onto present labels.

    Returns (covered_required, unmatched_present_used_as_extras_seed).
    """
    if not required:
        return set(), set(present)
    req = list(required)
    pred = list(present)
    used_p: Set[int] = set()
    covered: Set[str] = set()
    # Exact first
    pred_norm = {_norm(p): i for i, p in enumerate(pred)}
    for r in req:
        j = pred_norm.get(_norm(r))
        if j is not None and j not in used_p:
            used_p.add(j)
            covered.add(r)
    # Soft residual
    residual_r = [r for r in req if r not in covered]
    residual_p = [(i, p) for i, p in enumerate(pred) if i not in used_p]
    for r in residual_r:
        best_i = None
        best_sc = -1.0
        for i, p in residual_p:
            if i in used_p:
                continue
            sc = label_similarity(r, p)
            if sc > best_sc:
                best_sc = sc
                best_i = i
        if best_i is not None and best_sc >= thresh:
            used_p.add(best_i)
            covered.add(r)
    unmatched_present = {pred[i] for i in range(len(pred)) if i not in used_p}
    return covered, unmatched_present


def _inventory_specialized_attrs(
    inventory: Dict[str, Any],
) -> List[Tuple[str, str, str]]:
    """Return (entity, attribute, role) tuples activated from inventory."""
    act = inventory_as_activation_graph(inventory if isinstance(inventory, dict) else {})
    out: List[Tuple[str, str, str]] = []
    for ename, ent in act.entities.items():
        for attr in ent.attributes:
            role = (attr.role or "simple").lower()
            if role in ("multivalued", "composite", "derived"):
                out.append((ename, attr.name, role))
    return out


def inventory_preservation_report(
    inventory: Dict[str, Any],
    draft: EERGraph,
    refined: EERGraph,
    *,
    match_thresh: float = 0.75,
    max_entity_churn: int = 2,
    max_rel_churn: int = 2,
    max_new_entities: int = 2,
    max_new_rels: int = 2,
    filter_junk_entities: bool = True,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Compare refined vs inventory(+draft) for preservation violations.

    Violations:
      1. deletes inventory-supported entity present in draft
      2. deletes inventory-supported relationship present in draft
      3. introduces entity unsupported by inventory
      4. introduces relationship unsupported by inventory
      5. exceeds edit budget (entity/rel churn)
    """
    inv_ents = _entity_labels_from_inventory(inventory)
    inv_rels = _rel_labels_from_inventory(inventory)
    filter_junk = bool(filter_junk_entities if "filter_junk_entities" not in kwargs else kwargs.get("filter_junk_entities", True))
    if filter_junk:
        inv_ents = _filter_junk_entities(inv_ents)
    draft_ents = _graph_entity_labels(draft)
    draft_rels = _graph_rel_labels(draft)
    ref_ents = _graph_entity_labels(refined)
    ref_rels = _graph_rel_labels(refined)

    # Inventory-supported atoms that the draft actually materialized
    draft_cov_e, _ = _soft_cover(inv_ents, draft_ents, match_thresh)
    draft_cov_r, _ = _soft_cover(inv_rels, draft_rels, match_thresh)
    supported_ents = draft_cov_e
    supported_rels = draft_cov_r
    if filter_junk:
        supported_ents = _filter_junk_entities(supported_ents)

    ref_cov_e, unmatched_ref_e = _soft_cover(supported_ents, ref_ents, match_thresh)
    ref_cov_r, unmatched_ref_r = _soft_cover(supported_rels, ref_rels, match_thresh)
    deleted_ents = supported_ents - ref_cov_e
    deleted_rels = supported_rels - ref_cov_r

    # New labels in refined not covered by inventory
    inv_cov_new_e, _ = _soft_cover(ref_ents, inv_ents, match_thresh)
    # invert: which refined entities are supported by inventory?
    supported_in_ref_e, extras_e = _soft_cover(inv_ents, ref_ents, match_thresh)
    # extras_e are refined entities unmatched to any inventory entity
    introduced_ents = extras_e
    _, introduced_rels = _soft_cover(inv_rels, ref_rels, match_thresh)

    ent_churn = abs(len(ref_ents) - len(draft_ents))
    rel_churn = abs(len(ref_rels) - len(draft_rels))

    reasons: List[str] = []
    if deleted_ents:
        reasons.append(f"deleted inventory entities: {sorted(deleted_ents)[:5]}")
    if deleted_rels:
        reasons.append(f"deleted inventory relationships: {sorted(deleted_rels)[:5]}")
    if len(introduced_ents) > max_new_entities:
        reasons.append(
            f"introduced unsupported entities ({len(introduced_ents)}>{max_new_entities}): "
            f"{sorted(introduced_ents)[:5]}"
        )
    if len(introduced_rels) > max_new_rels:
        reasons.append(
            f"introduced unsupported relationships ({len(introduced_rels)}>{max_new_rels}): "
            f"{sorted(introduced_rels)[:5]}"
        )
    if ent_churn > max_entity_churn:
        reasons.append(f"entity edit budget exceeded ({ent_churn}>{max_entity_churn})")
    if rel_churn > max_rel_churn:
        reasons.append(f"relationship edit budget exceeded ({rel_churn}>{max_rel_churn})")

    for ename, aname, role in _inventory_specialized_attrs(inventory):
        if not _pred_has_attr_role(refined, ename, aname, role):
            reasons.append(f"dropped inventory {role} attribute {ename}.{aname}")

    accept = len(reasons) == 0
    return {
        "accept": accept,
        "reasons": reasons,
        "deleted_entities": sorted(deleted_ents),
        "deleted_relationships": sorted(deleted_rels),
        "introduced_entities": sorted(introduced_ents),
        "introduced_relationships": sorted(introduced_rels),
        "entity_churn": ent_churn,
        "relationship_churn": rel_churn,
        "n_inventory_entities": len(inv_ents),
        "n_inventory_relationships": len(inv_rels),
        "n_supported_entities": len(supported_ents),
        "n_supported_relationships": len(supported_rels),
    }


def apply_inventory_guard(
    inventory: Dict[str, Any],
    draft: EERGraph,
    refined: EERGraph,
    draft_scores: Dict[str, float],
    refined_scores: Dict[str, float],
    **kwargs: Any,
) -> Tuple[Dict[str, float], bool, str, Dict[str, Any]]:
    """
    Accept refined scores only if inventory preservation passes.

    Returns (chosen_scores, accepted, reason, report).
    """
    report = inventory_preservation_report(inventory, draft, refined, **kwargs)
    if report["accept"]:
        return (
            refined_scores,
            True,
            "accept refine (inventory preserved)",
            report,
        )
    # Optional: accept when RC improves and structure is non-decreasing.
    allow_override = bool(kwargs.get("allow_proc_gain_override"))
    proc_min = float(kwargs.get("proc_gain_min") or 0.0)
    if allow_override:
        dn = float(refined_scores.get("node_f1", 0)) - float(
            draft_scores.get("node_f1", 0)
        )
        de = float(refined_scores.get("edge_f1", 0)) - float(
            draft_scores.get("edge_f1", 0)
        )
        dp = float(refined_scores.get("procedural", 0)) - float(
            draft_scores.get("procedural", 0)
        )
        if dp >= proc_min and dn >= -1e-9 and de >= -1e-9:
            return (
                refined_scores,
                True,
                f"accept refine (proc gain {dp:+.3f} overrides inventory)",
                report,
            )
    why = "; ".join(report["reasons"][:3]) or "inventory violation"
    return draft_scores, False, f"reject refine ({why})", report


def classify_repair(
    draft_scores: Dict[str, float],
    refined_scores: Dict[str, float],
    accepted: bool,
) -> str:
    """
    Label a refine attempt as beneficial / harmful / neutral / rejected_harmful.

    beneficial: structure non-decreasing and procedure increases
    harmful: structure drops (node or edge)
    neutral: structure flat, procedure flat
    rejected_*: same labels when guard rejected (counterfactual refine)
    """
    dn = float(refined_scores.get("node_f1", 0)) - float(draft_scores.get("node_f1", 0))
    de = float(refined_scores.get("edge_f1", 0)) - float(draft_scores.get("edge_f1", 0))
    dp = float(refined_scores.get("procedural", 0)) - float(
        draft_scores.get("procedural", 0)
    )
    structure_drop = dn < -1e-9 or de < -1e-9
    structure_up = dn > 1e-9 or de > 1e-9
    if structure_drop:
        label = "harmful"
    elif dp > 1e-9 and not structure_drop:
        label = "beneficial"
    elif structure_up and dp >= -1e-9:
        label = "beneficial"
    else:
        label = "neutral"
    if not accepted:
        return f"rejected_{label}"
    return label
