#!/usr/bin/env python3
"""
Semantic (soft) matching of EER facts between gold and predicted graphs.

Exact canonical match still wins; remaining same-kind facts are paired by
label similarity (token overlap, edit ratio, acronyms) plus entity alignment
and cardinality value normalization (one↔1, many↔N).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple

from .facts import Fact, _match_facts, _norm

Canon = Tuple[str, Tuple[str, ...]]
MatcherKind = Literal["greedy", "hungarian"]

# Soft-match thresholds (0–1). Documented in the semantic error report.
THRESH = {
    "entity": 0.55,
    "attribute": 0.50,
    "key": 0.50,
    "relationship": 0.50,
    "isa": 0.55,
    "weak": 0.55,
    "weak_relationship": 0.50,
    "attribute_role": 0.50,
    "default": 0.55,
}

# Sensitivity sweep thresholds used in matching-robustness experiments.
SENSITIVITY_THRESHOLDS = (0.8, 0.9, 0.95)


def _soft(s: str) -> str:
    """Lowercase with separators collapsed to spaces."""
    s = re.sub(r"[_\-./]+", " ", s.strip().lower())
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokens(s: str) -> List[str]:
    soft = _soft(s)
    toks = re.findall(r"[a-z0-9]+", soft)
    # also split glued camel leftovers already handled; drop empties
    return [t for t in toks if t]


def _acronym(tokens: List[str]) -> str:
    return "".join(t[0] for t in tokens if t)


def _card_norm(v: str) -> str:
    """Normalize cardinality / participation surface forms."""
    x = _soft(str(v)).replace(" ", "")
    aliases = {
        "one": "1",
        "1": "1",
        "exactlyone": "1",
        "atmostone": "1",
        "many": "n",
        "n": "n",
        "m": "n",
        "*": "n",
        "multiple": "n",
        "several": "n",
        "two": "2",
        "2": "2",
        "zero": "0",
        "0": "0",
        "total": "total",
        "partial": "partial",
        "mandatory": "total",
        "optional": "partial",
    }
    return aliases.get(x, x)


def label_similarity(a: str, b: str) -> float:
    """
    Combined string similarity in [0, 1] for entity/attr/rel labels.
    Exact normalized match → 1.0; acronyms and token overlap boost short labels.
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if _norm(a) == _norm(b):
        return 1.0

    sa, sb = _soft(a), _soft(b)
    na, nb = _norm(a), _norm(b)
    ta, tb = _tokens(a), _tokens(b)

    seq = SequenceMatcher(None, sa, sb).ratio()
    seq_n = SequenceMatcher(None, na, nb).ratio()

    jacc = 0.0
    if ta and tb:
        sa_set, sb_set = set(ta), set(tb)
        jacc = len(sa_set & sb_set) / len(sa_set | sb_set)

    # Acronym: SSN ↔ social security number
    acr = 0.0
    if ta and tb:
        if len(ta) == 1 and len(ta[0]) <= 5 and _acronym(tb) == ta[0]:
            acr = 0.95
        elif len(tb) == 1 and len(tb[0]) <= 5 and _acronym(ta) == tb[0]:
            acr = 0.95
        # Cname ↔ company_name (leading initials + shared stem)
        elif len(ta) == 1 and len(tb) >= 2 and ta[0][0] == tb[0][0] and ta[0][1:] in "".join(tb):
            acr = max(acr, 0.75)
        elif len(tb) == 1 and len(ta) >= 2 and tb[0][0] == ta[0][0] and tb[0][1:] in "".join(ta):
            acr = max(acr, 0.75)

    # Containment after norm (companyname contains cname partially handled by seq)
    contain = 0.0
    if na in nb or nb in na:
        contain = 0.7 + 0.3 * (min(len(na), len(nb)) / max(len(na), len(nb)))

    return max(seq, seq_n, jacc, acr, contain)


def _greedy_pairs(
    scores: List[Tuple[float, int, int]],
    n_left: int,
    n_right: int,
    thresh: float,
) -> List[Tuple[int, int, float]]:
    """Greedy 1–1 matching from (score, i, j) descending."""
    used_l: Set[int] = set()
    used_r: Set[int] = set()
    pairs: List[Tuple[int, int, float]] = []
    for score, i, j in sorted(scores, key=lambda t: -t[0]):
        if score < thresh:
            break
        if i in used_l or j in used_r:
            continue
        used_l.add(i)
        used_r.add(j)
        pairs.append((i, j, score))
    return pairs


def _hungarian_pairs(
    scores: List[Tuple[float, int, int]],
    n_left: int,
    n_right: int,
    thresh: float,
) -> List[Tuple[int, int, float]]:
    """
    Optimal bipartite matching (Hungarian / linear_sum_assignment).

    Maximizes total similarity; pairs below ``thresh`` are discarded after
    assignment so the threshold semantics stay comparable to greedy.
    """
    if n_left <= 0 or n_right <= 0 or not scores:
        return []

    # Build dense score matrix (0 = no edge).
    mat = [[0.0] * n_right for _ in range(n_left)]
    for score, i, j in scores:
        if 0 <= i < n_left and 0 <= j < n_right:
            if score > mat[i][j]:
                mat[i][j] = float(score)

    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        cost = -np.asarray(mat, dtype=float)
        row_ind, col_ind = linear_sum_assignment(cost)
        pairs: List[Tuple[int, int, float]] = []
        for i, j in zip(row_ind.tolist(), col_ind.tolist()):
            sc = mat[i][j]
            if sc >= thresh:
                pairs.append((i, j, sc))
        return pairs
    except Exception:
        # Pure-Python fallback: greedy is already implemented; for small
        # matrices we still prefer optimality via a simple DP-free Kuhn pass.
        return _kuhn_munkres_pairs(mat, thresh)


def _kuhn_munkres_pairs(
    mat: List[List[float]], thresh: float
) -> List[Tuple[int, int, float]]:
    """Minimal Kuhn–Munkres for rectangular non-negative similarity matrices."""
    n_left = len(mat)
    n_right = len(mat[0]) if mat else 0
    if n_left == 0 or n_right == 0:
        return []

    # Convert to square cost (minimize negative similarity).
    n = max(n_left, n_right)
    INF = 1e9
    cost = [[INF] * n for _ in range(n)]
    for i in range(n_left):
        for j in range(n_right):
            cost[i][j] = -mat[i][j]

    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: List[Tuple[int, int, float]] = []
    for j in range(1, n + 1):
        i = p[j]
        if i == 0:
            continue
        ii, jj = i - 1, j - 1
        if ii < n_left and jj < n_right:
            sc = mat[ii][jj]
            if sc >= thresh:
                pairs.append((ii, jj, sc))
    return pairs


def _match_pairs(
    scores: List[Tuple[float, int, int]],
    n_left: int,
    n_right: int,
    thresh: float,
    matcher: MatcherKind = "greedy",
) -> List[Tuple[int, int, float]]:
    """Dispatch greedy vs Hungarian bipartite pairing."""
    if matcher == "hungarian":
        return _hungarian_pairs(scores, n_left, n_right, thresh)
    return _greedy_pairs(scores, n_left, n_right, thresh)


def uniform_thresholds(value: float) -> Dict[str, float]:
    """Build a threshold dict with the same cutoff for every fact kind."""
    return {k: float(value) for k in THRESH}


@dataclass
class SemanticMatchResult:
    """Exact + soft match outcome for one gold/pred pair."""

    exact_matched: Set[Canon]
    soft_matched: List[Tuple[Canon, Canon, float, str]]  # gold_c, pred_c, score, reason
    missed: Set[Canon]
    extras: Set[Canon]
    entity_alignment: Dict[str, str]  # gold_norm_ent -> pred_norm_ent

    @property
    def n_exact(self) -> int:
        return len(self.exact_matched)

    @property
    def n_soft(self) -> int:
        return len(self.soft_matched)

    @property
    def n_matched(self) -> int:
        return self.n_exact + self.n_soft


def match_facts_semantic(
    pred_facts: Set[Fact],
    gold_facts: Set[Fact],
    thresholds: Optional[Dict[str, float]] = None,
    matcher: MatcherKind = "greedy",
) -> SemanticMatchResult:
    """
    Match pred facts to gold facts with exact then semantic soft pairing.

    ``matcher`` selects greedy (default, paper baseline) or Hungarian optimal
    assignment for same-kind residual pairing.

    Returns unmatched gold (missed) and unmatched pred (extras) after soft match.
    """
    th = {**THRESH, **(thresholds or {})}
    pred_map = {f.canonical(): f for f in pred_facts}
    gold_map = {f.canonical(): f for f in gold_facts}

    exact, missed0, extras0 = _match_facts(pred_facts, gold_facts)
    # missed0/extras0 are canonical keys
    missed: Set[Canon] = set(missed0)
    extras: Set[Canon] = set(extras0)
    soft: List[Tuple[Canon, Canon, float, str]] = []
    ent_align: Dict[str, str] = {}

    # Seed entity alignment from exact entity matches
    for c in exact:
        if c[0] == "entity" and c[1]:
            ent_align[c[1][0]] = c[1][0]

    def _take(g_c: Canon, p_c: Canon, score: float, reason: str) -> None:
        if g_c not in missed or p_c not in extras:
            return
        missed.discard(g_c)
        extras.discard(p_c)
        soft.append((g_c, p_c, round(score, 4), reason))

    # --- Phase 1: soft-match entities ---
    g_ents = [c for c in missed if c[0] == "entity"]
    p_ents = [c for c in extras if c[0] == "entity"]
    scores: List[Tuple[float, int, int]] = []
    for i, gc in enumerate(g_ents):
        g_lab = gold_map[gc].payload[0]
        for j, pc in enumerate(p_ents):
            p_lab = pred_map[pc].payload[0]
            scores.append((label_similarity(g_lab, p_lab), i, j))
    for i, j, sc in _match_pairs(scores, len(g_ents), len(p_ents), th["entity"], matcher=matcher):
        gc, pc = g_ents[i], p_ents[j]
        ent_align[gc[1][0]] = pc[1][0]
        _take(gc, pc, sc, "entity_label")

    def _ent_mapped(g_ent_norm: str, p_ent_norm: str) -> bool:
        if g_ent_norm == p_ent_norm:
            return True
        return ent_align.get(g_ent_norm) == p_ent_norm

    def _best_ent_score(g_ent: str, p_ent: str) -> float:
        # Compare via original labels when possible
        return 1.0 if _ent_mapped(_norm(g_ent), _norm(p_ent)) else label_similarity(g_ent, p_ent)

    # --- Phase 2: attributes / keys (entity must align or be soft-similar) ---
    for kind in ("attribute", "key"):
        g_list = [c for c in list(missed) if c[0] == kind]
        p_list = [c for c in list(extras) if c[0] == kind]
        scores = []
        for i, gc in enumerate(g_list):
            gf = gold_map[gc]
            for j, pc in enumerate(p_list):
                pf = pred_map[pc]
                ent_sc = _best_ent_score(gf.payload[0], pf.payload[0])
                if ent_sc < th["entity"]:
                    continue
                name_sc = label_similarity(gf.payload[1], pf.payload[1])
                # require both sides; weight name more
                combined = 0.35 * ent_sc + 0.65 * name_sc
                if _ent_mapped(_norm(gf.payload[0]), _norm(pf.payload[0])):
                    combined = max(combined, name_sc)
                scores.append((combined, i, j))
        for i, j, sc in _match_pairs(scores, len(g_list), len(p_list), th[kind], matcher=matcher):
            _take(g_list[i], p_list[j], sc, f"{kind}_label")

    # --- Phase 3: relationships (name + endpoint entities) ---
    g_rels = [c for c in list(missed) if c[0] == "relationship"]
    p_rels = [c for c in list(extras) if c[0] == "relationship"]
    scores = []
    for i, gc in enumerate(g_rels):
        gf = gold_map[gc]
        g_name = gf.payload[0]
        g_ends = list(gf.payload[1:])
        for j, pc in enumerate(p_rels):
            pf = pred_map[pc]
            p_name = pf.payload[0]
            p_ends = list(pf.payload[1:])
            name_sc = label_similarity(g_name, p_name)
            if len(g_ends) >= 2 and len(p_ends) >= 2:
                g_e1, g_e2 = g_ends[0], g_ends[1]
                p_e1, p_e2 = p_ends[0], p_ends[1]
                direct = (
                    _best_ent_score(g_e1, p_e1) + _best_ent_score(g_e2, p_e2)
                ) / 2
                swapped = (
                    _best_ent_score(g_e1, p_e2) + _best_ent_score(g_e2, p_e1)
                ) / 2
                end_sc = max(direct, swapped)
            elif g_ends and p_ends:
                end_sc = _best_ent_score(g_ends[0], p_ends[0])
            else:
                end_sc = 0.0
            # Require clear endpoint agreement; avoid Also_A_Director↔Directs-style pairs
            if end_sc < 0.70 and name_sc < 0.75:
                continue
            if name_sc < 0.45:
                continue
            combined = 0.45 * name_sc + 0.55 * end_sc
            scores.append((combined, i, j))
    for i, j, sc in _match_pairs(scores, len(g_rels), len(p_rels), max(th["relationship"], 0.55), matcher=matcher):
        _take(g_rels[i], p_rels[j], sc, "relationship")

    # Build relationship name alignment from exact + soft relationship matches
    rel_align: Dict[str, str] = {}  # gold_norm_rel -> pred_norm_rel
    for c in exact:
        if c[0] == "relationship" and c[1]:
            rel_align[c[1][0]] = c[1][0]
    for gc, pc, _, _ in soft:
        if gc[0] == "relationship":
            rel_align[gc[1][0]] = pc[1][0]

    def _rel_mapped(g_rel: str, p_rel: str) -> bool:
        gn, pn = _norm(g_rel), _norm(p_rel)
        if gn == pn:
            return True
        return rel_align.get(gn) == pn

    # --- Phase 4: cardinality / participation ---
    for kind in ("cardinality", "participation"):
        g_list = [c for c in list(missed) if c[0] == kind]
        p_list = [c for c in list(extras) if c[0] == kind]
        scores = []
        for i, gc in enumerate(g_list):
            gf = gold_map[gc]
            g_rel, g_ent, g_val = gf.payload[0], gf.payload[1], gf.payload[2]
            for j, pc in enumerate(p_list):
                pf = pred_map[pc]
                p_rel, p_ent, p_val = pf.payload[0], pf.payload[1], pf.payload[2]
                # Strict: same relationship + same entity (aligned or high sim)
                rel_sim = label_similarity(g_rel, p_rel)
                ent_sim = label_similarity(g_ent, p_ent)
                rel_ok = _rel_mapped(g_rel, p_rel) or rel_sim >= 0.75
                ent_ok = _ent_mapped(_norm(g_ent), _norm(p_ent)) or ent_sim >= 0.75
                if not (rel_ok and ent_ok):
                    continue
                if _card_norm(g_val) == _card_norm(p_val):
                    scores.append((1.0, i, j))
                elif label_similarity(str(g_val), str(p_val)) >= 0.85:
                    scores.append((0.9, i, j))
        for i, j, sc in _match_pairs(scores, len(g_list), len(p_list), 0.85, matcher=matcher):
            _take(g_list[i], p_list[j], sc, f"{kind}_value")

    # --- Phase 5: isa ---
    g_isa = [c for c in list(missed) if c[0] == "isa"]
    p_isa = [c for c in list(extras) if c[0] == "isa"]
    scores = []
    for i, gc in enumerate(g_isa):
        gf = gold_map[gc]
        for j, pc in enumerate(p_isa):
            pf = pred_map[pc]
            sc = (
                _best_ent_score(gf.payload[0], pf.payload[0])
                + _best_ent_score(gf.payload[1], pf.payload[1])
            ) / 2
            scores.append((sc, i, j))
    for i, j, sc in _match_pairs(scores, len(g_isa), len(p_isa), th["isa"], matcher=matcher):
        _take(g_isa[i], p_isa[j], sc, "isa")

    # --- Phase 6: weak / weak_relationship / attribute_role (lighter) ---
    for kind in ("weak", "weak_relationship"):
        g_list = [c for c in list(missed) if c[0] == kind]
        p_list = [c for c in list(extras) if c[0] == kind]
        scores = []
        for i, gc in enumerate(g_list):
            gf = gold_map[gc]
            for j, pc in enumerate(p_list):
                pf = pred_map[pc]
                scores.append((label_similarity(gf.payload[0], pf.payload[0]), i, j))
        for i, j, sc in _match_pairs(scores, len(g_list), len(p_list), th.get(kind, th["default"]), matcher=matcher):
            _take(g_list[i], p_list[j], sc, kind)

    # attribute_role: entity+attr name soft, role exact-ish
    g_list = [c for c in list(missed) if c[0] == "attribute_role"]
    p_list = [c for c in list(extras) if c[0] == "attribute_role"]
    scores = []
    for i, gc in enumerate(g_list):
        gf = gold_map[gc]
        for j, pc in enumerate(p_list):
            pf = pred_map[pc]
            ent_sc = _best_ent_score(gf.payload[0], pf.payload[0])
            name_sc = label_similarity(gf.payload[1], pf.payload[1])
            role_sc = 1.0 if _norm(gf.payload[2]) == _norm(pf.payload[2]) else 0.0
            if role_sc < 1.0:
                continue
            scores.append((0.4 * ent_sc + 0.6 * name_sc, i, j))
    for i, j, sc in _match_pairs(scores, len(g_list), len(p_list), th["attribute_role"], matcher=matcher):
        _take(g_list[i], p_list[j], sc, "attribute_role")

    return SemanticMatchResult(
        exact_matched=set(exact),
        soft_matched=soft,
        missed=missed,
        extras=extras,
        entity_alignment=ent_align,
    )


def fact_prf_semantic(
    predicted,
    gold,
    thresholds: Optional[Dict[str, float]] = None,
    matcher: MatcherKind = "greedy",
) -> Dict[str, float]:
    """Precision / recall / F1 under semantic fact matching."""
    from .facts import extract_facts

    pred_facts = extract_facts(predicted)
    gold_facts = extract_facts(gold)
    res = match_facts_semantic(pred_facts, gold_facts, thresholds, matcher=matcher)
    p = res.n_matched / len(pred_facts) if pred_facts else 0.0
    r = res.n_matched / len(gold_facts) if gold_facts else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "n_exact": res.n_exact,
        "n_soft": res.n_soft,
        "n_missing": len(res.missed),
        "n_extra": len(res.extras),
        "matcher": matcher,
    }
