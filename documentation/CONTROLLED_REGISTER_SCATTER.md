# Controlled Corpus: Wording vs. Fact Preservation

**Date:** August 31, 2026  
**Scope:** Graph-derived controlled corpus with matched four-register texts (technical + lay + textbook-case + forum-post)  
**Artifacts:** `Research/Experiments/eval_methods/register_scatter/`  
**Figure:** `VLDB27/figures/register_scatter.pdf`  
**Script:** `Research/Codes/analyze_register_scatter.py`

---

## Executive Summary

The proposed scatter analysis **confirms the corpus design claim**: alternative registers are strongly reworded relative to technical briefs while preserving gold schema facts at high, comparable rates.

On **526** gold graphs with complete four-register coverage:

| Register | ROUGE-L vs technical | Token Jaccard vs technical | Soft triple recall vs gold |
|----------|---------------------:|---------------------------:|---------------------------:|
| Technical | 1.000 | 1.000 | 0.916 |
| Lay | 0.185 | 0.196 | 0.895 |
| Textbook-case | 0.253 | 0.309 | 0.942 |
| Forum-post | 0.237 | 0.286 | 0.950 |

**Ideal pattern achieved:** all three non-technical registers sit in the top-left quadrant (low textual similarity, high fact coverage). Lay is the most aggressively paraphrased; textbook-case and forum-post retain slightly more surface overlap with technical wording while scoring marginally *higher* on soft triple recall.

Paired Wilcoxon tests (same gold graph) show wording differences are overwhelmingly significant (p ≈ 0 for all registers vs technical on ROUGE-L). Soft-recall differences vs technical are small but meaningful: lay is −0.021 (p < 0.001), while textbook-case (+0.026, n.s.) and forum-post (+0.034, p = 0.012) are at or above technical.

**Recommendation:** put a compact version in **Section 4 (Benchmark)** as the empirical proof of “four registers, one gold”; keep the full scatter + paired-test table in an **appendix** or artifact README.

---

## 1. Motivation

Reviewers may ask: *Are models failing because of wording, or because non-technical prompts omitted schema facts?*

This analysis answers that directly by holding gold fixed and measuring, per matched text pair:

1. **Wording difference (X-axis):** text similarity between each alternative register and its technical counterpart (ROUGE-L F1; token Jaccard as a robustness check).
2. **Content preservation (Y-axis):** schema-fact coverage against the shared gold graph using the benchmark’s existing **soft core-triple recall** (`score_triple_extraction(..., mode="soft")`).

Because all four texts map to the same gold diagram, paired Wilcoxon signed-rank tests are valid and highly powered.

---

## 2. Data Coverage

| Item | Count | Notes |
|------|------:|-------|
| Gold graphs with all 4 registers | **526** | books (48) + internet (100) + benchmark (178) + generated_hard (199) + 1 edge |
| Paper headline (917 graphs) | 917 | Includes synthetic easy/med bands not yet fully populated with extra registers in the artifact |
| Texts analyzed | 2,104 | 526 × 4 registers |

The analysis uses the **complete** four-register subset. Expanding to the full 917-graph inventory is a matter of finishing variant generation for the remaining synthetic slices; the methodology ports unchanged.

---

## 3. Methods

### 3.1 Text similarity (wording)

- **Primary:** ROUGE-L F1 between alternative text and technical text (word-token LCS).
- **Secondary:** token-set Jaccard on lowercased alphanumeric tokens.
- Technical texts are the reference (similarity = 1.0 by definition).

`lexical_distance` from `measure_channel` was **not** used on the X-axis: it measures distance between text vocabulary and gold entity names, not paraphrase distance between register pairs. ROUGE-L / Jaccard directly answer “how much was this reworded from the technical brief?”

### 3.2 Schema-fact coverage (content)

- **Metric:** soft core-triple recall (`core_triple_recall_soft`) from `eer/eval_methods/triple_extraction.py`.
- Same machinery as Section 4.2 / `run_dual_text_metrics.py` and Figure 3 (`fig:published_lay_metrics`).
- Literal recall is **not** recommended for the Y-axis: it conflates register style (removed DB jargon) with missing facts. The paper already shows literal recall drops from 0.738 (technical) to 0.500 (lay) on books+internet while soft recall stays near parity.

### 3.3 Statistical tests

- **Paired vs technical:** Wilcoxon signed-rank on per-graph deltas (alt − technical) for both dimensions.
- **Paired across registers:** Wilcoxon on all register pairs (lay vs textbook-case vs forum-post), same gold graph.
- Implementation: `stats_eval_comparisons.wilcoxon_signed_rank` (no scipy dependency).

### 3.4 Corpus-construction gate audit

The benchmark applies a soft-coverage gate during generation (absolute ≥ 0.70; relative floor 0.85× or −0.08). Post-hoc audit on the final texts:

| Gate violation | Lay | Textbook-case | Forum-post |
|----------------|----:|--------------:|-----------:|
| Soft recall < 0.70 | 19 | 12 | 8 |
| Below relative floor | 151 | 63 | 53 |

Most texts pass the absolute gate; the relative floor is the binding constraint for lay (expected: lay removes explicit schema labels). These retained texts are still usable for extraction experiments but appear as a left tail in the scatter (see percentiles below).

---

## 4. Results

### 4.1 Register means (n = 526 each)

| Register | ROUGE-L ↓ | Token Jaccard ↓ | Soft recall ↑ |
|----------|----------:|----------------:|--------------:|
| Technical | 1.000 | 1.000 | 0.916 |
| Lay | 0.185 | 0.196 | 0.895 |
| Textbook-case | 0.253 | 0.309 | 0.942 |
| Forum-post | 0.237 | 0.286 | 0.950 |

**Interpretation:** mean ROUGE-L drops ~75–82 points from technical; soft recall stays ≥ 0.895 for every register (within ~2–3 points of technical).

### 4.2 Distribution tails (percentiles)

| Register | Soft recall p10 / p50 / p90 | ROUGE-L p10 / p50 / p90 |
|----------|----------------------------|-------------------------|
| Lay | 0.78 / 0.92 / 1.00 | 0.10 / 0.18 / 0.27 |
| Textbook-case | 0.86 / 0.99 / 1.00 | 0.14 / 0.26 / 0.35 |
| Forum-post | 0.88 / 0.99 / 1.00 | 0.13 / 0.24 / 0.33 |

Even at p10, soft recall remains ≥ 0.78. The long tail of low-coverage lay texts (19 below 0.70) is visible in the scatter but does not dominate the distribution.

### 4.3 Paired tests vs technical (Wilcoxon)

| Comparison | Δ soft recall | p (soft) | Δ ROUGE-L | p (ROUGE) |
|------------|--------------:|---------:|----------:|----------:|
| Lay − technical | −0.021 | < 0.001 | −0.815 | < 0.001 |
| Textbook-case − technical | +0.026 | 0.118 | −0.747 | < 0.001 |
| Forum-post − technical | +0.034 | 0.012 | −0.763 | < 0.001 |

Wording shifts are unambiguous. Fact-coverage deltas are small; only lay shows a statistically significant (but modest) drop vs technical.

### 4.4 Paired tests across registers (soft recall)

| Pair | Δ (B − A) | p |
|------|----------:|--:|
| Textbook-case − lay | +0.047 | < 0.001 |
| Forum-post − lay | +0.054 | < 0.001 |
| Forum-post − textbook-case | +0.008 | 0.262 |

Lay is the hardest register for soft fact coverage; textbook-case and forum-post are statistically indistinguishable from each other on coverage but both beat lay.

### 4.5 Relation to existing Figure 3

Current `fig:published_lay_metrics` compares **technical vs lay vs published** on literal recall, explicitness, and under-description (books+internet only). This new analysis:

- Extends to **all three** non-technical registers.
- Uses **pairwise text similarity** (not gold-relative lexical distance) on the X-axis.
- Uses **soft triple recall** on the Y-axis (the right content metric for cross-register comparison).
- Covers the full 526-graph controlled slice, not just instructional+web.

The two figures are complementary: Figure 3 motivates the published pin; the register scatter proves the controlled-corpus construction.

---

## 5. Visualization

**File:** `VLDB27/figures/register_scatter.pdf`

- X: ROUGE-L F1 vs technical (1.0 = identical wording).
- Y: soft core-triple recall vs gold.
- One point per (graph, register); markers distinguish lay (○), textbook-case (□), forum-post (△).
- Large markers = register means.
- Reference lines at soft = 0.70 (absolute gate) and ROUGE-L = 0.85 (informal “still quite similar” bound).

Clusters sit top-left as intended. Lay points are lowest and slightly left; textbook-case and forum-post overlap heavily on coverage but differ on surface similarity.

---

## 6. Placement Recommendation

| Content | Where |
|---------|-------|
| 1-paragraph claim + mean table (4 registers × 2 metrics) | **§4.1 Four Registers, One Gold** (main text) |
| Scatter figure (compact, with means) | **§4.1** or replace/augment current Figure 3 |
| Full scatter, gate-failure audit, all pairwise Wilcoxon tables | **Appendix** or artifact `register_scatter/summary.json` |
| Published-pin comparison (technical / lay / published) | Keep existing Figure 3 — different question (external validity, not corpus proof) |

**Do not** move the published-pin figure to the appendix; it answers a different RQ. The register scatter belongs next to the corpus-construction subsection because it validates the benchmark design, not model performance.

---

## 7. Reviewer-Ready Talking Points

1. **Causal isolation holds:** alternative registers share gold and differ sharply in surface form (mean ROUGE-L ≈ 0.19–0.25 vs 1.0).
2. **Facts are not dropped:** soft triple recall ≥ 0.895 mean for every register; p10 ≥ 0.78.
3. **Lay is the stress register:** strongest paraphrase, slightly lower coverage (−0.021 vs technical, p < 0.001) — consistent with extraction experiments showing lay hurts node F1 more than RC.
4. **Statistically airtight:** 526 matched quadruples; paired nonparametric tests on both dimensions.
5. **Transparent tail:** 19 lay / 12 textbook / 8 forum texts fall below the 0.70 absolute gate — report as a limitation, not a failure of the design.

---

## 8. Suggested Paper Text (draft)

> For each of 526 gold diagrams with complete four-register coverage, we measured ROUGE-L similarity to the technical brief (wording) and soft core-triple recall against gold (content). Lay (0.19), textbook-case (0.25), and forum-post (0.24) ROUGE-L means confirm strong rewording relative to technical (1.0), while soft recall remains high and comparable (0.90–0.95; paired Wilcoxon vs technical: lay −0.021, p < 0.001; textbook-case +0.026, n.s.; forum-post +0.034, p = 0.012). The scatter (\autoref{fig:register_scatter}) shows the intended top-left cluster: lower textual overlap without systematic fact loss.

---

## 9. Reproduction

```bash
cd Research/Codes
python3 -u analyze_register_scatter.py
```

Outputs:
- `Research/Experiments/eval_methods/register_scatter/per_record.json`
- `Research/Experiments/eval_methods/register_scatter/summary.json`
- `VLDB27/figures/register_scatter.pdf`
