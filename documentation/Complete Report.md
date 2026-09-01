# Evaluating Text-to-EER Diagram Generation: Dataset, Metrics, and Empirical Findings

**Project:** TTD (Text ↔ Diagram)  
**Scope:** Books, Internet, Benchmark, Graphviz-hard, and **published case-study** gold EER diagrams with technical + human / published texts  
**Last updated:** 2026-08-03 (case studies: all models evaluated · Q2 Gemini+GPT · paper figures)

---

## Abstract

We study text-to-Enhanced Entity–Relationship Diagram (EERD) generation with a multi-axis evaluation suite spanning text quality, diagram fidelity, and application-style probes. The indexed gold set provides **327** schemas (books 48 + internet 100 + benchmark 179) with **326** technical texts, plus an additional **199** Graphviz-JSON **hard** schemas with dual texts (`generated_hard`). On the books+internet foundation (**n=148**), free extractors recover entities well but lose round-trip structure (true cycle **0.135**) and fail procedural probes (**0.460**). After restoring benchmark gold, we scale free/Llama baselines on benchmark and run **Gemini Flash**, **Qwen 3.7+**, and **`openai/gpt-5.3-chat`** on **n=326** (Gemini **326/326**, Qwen **324**, GPT **323**). On the full set, node F1 is ~**0.78–0.79** [95% CIs overlap]; **paired Wilcoxon finds no significant node/edge gaps among the three strong models**. GPT-5.3 does lead **procedural** and **hardened query** vs Gemini (*p*=0.029 / 0.042) and query vs Qwen (*p*=0.003). **Benchmark is harder than books** (node ~0.72–0.75 vs ~0.86–0.88). The **xlarge** band (size ≥ 30) collapses prediction-fidelity (~0.08–0.13).

**Q1 is a three-way decomposition (not two):** (1) **completeness** — text-driven structure (under-description *r*≈−0.55; high-text CEA node F1 ~**0.94**); (2) **register/indirection** — text-driven but *distinct* from completeness (§5.19–5.21: soft-parity storytelling **widens** structure gaps; soft fact match still leaves Δ −0.15 to −0.19; noise-menu ranks transforms); (3) **rule-application** — model-driven procedural / Diagramnesia (high-text procedural still ~0.51–0.58; tech↔human procedural flat at the mean). Fact-level gold↔pred diffs (§5.13) concentrate in **missing attributes** (~21% on ×326) and **cardinality/participation**; **semantic re-scoring (§5.14)** lifts fact F1 by **~+0.22–0.27**. **Q2 scale cohort (§5.15):** verify-then-refine on Gemini **n=147** (all books + ½ internet + ¼ hard) raises procedural **0.548 → 0.938** (Δ **+0.390**) with node F1 **flat (+0.005)** and **0** procedural regressions; an accept-if-node-preserved guard rejects **2/147** refinements and keeps procedural **0.933** with node **0.901**. On the prior high-text ×326 slice (**n=114**), the same guard rejects **13/114** Spider-heavy regressions and removes the mean node drop.

**Text-channel redesign (§5.17–5.23):** soft-gated paraphrase yields soft recall **0.914 / 0.897**, but re-extraction shows structure gaps **widen**; exact and soft fact match still favor technical (Δ soft −0.15 to −0.19). Noise-menu **confirm** (GPT n=37) keeps **T2≈T4** (Δ node **−0.176 / −0.172**) with **T5** milder (**−0.117**); Gemini/Llama cross replicate the ranking. A **canonicalization rewrite** (§5.23) lifts raw noisy extracts by **+0.27 to +0.29** node on the n=12 noise pilot and **+0.257** node on the GPT n=37 paraphrase-v1 replicate; strict hallucination rate drops versus raw in both checks. **Deployment:** prefer technical-register input, or rewrite informal text to canonical form before extraction with strict-extra monitoring.

**Published case studies (§5.24):** **54** verbatim university/textbook/tutorial requirement narratives (not LLM-written) with transcribed gold IR. Offline text metrics place published prose near the **layman** channel on literal recall/explicitness (0.54 / 0.63) while soft triple recall stays high (**0.902**). Extraction (Free/Llama/Gemini/Qwen/GPT) matches full-corpus node F1 (~**0.74–0.80**); procedural remains weak (0.44–0.59). Q2 (**n=54**): Llama **+0.139**, Gemini **+0.312**, Qwen **+0.330**, GPT **+0.426** procedural. Charts: [`CASE_STUDIES_CHARTS.pdf`](CASE_STUDIES_CHARTS.pdf).

---

## 1. Introduction

Text-to-diagram systems must be judged on more than entity name overlap. Prior single-metric pilots in this project were invalidated by mock contamination (gold copied as predictions). This report consolidates a corrected evaluation stack and the experiments run under it:

1. **Challenge 1 — Text quality:** Does the natural-language specification convey the gold schema?
2. **Challenge 2 — Diagram quality:** Does the extracted EER graph match gold structure and support downstream use?

We separate **evaluation methods** (what we measure) from the **extraction method** (how diagrams are produced) and from **experimental conditions** (which models and text channels).

**Experiment vs corpus.** Sections 5.1–5.9 report the books+internet foundation (**n=148**) and reviewer-rigor package. **§5.11** reports the post-restore scale-up. **§5.12** answers Q1 (three-way). **§5.13–5.14** exact vs semantic gold↔pred errors. **§5.15** Q2 verify-then-refine (scale **n=147**; prior full114). **§5.16** Graphviz hard dual texts (n=199). **§5.17** human paraphrase regen (n=525). **§5.18** GPT pre-v1 hard pairs. **§5.19** paraphrase-v1 tech↔human re-extract. **§5.20** exact vs soft on those diagrams. **§5.21** noise-menu pilot + confirm + cross-model. **§5.22** xlarge decomposition. **§5.23** canonicalization rewrite. **§5.24** published case studies (real-world texts + extract + Q2).

---

## 2. Dataset

### 2.1 Corpus overview

Gold EER graphs and paired texts live under `Research/Dataset/`. The master index (`index.json`, v3.0) lists **1080** records after Graphviz-hard upserts and the published case-studies slice (books 48 + internet 100 + benchmark 179 + generated_hard 199 + **case_studies 54** + synthetic 500). Gold graphs share one IR: `{"entities": [...], "relationships": [...]}`.

| Source | Indexed | Gold on disk | Tech texts | Human texts | Status |
|--------|--------:|-------------:|-----------:|------------:|--------|
| **Books** | 48 | **48** | **48** | **48** | Foundation + full-326 + paraphrase v1 |
| **Internet** | 100 | **100** | **100** | **100** | Foundation + full-326 + paraphrase v1 |
| **Benchmark** | 179 | **179** | **178** | **178**† | Free/Llama + full-326 + paraphrase v1 |
| **Generated hard** | **199** | **199** | **199** | **199** | Graphviz-JSON hard; text metrics + paraphrase v1 |
| **Case studies** | **54** | **54** | **54**‡ | **54**‡ | Verbatim published requirements; extract+eval §5.24 |
| Synthetic | 500 | 0 | 0 | 0 | Instructions-only; `schema_path` null |

‡ Case-study `technical` / `human` / `story` files currently hold the **same verbatim published** narrative (not LLM paraphrases). `text_tier=human_text`.

† One tech missing (`benchmark-spider_book_2`); human paraphrase skipped that ID.

| Availability cut | n |
|------------------| --:|
| Gold schemas (books+internet+benchmark) | **327** |
| Gold + technical text (foundation scale-up) | **326** |
| Gold + tech + human (books+internet+benchmark) | **~321–326** |
| Graphviz hard dual texts | **199** |
| Soft-parity dual metrics (all dual sources) | **525** |
| **Published case-study narratives** | **54** |
| Noise-menu ablation texts (pilot) | **72** (12 IDs × 6) |
| Reported foundation (books+internet) | **148** |
| Full scale-up scored (gold+tech) | **326** |
| Case-studies extract scored (Gemini/GPT/Llama) | **54** |

| Artifact | Path | Count |
|----------|------|------:|
| Gold (books) | `Dataset/Real-world/JSON/Books-JSON/` | 48 |
| Gold (internet) | `Dataset/Real-world/JSON/Internet-JSON/` | 100 |
| Gold (benchmark) | `Dataset/erd_outputs/erd_outputs/*_erd.json` | **179** |
| Gold (Graphviz hard) | `Dataset/Generated/Graphviz-JSON/hard/` | **199** |
| Gold (case studies) | `Dataset/Real-world/JSON/CaseStudies-JSON/` | **54** |
| Technical texts | `Dataset/texts/technical/{books,internet,benchmark,generated_hard}/` | **525** |
| Human / layperson texts | `Dataset/texts/human/{books,internet,benchmark,generated_hard}/` | **525** |
| Case-study published texts | `Dataset/texts/{story,technical,human}/case_studies/` | **54** each |
| Case-study citations | `Dataset/case_studies/SOURCES.md` | **54** |

**Text generation.** Technical texts for books/internet/benchmark/hard were generated **from gold JSON graphs**. Human texts (2026-07-23) are **paraphrases of the technical channel** with a soft coverage gate (`generation_method_human=paraphrase_of_tech_v1`), not independent summaries — see §5.17. Prior chatty human drafts are backed up under `texts/human/_backup_pre_paraphrase/`.

**Published case studies (§5.24).** Separately, we curated **54** requirement narratives copied **verbatim** from public university assignments, textbook exercises, course handouts, and open tutorials (no LLM-written stories). Gold IR was transcribed from the same sources’ published entity/relationship lists. This slice directly addresses the circularity limit of graph-derived texts.

**Circularity (Challenge 1).** Technical texts for the dual-channel corpus remain LLM paraphrases of gold. Soft-parity human texts still derive from those technicals. The case-studies slice is the first indexed set of **independently published** requirement narratives.

**Synthetic vs Generated.** Index rows `synthetic-1…500` have no gold. `Dataset/Generated/Graphviz-JSON/` holds further generated graphs; the **hard/** band is now indexed as `generated_hard` for text work.

### 2.2 Schema size and difficulty bands

Let \(\mathrm{size} = \#\mathrm{entities} + \#\mathrm{relationships}\).

**Legacy 3-band** (used in all n=148 result tables below):

| Band | Definition | Books+internet (reported) |
|------|------------|--------------------------:|
| Small | size ≤ 8 | 60 |
| Medium | 9–14 | 48 |
| Large | size ≥ 15 | 40 |
| **Total** | | **148** |

**Scale-up 4-band** (locked before Gemini/Qwen/GPT×326; needed once benchmark is included):

| Band | Definition | Full gold+tech n |
|------|------------|-----------------:|
| Small | ≤ 8 | 171 |
| Medium | 9–14 | 78 |
| Large | 15–29 | 66 |
| **XLarge** | **≥ 30** | **11** (all benchmark; max size **153**) |

Size range on the full gold+tech set: **1–153** (median 8, p90 ≈21). Legacy `large` (≥15) collapses the new high-end tail and should not be used alone for full-corpus reporting.

**Hard dual-text stress (reported):** books+internet with size ≥ 15 (Llama/Gemini/GPT paired extracts). Graphviz-JSON **hard** band is a separate 199-schema stress set (§5.16).

### 2.3 Text channels

| Channel | Register | Files | Use |
|---------|----------|------:|-----|
| **Technical** | Project-brief / schema-oriented prose | **525** | Primary extractor benchmark |
| **Human / layperson** | Storytelling paraphrase of technical (soft-gated) | **525** | Challenge-1 noise stress; paired extract on hard band |
| **Published case study** | Verbatim course/textbook/tutorial requirements | **54** | External validity; human_text tier (§5.24) |
| **Human ablation** | Single-factor noise transforms (pilot) | **72** (12×6) | Register mechanism (§5.21) |

On disk:

```
Dataset/texts/{technical,human}/{books,internet,benchmark,generated_hard}/<id>.txt
Dataset/texts/{story,technical,human}/case_studies/case_studies-<n>.txt
```

**Design target (post-§5.17):** soft/semantic core-triple recall ≈ matched across channels; surface noise (lexical distance, channel θ, literal recall) higher for human.

### 2.4 Benchmark gold restore note

Earlier pipeline reports marked benchmark as “gold missing” because `index.json` paths point to `Dataset/erd_outputs/erd_outputs/`, and that directory had been moved off the Dataset tree (recovered from Trash). **Texts were never the blocker** — they were already generated from those JSON files. After restore (2026-07-16): **179/179** gold files resolve and parse; **178/179** have technical text.

### 2.5 Scale-up sequencing (executed)

Order completed 2026-07-16 → 2026-07-17:

1. Free + Llama on benchmark (~178) — ✅ (155 / 174 OK)  
2. Lock 4-band difficulty — ✅  
3. Gemini + Qwen + `openai/gpt-5.3-chat` on full **n=326** — ✅ (parallel workers)  
4. Human-channel benchmark — deferred  
5. Structural inventory + §5.11 metric bands — ✅  

Runner: `Research/Codes/run_scale_sequence.py` · `launch_parallel_extracts.sh` · results: `eval_methods/scale_up/`.

---

## 3. Evaluation methods

Implementation: `Research/Codes/eer/eval_methods/`. Methods are registered in `suite.py` and scored per `(gold, prediction, text)` record.

### 3.1 Challenge 1 — Text quality

| Method | What it measures |
|--------|------------------|
| **Triple extraction** | Fraction of gold structural triples recoverable from text (`mode=literal` or `soft` — entity soft-match + relation paraphrases) |
| **NLI text quality** | Coverage / contradiction of gold facts against the text |
| **Gricean quantity** | Under-description vs over-description (Maxim of Quantity) |
| **True cycle consistency** | Independent text→diagram reconstruction scored against gold |
| **Channel noise / lexical distance** | Surface register divergence between text and gold labels (Challenge-1 noise) |

**Critical distinction.** Historical suite scores labeled `cycle_consistency` silently compared the **extractor prediction** to gold. That quantity is now named **prediction fidelity**. True cycle requires `ctx.reconstructions` from an **independent** reconstructor and refuses silent fallback.

### 3.2 Challenge 2 — Diagram quality

| Method | What it measures |
|--------|------------------|
| **Decomposed scoring** | Node F1, edge F1, constraint accuracy; whitelist of benign extras |
| **GED / fact F1** | Graph edit distance (label-normalized) and SMATCH-style facts |
| **Execution match** | Compile predicted schema to DDL and load SQLite |
| **Decoupled metrics** | Faithfulness, schema quality, strict hallucination |
| **Whitelist** | Treat PK/FK/junction extras as non-hallucinations |
| **Downstream queries** | Can gold JOIN intents execute on the predicted schema? |
| **LLM-as-judge** | Architect rubric (coverage, extras, hallucination, cardinality) |
| **Declarative × procedural** | Know-the-rule vs apply-the-rule (Diagramnesia-style) |

**Hardened queries (default primary).** Loose connectivity support saturates (~0.84–0.92). The hardened metric requires **PK presence on join endpoints** and scores **2-hop** paths; primary rate is the strict support rate (~0.53–0.59 across conditions).

### 3.3 Diagnostics and framing metrics

| Method | Role |
|--------|------|
| **Self-consistency** | Multi-sample extract variance / ambiguity (Challenge 1 + stability) |
| **Rate–distortion** | Tokens vs reconstruction quality — **supplementary** |
| **Signaling game** | Weighted speaker/listener stub — **supplementary**, not a trained game |

### 3.4 Metric axes (not 15 independent scores)

Cross-method Pearson analysis on free n=148 (`mining/method_correlation.json`) shows high redundancy (|*r*| ≥ 0.85 for several pairs; heuristic judge coverage ≡ faithfulness). Contribution is better framed as **~4–5 orthogonal axes**:

1. Structure match (node/edge/fact, prediction-fidelity)  
2. Schema validity / execution  
3. Text quantity / coverage (Gricean, NLI, triples)  
4. Procedural application  
5. Soft architect judgment (**real LLM only**)

---

## 4. Method (extraction pipeline and experimental setup)

### 4.1 Extraction pipeline

`Research/Codes/eer/pipeline.py`:

1. **LLM extract** — recall-oriented JSON EER graph from text.  
2. **Deterministic canonicalize + validate** — normalize labels/types; do not invent unresolved constraints.

Outputs are stored as `pipeline.json` under `Research/Experiments/text-to-eerd/<model_slug>/...`.

### 4.2 Models

| Role | Model ID |
|------|----------|
| Free extractor (main n=148) | `openai/gpt-oss-20b:free` |
| Strong extractor / tech–human pairs | `meta-llama/llama-3.1-8b-instruct` |
| Pilot / full-326 extractors | `google/gemini-3-flash-preview`, `qwen/qwen3.7-plus`, `openai/gpt-5.3-chat` |
| True-cycle reconstructor | `mistralai/mistral-nemo` |
| Real LLM judge | `meta-llama/llama-3.1-8b-instruct` |
| Self-consistency samples (N=3) | Llama 3.1 8B |
| Cheap text / paraphrase pool | `OPENROUTER_USE_CHEAP_TEXT=1` → `CHEAP_TEXT_MODELS` |

### 4.3 Experimental conditions

Foundation conditions used **books+internet technical texts** unless noted. Later cuts add benchmark (n=326), Graphviz hard dual texts, and paraphrase-v1 humans.

| Experiment | Design | n |
|------------|--------|--:|
| Full free eval | Tech texts; post-retry coverage | 148 |
| Free vs Llama | Same tech texts | 148 / 147 |
| Self-consistency | Llama ×3 independent extracts | 145 scored |
| Strong pilot | Stratified 1/3 of ready IDs (seed 42; 20/16/13 by band); texts fixed | 49 (Qwen 48) |
| Full scale-up | Gemini / Qwen / GPT-5.3 on gold+tech | 326 / 324 / 323 |
| True cycle rescore | Mistral reconstruct from text; pilot ∪ hard tech | 76 targets (68 ok) |
| Real judge | Llama judge on free / Gemini / Qwen preds | 148 / 49 / 48 |
| Tech vs human (Llama) | Hard books+internet; Llama both channels | 34 paired |
| Tech vs human (Gemini) | Hard ∩ pilot overlap | 13 paired |
| Tech vs human (GPT-5.3) | Hard books+internet | 37 paired |
| Graphviz hard text metrics | Challenge-1 offline on `generated_hard` | 199 × 2 channels |
| Human paraphrase regen | Soft-gated paraphrase of technical | 525 written |
| Dual text metrics v2 | Literal + soft after paraphrase | 525 paired |
| Paraphrase-v1 tech↔human re-extract | Same cohorts; new human pipes | Llama 32 / Gemini 13 / GPT 37 |
| Exact vs soft on same diagrams | Offline fact F1 tech vs human pipes | 32 / 13 / 37 |
| Noise-menu ablation (GPT pilot) | Single-factor soft-gated transforms T1–T6 | 12 IDs × 6 |
| Noise-menu confirm (GPT) | T2/T4/T5 on full hard cohort | 37 IDs × 3 |
| Noise-menu cross-model | T2/T4/T5 on pilot IDs; Llama + Gemini | 12 IDs × 3 × 2 |
| Canonicalization rewrite | Soft-gated tech rewrite → extract | 12 IDs × 6 + GPT n=37 |

**Reliability note.** Pre-retry free miss rates rose with difficulty (small 26.7%, medium 45.8%, large 62.5%). Retries recovered **63/63** failed free pipes (often via Llama fill-in when free returned non-JSON). Quality tables should be read beside failure/retry rates.

### 4.4 Statistics

Bootstrap **95% CIs** (1000 resamples) and paired Wilcoxon signed-rank tests: `eval_methods/stats/comparison_tests.json`. Significance claimed at α = 0.05.

---

## 5. Experiments and results

### 5.1 Free extractor — full coverage (n=148)

Canonical condition: `openai/gpt-oss-20b:free` on technical texts after retry fill. Means with bootstrap 95% CIs:

| Metric | Mean [95% CI] |
|--------|--------------:|
| Node F1 | **0.834 [0.785, 0.877]** |
| Edge F1 | 0.642 [0.579, 0.707] |
| Execution score | **0.757 [0.713, 0.803]** |
| Decoupled combined | **0.597 [0.573, 0.619]** |
| Prediction fidelity (pred↔gold) | **0.191 [0.145, 0.236]** |
| Procedural accuracy | **0.460 [0.389, 0.534]** |
| Query support (loose) | 0.875 [0.825, 0.921] |
| Query support (**hardened**) | **0.529** |
| Heuristic judge coverage | 0.452 |
| Real Llama judge coverage | **0.793** |

**By difficulty**

| Band | n | Pred-fid | Node F1 | Edge F1 | Procedural | Exec |
|------|--:|---------:|--------:|--------:|-----------:|-----:|
| Small | 60 | **0.241** | 0.809 | **0.683** | **0.608** | **0.795** |
| Medium | 48 | 0.206 | 0.798 | 0.594 | 0.354 | 0.755 |
| Large | 40 | **0.099** | **0.913** | 0.639 | 0.363 | 0.703 |

**By source**

| Source | n | Pred-fid | Procedural | Exec |
|--------|--:|---------:|-----------:|-----:|
| Books | 48 | **0.255** | **0.562** | **0.801** |
| Internet | 100 | 0.160 | 0.410 | 0.736 |

**Reading.** Entities are often found (high node F1, especially on large schemas), but prediction-fidelity and procedural application collapse with difficulty. Books outperform internet on reconstruction and procedural probes.

### 5.2 True cycle vs prediction fidelity

Independent reconstructor: `mistralai/mistral-nemo` on pilot 49 ∪ hard tech texts.

| | |
|--|--:|
| Targets | 76 |
| OK / fail | **68 / 8** |
| Mean **true** cycle | **0.135** |
| Small / medium / large | 0.184 / 0.120 / 0.113 |

Prior published “cycle” numbers for free/Llama/Gemini/Qwen suite runs are **prediction fidelity**, not Challenge-1 round-trip. True cycle is substantially harder (~0.14 overall).

### 5.3 Self-consistency

Llama 3.1 8B, N=3 extracts; **145/148** scored.

| Metric | Mean |
|--------|-----:|
| Cycle vs gold (recon samples) | 0.111 |
| Ambiguity score | 0.153 |
| Pairwise entity Jaccard | **0.851** |

Low cycle + high Jaccard indicates **shared information loss** (consistently wrong structure), not high sample-to-sample disagreement.

### 5.4 Free vs strong extractor (Llama 3.1 8B)

| Metric | Free (n=148) | Llama (n=147) |
|--------|-------------:|--------------:|
| Pred-fid | **0.191 [0.145, 0.236]** | 0.112 [0.082, 0.144] |
| Node F1 | **0.834 [0.785, 0.877]** | 0.827 [0.784, 0.869] |
| Edge F1 | **0.642 [0.579, 0.707]** | 0.626 [0.564, 0.691] |
| Execution | **0.757 [0.713, 0.803]** | 0.746 [0.704, 0.791] |
| Procedural | 0.460 [0.389, 0.534] | **0.527 [0.449, 0.609]** |
| Hardened query | 0.529 | **0.566** |

Paired node F1 free vs Llama: **n.s.** (*p* = 0.24). Stronger extraction helps **procedural** probes more than structure under technical texts.

### 5.5 Strong-model pilot (Gemini + Qwen, n=49)

Stratified sample (seed 42): small 20 / medium 16 / large 13. Texts held fixed. Gemini **49/49**; Qwen **48/49** (fail: `books-elmasri_12`).

| Metric | Free | Llama | Gemini | Qwen |
|--------|-----:|------:|-------:|-----:|
| n | 49 | 49 | **49** | 48 |
| Pred-fid | 0.160 | 0.073 | **0.174** | 0.162 |
| Node F1 | 0.851 | 0.831 | **0.870** | **0.870** |
| Edge F1 | 0.723 | 0.707 | **0.734** | 0.706 |
| Decoupled | 0.611 | 0.558 | **0.639** | 0.625 |
| Procedural | 0.459 | **0.531** | 0.500 | **0.531** |
| Hardened query | — | — | 0.543 | **0.591** |

**Significance.** Pilot free vs Gemini node F1 *p* = 0.56; Llama vs Gemini *p* = 0.10; Gemini vs Qwen *p* = 0.87 — **not significant**. Treat Gemini’s structural lead as descriptive.

**Diagramnesia.** Across all four extractors, procedural accuracy stays ≤ ~0.53 while declarative probes remain near ceiling (1.0 on free real-judge runs; 0.75 on pilot judge runs). Large-band procedural is weak for every model (~0.23–0.33).

**Real Llama judge (post-hoc).** Gemini business coverage **0.777** (45/49 llm; 4 parse-fallback); Qwen **0.789** (45/48 llm). Comparable to free+real-judge (**0.793**). Heuristic coverage (~0.45–0.53) is **not** a proxy for real judging.

### 5.6 Under-description predicts extraction failure

Pearson *r* (free n=148), Gricean under-description vs extractor metrics:

| vs Metric | *r* |
|-----------|----:|
| Node F1 | **−0.545** |
| Edge F1 | **−0.482** |
| Prediction fidelity | **−0.472** |
| Procedural | −0.312 |

Over-description is weakly helpful or neutral. Texts that **omit** gold structure fail extraction — a Challenge-1 signal that predicts Challenge-2 failure.

### 5.7 Technical vs human (layperson) texts

Paired extracts on **hard** books+internet schemas (size ≥ 15). Δ = human − tech.

**Pre-paraphrase humans** (independent chatty drafts; historical baseline):

| Extractor | n | Δ node | Δ edge | Δ procedural |
|-----------|--:|-------:|-------:|-------------:|
| Llama 3.1 8B | 34 | **−0.179** | **−0.238** | +0.015 (*p*=0.81) |
| Gemini Flash | 13 | −0.110 | −0.238 | +0.115 |
| GPT-5.3-chat | 37 | **−0.123** | **−0.135** | −0.027 |

**Paraphrase-v1 humans** (soft-parity re-extract on the same cohorts — §5.19):

| Extractor | n | Δ node | Δ edge | Δ procedural |
|-----------|--:|-------:|-------:|-------------:|
| Llama 3.1 8B | 32† | **−0.242** | **−0.354** | **0.000** |
| Gemini Flash | 13 | −0.148 | −0.245 | **0.000** |
| GPT-5.3-chat | 37 | **−0.202** | **−0.226** | −0.041 |

† 2/34 Llama extracts failed JSON parse (`books-elmasri_14`, `books-elmasri_18`).

**Headline.** Soft-recall parity **did not close** the structure gap — node/edge Δ got **worse** (not better) under storytelling paraphrase. Procedural stays near-flat. Completeness was not the sole driver; **surface register still hurts extraction**.

**Llama pre-v1 detail (n=34).**

| Metric | Tech | Human | Δ | *p* |
|--------|-----:|------:|--:|----:|
| Node F1 | 0.906 | 0.727 | **−0.179** | **0.0004** |
| Edge F1 | 0.658 | 0.419 | **−0.238** | **0.0003** |
| Procedural | 0.412 | 0.427 | +0.015 | 0.81 |
| Pred-fid | 0.070 | 0.032 | −0.038 | 0.06 |

**Rate–distortion (2-point, supplementary, pre-v1).** Tech: 305 tokens, recon F1 0.382. Human: 610 tokens, recon F1 0.243.

**Gemini / GPT detail:** pre-v1 in historical tables; post-v1 absolute means in §5.19.

### 5.8 Hardened downstream queries

| Condition | Loose | **Strict (primary)** | 2-hop strict |
|-----------|------:|---------------------:|-------------:|
| Free | 0.853 | **0.529** | 0.508 |
| Llama | 0.857 | **0.566** | 0.554 |
| Gemini | 0.900 | **0.543** | 0.529 |
| Qwen | 0.876 | **0.591** | 0.568 |

Hardening restores discriminativeness lost to the connectivity ceiling.

### 5.9 Validation of automatic tags (interim)

Annotation pack: 25 stratified records (`validation/annotation_pack.csv`). LLM-proxy agreement vs automatic whitelist/Gricean tags: **0.46** overall (whitelist extras ~0.56; gricean_under ~0.20). **Human IAA still required** before claiming tag validity.

### 5.10 Dataset scale status

| Cut | Extract OK | Eval OK |
|-----|----------:|--------:|
| Books+internet foundation (§5.1–5.9) | 148 | 148 |
| Free on benchmark | **155**/178 | 155 |
| Llama on benchmark | **174**/178 | 174 |
| Gemini Flash on full 326 | **326**/326 | 326 |
| Qwen 3.7+ on full 326 | **324**/326 | 324 |
| GPT-5.3-chat on full 326 | **323**/326 | 323 |
| Graphviz hard dual texts (metrics only) | — | **199** × 2 |
| Human paraphrase regen (v1) | — | **525**/526 |
| Dual text metrics v2 (soft+literal) | — | **525** paired |
| GPT hard tech↔human extract (pre-v1) | **37**/37 human | 37 paired |
| Tech↔human re-extract on paraphrase-v1 | Llama 32/34 · Gemini 13/13 · GPT 37/37 | ✅ §5.19 |
| Exact vs soft on same tech/human diagrams | — | ✅ §5.20 |
| Noise-menu ablation GPT pilot | 12 × 6 conditions | ✅ §5.21 |
| Noise-menu confirm + cross-model | GPT 37 × 3; Llama/Gemini 12 × 3 | ✅ §5.21 |
| Canonicalization rewrite | noise-pilot 12 × 6 + paraphrase-v1 GPT n=37 | ✅ §5.23 |
| Q2 scale (books+½net+¼hard) | Gemini n=147 + node-preserved guard | ✅ §5.15 |
| Q2 high-text ×326 (prior) | Gemini n=114 + node-preserved guard | ✅ §5.15 |
| Xlarge decomposition | offline ×326 | ✅ §5.22 |
| Human-channel benchmark extract | deferred | — |

### 5.11 Full scale-up results (2026-07-17) ✅

Parallel workers (`OPENROUTER_PIN_MODEL=1`, `max_tokens=8192`, small-first). Artifacts: `eval_methods/scale_up/`.

#### Extract reliability

| Condition | Scope | OK | Fail | Fail notes |
|-----------|-------|---:|-----:|------------|
| Free 20B | benchmark | **155** | 23 | Mostly large (11) + xlarge (8); survivor-biased eval |
| Llama 8B | benchmark | **174** | 4 | Includes AdventureWorks |
| Gemini Flash | full 326 | **326** | **0** | Best reliability |
| Qwen 3.7+ | full 326 | **324** | 2 | `spider_department_management`, AdventureWorks |
| GPT-5.3-chat | full 326 | **323** | 3 | `internet-78`, `spider_geo`, `books-elmasri_12` |

#### Benchmark baseline (free vs Llama)

Means on successfully extracted pipes (heuristic suite; query = hardened primary).

| Metric | Free (n=155) | Llama (n=174) |
|--------|-------------:|--------------:|
| Node F1 | **0.753** | 0.726 |
| Edge F1 | **0.599** | 0.542 |
| Execution | 0.843 | 0.841 |
| Pred-fid | **0.234** | 0.169 |
| Procedural | 0.477 | 0.463 |
| Hardened query | **0.625** | 0.608 |

**By band (benchmark).** Free xlarge is nearly empty (n=3 survivors) with edge F1 **0.0** and query **0.03** — do not over-read free xlarge means. Llama covers 10/11 xlarge: pred-fid **0.033**, edge **0.240**.

| Band | Free n | Free node | Llama n | Llama node | Llama pred-fid |
|------|-------:|----------:|--------:|-----------:|---------------:|
| Small | 109 | 0.788 | 110 | 0.740 | 0.211 |
| Medium | 28 | 0.721 | 29 | 0.746 | 0.126 |
| Large | 15 | 0.622 | 25 | 0.648 | 0.091 |
| XLarge | 3 | 0.410 | 10 | 0.707 | **0.033** |

#### Strong models on full gold+tech (n≈326)

Means with bootstrap 95% CIs (`stats/comparison_tests_326.json`). Query = hardened primary.

| Metric | Gemini (326) | Qwen (324) | GPT-5.3 (323) |
|--------|-------------:|-----------:|--------------:|
| Node F1 | 0.781 [0.74, 0.82] | 0.794 [0.76, 0.83] | 0.781 [0.75, 0.82] |
| Edge F1 | 0.603 [0.56, 0.65] | 0.615 [0.57, 0.66] | 0.607 [0.56, 0.65] |
| Execution | **0.817** | 0.796 | 0.812 |
| Pred-fid | 0.211 [0.18, 0.24] | 0.210 [0.18, 0.24] | 0.217 [0.19, 0.25] |
| Procedural | 0.495 [0.45, 0.54] | 0.514 [0.47, 0.56] | **0.537 [0.50, 0.58]** |
| Decoupled | 0.608 | 0.604 | **0.619** |
| Hardened query | 0.629 [0.58, 0.67] | 0.620 [0.57, 0.67] | **0.665 [0.62, 0.71]** |

**Paired significance (Wilcoxon, shared IDs):** node/edge among Gemini↔Qwen↔GPT all **n.s.** GPT > Gemini on procedural (*p*=0.029) and query (*p*=0.042); GPT > Qwen on query (*p*=0.003). Full tables in the statistical-tests subsection below.

**By 4-band (Gemini; others similar shape).** Pred-fid falls monotonically with size; xlarge remains the stress band.

| Band | n | Node | Edge | Pred-fid | Procedural | Query |
|------|--:|-----:|-----:|---------:|-----------:|------:|
| Small | 171 | 0.791 | 0.608 | **0.267** | 0.512 | 0.674 |
| Medium | 78 | 0.745 | 0.606 | 0.176 | 0.468 | 0.607 |
| Large | 66 | 0.813 | 0.605 | 0.131 | 0.455 | 0.527 |
| XLarge | 11 | 0.707 | 0.494 | **0.084** | 0.682 | 0.703 |

#### By source (strong ×326)

Benchmark is the hard source for structure; books remain easiest.

| Model | Books node | Internet node | **Benchmark node** |
|-------|-----------:|--------------:|-------------------:|
| Gemini | **0.880** | 0.845 | **0.719** |
| Qwen | 0.857 | 0.840 | **0.750** |
| GPT-5.3 | 0.873 | 0.821 | **0.735** |

**Books+internet slice of the 326 run** (fair compare to §5.1 / pilot): Gemini node **0.856**, Qwen **0.846**, GPT **0.838** — in line with the n=49 pilot (~0.87) once the full 148 is included; no dramatic jump from pilot to full books+internet.

#### Reading

1. **4-band is necessary.** Collapsing size ≥15 into one “large” hides the xlarge collapse in prediction-fidelity and free reliability.  
2. **Benchmark ≠ books.** Adding Spider/BIRD/classic DB schemas drops node F1 by ~0.12–0.16 vs books.  
3. **Reliability hierarchy:** Gemini (0 fails) > GPT/Qwen (2–3) ≫ free (23 on benchmark).  
4. **Do not rank strong models on node F1** — CIs overlap and Wilcoxon is n.s.; GPT’s supported edges are **procedural + hardened query**.  
5. **Diagramnesia persists** at scale (procedural ~0.50–0.54).  
6. Suite “cycle” here is **prediction-fidelity**; true cycle (§5.2) covers an earlier slice only.

#### Statistical tests (full-326)

Bootstrap 95% CIs + paired Wilcoxon (`stats/comparison_tests_326.json`). Δ = b − a. “cycle” = prediction-fidelity.

**Overall means [95% CI]**

| Condition | n | Node F1 | Edge F1 | Procedural | Query | Pred-fid |
|-----------|--:|--------:|--------:|-----------:|------:|---------:|
| Gemini | 326 | 0.781 [0.74, 0.82] | 0.603 [0.56, 0.65] | 0.495 [0.45, 0.54] | 0.629 [0.58, 0.67] | 0.211 [0.18, 0.24] |
| Qwen | 324 | 0.794 [0.76, 0.83] | 0.615 [0.57, 0.66] | 0.514 [0.47, 0.56] | 0.620 [0.57, 0.67] | 0.210 [0.18, 0.24] |
| GPT-5.3 | 323 | 0.781 [0.75, 0.82] | 0.607 [0.56, 0.65] | 0.537 [0.50, 0.58] | 0.665 [0.62, 0.71] | 0.217 [0.19, 0.25] |

**Paired strong three-way (shared IDs)**

| Comparison | n | Node p | Edge p | Proc p | Query p | Sig findings |
|------------|--:|-------:|-------:|-------:|--------:|--------------|
| Gemini vs Qwen | 324 | 0.15 | 0.28 | 0.21 | 0.64 | Exec only (*p*=0.049) |
| Gemini vs GPT | 323 | 0.73 | 0.93 | **0.029** | **0.042** | GPT ↑ procedural, query, decoupled |
| Qwen vs GPT | 321 | 0.12 | 0.55 | 0.35 | **0.003** | GPT ↑ query, decoupled |

**Books+internet slice of the 326 run (n≈146–148)**

| Comparison | Node | Notes |
|------------|------|-------|
| Gemini vs Qwen | n.s. (*p*=0.24) | — |
| Gemini vs GPT | GPT lower node (*p*=**0.001**) | Wilcoxon Δ ≈ −0.09 |
| Qwen vs GPT | n.s. (*p*=0.10) | — |

**Benchmark-only**

| Comparison | n | Node | Notes |
|------------|--:|------|-------|
| Free vs Llama | 153 | Free higher (*p*=**0.033**) | Free also ↑ edge / pred-fid; **survivor-biased** (23 free fails) |
| Free vs Gemini | 155 | Free higher node (*p*=**0.005**) | Same caveat; Gemini ↑ hardened query |
| Llama vs Gemini | 174 | n.s. node (*p*=0.86) | Gemini ↑ pred-fid & query |

**Reading (stats).** On the clean full-326 strong trio, **node/edge gaps among Gemini / Qwen / GPT are not significant**. GPT’s advantages that *are* significant are **procedural** and **hardened query** (vs Gemini) and **query** (vs Qwen). Do not treat free-vs-strong node wins on benchmark as unbiased — free fails the hardest schemas. Merged free/Llama “full 326” query CIs mix foundation pipes that may predate hardened-query primary and should not be used for query ranking.

### 5.12 Text quality vs model capability (Q1) ✅

**Verdict (reframed after §5.19–5.20):** three independent axes — do not collapse (1) and (2).

| Axis | Driver | What fails | Key evidence |
|------|--------|------------|--------------|
| **1. Completeness** | Text | Structure when facts are omitted | Under-description *r*≈−0.55; high-text CEA node F1 ~**0.94**; low-text node collapse |
| **2. Register / indirection** | Text (distinct from #1) | Structure even when soft facts are recoverable | Soft-parity regen (§5.17) + re-extract (§5.19); soft diagram match (§5.20); noise-menu confirm+cross (§5.21); rewrite fix (§5.23) |
| **3. Rule-application** | Model | Procedural / Diagramnesia | High-text procedural ceiling ~0.51–0.58; tech↔human procedural **flat at the mean**; Q2 verify-then-refine lifts proc without node |

Axis 2 is the novel contribution relative to the original two-way Q1 story: extractors are brittle to **indirect/narrative surface form**, not only to missing content. That is a surface-robustness / IE finding, not merely a completeness finding.

#### Evidence map

| Evidence | Axis |
|----------|------|
| Under-description ↔ node (*r*≈−0.545); high-text CEA ~0.94 | **1 Completeness** |
| Soft text recall matched (0.914 / 0.897) but structure Δ worsens (§5.19) | **2 Register** |
| Soft fact F1 still favors tech by −0.15 to −0.19 on same diagrams (§5.20) | **2 Register** |
| Noise-menu pilot + confirm: T2≈T4; T5 mildest; cross-model same rank (§5.21) | **2 Register (mechanistic)** |
| Canonical rewrite recovers +0.27–0.29 node on high-cost transforms and +0.257 on GPT n=37 (§5.23) | **2 Register (fix)** |
| Pre-v1 tech≻human structure (*p*<0.001 Llama) | **1+2 mixed** (pre-v1 humans also incomplete) |
| Procedural flat at mean under tech↔human; high-text proc ~0.51–0.58 | **3 Rule-application** |
| Q2 scale: proc +0.39, node flat; guard preserves structure | **3** (prompting mitigates model-side) |

#### Conditional extraction (completeness CEA)

Script: `Codes/analyze_text_vs_model.py` → `mining/text_vs_model_decomposition.json`.  
**High-text** = `core_triple_recall ≥ 0.85` **or** NLI coverage ≥ 0.85. **Low-text** = either < 0.50.  
**CEA (primary)** = mean node/edge F1 on the high-text subset.

| Condition | High-text n | High node F1 [CI] | Low-text n | Low node F1 | High proc | Low proc |
|-----------|------------:|------------------:|-----------:|------------:|----------:|---------:|
| Free (148) | 86 | **0.936 [0.89, 0.97]** | 33 | 0.566 | 0.512 | 0.318 |
| Gemini (326) | 124 | **0.949 [0.91, 0.98]** | 124 | 0.551 | 0.552 | 0.411 |
| Qwen (324) | 124 | **0.947 [0.91, 0.97]** | 122 | 0.578 | 0.581 | 0.414 |
| GPT-5.3 (323) | 122 | **0.937 [0.90, 0.97]** | 123 | 0.565 | 0.561 | 0.512 |

Correlations (free): triple↔node *r*=**0.593**; under↔node *r*=**−0.545**; triple↔procedural *r*=0.23 (weaker).

**Procedural “flat” audit (§5.19).** Llama/Gemini mean Δ = **exactly 0.000** (identical means): not a float bug, but **11/32** and **2/13** records flip ±1.0 and cancel. GPT mean Δ **−0.041** from **13/37** flips; corr(Δnode, Δproc) ≈ **−0.17** — weak, so GPT’s small drift is mostly **not** the same records as the structure drop. Prefer: “flat **at the mean**”; do not claim per-record stability.

**Deployment takeaway.** For a real text→diagram tool, prefer **direct technical-register** specs. Informal/storytelling paraphrase that still contains the same soft-recoverable facts measurably hurts structure under current extractors.

#### Follow-ons

1. **Noise-menu confirm** — T2/T4/T5 on GPT n=37 + cross-model · ✅ §5.21 · [`NOISE_MENU_ABLATION.md`](NOISE_MENU_ABLATION.md).  
2. **Canonicalization rewrite + n=37 replicate + hallucination check** — ✅ §5.23 · [`CANONICALIZE_REWRITE.md`](CANONICALIZE_REWRITE.md).  
3. **Q2 scale n=147 + node-preserved guard** — ✅ §5.15 (guarded Δ proc +0.386, node +0.007); prior full114 guarded for Spider contrast.  
4. **Xlarge decomposition** — ✅ §5.22.  
5. **20–30 human-authored specs** — closes circularity.  
7. **Human IAA** on Gricean/whitelist tags.  
8. **Completeness ablation** dose–response on technical texts (axis 1 control).

### 5.13 Gold vs predicted — error categories ✅

Fact-level diffs (shared vocabulary in `eer.facts`): **missing** = gold∖pred; **extra** = pred∖gold.  
Full tables: [`ERROR_CATEGORIES_REPORT.md`](ERROR_CATEGORIES_REPORT.md) · JSON `mining/gold_pred_error_categories.json` · script `Codes/analyze_gold_pred_errors.py`.

| Condition | n | Miss rate (vs gold) | Extra rate (vs pred) | #1 category | #2 | #3 |
|-----------|--:|--------------------:|---------------------:|-------------|----|----|
| Free (books+internet) | 148 | 52.1% | 59.3% | extra_cardinality (16%) | missing_attribute (15%) | missing_cardinality (15%) |
| Gemini ×326 | 326 | 62.0% | 56.5% | **missing_attribute (21%)** | missing_cardinality (13%) | extra_cardinality (11%) |
| Qwen ×326 | 324 | 61.2% | 56.4% | **missing_attribute (22%)** | missing_cardinality (13%) | extra_cardinality (12%) |
| GPT-5.3 ×326 | 323 | 61.7% | 56.6% | **missing_attribute (21%)** | missing_cardinality (13%) | extra_attribute (12%) |

**Headline.** On strong ×326, **~21% of all mismatched facts are missing attributes**; cardinality+participation (miss+extra) account for **~40%**. Entity errors are rare (~1 miss / ~1.5 extra per record). Gemini/Qwen/GPT share the **same** top category ranking — stronger extractors do not change *what* fails, only how often.

**Caveat (free n=148):** books+internet gold stores **empty participation** on binary relationships, so free `extra_participation` is partly an annotation asymmetry; benchmark gold *does* encode participation.

Mean per record (Gemini ×326): **33** missing facts, **26** extras; attribute omissions dominate the per-record mode (142/326 records).

### 5.14 Exact vs semantic fact matching ✅

Many exact “errors” are near-paraphrases (`Cname`↔`company_name`, `Sid`↔`staff identifier`, `one`↔`1`, `many`↔`N`). We re-score all conditions with soft matching: token overlap + edit ratio + acronyms (`SSN`↔`social_security_number`) + entity alignment + cardinality normalization.

Full report: [`ERROR_CATEGORIES_SEMANTIC_REPORT.md`](ERROR_CATEGORIES_SEMANTIC_REPORT.md) · JSON `mining/gold_pred_semantic_comparison.json` · remaining errors TXT `Reports/dumps/gold_pred_errors_semantic.txt` · script `Codes/analyze_gold_pred_semantic.py` (`eer/semantic_match.py`).

| Condition | n | Exact F1 (micro) | Semantic F1 | Δ F1 | Soft matches | Exact errors ↓ |
|-----------|--:|-----------------:|------------:|-----:|-------------:|---------------:|
| Free 148 | 148 | 0.440 | **0.661** | +0.221 | 1311 | 39.5% |
| Gemini ×326 | 326 | 0.406 | **0.665** | +0.259 | 4200 | 43.6% |
| Qwen ×324 | 324 | 0.411 | **0.655** | +0.244 | 3783 | 41.5% |
| GPT-5.3 ×323 | 323 | 0.407 | **0.679** | +0.272 | 4388 | 45.8% |

**What soft matching recovers most (Gemini ×326):** attributes (**1689**), cardinality aliases (**1209**), relationships (**595**), keys (**242**), entities (**225**).

**What remains after semantic (Gemini top):** `missing_attribute` (22%), `missing_participation` (15%), `missing_cardinality` (13%), `extra_participation` (11%) — true gaps, not renames.

**Caveat:** this is **heuristic string/acronym similarity**, not an embedding or LLM judge. Thresholds are documented; over-loose pairing was tightened (relationship endpoints must agree) after QA.

### 5.15 Q2 — Verify-then-refine on procedural failures ✅

With Q1 locked, the cleanest test of “can prompting fix a **model-side** failure?” holds text fixed and intervenes only on the procedural axis (verify checklist → refine extract), watching node/edge as guardrails.

#### Design

| Slot | Choice | Why |
|------|--------|-----|
| **Primary cohort** | All books (48) + ½ internet (50) + ¼ `generated_hard` (49), seed 42 | Mixed real + hard stress; n=147 |
| **Prior cohort** | `core_triple_recall ≥ 0.85` on Gemini ×326 | High-text confound removed; n=114 |
| **Primary DV** | `procedural_accuracy` | Model-driven failure mode from Q1 |
| **Secondary** | node/edge F1 | Ensure refine does not destroy structure |
| **Baseline** | One-shot extract (`pipeline.json`) | Same model; hard pipes under `hard_quarter_annotation/` |
| **Verify** | Offline procedural checklist on the draft | Surfaces failed rules (PK, M:N/junction, weak, …) |
| **Refine** | Second extract: text + draft JSON + failed-rule feedback | Fix design-rule violations; stay faithful to text |
| **Guard** | `--skip-if-clean`; post-hoc accept-if-node-preserved | Skip clean records; reject refinements with node F1 drop |

Full write-up: [`Q2_VERIFY_REFINE_REPORT.md`](Q2_VERIFY_REFINE_REPORT.md).

#### Scale cohort (n=147) ✅ — primary

Artifacts: `q2_verify_refine/…/annotation_scale_147/`. Hard extracts **49/49**.

| | Baseline | Refined | Δ |
|--|--------:|--------:|--:|
| Procedural mean | 0.548 | **0.938** | **+0.390** |
| Node F1 mean | 0.894 | 0.899 | **+0.005** |
| Edge F1 mean | 0.730 | 0.726 | −0.003 |
| Improved / same / worse (proc) | | | **78 / 69 / 0** |
| Skip-if-clean | | | **58** |

| Source | n | Δ proc | Δ node |
|--------|--:|-------:|-------:|
| Books | 48 | **+0.458** | +0.002 |
| Internet (½) | 50 | **+0.460** | +0.017 |
| Hard (¼) | 49 | **+0.252** | −0.006 |

**Reading.** Procedural mitigation **holds** and is **stronger** than full114 (+0.39 vs +0.30), with **structure guardrails intact** (node/edge ~flat, zero proc regressions). The accept-if-node-preserved guard rejects **2/147** refinements and keeps almost all procedural gain: procedural **0.548 → 0.933**, node **0.894 → 0.901**, edge **0.730 → 0.731**.

#### Prior full high-text (n=114) — Spider contrast

Artifacts: `q2_verify_refine/…/full114/` (seeded half57).

| | Baseline | Refined | Δ |
|--|--------:|--------:|--:|
| Procedural mean | 0.557 | **0.860** | **+0.303** |
| Node F1 mean | 0.963 | 0.915 | **−0.047** |
| Improved / same / worse (proc) | | | **43 / 70 / 1** |

Half n=57 was node-flat (Δ proc +0.333); Spider-heavy second half drove node **−0.095**. The accept-if-node-preserved guard rejects **13/114** full114 refinements and changes the outcome to procedural **0.557 → 0.842**, node **0.963 → 0.963**, edge **0.795 → 0.797**.

#### Atomic fact-verification pack (companion)

Semantic-match residuals for human binary checks on the same seed-42 subsample: **139** samples / **960** items → shareable `annotation/` (+ zip). See pack README; match mode = **semantic** (not exact).

```bash
python3 run_annotation_scale.py --phase extract_and_refine
python3 run_q2_verify_refine.py --model google/gemini-3-flash-preview \
  --ids-file ../Experiments/eval_methods/validation/annotation_scale/sample_ids.json \
  --out-subdir annotation_scale_147 --resume
```

### 5.16 Graphviz hard dual texts — Challenge-1 text metrics ✅

**Corpus.** `source=generated_hard` — **199** Graphviz-JSON hard schemas with technical + human texts  
(`texts/{technical,human}/generated_hard/`). Offline text metrics only (no extract).  
**Runner:** `Codes/run_hard_text_metrics.py` · **Artifacts:** `eval_methods/generated_hard_text_metrics/`  
**NLI backend:** span-match (`use_nli=False`, same as scaled evals). Full notes: [`HARD_TEXT_GENERATION.md`](HARD_TEXT_GENERATION.md).

**Caveat.** The table below is the **pre-paraphrase** human channel (independent chatty drafts). After soft-gated regen (§5.17), hard soft recall is tech **0.951** / human **0.866** (Δ −0.085) — still the largest soft gap by source, but no longer the literal-only collapse shown here.

| Metric (mean) | Technical (n=199) | Human pre-v1 (n=199) | Books+internet tech (n=148)† |
|---------------|------------------:|---------------------:|-----------------------------:|
| Words | 278 | 230 | — |
| Core triple recall (literal) | **0.718** | 0.363 | 0.738 |
| NLI coverage | 0.583 | 0.317 | 0.762 |
| Under-description | 0.413 | **0.652** | 0.222 |
| Over-description | 0.669 | 0.972 | 0.731 |
| Quantity score | 0.459 | 0.188 | 0.524 |
| Structural omission | 0.362 | 0.802 | 0.232 |
| Channel explicitness | 0.583 | 0.317 | — |
| Channel noise θ | 0.307 | 0.470 | — |
| Lexical distance | 0.083 | 0.223 | — |
| Style llm_likeness | 0.194 | 0.205 | — |
| Style pass rate | 1.00 | 1.00 | — |
| High-text rate‡ | **0.362** (72) | 0.000 (0) | ~0.58 (86/148) |

† From `scaled_free/openai_gpt-oss-20b-free/summary.json` (technical only).  
‡ High-text = `core_triple_recall ≥ 0.85` **or** NLI coverage ≥ 0.85.

**Reading.** Technical hard texts nearly match books+internet on **literal triple recall** (0.72 vs 0.74) but are **more under-described** (0.41 vs 0.22). Pre-v1 human was intentionally lossy (triple **0.36**, **zero** high-text) — that motivated the paraphrase redesign. Style pass rate was 100%; chatty drafts stayed ~150–280 words (mean 230).

```bash
cd Research/Codes
python3 run_hard_text_metrics.py
```

---

### 5.17 Human paraphrase regen — soft recall parity ✅

**Problem.** Independent “chatty” human generation dropped facts (completeness), not just surface form. Soft recall must stay near technical while noise rises.

**Fix.** Human = paraphrase-of-technical + noise menu + soft coverage gate (`paraphrase_of_tech_v1`).  
Runner: `Codes/regenerate_human_paraphrase.py` · Soft metric: `triple_extraction` `mode=soft`.  
Backups: `Dataset/texts/human/_backup_pre_paraphrase/`.  
Full write-up: [`HUMAN_PARAPHRASE_REGEN.md`](HUMAN_PARAPHRASE_REGEN.md).

**Regen:** 525/526 dual-text records (books+internet+benchmark+generated_hard); **372** gate PASS / **153** best-effort / **1** fail (`benchmark-spider_book_2` — missing tech text). Cheap OpenRouter pool.

| Overall n=525 | Tech | Human | Δ (H−T) |
|---------------|-----:|------:|--------:|
| Soft core triple recall | **0.914** | **0.897** | **−0.017** |
| Literal core triple recall | 0.651 | 0.360 | −0.290 |
| Channel noise θ | 0.303 | 0.459 | **+0.157** |
| Lexical distance | 0.146 | 0.249 | +0.103 |
| Under-description (literal Gricean) | 0.383 | 0.586 | +0.203 |
| Words | 260 | 383 | — |

**`soft_parity_ok = true`** (|Δ soft| ≤ 0.08). Literal under-description is still higher on human — interpret with soft recall, not as omission-only.

**By source**

| Source | Soft tech / human | Literal tech / human | Noise tech / human |
|--------|------------------:|---------------------:|-------------------:|
| Books (48) | 0.920 / 0.904 | 0.791 / 0.549 | 0.164 / 0.300 |
| Internet (100) | 0.898 / 0.909 | 0.713 / 0.477 | 0.216 / 0.332 |
| Benchmark (178) | 0.881 / 0.922 | 0.503 / 0.240 | 0.384 / 0.539 |
| Graphviz hard (199) | 0.951 / 0.866 | 0.718 / 0.364 | 0.307 / 0.490 |

**Reading.** Soft recall is nearly matched — human keeps facts recoverable. Literal recall and noise still diverge (noisier / less canonical register, as intended). Hard band retains the largest soft gap (−0.085). **§5.19** re-extract shows that soft parity does **not** shrink structure gaps — register still taxes extraction.

Artifacts: `eval_methods/dual_channel_text_metrics_v2/`, `eval_methods/human_paraphrase_regen/`. Charts: `Reports/TECH_VS_HUMAN_CHARTS.pdf`.

```bash
OPENROUTER_USE_CHEAP_TEXT=1 python3 regenerate_human_paraphrase.py --force
python3 run_dual_text_metrics.py
```

---

### 5.18 GPT-5.3 hard tech↔human extract (pre-paraphrase baseline)

**Design.** Same hard books+internet cohort as Llama; extractor `openai/gpt-5.3-chat` on both channels.  
Pre-v1 human texts. Superseded for current human channel by §5.19; kept as baseline.

| Metric (n=37) | Tech | Human | Δ (H−T) |
|---------------|-----:|------:|--------:|
| Node F1 | 0.909 | 0.786 | **−0.123** |
| Edge F1 | 0.668 | 0.532 | **−0.135** |
| Procedural | 0.351 | 0.324 | −0.027 |

---

### 5.19 Paraphrase-v1 tech↔human re-extract ✅

**Question.** Does soft-recall parity (§5.17) shrink the tech≻human **structure** gap, or was that gap mostly completeness?

**Design.** Exact same paired cohorts as §5.7 / §5.18 (union **38** IDs). Deleted prior human pipes; re-extracted on `paraphrase_of_tech_v1` texts only.  
**Runner:** `Codes/run_tech_vs_human_paraphrase_v1.py`  
**Artifacts:** `eval_methods/tech_vs_human_paraphrase_v1/{llama,gemini,gpt}/` · pipes under `text-to-eerd/*/human_hard_paraphrase_v1/`  
Pre-v1 human results archived under `…/backup_pre_v1_*`.

| Model | n | Tech node | Human node | Δ node | Δ edge | Δ procedural |
|-------|--:|----------:|-----------:|-------:|-------:|-------------:|
| Llama | 32 | 0.901 | 0.659 | **−0.242** | **−0.354** | **0.000** |
| Gemini | 13 | 0.937 | 0.788 | −0.148 | −0.245 | **0.000** |
| GPT-5.3 | 37 | 0.909 | 0.707 | **−0.202** | **−0.226** | −0.041 |

**Pre → post Δ node / edge / procedural**

| Model | Pre Δ node | Post Δ node | Pre Δ edge | Post Δ edge | Pre Δ proc | Post Δ proc |
|-------|-----------:|------------:|-----------:|------------:|-----------:|------------:|
| Llama | −0.179 | **−0.242** | −0.238 | **−0.354** | +0.015 | **0.000** |
| Gemini | −0.110 | −0.148 | −0.238 | −0.245 | +0.115 | **0.000** |
| GPT | −0.123 | **−0.202** | −0.135 | **−0.226** | −0.027 | −0.041 |

**Reading.** Soft parity fixed Challenge-1 completeness, but **extractability of structure got worse**, not better: storytelling register still costs node/edge F1 (larger gaps than the lossy pre-v1 drafts). Procedural remains flat (Llama/Gemini exactly 0.000; GPT −0.041). So the prior “expect smaller gaps if completeness-driven” hypothesis is **rejected** — register/noise is a real extraction tax even when soft facts are recoverable. Q1 still holds: structure is text-channel-sensitive; procedural is not.

Absolute means (technical vs human paraphrase-v1):

| Model | n | Tech node | Human node | Tech edge | Human edge | Tech proc | Human proc |
|-------|--:|----------:|-----------:|----------:|-----------:|----------:|-----------:|
| Llama | 32 | 0.901 | 0.659 | 0.681 | 0.327 | 0.391 | 0.391 |
| Gemini | 13 | 0.937 | 0.789 | 0.742 | 0.497 | 0.308 | 0.308 |
| GPT-5.3 | 37 | 0.909 | 0.707 | 0.667 | 0.441 | 0.351 | 0.311 |

```bash
cd Research/Codes
python3 run_tech_vs_human_paraphrase_v1.py --model all
```

---

### 5.20 Exact vs soft fact match on the same diagrams ✅

**Question.** Does soft/semantic gold↔pred matching erase the tech≻human structure gap (rename/alias only), or is the gap real under both matchers?

**Design.** Offline re-score of the **same** paired `pipeline.json` files from §5.19 (tech channel pipes vs `human_hard_paraphrase_v1`). Exact = canonical fact match; soft = `match_facts_semantic` (label similarity + cardinality aliases). Only IDs with **both** pipes.

| Model | n | Exact F1 tech | Exact F1 human | Δ exact | Soft F1 tech | Soft F1 human | Δ soft |
|-------|--:|--------------:|---------------:|--------:|-------------:|--------------:|-------:|
| Llama | 32 | **0.383** | 0.176 | **−0.207** | **0.582** | 0.407 | **−0.176** |
| Gemini | 13 | **0.527** | 0.286 | **−0.241** | **0.746** | 0.557 | **−0.189** |
| GPT-5.3 | 37 | **0.448** | 0.265 | **−0.183** | **0.717** | 0.568 | **−0.149** |

**Reading.** Soft matching lifts both channels by ~**+0.20–0.27** F1 (many misses are renames). Soft **narrows** the channel gap slightly vs exact, but **does not close it** (Δ soft still −0.15 to −0.19). Technical diagrams remain better under both regimes.

**Artifact:** `eval_methods/tech_vs_human_paraphrase_v1/exact_vs_soft_tech_human.json` · charts: [`TECH_VS_HUMAN_CHARTS.pdf`](TECH_VS_HUMAN_CHARTS.pdf).

---

### 5.21 Noise-menu ablation — GPT pilot ✅

**Question.** Which single register transform drives the structure tax when soft completeness is held fixed?

**Design.** Soft-gated single-factor paraphrases of technical (`T1`–`T5`) plus full bundle (`T6`); GPT-5.3 extract; Δ vs same-ID technical pipes (`all_ready_326`). Soft text recall held near tech (gate).  
**Runner:** `Codes/run_noise_menu_ablation.py --pilot` · **n=12** (4 books + 8 internet from GPT hard cohort).  
**Artifacts:** `eval_methods/noise_menu_ablation/` · texts `Dataset/texts/human_ablation/{condition}/` · pipes `text-to-eerd/openai_gpt-5.3-chat/noise_ablation_*/`  
Full write-up: [`NOISE_MENU_ABLATION.md`](NOISE_MENU_ABLATION.md).

| Condition | Tech node | Cond node | Δ node | Δ edge | Δ proc | Δ exact F1 | Δ soft F1 | Soft text Δ | Gate PASS |
|-----------|----------:|----------:|-------:|-------:|-------:|-----------:|----------:|------------:|----------:|
| T2_distribution | 0.894 | 0.649 | **−0.245** | **−0.213** | −0.083 | −0.205 | −0.089 | −0.007 | 75% |
| T4_vocab | 0.894 | 0.662 | **−0.232** | −0.175 | −0.208 | −0.221 | −0.161 | −0.024 | 83% |
| T3_implicitness | 0.894 | 0.670 | −0.225 | −0.134 | −0.083 | −0.197 | −0.105 | −0.007 | **100%** |
| T1_indirection | 0.894 | 0.671 | −0.223 | −0.115 | −0.250 | −0.207 | −0.146 | −0.018 | 75% |
| T6_all | 0.894 | 0.672 | −0.222 | −0.165 | −0.083 | −0.199 | −0.099 | −0.030 | 58% |
| T5_reordering | 0.894 | **0.816** | **−0.078** | −0.050 | −0.083 | −0.175 | −0.076 | −0.017 | 83% |

**Ranking by |Δ node|:** distribution ≻ vocab ≻ implicitness ≻ indirection ≈ all-bundle ≫ **reordering**.

**Mechanism (what the pilot actually tells you).** This is **not** “one bad transform.” Four independent transforms converge to almost the same cost (Δ node −0.22 to −0.25), while **reordering is cheap (−0.08)** and **T6 does not stack super-additively**. If unrelated surface transforms cost the same, damage is likely a general **distance-from-canonical-form** measure — each transform reduces how literally/canonically the fact is stated — not a specific adversarial trigger. That fits soft text Δ ≈ 0 (completeness held) + large structure Δ (extraction still fails): the failure is matching surface form to schema concepts. **T5_reordering is the negative control** (position only; phrasing untouched) and should be featured as such. A fix should therefore be a **general technical rewrite** (vocab + connectors + sentence–fact binding together) — validated in §5.23.

**Reading (pilot).** Soft text Δ ≈ 0 → completeness held; structure drops are form/register. Fine rank among T1/T3/T4 at n=12 is within noise — prefer the **convergence** claim. Soft fact F1 still drops (−0.08 to −0.16).

#### Confirm — GPT hard cohort n=37 × T2/T4/T5 ✅

Artifacts: `noise_menu_ablation/confirm_gpt37/`.

| Condition | n | Δ node | Δ edge | Δ proc | Δ exact F1 | Δ soft F1 | Soft text Δ | Gate PASS |
|-----------|--:|-------:|-------:|-------:|-----------:|----------:|------------:|----------:|
| T2_distribution | 37 | **−0.176** | **−0.239** | −0.108 | −0.171 | −0.127 | −0.029 | 81% |
| T4_vocab | 37 | **−0.172** | −0.218 | −0.041 | −0.196 | −0.157 | −0.035 | 81% |
| T5_reordering | 37 | **−0.117** | −0.182 | −0.068 | −0.167 | −0.145 | −0.039 | 84% |

**Confirm reading.** **T2 ≈ T4** still (within 0.004) — convergence survives at n=37. **T5 remains mildest**, though the gap to T2/T4 narrows vs pilot (−0.078 → −0.117 vs −0.176). Soft text Δ still small (~−0.03). Magnitudes shrink vs pilot n=12 (regression to mean) but the **pattern** holds.

#### Cross-model — pilot n=12 × T2/T4/T5 ✅

| Model | T2 Δ node | T4 Δ node | T5 Δ node |
|-------|----------:|----------:|----------:|
| GPT (pilot) | −0.245 | −0.232 | −0.078 |
| Gemini | −0.194 | −0.190 | −0.092 |
| Llama | −0.329 | −0.262 | −0.133 |

Same ranking everywhere: **T2 ≳ T4 ≫ T5**. Llama shows larger absolute taxes (weaker extractor). Gemini nearly ties T2/T4 (−0.194 / −0.190).

```bash
cd Research/Codes
OPENROUTER_USE_CHEAP_TEXT=1 python3 run_noise_menu_ablation.py --phase all --full-gpt --model gpt \
  --conditions T2_distribution T4_vocab T5_reordering --tag confirm_gpt37
```

---

### 5.22 Xlarge-band decomposition ✅

**Question.** Is the ×326 xlarge (size ≥ 30) collapse text-driven, model-driven, or both?

**Design.** Offline split of Gemini/Qwen/GPT ×326 per_record by band × high-text (core_triple_recall ≥ 0.85). No new extracts.

| Model | xlarge n | xlarge∩high-text n | Δ node (xlarge−large) | node (xlarge∩hi) |
|-------|--------:|-------------------:|----------------------:|-----------------:|
| Gemini | 11 | **1** | −0.107 | **1.000** |
| Qwen | 10 | **1** | −0.094 | **1.000** |
| GPT | 11 | **1** | −0.076 | **1.000** |

**Reading.** ~10/11 xlarge IDs are low-text; the single high-text xlarge recovers to node F1 1.0. Primary driver looks like **axis-1 incompleteness**, not a unique size≥30 model failure — with the caveat that n_high-text=1. Full write-up: [`XLARGE_DECOMPOSITION.md`](XLARGE_DECOMPOSITION.md).

---


### 5.23 Canonicalization rewrite — register-tax fix ✅

**Question.** Can a general “restate as canonical technical prose” pass recover structure across *all* noise transforms (not one adversarial detector)?

**Design.** Soft-gated rewrite (`eer/canonicalize_text.py`) normalizing vocab + connectors + sentence–fact binding together → GPT-5.3 extract. Tested on noise-menu pilot **n=12 × T1–T6** and paraphrase-v1 hard replicate **n=37**. Compare **raw** noisy/human extract vs **rewrite** vs **technical** baseline on the same IDs.  
**Runner:** `Codes/run_canonicalize_rewrite.py --surface noise_pilot --model gpt`; `OPENROUTER_PIN_MODEL=1 ... --surface paraphrase_v1 --model gpt`  
**Artifacts:** `eval_methods/canonicalize_rewrite/noise_pilot_gpt12/`, `eval_methods/canonicalize_rewrite/paraphrase_v1_gpt37/` · texts `Dataset/texts/canonicalized/...`  
Full write-up: [`CANONICALIZE_REWRITE.md`](CANONICALIZE_REWRITE.md).

| Condition | Raw node | Rewrite node | Tech node | Δ(rew−raw) | Δ(rew−tech) |
|-----------|---------:|-------------:|----------:|-----------:|------------:|
| T1_indirection | 0.671 | **0.965** | 0.894 | **+0.294** | +0.071 |
| T2_distribution | 0.649 | **0.920** | 0.894 | **+0.271** | +0.026 |
| T3_implicitness | 0.670 | **0.952** | 0.894 | **+0.283** | +0.058 |
| T4_vocab | 0.662 | **0.941** | 0.894 | **+0.279** | +0.047 |
| T5_reordering | 0.816 | **0.947** | 0.894 | +0.131 | +0.052 |
| T6_all | 0.672 | **0.948** | 0.894 | **+0.276** | +0.054 |

**Paraphrase-v1 replicate (GPT n=37).** On the independent hard cohort, rewrite raises node F1 **0.707 → 0.964** (Δ **+0.257**) and edge F1 **0.441 → 0.805** (Δ **+0.364**). Soft fact F1 rises **0.568 → 0.801**. Strict hallucination rate drops **0.639 → 0.409** (tech baseline 0.489), although **6/37** records are individually worse than raw on strict rate.

**Reading.** One general rewrite recovers **all four high-cost transforms** (~+0.27–0.29 node), the bundle, and the n=37 paraphrase-v1 replicate — consistent with a shared distance-from-canonical-form mechanism. **T5** (already mild) gets a smaller lift (+0.131), as predicted for the negative control. Rewrite reaches **at or above** technical node in both runs; because the rewrite prompt includes a gold-fact checklist, treat this as a validated scaffold result with leakage caveat, not proof that generated rewrites are intrinsically superior to original technical text. Strict hallucination checks reduce the main safety concern: rewrite lowers strict rate versus raw in every pilot condition and in the n=37 replicate.

```bash
OPENROUTER_USE_CHEAP_TEXT=1 python3 run_canonicalize_rewrite.py --phase all --surface noise_pilot --model gpt
OPENROUTER_PIN_MODEL=1 python3 run_canonicalize_rewrite.py --phase all --surface paraphrase_v1 --model gpt
python3 analyze_rewrite_hallucination.py
python3 analyze_rewrite_hallucination.py --root ../Experiments/eval_methods/canonicalize_rewrite/paraphrase_v1_gpt37
```

---

### 5.24 Published case studies — real-world requirements ✅

**Question.** Do findings from graph-derived technical/lay texts hold on **independently published** requirement narratives (university assignments, textbook exercises, course handouts, open tutorials)?

**Design.** Curate **54** unique published case-study texts **verbatim** (no LLM-generated stories). Transcribe gold IR from the same sources’ published entity/relationship lists into `CaseStudies-JSON/{1..54}.json`. Index as `source=case_studies`, `text_tier=human_text`. On-disk `story` / `technical` / `human` channels currently store the **same published** narrative. Citations: `Dataset/case_studies/SOURCES.md`. Source mix: university_assignment 22, textbook_exercise 14, web_tutorial 13, course_handout 2, university_page 2, open_source_case_study 1. Size bands (4-band): small 33, medium 18, large 3.  
**Runners:** `Codes/compare_case_studies_text_metrics.py`; `Codes/run_case_studies_experiments.py`; Q2 via `run_q2_verify_refine.py --pipe-subdir case_studies_54`.  
**Artifacts:** `eval_methods/case_studies_text_metrics/`; `eval_methods/scale_up/*_case_studies_54/`; `eval_methods/q2_verify_refine/.../case_studies_54/`; live notes [`CASE_STUDIES_TEXT_METRICS.md`](CASE_STUDIES_TEXT_METRICS.md), [`CASE_STUDIES_EXPERIMENTS.md`](CASE_STUDIES_EXPERIMENTS.md).

#### Text metrics vs technical / layman (books+internet n=148)

Same offline `score_channel` suite as dual-channel metrics. Case-study column = published narrative once.

| Metric | Technical | Layman | Case studies | Δ vs tech | Δ vs lay |
|--------|----------:|-------:|-------------:|----------:|---------:|
| n | 148 | 148 | **54** | — | — |
| n_words | 238.5 | 372.6 | **299.4** | +60.9 | −73.2 |
| literal triple recall | 0.738 | 0.500 | **0.541** | −0.197 | +0.041 |
| soft triple recall | 0.905 | 0.908 | **0.902** | −0.003 | −0.006 |
| explicitness | 0.762 | 0.605 | **0.629** | −0.133 | +0.024 |
| under-description | 0.222 | 0.374 | **0.391** | +0.169 | +0.017 |
| lexical distance | 0.106 | 0.159 | **0.179** | +0.073 | +0.020 |
| noise level | 0.199 | 0.322 | **0.288** | +0.089 | −0.034 |

**Reading (text).** Published requirements behave like **layman**, not technical: low literal recall / explicitness, higher lexical distance and under-description. Soft recall stays ~**0.90** — facts are present under soft matching, but wording is not schema-label-explicit. This is external validity for the register axis without relying on LLM paraphrases.

#### Extraction results

| Model | n | Node F1 | Edge F1 | Procedural | Query support |
|-------|--:|--------:|--------:|-----------:|--------------:|
| Free | 54 | **0.807** | 0.584 | 0.500 | 0.597 |
| Qwen | 54 | 0.798 | 0.563 | **0.590** | 0.574 |
| GPT-5.3 | 54 | 0.778 | **0.593** | 0.441 | 0.617 |
| Gemini Flash | 54 | 0.769 | 0.581 | 0.540 | **0.664** |
| Llama 3.1 8B | 54 | 0.737 | 0.469 | 0.466 | 0.660 |

Charts: [`CASE_STUDIES_CHARTS.pdf`](CASE_STUDIES_CHARTS.pdf).

**vs full technical corpus (books+internet+benchmark):**

| Cohort | Node F1 | Edge F1 | Procedural |
|--------|--------:|--------:|-----------:|
| case_studies Gemini | 0.769 | 0.581 | **0.540** |
| full ×326 Gemini | 0.781 | 0.603 | 0.495 |
| case_studies Qwen | 0.798 | 0.563 | **0.590** |
| full ×324 Qwen | 0.794 | 0.615 | 0.514 |
| case_studies GPT | 0.778 | 0.593 | 0.441 |
| full ×323 GPT | 0.781 | 0.607 | 0.537 |

**Reading (extract).** Node F1 on published texts ≈ full-corpus technical extracts (~0.74–0.80). Published prose is **not** a harder structural extract problem than the graph-derived tech corpus. The persistent gap is still **procedural** (0.44–0.59) — Diagramnesia holds on real course/textbook wording. Gemini/Qwen procedural means are slightly *higher* on case studies than on ×326; GPT’s is lower — model×slice variation, not a claim that published text “fixes” procedure.

#### Q2 verify-then-refine (Llama / Gemini / Qwen / GPT, n=54 final)

`--always-refine` on all 54 case-study pipes for four models.

| Model | Proc base → refined | Δ proc | Node base → refined | Δ node | Proc up/same/down |
|-------|--------------------:|-------:|--------------------:|-------:|------------------:|
| Llama | 0.429 → 0.568 | +0.139 | 0.709 → 0.732 | +0.023 | 22 / 28 / 4 |
| Gemini | 0.540 → **0.852** | +0.312 | 0.769 → 0.807 | +0.039 | 27 / 26 / 1 |
| Qwen | 0.590 → **0.920** | +0.330 | 0.798 → 0.825 | +0.027 | **29 / 25 / 0** |
| GPT-5.3 | 0.441 → **0.867** | **+0.426** | 0.778 → 0.796 | +0.018 | 37 / 16 / 1 |
| Gemini scale n=147 (ref) | 0.548 → 0.938 | +0.390 | 0.894 → 0.899 | +0.005 | 78 / 69 / 0 |

Edge F1 stays nearly flat for strong models. Node up/same/down: Llama **7/35/12**, Gemini **10/42/2**, Qwen **8/44/2**, GPT **5/47/2**.

**Reading (Q2).** Same directional result as the n=147 scale cohort, now replicated on published requirements for **four** models. Strong extractors (Gemini/Qwen/GPT) gain ~+0.31–0.43 procedural with small node change; Llama gains less (+0.14) and has more node regressions. Qwen is the only model with **0** procedural regressions. Still report the accept-if-node-preserved caveat from §5.15 (unguarded `--always-refine`).

**Caveats.** (1) Gold IR is **transcribed** from published answer schemas / entity lists — not always a full official diagram scan. (2) Some tutorials are entity-list style rather than narrative prose. (3) Tech/human channel files are currently identical for this source (published text only).

```bash
python3 compare_case_studies_text_metrics.py
python3 run_case_studies_experiments.py --phase extract_eval --models gemini,gpt,llama
OPENROUTER_PIN_MODEL=1 python3 run_q2_verify_refine.py --model google/gemini-3-flash-preview \
  --pipe-subdir case_studies_54 --always-refine
OPENROUTER_PIN_MODEL=1 python3 run_q2_verify_refine.py --model openai/gpt-5.3-chat \
  --pipe-subdir case_studies_54 --always-refine
python3 export_case_studies_charts.py
```

---


## 6. Discussion

### 6.1 What holds as headline findings

1. **Q1 — three axes:** **completeness** (text), **register/indirection** (text, distinct — §5.19–5.21), **rule-application** (model / Diagramnesia). Soft parity ≠ extractability is a main result, not a caveat.  
2. **Diagramnesia-style gap:** procedural ≪ declarative across free → Llama → Gemini → Qwen → GPT-5.3 (even on high-text subsets).  
3. **Consistent information loss:** self-consistency shows high Jaccard with low reconstruction quality.  
4. **Tech > human on structure:** holds for pre-v1 **and** paraphrase-v1; gaps **widen** under soft-parity storytelling.  
5. **Exact and soft fact match (§5.20):** soft lifts both channels; tech still leads (Δ soft −0.15 to −0.19).  
6. **Under-description predicts structural failure** (*r*≈−0.55); high-text CEA node F1 ~0.94 (axis 1).  
7. **Hardened queries** are the usable downstream metric.  
8. **True cycle** ≪ prediction fidelity.  
9. **Full-corpus scale (§5.11):** benchmark harder than books/internet; **xlarge** required; Gemini most reliable; GPT-5.3 leads procedural/query **with significance**; **node F1 among Gemini/Qwen/GPT is n.s.**  
10. **Error mix (§5.13):** dominant exact mismatches are **missing attributes** and **cardinality/participation** — not entities; mix stable across strong models.  
11. **Semantic scoring (§5.14):** ~**40–46%** of exact fact-errors are rename/alias-style; micro F1 rises ~**+0.22–0.27** to ~**0.66–0.68**. Residual errors are real omissions/extras.  
12. **Q2 scale cohort (§5.15):** Gemini n=147 (books+½internet+¼hard) lifts procedural **0.548 → 0.938** (Δ **+0.390**); node **+0.005**, **0** worse. Guarded accept-if-node-preserved keeps procedural **0.933** and node **+0.007**; on full114 it removes the Spider-heavy node drop.  
13. **Graphviz hard texts (§5.16):** 199 dual texts; tech literal triple ≈ books+internet but higher under-description.  
14. **Human paraphrase v1 (§5.17):** soft core recall tech/human **0.914 / 0.897** with higher noise on human.  
15. **Deployment:** prefer technical-register specs for text→diagram — same soft facts in narrative form still cost structure.  
16. **Noise-menu (§5.21):** pilot + confirm (GPT n=37) + cross-model — **T2≈T4** still; **T5** mildest negative control; Llama/Gemini replicate ranking.
17. **Xlarge collapse (§5.22):** mostly low-text (10/11); single high-text xlarge → node F1 1.0 — axis-1 incompleteness primary (n_hi=1 caveat).
18. **Canonicalization rewrite (§5.23):** general technical rewrite lifts high-cost transforms **+0.27 to +0.29** node on the noise-pilot and **+0.257** on GPT n=37 paraphrase-v1; strict hallucination rate drops vs raw.
19. **Published case studies (§5.24):** 54 verbatim requirements ≈ **layman** on literal/explicitness, soft recall ~0.90; extract node F1 ≈ full ×326 across Free/Llama/Gemini/Qwen/GPT; procedural still weak; Q2 Δ proc Llama **+0.139**, Gemini **+0.312**, Qwen **+0.330**, GPT **+0.426** (vs scale-cohort +0.390).

### 6.2 What must not be over-claimed

| Claim | Status |
|-------|--------|
| Gemini “wins” on node F1 | Pilot & full-326 strong trio: **n.s.** vs Qwen/GPT; Qwen descriptive mean slightly higher |
| Free benchmark means | **Survivor-biased** (23 fails, mostly large/xlarge) |
| Suite “cycle” from suite runs | Prediction fidelity unless `cycle_rescore/` |
| Heuristic judge coverage as architect quality | Not interchangeable with real LLM |
| Whitelist/Gricean automatic tags | Proxy agree 0.46 — unvalidated |
| Human-channel on benchmark extract | Not run yet |
| Semantic fact F1 as “true” structure | Heuristic string/acronym match — not neural; report exact **and** semantic |
| Procedural flat under tech↔human | **Flat at the mean** (Llama/Gemini 0.000; GPT −0.041); per-record ±1 flips cancel — not per-ID stability |
| Soft parity closes structure gap | **Rejected** — §5.19 gaps widened |
| Soft fact match closes tech≻human gap | **Rejected** — §5.20 Δ soft still −0.15 to −0.19 |
| Soft parity = identical Challenge-1 quality for extractors | Soft matched; surface register still taxes extraction |
| Which noise transform drives the tax | **Convergence, not one winner** — confirm GPT n=37: T2≈T4 (−0.176/−0.172); T5 mildest (−0.117); cross-model same rank |
| Indirection uniquely causes the gap | **Rejected as unique** — vocab/implicitness/distribution match it |
| Canonical rewrite closes register tax | **Supported on noise-pilot + GPT n=37 replicate** §5.23; still report gold-checklist leakage caveat |
| Q2 verify-then-refine “solves” Diagramnesia | Scale n=147 supports proc lift + node-flat; accept-if-node-preserved guards Spider-heavy full114; GPT/Qwen replicate pending |
| Published case studies “are harder” than tech corpus | **Rejected for node F1** — ≈ ×326; procedural still weak |
| Case-study gold = scanned official diagrams | **No** — transcribed from published answer schemas / entity lists |
| Case-study Q2 magnitudes final | **Yes for Gemini+GPT n=54** (unguarded always-refine) |
| Free/Qwen case-study means = full n=54 | **Yes** — all 54 after `case_studies-19` completed |

### 6.3 Limitations

- Circularity: tech texts and paraphrase-v1 humans are still LLM-derived from gold — Q1 structure findings hold for that channel. The **case-studies** slice (§5.24) supplies independently published narratives, but gold IR is transcribed from published answers (not always full official diagrams), and some sources are entity-list tutorials.  
- Free benchmark eval excludes 23 failed extracts — report fail rates beside quality.  
- Human IAA on Gricean/whitelist still pending.  
- Synthetic still has no gold in the index.  
- Llama paraphrase-v1: 2/34 JSON extract failures.  
### 6.4 Next experiments

**Completed this arc (§5.15, §5.21–5.24):**
1. Noise-menu confirm + cross-model · ✅  
2. Canonicalization rewrite on noise-pilot + paraphrase-v1 GPT n=37 · ✅  
3. Rewrite strict hallucination checks · ✅  
4. Q2 scale n=147 (books+½internet+¼hard) + accept-if-node-preserved guard · ✅ · prior full114 guarded  
5. Xlarge decomposition · ✅  
6. Semantic atomic-fact annotation pack (`annotation/`) · ✅  
7. Published case studies n=54 (all five models + Q2 Gemini/GPT) · ✅  

**Next:**
8. Optional case-study Q2 for Qwen.  
9. **Q2 GPT/Qwen replicate** on ×326 with node-preserved acceptance.  
10. **Human IAA** on `annotation/` semantic residual pack.  
11. **Completeness ablation** dose–response on technical texts (axis 1), informed by §5.22.  
12. Dose ladder (noise level 0/1/2/3).

---

## 7. Conclusion

We assembled a multi-axis evaluation suite for text-to-EERD, corrected cycle and judge confounds, scaled to **n=326**, and answered **Q1 as three axes**: completeness (text), **register/indirection** (text, distinct — soft parity ≠ extractability; noise-menu shows a shared distance-from-canonical-form tax), and rule-application / Diagramnesia (model). **Confirm** (GPT n=37) and cross-model keep **T2≈T4** with **T5** as negative control. A **canonicalization rewrite** recovers **+0.27–0.29** node on high-cost transforms and **+0.257** on the GPT n=37 paraphrase-v1 replicate while lowering strict hallucination rate vs raw. **Q2 scale n=147** lifts procedural **+0.39** with node flat; accept-if-node-preserved keeps procedural **0.933** and removes the prior full114 node drop. **Xlarge** stress is mostly low-text. **Published case studies (n=54)** show that real course/textbook wording matches the lay channel on register metrics yet yields extract node F1 comparable to the technical ×326 corpus, with the same procedural gap; Q2 lifts procedure on Llama (+0.14), Gemini (+0.31), Qwen (+0.33), and GPT (+0.43). Prefer technical-register input — or rewrite to it — before extraction.

---

## Appendix A — Artifact index

| Path | Contents |
|------|----------|
| `Research/Dataset/index.json` | Master index (**1080** records incl. generated_hard + case_studies) |
| `Research/Dataset/erd_outputs/erd_outputs/` | Benchmark gold (**179** `*_erd.json`) |
| `Research/Dataset/Generated/Graphviz-JSON/hard/` | Graphviz hard gold (**199**) |
| `Research/Dataset/Real-world/JSON/CaseStudies-JSON/` | Published case-study gold (**54**) |
| `Research/Dataset/case_studies/SOURCES.md` | Case-study citations + URLs |
| `Research/Dataset/texts/{story,technical,human}/case_studies/` | Verbatim published narratives (**54** each) |
| `Research/Dataset/texts/technical/{books,internet,benchmark,generated_hard}/` | Technical texts (**525**) |
| `Research/Dataset/texts/human/{books,internet,benchmark,generated_hard}/` | Human paraphrase-v1 texts (**525**) |
| `Research/Dataset/texts/human/_backup_pre_paraphrase/` | Pre-v1 human drafts |
| `Research/Experiments/eval_methods/generated_hard_text_metrics/` | Hard-text Challenge-1 (pre-v1 humans) |
| `Research/Experiments/eval_methods/dual_channel_text_metrics_v2/` | Soft+literal dual metrics post-regen |
| `Research/Experiments/eval_methods/tech_vs_human_paraphrase_v1/` | Soft-parity re-extract + exact/soft comparison + pre-v1 backups |
| `Research/Experiments/eval_methods/tech_vs_human_paraphrase_v1/exact_vs_soft_tech_human.json` | Exact vs soft fact F1 on same diagrams |
| `Research/Codes/eer/eval_methods/` | Metric suite |
| `Research/Codes/eer/human_paraphrase.py` | Soft-gated paraphrase generator |
| `Research/Codes/eer/pipeline.py` | Extract → canonicalize |
| `Research/Experiments/eval_methods/scaled_free/` | Free / Llama full evals |
| `Research/Experiments/eval_methods/strong_pilot/` | Gemini / Qwen pilot + real judge |
| `Research/Experiments/eval_methods/cycle_rescore/` | True cycle (Mistral) |
| `Research/Experiments/eval_methods/tech_vs_human_paraphrase_v1/backup_pre_v1_*` | Archived pre-v1 human eval JSON |
| `Research/Experiments/eval_methods/stats/` | CIs + Wilcoxon: `comparison_tests.json`, **`comparison_tests_326.json`** |
| `Research/Experiments/eval_methods/mining/` | Correlations, Gricean, RD, hardened queries, Confound B |
| `Research/Experiments/eval_methods/validation/` | Annotation packs + LLM-proxy |
| `Research/Experiments/eval_methods/validation/annotation_scale/` | Seed-42 IDs · hard extract · semantic fact pack |
| `annotation/` · `annotation.zip` | Shareable atomic fact-verification UI + diagrams |
| `Research/Experiments/eval_methods/scale_up/` | Full-326 + benchmark baseline evals + `compare_scale_up.json` |
| `Research/Experiments/eval_methods/q2_verify_refine/` | Q2 scale n=147 + full114 + half57 + guarded summaries |
| `Reports/Q2_VERIFY_REFINE_REPORT.md` | Q2 design + scale + prior cohorts |
| `Reports/ERROR_CATEGORIES_REPORT.md` | Exact gold↔pred error categories |
| `Reports/ERROR_CATEGORIES_SEMANTIC_REPORT.md` | Exact vs semantic comparison |
| `Reports/HUMAN_PARAPHRASE_REGEN.md` | Soft-recall parity design + results |
| `Reports/HARD_TEXT_GENERATION.md` | Graphviz hard dual-text generation |
| `Research/Dataset/texts/human_ablation/{T1_…,T6_all}/` | Noise-menu pilot texts (n=12 × 6) |
| `Research/Experiments/eval_methods/noise_menu_ablation/` | GPT pilot compare + per-condition per_record |
| `Reports/NOISE_MENU_ABLATION.md` | Ablation design + pilot + confirm + cross |
| `Reports/CANONICALIZE_REWRITE.md` | Canonicalization rewrite intervention + n=37 replicate + hallucination check |
| `Reports/XLARGE_DECOMPOSITION.md` | Xlarge text vs model decomposition |
| `Reports/CASE_STUDIES_TEXT_METRICS.md` | Published vs tech/lay text metrics |
| `Reports/CASE_STUDIES_EXPERIMENTS.md` | Case-studies extract/eval live table |
| `Research/Experiments/eval_methods/case_studies_text_metrics/` | Offline published-text Challenge-1 scores |
| `Research/Experiments/eval_methods/scale_up/*_case_studies_54/` | Gemini/GPT/Llama case-study suite evals |
| `Research/Experiments/eval_methods/q2_verify_refine/.../case_studies_54/` | Gemini + GPT Q2 on published texts (n=54) |
| `Reports/CASE_STUDIES_CHARTS.pdf` | Case-study text / extract / vs-full / Q2 charts |
| `AuthorKit27/Figures/case_studies_*.{pdf,png}` | Paper figures for § case studies |
| `Research/Experiments/eval_methods/canonicalize_rewrite/` | Rewrite compare + per-condition scores |
| `Research/Experiments/eval_methods/noise_menu_ablation/confirm_gpt37/` | GPT n=37 confirm |
| `Research/Experiments/eval_methods/noise_menu_ablation/cross_{gemini,llama}12/` | Cross-model confirm |
| `Reports/TECH_VS_HUMAN_CHARTS.pdf` | Results charts PDF (tech↔human · noise-menu · rewrite · Q2 · xlarge) |
| `Research/Experiments/text-to-eerd/*/all_ready_326/` | Gemini/Qwen/GPT pipes |
| `Research/Experiments/text-to-eerd/*/benchmark_178/` | Free/Llama benchmark pipes |
| `Research/Experiments/text-to-eerd/*/human_hard_paraphrase_v1/` | Current human-channel hard extracts |
| `Research/Experiments/text-to-eerd/openai_gpt-5.3-chat/noise_ablation_*/` | Noise-menu extract pipes |

## Appendix B — Reproducibility scripts

| Script | Role |
|--------|------|
| `run_followup_experiments.py` | Retry → self-cons → Llama → eval → judge |
| `run_strong_pilot.py` | Stratified Gemini + Qwen pilot |
| `run_cycle_rescore.py` | True cycle with Mistral |
| `Research/Codes/run_tech_vs_human_paraphrase_v1.py` | Soft-parity human re-extract (Llama/Gemini/GPT cohorts) |
| `Research/Codes/export_tech_vs_human_pdf.py` | Charts PDF (text + extract + exact/soft) |
| `stats_eval_comparisons.py` | Bootstrap CIs + Wilcoxon |
| `reeval_hardened_queries.py` | Hardened query re-score |
| `validate_whitelist_gricean.py` | Annotation pack + proxy |
| `Research/Codes/analyze_text_vs_model.py` | Q1 text-vs-model decomposition |
| `Research/Experiments/eval_methods/mining/text_vs_model_decomposition.json` | High-text CEA + correlations |
| `Research/Codes/analyze_gold_pred_errors.py` | Gold↔pred fact-error categories |
| `Research/Experiments/eval_methods/mining/gold_pred_error_categories.json` | Per-condition miss/extra by kind |
| `Research/Codes/analyze_gold_pred_semantic.py` | Exact vs semantic fact re-score |
| `Research/Codes/eer/semantic_match.py` | Soft label / cardinality matcher |
| `Research/Codes/run_q2_verify_refine.py` | Q2 verify-then-refine |
| `Research/Codes/run_annotation_scale.py` | Scale cohort select · hard extract · pack sync |
| `Research/Codes/build_atomic_fact_pack.py` | Semantic residual annotation items |
| `Research/Codes/generate_graphviz_hard_texts.py` | Graphviz hard dual texts |
| `Research/Codes/run_hard_text_metrics.py` | Challenge-1 + channel + style on `generated_hard` |
| `Research/Codes/regenerate_human_paraphrase.py` | Paraphrase-of-tech human regen + soft coverage gate |
| `Research/Codes/run_dual_text_metrics.py` | Literal+soft dual-channel text metrics |
| `Research/Codes/run_noise_menu_ablation.py` | Single-factor register ablation (generate/extract/eval/compare) |
| `Research/Codes/eer/canonicalize_text.py` | Soft-gated technical rewrite module |
| `Research/Codes/run_canonicalize_rewrite.py` | Rewrite → extract → compare vs raw/tech |
| `Research/Codes/analyze_xlarge_decomposition.py` | Offline xlarge × high-text split |
| `Research/Codes/compare_case_studies_text_metrics.py` | Published vs tech/lay Challenge-1 metrics |
| `Research/Codes/run_case_studies_experiments.py` | Case-studies extract + suite eval orchestrator |
| `Research/Experiments/eval_methods/q2_verify_refine/google_gemini-3-flash-preview/annotation_scale_147/` | Primary Q2 scale summary + per_record |
| `Research/Experiments/text-to-eerd/google_gemini-3-flash-preview/hard_quarter_annotation/` | Hard-quarter baseline pipes |
| `Research/Experiments/eval_methods/scale_up/` | Bands, structural expanded, baseline/strong evals |
| `Research/Experiments/eval_methods/noise_menu_ablation/` | Pilot summary + compare.json |
