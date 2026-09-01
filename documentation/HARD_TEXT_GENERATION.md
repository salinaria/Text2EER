# Hard-diagram dual text generation

## Two different “hard” sets

| Set | What | Texts? |
|-----|------|--------|
| **A. Books/internet Large band** (`size ≥ 15`) | Indexed gold EERs | Already under `texts/{technical,human}/{books,internet}/` via older `generate_hard_diagram_texts.py` |
| **B. Graphviz-JSON hard** | `Dataset/Generated/Graphviz-JSON/hard/*.json` (**199** schemas) | **199/199** tech + human ✅ |

## B — Graphviz-JSON hard

**Gold:** `Research/Dataset/Generated/Graphviz-JSON/hard/`  
**Runner:** `Research/Codes/generate_graphviz_hard_texts.py`  
**Models:** cheap OpenRouter pool (`OPENROUTER_USE_CHEAP_TEXT=1`):

`qwen/qwen3-8b`, `mistralai/ministral-8b-2512`, `qwen/qwen3-30b-a3b`, `qwen/qwen3-next-80b-a3b-instruct`, `tencent/hunyuan-a13b-instruct`, `tencent/hy3`, `nousresearch/hermes-4-70b`, `allenai/olmo-3-32b-think`, `qwen/qwen3-coder-next`, `mistralai/mistral-small-2603`, `kwaipilot/kat-coder-air-v2.5`

(Skipped VL / Llama-Guard / thinking-only SKUs.)

### Style targets

| Variant | Prompt / constraints |
|---------|----------------------|
| Technical | Formal schema description |
| Human | Chatty lay voice (story / email / meeting / client); **~150–250 words** (hard ≤280); **no** markdown `*` |

Human rewrite (2026-07-21): restored chatty voices but capped length (was ~500+ with `*notes*`; then briefly over-compressed to dry lists).

### Outputs

```
Dataset/texts/technical/generated_hard/generated-hard-<Stem>.txt
Dataset/texts/human/generated_hard/generated-hard-<Stem>.txt
```

Index upserts `source=generated_hard` with `schema_path` pointing at the Graphviz JSON.

### Commands

```bash
cd Research/Codes
OPENROUTER_USE_CHEAP_TEXT=1 python3 generate_graphviz_hard_texts.py --limit 3 --force
OPENROUTER_USE_CHEAP_TEXT=1 python3 generate_graphviz_hard_texts.py
OPENROUTER_USE_CHEAP_TEXT=1 python3 generate_graphviz_hard_texts.py --human-only --force
```

Log / summary: `Experiments/eval_methods/graphviz_hard_text_gen/`

---

## Text metrics (Challenge 1 + channel + style) ✅

**Runner:** `Research/Codes/run_hard_text_metrics.py` (offline; span-match NLI)  
**Artifacts:** `Research/Experiments/eval_methods/generated_hard_text_metrics/`  
(`per_record_technical.json`, `per_record_human.json`, `summary.json`)

Scored **199/199** technical + **199/199** human. No extract / no diagram metrics here.

| Metric (mean) | Technical | Human | Books+internet tech† |
|---------------|----------:|------:|---------------------:|
| Words | 278 | 230 | — |
| Core triple recall | **0.718** | 0.363 | 0.738 |
| NLI coverage | 0.583 | 0.317 | 0.762 |
| Under-description | 0.413 | **0.652** | 0.222 |
| Over-description | 0.669 | 0.972 | 0.731 |
| Quantity score | 0.459 | 0.188 | 0.524 |
| Structural omission | 0.362 | 0.802 | 0.232 |
| Explicitness (channel θ) | 0.583 | 0.317 | — |
| Absent rate | 0.414 | 0.677 | — |
| Lexical distance | 0.083 | 0.223 | — |
| Discourse scatter | 3.67 | 3.07 | — |
| Noise level θ | 0.307 | 0.470 | — |
| Style llm_likeness | 0.194 | 0.205 | — |
| Style pass rate | 1.00 | 1.00 | — |
| High-text rate‡ | **36.2%** (72) | **0%** (0) | ~58% (86/148) |

† `scaled_free/openai_gpt-oss-20b-free` technical means.  
‡ `core_triple_recall ≥ 0.85` or NLI coverage ≥ 0.85.

### Reading

- **Technical** hard texts are close to books+internet on triple recall, but more under-described / lower NLI coverage (harder, denser gold + shorter prose).
- **Human** chatty channel is much lossier by design — useful for tech≻human contrasts; not a high-text CEA band (0 high-text).
- Style gate passes all 398 texts; no markdown `*` in the chatty-short regen.

```bash
cd Research/Codes
python3 run_hard_text_metrics.py
```

Also mirrored in main report **§5.16** of [`EVAL_METHODS_REPORT.md`](EVAL_METHODS_REPORT.md).

### Cross-dataset dual text metrics ✅

All sources with both channels were scored the same way:

`Research/Codes/` one-shot → `Experiments/eval_methods/dual_channel_text_metrics/summary.json`

| Dataset | n | Triple tech / human | Under tech / human | High-text tech / human |
|---------|--:|--------------------:|-------------------:|-----------------------:|
| Books | 48 | 0.79 / 0.55 | 0.17 / 0.31 | 71% / 21% |
| Internet | 100 | 0.71 / 0.57 | 0.25 / 0.36 | 52% / 28% |
| Benchmark | 173 | 0.51 / 0.34 | 0.48 / 0.60 | 22% / 9% |
| Graphviz hard | 199 | 0.72 / 0.36 | 0.41 / 0.65 | 36% / 0% |

Charts: see `documentation/` reports and export scripts under `scripts/`.

### Pending (not text metrics)

- Extract + full DEFAULT_METHODS diagram eval on `generated_hard`
- Paired tech↔human extract on a hard subsample


## Human channel redesign (2026-07-23)

Human texts for all dual corpora were regenerated as **paraphrase-of-technical** with soft coverage gate. See [`HUMAN_PARAPHRASE_REGEN.md`](HUMAN_PARAPHRASE_REGEN.md).
