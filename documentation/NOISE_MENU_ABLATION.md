# Noise-menu ablation — design + results

**Status:** GPT pilot ✅ · confirm GPT n=37 ✅ · cross Gemini/Llama n=12 ✅  
**Goal:** Isolate *which* human-style transform drives the register/indirection extraction cost.  
**Runner:** `Codes/run_noise_menu_ablation.py`  
**Artifacts:** `Experiments/eval_methods/noise_menu_ablation/` · texts under `Dataset/texts/human_ablation/`

---

## What the pilot tells you (mechanism)

The result is **not** “one bad transform.” Four independent transforms
(**distribution, vocab, implicitness, indirection**) converge to almost the same
cost on the pilot (Δ node **−0.22 to −0.25**), while **reordering** is cheaper
and the full bundle (**T6**) does **not** stack super-additively.

That pattern is about **mechanism**:

- Damage tracks **distance-from-canonical-form**, not a specific adversarial trigger.
- Soft text Δ ≈ 0 + structure Δ large → facts are present; surface form fails extraction.
- **T5_reordering is the negative control** (position only; phrasing untouched).

**Fix implication:** a general technical rewrite (vocab + connectors + sentence–fact
binding) — see [`CANONICALIZE_REWRITE.md`](CANONICALIZE_REWRITE.md) / Complete Report §5.23.

---

## Pilot (GPT n=12 × T1–T6) ✅

| Condition | Δ node | Soft text Δ |
|-----------|-------:|------------:|
| T2_distribution | **−0.245** | −0.007 |
| T4_vocab | **−0.232** | −0.024 |
| T3_implicitness | −0.225 | −0.007 |
| T1_indirection | −0.223 | −0.018 |
| T6_all | −0.222 | −0.030 |
| T5_reordering | **−0.078** | −0.017 |

---

## Confirm — GPT hard n=37 × T2/T4/T5 ✅

Artifacts: `noise_menu_ablation/confirm_gpt37/`

| Condition | n | Δ node | Δ edge | Δ proc | Δ soft F1 | Soft text Δ | Gate PASS |
|-----------|--:|-------:|-------:|-------:|----------:|------------:|----------:|
| T2_distribution | 37 | **−0.176** | **−0.239** | −0.108 | −0.127 | −0.029 | 81% |
| T4_vocab | 37 | **−0.172** | −0.218 | −0.041 | −0.157 | −0.035 | 81% |
| T5_reordering | 37 | **−0.117** | −0.182 | −0.068 | −0.145 | −0.039 | 84% |

**Confirm reading.** **T2 ≈ T4** (Δ 0.004) — convergence survives at scale. **T5 still mildest.** Magnitudes shrink vs pilot (regression to mean) but the pattern holds. Soft text Δ remains small.

---

## Cross-model — pilot n=12 × T2/T4/T5 ✅

| Model | T2 Δ node | T4 Δ node | T5 Δ node |
|-------|----------:|----------:|----------:|
| GPT (pilot) | −0.245 | −0.232 | −0.078 |
| Gemini | −0.194 | −0.190 | −0.092 |
| Llama | −0.329 | −0.262 | −0.133 |

Same ranking on all three models: **T2 ≳ T4 ≫ T5**. Llama shows larger absolute taxes.

---

## Design

| Condition ID | Transform |
|--------------|-----------|
| `T0_tech` | technical baseline |
| `T1_indirection` | situational / narrative verbs |
| `T2_distribution` | one fact → many sentences / anecdote |
| `T3_implicitness` | drop explicit relationship connectors |
| `T4_vocab` | nontechnical everyday lexicon |
| `T5_reordering` | bury facts mid-paragraph (**negative control**) |
| `T6_all` | all five |

```bash
cd Research/Codes
OPENROUTER_USE_CHEAP_TEXT=1 python3 run_noise_menu_ablation.py --phase all --full-gpt --model gpt \
  --conditions T2_distribution T4_vocab T5_reordering --tag confirm_gpt37
python3 run_noise_menu_ablation.py --phase extract,eval,compare --pilot --model gemini \
  --conditions T2_distribution T4_vocab T5_reordering --tag cross_gemini12
```
