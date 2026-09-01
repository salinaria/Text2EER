# Canonicalization rewrite — register scaffold (+ zero-gold ablation)

**Role in paper:** guided human-in-the-loop scaffold hypothesis, **not** an autonomous fix.  
**Module:** `Codes/eer/canonicalize_text.py` (`inject_gold_facts`, methods `default`/`strict`/`twostep`/`twostep_strict`)  
**Runner:** `Codes/run_canonicalize_rewrite.py` (`--no-gold-facts`, `--rewrite-method`)  
**Scaffold pilots:** `Experiments/eval_methods/canonicalize_rewrite/noise_pilot_gpt12/`, `paraphrase_v1_gpt37/`  
**Zero-gold ablation:** `noise_pilot_gpt6_nogold/`, internet method packs `noise_pilot_gpt6_{strict,twostep,twostep_strict}/`  
**Failure dump:** `NOGOLD_REWRITE_FAILURES_ABLATION.json`  
**Manuscript:** `AuthorKit27/CameraReady2027.tex` (Results § rewrite + zero-gold; Limitations; App.~C)

## Framing

1. **With-gold pilot** measures a fact-guided upper bound (checklist leakage).
2. **No-gold** shows naive rewrite is summarizer-lossy (text soft ~0.99→0.88; $\Delta_{\mathrm{leak}}$ node F1 = **0.222**).
3. Classroom rewrite = human verifies facts → then technical prose.
4. **Q2 verify-then-refine** remains primary procedural scaffold (no gold rewrite leakage).

## Scaffold pilot numbers (gold checklist still in prompt)

| Cohort | Raw node | Rewrite node | Δ |
|--------|---------:|-------------:|--:|
| Noise pilot T2 n=12 | 0.649 | 0.920 | +0.271 |
| Noise pilot T4 n=12 | 0.662 | 0.941 | +0.279 |
| Paraphrase-v1 n=37 | 0.707 | 0.964 | +0.257 |

## Zero-gold ablation (paired, n=6 IDs × T1+T6)

| Arm | Node | Edge | Proc | Soft |
|-----|-----:|-----:|-----:|-----:|
| Raw | 0.825 | 0.379 | 0.292 | 0.889 |
| With gold | 0.965 | 0.606 | 0.250 | 0.990 |
| No gold | 0.743 | 0.344 | 0.250 | 0.878 |
| **Leakage gap (with−no)** | **+0.222** | +0.262 | 0 | +0.112 |

No-gold node is below raw. Residual unsolved mass ~ cardinality/attribute/relationship.

**Status:** Noise-pilot GPT ✅ (n=12 × T1–T6) · paraphrase-v1 GPT ✅ (n=37) · hallucination checks ✅  
**Module:** `Codes/eer/canonicalize_text.py`  
**Runner:** `Codes/run_canonicalize_rewrite.py`  
**Artifacts:** `Experiments/eval_methods/canonicalize_rewrite/noise_pilot_gpt12/`, `Experiments/eval_methods/canonicalize_rewrite/paraphrase_v1_gpt37/`  
**Texts:** `Dataset/texts/canonicalized/{noise_pilot,paraphrase_v1}/...`

---

## Motivation

Noise-menu results (§5.21) show four unrelated transforms converge on similar structure
cost while soft completeness is held. Damage is **distance-from-canonical-form**, so the
fix should be a **general** technical rewrite (vocab + connectors + sentence–fact
binding), not four separate detectors.

---

## Design

1. Soft-gated rewrite of noisy text → canonical technical prose (preserve recoverable facts).  
2. Extract with GPT-5.3 from the rewrite.  
3. Compare **raw** noisy extract vs **rewrite** vs **technical** baseline on the same IDs.

---

## Results — noise-pilot GPT n=12 × T1–T6 ✅

| Condition | Raw node | Rewrite node | Tech node | Δ(rew−raw) | Δ(rew−tech) |
|-----------|---------:|-------------:|----------:|-----------:|------------:|
| T1_indirection | 0.671 | **0.965** | 0.894 | **+0.294** | +0.071 |
| T2_distribution | 0.649 | **0.920** | 0.894 | **+0.271** | +0.026 |
| T3_implicitness | 0.670 | **0.952** | 0.894 | **+0.283** | +0.058 |
| T4_vocab | 0.662 | **0.941** | 0.894 | **+0.279** | +0.047 |
| T5_reordering | 0.816 | **0.947** | 0.894 | +0.131 | +0.052 |
| T6_all | 0.672 | **0.948** | 0.894 | **+0.276** | +0.054 |

### Also

- Edge F1 lifts vs raw: ~**+0.26 to +0.48**.  
- Soft fact F1 lifts vs raw: ~**+0.13 to +0.27**.  
- Rewrite soft text recall ~**0.96** (gate held).

### Hallucination check

Strict hallucination was checked with the existing decoupled/whitelist metric. Lower is better.

| Condition | n | Raw strict rate | Rewrite strict rate | Tech strict rate | Δ rew−raw | Δ rew−tech |
|-----------|--:|----------------:|--------------------:|-----------------:|----------:|-----------:|
| T1_indirection | 12 | 0.715 | **0.428** | 0.509 | **−0.286** | −0.081 |
| T2_distribution | 12 | 0.712 | **0.401** | 0.509 | **−0.311** | −0.108 |
| T3_implicitness | 12 | 0.652 | **0.505** | 0.509 | **−0.146** | −0.004 |
| T4_vocab | 12 | 0.716 | **0.487** | 0.509 | **−0.229** | −0.023 |
| T5_reordering | 12 | 0.657 | **0.441** | 0.509 | **−0.216** | −0.069 |
| T6_all | 12 | 0.688 | **0.509** | 0.509 | **−0.179** | −0.001 |

Artifact: `noise_pilot_gpt12/hallucination_check.{json,md}`.

---

## Results — paraphrase-v1 GPT n=37 ✅

This is the confirmatory replication on the same GPT hard cohort used for the noise-menu confirm. The input is the human paraphrase-v1 text; the comparison arms are raw human text, rewritten human text, and the original technical baseline.

| Condition | n | Raw node | Rewrite node | Tech node | Δ(rew−raw) | Δ(rew−tech) |
|-----------|--:|---------:|-------------:|----------:|-----------:|------------:|
| human_paraphrase_v1 | 37 | 0.707 | **0.964** | 0.909 | **+0.257** | +0.055 |

| Metric | Raw | Rewrite | Tech | Δ(rew−raw) | Δ(rew−tech) |
|--------|----:|--------:|-----:|------------:|------------:|
| Edge F1 | 0.441 | **0.805** | 0.668 | **+0.364** | +0.138 |
| Procedural accuracy | 0.311 | **0.405** | 0.351 | +0.095 | +0.054 |
| Exact fact F1 | 0.265 | **0.612** | 0.448 | **+0.347** | +0.164 |
| Soft fact F1 | 0.568 | **0.801** | 0.718 | **+0.232** | +0.083 |
| Text soft recall | 0.906 | **0.985** | 0.948 | +0.080 | +0.037 |

Strict hallucination also improves:

| n | Raw strict rate | Rewrite strict rate | Tech strict rate | Δ rew−raw | Δ rew−tech | Worse than raw |
|--:|----------------:|--------------------:|-----------------:|----------:|-----------:|---------------:|
| 37 | 0.639 | **0.409** | 0.489 | **−0.229** | −0.080 | 6 |

Artifacts: `paraphrase_v1_gpt37/summary.md`, `compare.json`, `hallucination_check.{json,md}`.

---

## Reading (updated framing)

- With-gold pilot lifts measure a **fact-guided scaffold upper bound**, not autonomous rewrite utility.
- **Zero-gold** does not beat raw ($\Delta_{\mathrm{leak}}{=}0.222$ node); naive LLM rewrite is summarizer-lossy.
- **T5** (negative control) still gets the smallest with-gold lift (+0.131), consistent with milder register damage.
- Deployment path: informal input → **human/extractor fact verify** → (optional) technical rewrite → extract; prefer **Q2 verify-then-refine** for procedure without gold rewrite leakage.

```bash
cd Research/Codes
# legacy scaffold pilot (gold checklist; do not report as autonomous)
OPENROUTER_USE_CHEAP_TEXT=1 python3 run_canonicalize_rewrite.py \
  --phase all --surface noise_pilot --model gpt
# zero-gold ablation
python3 run_canonicalize_rewrite.py --phase all --surface noise_pilot --model gpt \
  --no-gold-facts --ids internet-2 internet-12 internet-14 internet-27 internet-33 internet-37 \
  --conditions T1_indirection T6_all
python3 audit_rewrite_residual_misses.py
```
