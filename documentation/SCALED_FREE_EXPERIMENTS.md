# Scaled Free-Model Experiments

**Started:** 2026-07-13  
**Runner:** `Research/Codes/run_scaled_free_experiments.py`  
**Log:** `Experiments/eval_methods/scaled_free_run.log`

## Scope (beyond the invalidated n=19 mock pilot)

| Item | Value |
|------|--------|
| Ready gold+text on disk | **147** (books 47 + internet 100) |
| Difficulty bands | small 59 / medium 48 / large 40 |
| Excluded | benchmark (179) + synthetic (500) — **gold JSON files missing on disk** |
| Primary model | `openai/gpt-oss-20b:free` (rotates through free extractor pool on 429) |
| Mock pipelines | Ignored / regenerated |

## Phases (all running)

1. **Extract** — real text→diagram for all 147 → `Experiments/text-to-eerd/openai_gpt-oss-20b-free/all_ready/`
2. **Eval** — full method suite + **breakdown by difficulty & source** → `Experiments/eval_methods/scaled_free/openai_gpt-oss-20b-free/`
3. **Self-consistency** — N=3 live reconstructions → `Experiments/eval_methods/scaled_free/self_consistency/`

## Commands

```bash
cd Research/Codes

# Stratification only
python3 run_scaled_free_experiments.py --stratify-print

# Full pipeline (resumable)
python3 run_scaled_free_experiments.py --phase all --sources books,internet

# Eval only after extract
python3 run_scaled_free_experiments.py --phase eval

# Extra free-model comparison (second model, e.g. stratified later)
python3 run_scaled_free_experiments.py --phase extract \
  --model nvidia/nemotron-3-nano-30b-a3b:free --sources books,internet
```

## Why not “all 827”?

Index has 827 entries, but:

- **500 synthetic_only** — no gold graph  
- **179 benchmark** — `text_path` exists; `schema_path` points at missing `Dataset/erd_outputs/...` files  

Once benchmark ERDs are restored on disk, re-run with `--sources books,internet,benchmark`.

## Status

**Running now** (resumable, background):

```text
python3 run_scaled_free_experiments.py --phase all --sources books,internet --selfcons-n 3
```

Log: `scaled_free_run.log`  
Expect many hours (~1–2 min/extract × 147, then eval, then ×3 self-consistency).

Monitor:

```bash
tail -f Research/Experiments/eval_methods/scaled_free_run.log
ls Research/Experiments/text-to-eerd/openai_gpt-oss-20b-free/all_ready | wc -l
```

