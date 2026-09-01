# Research code

Python package `eer/` plus experiment runners. Run everything from this directory:

```bash
cd Research/Codes
cp .env.example .env   # then set OPENROUTER_API_KEY
pip install -r ../requirements.txt
```

## Package (`eer/`)

| Module | Role |
|--------|------|
| `dataset.py` | Load `Dataset/index.json` and gold graphs |
| `extractor.py` | Text → EER JSON |
| `fact_preserving_pipeline.py` | FEV: inventory → draft → guarded refine |
| `inventory_guard.py` | Gold-free accept/reject of a repair |
| `eval_methods/` | Structure, procedure, self-consistency scorers |
| `llm_client.py` | OpenRouter / Ollama client (keys from `.env` only) |
| `facts.py` / `semantic_match.py` | Fact alignment for evaluation |

## Common runners

| Script | What it does |
|--------|----------------|
| `run_text_to_eerd.py` | Extract + canonicalize on a dataset split |
| `run_fact_preserving_pilot.py` | FEV ablations (raw vs inventory vs rewrite) |
| `run_canonicalize_rewrite.py` | Pre-extract technical rewrite |
| `run_q2_verify_refine.py` | Procedural verify-then-refine |
| `run_reviewer_followup_experiments.py` | Follow-up tables (baselines, guards, cost) |
| `run_schemaagent_baseline.py` | SchemaAgent-style baseline |
| `export_paper_review_figures.py` | Paper figures under `NAACL27/Figures/` |

Smoke test (no paid models required if you have a free OpenRouter key or Ollama):

```bash
LLM_BACKEND=openrouter python3 run_text_to_eerd.py --split test --limit 2
```

## API keys

1. Create [an OpenRouter key](https://openrouter.ai/keys).
2. Put it in `.env` (see `.env.example`). Multiple keys: `OPENROUTER_API_KEY_2` or `OPENROUTER_API_KEYS=k1,k2`.
3. Optional: `OPENROUTER_PIN_MODEL=1` to disable free-pool rotation when you pass `--model`.

**Never pass keys on the command line** (they end up in shell history). **Never commit `.env` or `.env.*` backups.**

## Outputs

Runners write under `Research/Experiments/`. Prefer checking in `summary.md` / `summary.json`; raw per-item `cells/` dumps and `*_run.log` files are local artifacts.
