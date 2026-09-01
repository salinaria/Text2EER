# Text2EER

**Text2EER** is a diagnostic corpus and toolkit for **text-to-EER** (Enhanced Entity–Relationship) modeling.

End-to-end diagram scores mix two failures: not recovering facts stated in the requirements, and not applying EER construction rules to facts that were recovered. Text2EER holds gold schemas fixed under controlled wording changes, tests transfer on independently authored published requirements, and scores **structure** (node/edge F1) separately from **procedure** (textbook EER checklist).

**Fact-Externalize→Verify (FEV)** first writes a zero-gold schema inventory, then applies a deterministic checker with a gold-free accept guard.

## Repository layout

```
Dataset/           Gold diagrams, requirement texts, splits, and index
  case_studies/    54 verbatim published requirements (with source citations)
  external/        Third-party benchmark schemas (RSchema, ScribbleDB, Menezes, …)
  Real-world/      Instructional and web ERD diagrams + JSON annotations
  Generated/       Synthetic hard Graphviz-JSON schemas
  texts/           NL requirement texts (technical, human, variants, …)
  erd_outputs/     Pre-fetched ERD JSON for benchmark schemas
documentation/     Experiment reports, evaluation notes, and study writeups
prompts/           Standalone copies of all LLM prompts used in the toolkit
scripts/           Experiment runners, evaluation scripts, and the `eer/` package
LICENSE            MIT license for project code
```

## Quick start

```bash
git clone https://github.com/salinaria/Text2EER.git
cd Text2EER

python3 -m venv .venv
source .venv/bin/activate
pip install -r scripts/requirements.txt
```

Copy the env template and add an [OpenRouter](https://openrouter.ai/keys) key (never commit `.env`):

```bash
cp scripts/.env.example scripts/.env
# edit scripts/.env and set OPENROUTER_API_KEY=...
```

Local [Ollama](https://ollama.com/) is also supported (`LLM_BACKEND=ollama`).

### Run extraction

```bash
cd scripts
python3 run_text_to_eerd.py --split test --limit 5
```

### Run FEV (inventory → guarded verify-then-refine)

```bash
cd scripts
python3 -u run_fact_preserving_pilot.py --cohort case_studies --arms A,F --limit 5
```

### Refresh prompt catalog

Prompts are extracted from the Python modules under `scripts/eer/`. After editing prompts in code:

```bash
cd scripts
python3 extract_prompts.py
```

## Dataset

`Dataset/index.json` is the master catalog: each record links a gold schema to one or more NL requirement texts. `Dataset/splits.json` defines train/val/test partitions; `Dataset/instructions.csv` holds generation metadata.

Texts are grouped by **channel** (technical vs layperson) and **gold source**:

| Path | Meaning |
|------|---------|
| `Dataset/texts/technical/books/` | Technical NL for **instructional** diagrams |
| `Dataset/texts/technical/internet/` | Technical NL for **web** diagrams |
| `Dataset/texts/technical/benchmark/` | Technical NL for **production** schemas |
| `Dataset/texts/technical/generated_hard/` | Technical NL for **synthetic hard** diagrams |
| `Dataset/texts/human/.../` | Same splits, layperson voice |
| `Dataset/texts/human_ablation/` | Noise-menu (register) ablations |
| `Dataset/texts/canonicalized/` | Rewrite-intervention outputs |
| `Dataset/texts/variants/` | Extra register variants |
| `Dataset/texts/story/` | Story-style layperson narratives |

Graph-derived texts (instructional, web, production, synthetic hard) are **LLM-generated**.
The 54 **real-world published requirements** in `case_studies` are verbatim human-authored texts with citable answer keys — see [`Dataset/case_studies/SOURCES.md`](Dataset/case_studies/SOURCES.md).

## Documentation

| Doc | Contents |
|-----|----------|
| [`documentation/README.md`](documentation/README.md) | Index of experiment reports |
| [`documentation/Complete Report.md`](documentation/Complete%20Report.md) | Long-form results writeup |
| [`documentation/EVAL_METHODS_README.md`](documentation/EVAL_METHODS_README.md) | Evaluation-method artifacts |
| [`documentation/ANNOTATION_README.md`](documentation/ANNOTATION_README.md) | Atomic-fact annotation UI |
| [`documentation/CASE_STUDIES_SOURCES.md`](documentation/CASE_STUDIES_SOURCES.md) | Case-study provenance notes |
| [`prompts/README.md`](prompts/README.md) | LLM prompt catalog |

## Secrets

- **Do not commit API keys.** Keys live only in local `scripts/.env` (gitignored).
- If a key was ever committed, **revoke it on OpenRouter and mint a new one** — deleting the file from a later commit does not erase git history.

## License

Code is released under the [MIT License](LICENSE).

Published requirement excerpts remain under their original source terms; cite [`Dataset/case_studies/SOURCES.md`](Dataset/case_studies/SOURCES.md). Graph-derived texts were generated for this project.
