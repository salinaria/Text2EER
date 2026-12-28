# Text2EER

**Evaluating Structural Recovery and EER Modeling Correctness**

[![arXiv](https://img.shields.io/badge/arXiv-2612.31621-b31b1b.svg)](https://arxiv.org/abs/2612.31621)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3](https://img.shields.io/badge/python-3-blue.svg)](scripts/requirements.txt)

Official code and data for **Text2EER**, a diagnostic benchmark for text-to-Enhanced Entity–Relationship (EER) modeling.

- Paper: [arXiv:2612.31621](https://arxiv.org/abs/2612.31621) · [PDF](https://arxiv.org/pdf/2612.31621)
- Dataset: [huggingface.co/datasets/salinaria/Text2EER](https://huggingface.co/datasets/salinaria/Text2EER)
- Authors: Ali Ansari, Yasmin Mohammadi, Eduard Dragut
- Related releases: [ERUnderstand](https://github.com/salinaria/ERUnderstand) · [SeeTheFlow](https://github.com/salinaria/SeeTheFlow)

![Example EER diagram used in Text2EER](assets/example-erd.png)

## Overview

Natural-language-to-EER systems must recover schema-relevant facts from text **and** represent those facts with the correct EER constructs. End-to-end diagram scores mix these two failures.

Text2EER evaluates them separately:

- **Structural recovery**: node and edge F1 against a gold EER graph
- **EER modeling correctness**: EER Rule Compliance (EER-RC) for keys, cardinalities, participation, weak entities, and higher-order relationships

The benchmark includes **917 schemas** with controlled wording variants and **54 independently authored instructional texts**. Across six LLMs, strong structural recovery does not imply correct EER modeling: on the independently authored texts, node F1 exceeds EER-RC by **0.19–0.38**.

**Fact-Extraction→Verify (FEV)** first writes an explicit schema inventory, then verifies and refines the EER graph. FEV improves EER-RC for all six models on the independently authored texts. Verification remains limited by fact recovery: extracted facts match the gold design on only **42.6%** of generated schemas.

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
assets/            Figures used in this README
LICENSE            MIT license for project code
CITATION.cff       Citation metadata
```

## Quick start

```bash
git clone https://github.com/salinaria/Text2EER.git
cd Text2EER

python3 -m venv .venv
source .venv/bin/activate
pip install -r scripts/requirements.txt
```

Copy the env template and add an [OpenRouter](https://openrouter.ai/keys) key. Never commit `.env`.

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

`Dataset/index.json` is the master catalog: each record links a gold schema to one or more NL requirement texts. `Dataset/splits.json` defines train/val/test partitions.

Texts are grouped by **channel** (technical vs layperson) and **gold source**:

| Path | Meaning |
|------|---------|
| `Dataset/texts/technical/books/` | Technical NL for instructional diagrams |
| `Dataset/texts/technical/internet/` | Technical NL for web diagrams |
| `Dataset/texts/technical/benchmark/` | Technical NL for production schemas |
| `Dataset/texts/technical/generated_hard/` | Technical NL for synthetic hard diagrams |
| `Dataset/texts/human/.../` | Same splits, layperson voice |
| `Dataset/texts/human_ablation/` | Noise-menu (register) ablations |
| `Dataset/texts/canonicalized/` | Rewrite-intervention outputs |
| `Dataset/texts/variants/` | Extra register variants |
| `Dataset/texts/story/` | Story-style layperson narratives |

Graph-derived texts (instructional, web, production, synthetic hard) are LLM-generated. The 54 published requirements in `case_studies` are verbatim human-authored texts with citable answer keys. See [`Dataset/case_studies/SOURCES.md`](Dataset/case_studies/SOURCES.md).

## Documentation

| Doc | Contents |
|-----|----------|
| [`documentation/README.md`](documentation/README.md) | Index of experiment reports |
| [`documentation/Complete Report.md`](documentation/Complete%20Report.md) | Long-form results writeup |
| [`documentation/EVAL_METHODS_README.md`](documentation/EVAL_METHODS_README.md) | Evaluation-method artifacts |
| [`documentation/ANNOTATION_README.md`](documentation/ANNOTATION_README.md) | Atomic-fact annotation UI |
| [`documentation/CASE_STUDIES_SOURCES.md`](documentation/CASE_STUDIES_SOURCES.md) | Case-study provenance notes |
| [`prompts/README.md`](prompts/README.md) | LLM prompt catalog |

## Citation

If you use Text2EER, please cite:

```bibtex
@article{ansari2026text2eer,
  title   = {{Text2EER}: Evaluating Structural Recovery and {EER} Modeling Correctness},
  author  = {Ansari, Ali and Mohammadi, Yasmin and Dragut, Eduard},
  journal = {arXiv preprint arXiv:2612.31621},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.31621},
  eprint  = {2612.31621},
  archivePrefix = {arXiv}
}
```

## Secrets

- Do not commit API keys. Keys live only in local `scripts/.env` (gitignored).
- If a key was ever committed, revoke it on OpenRouter and mint a new one. Deleting the file from a later commit does not erase git history.

## License

Code is released under the [MIT License](LICENSE).

Published requirement excerpts remain under their original source terms; cite [`Dataset/case_studies/SOURCES.md`](Dataset/case_studies/SOURCES.md). Graph-derived texts were generated for this project.
