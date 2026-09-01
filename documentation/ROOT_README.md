# TTD — Text-to-Diagram

**TTD** is a diagnostic corpus and toolkit for **text-to-EER** (Enhanced Entity–Relationship) modeling.

End-to-end diagram scores mix two failures: not recovering facts stated in the requirements, and not applying EER construction rules to facts that were recovered. TTD holds gold schemas fixed under controlled wording changes, tests transfer on independently authored published requirements, and scores **structure** (node/edge F1) separately from **procedure** (textbook EER checklist).

**Fact-Externalize→Verify (FEV)** first writes a zero-gold schema inventory, then applies a deterministic checker with a gold-free accept guard.

> Paper (anonymous NAACL 2027 submission): [NAACL27/AnonymousSubmission.tex](NAACL27/AnonymousSubmission.tex)

## Repository layout

```
NAACL27/                 Paper source, figures, bibliography
Reports/                 Narrative experiment reports
Research/
  Dataset/               Gold diagrams, requirement texts, index.json
  Codes/                 Active runners + eer/ Python package
  Codes/archive/         Superseded one-off scripts
  Experiments/           Run outputs (JSON summaries, logs)
  requirements.txt       Python dependencies
Production/              Desktop GUI for interactive extraction
annotation/              Human annotation pack (atomic fact residuals)
```

## Quick start

```bash
git clone https://github.com/salinaria/TTD.git
cd TTD

python3 -m venv .venv
source .venv/bin/activate
pip install -r Research/requirements.txt
```

Copy the env template and add an [OpenRouter](https://openrouter.ai/keys) key (never commit `.env`):

```bash
cp Research/Codes/.env.example Research/Codes/.env
# edit Research/Codes/.env and set OPENROUTER_API_KEY=...
```

Local Ollama is also supported (`LLM_BACKEND=ollama`).

### Run extraction

```bash
cd Research/Codes
python3 run_text_to_eerd.py --split test --limit 5
```

### Run FEV (inventory → guarded verify-then-refine)

```bash
cd Research/Codes
python3 -u run_fact_preserving_pilot.py --cohort case_studies --arms A,F --limit 5
```

See [Research/Codes/README.md](Research/Codes/README.md) for the full runner list.

### Interactive GUI

```bash
cd Production
pip install -r requirements.txt
python3 GUI.py
```

The GUI reads `OPENROUTER_API_KEY` from the environment, `Production/.env`, or `Research/Codes/.env`.

## Dataset

Texts are grouped by **channel** (technical vs layperson) and **gold source**. Internal folder names are unchanged; paper-facing names are in parentheses.

| Path | Meaning |
|------|---------|
| `Research/Dataset/texts/technical/books/` | Technical NL for **instructional** diagrams |
| `Research/Dataset/texts/technical/internet/` | Technical NL for **web** diagrams |
| `Research/Dataset/texts/technical/benchmark/` | Technical NL for **production** schemas |
| `Research/Dataset/texts/technical/generated_hard/` | Technical NL for **synthetic hard** diagrams |
| `Research/Dataset/texts/human/.../` | Same split, layperson voice |
| `Research/Dataset/texts/human_ablation/` | Noise-menu (register) ablations |
| `Research/Dataset/texts/canonicalized/` | Rewrite-intervention outputs |
| `Research/Dataset/texts/variants/` | Extra register variants |

Graph-derived texts (instructional, web, production, synthetic hard) are **LLM-generated**.
The 54 **real-world published requirements** (`case_studies`) are verbatim human-authored texts with citable answer keys — see [Research/Dataset/case_studies/SOURCES.md](Research/Dataset/case_studies/SOURCES.md).

`Research/Dataset/index.json` stores `text_path` / `text_path_human`.

## Documentation

| Doc | Contents |
|-----|----------|
| [Reports/README.md](Reports/README.md) | Index of experiment reports |
| [Reports/Complete Report.md](Reports/Complete%20Report.md) | Long-form results writeup |
| [NAACL27/README.md](NAACL27/README.md) | How to build the paper |
| [Research/Codes/README.md](Research/Codes/README.md) | Runners, package, API keys |
| [annotation/README.md](annotation/README.md) | Atomic-fact annotation UI |

## Secrets

- **Do not commit API keys.** Keys live only in local `.env` files (gitignored).
- If a key was ever committed, **revoke it on OpenRouter and mint a new one** — deleting the file from a later commit does not erase git history.

## License

Code is released under the [MIT License](LICENSE).

Published requirement excerpts remain under their original source terms; cite [SOURCES.md](Research/Dataset/case_studies/SOURCES.md). Graph-derived texts were generated for this project.
