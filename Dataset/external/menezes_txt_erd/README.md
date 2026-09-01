# Menezes & Campelo TXT-to-ERD (external; not in TTD scoring)

Source: Menezes and Campelo, SBBD 2025, *Database Modeling Automation from Natural Language Requirements*.
GitHub: https://github.com/juliaokmenezes/TXT-to-ERD

Copied files (gold only; model dumps under `output/` were not copied):
- `txt_examples/` — English real-estate requirement variants (`01.txt`–`30.txt`).
- `json_examples/` — ERDot-style gold (`tables` with `*pk` / `+fk` columns, `relations` cardinality strings). `12.json` is missing upstream; `012.json` was empty and skipped.
- `txt_new_examples/` + `json_examples_new_examples/` — extra variants from the repo.
- `txt_pt_examples/` — Portuguese texts (no paired gold JSON).

The paper evaluates 20 author-written variants with student ratings, not closed-copy EER IR. Gold is logical/ERDot, not TTD EER. Do **not** mix into the 54-case published pin or the 917 graph-derived wording control. Projected TTD IR lives in `converted_ttd_ir/menezes.jsonl` after `convert_external_schemas.py`.
