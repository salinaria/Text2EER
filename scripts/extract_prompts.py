#!/usr/bin/env python3
"""
One-off utility: extract LLM prompt constants from the eer package and runners
into standalone markdown files under ../prompts/. Run from Publishable/scripts/.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "prompts"

# (relative path, constant names to export)
PROMPT_SOURCES: list[tuple[str, list[str]]] = [
    ("eer/extractor.py", ["EXTRACTOR_SYSTEM", "EXTRACTOR_USER_TEMPLATE", "EXTRACTOR_JSON_FORMAT"]),
    ("eer/baseline.py", ["BASELINE_SYSTEM"]),
    ("eer/fact_preserving_pipeline.py", [
        "INVENTORY_SYSTEM", "AUDIT_SYSTEM", "REWRITE_FROM_INV_SYSTEM",
        "REPAIR_REWRITE_SYSTEM", "REFINE_SYSTEM",
    ]),
    ("eer/canonicalize_text.py", [
        "SYSTEM_CANONICAL", "SYSTEM_STRICT", "FACT_EXTRACT_SYSTEM",
        "FACT_EXTRACT_SYSTEM_STRICT", "REWRITE_FROM_FACTS_SYSTEM",
        "REWRITE_FROM_FACTS_SYSTEM_STRICT",
    ]),
    ("eer/eval_methods/llm_judge.py", ["JUDGE_SYSTEM"]),
    ("eer/human_paraphrase.py", ["SYSTEM_STORYTELLER", "STYLE_RULES"]),
    ("eer/human_text_generator.py", ["HUMAN_VOICE_PROMPTS", "HUMAN_STYLE_RULES"]),
    ("eer/llm_text_generator.py", ["REGISTER_PROMPTS"]),
    ("run_schemaagent_baseline.py", ["MANAGER_SYSTEM", "CONCEPTUAL_SYSTEM", "REVIEWER_SYSTEM"]),
    ("run_q2_verify_refine.py", ["REFINE_SYSTEM"]),
    ("run_stage1_grounding.py", ["JUDGE_SYSTEM"]),
]


def _literal_value(node: ast.AST) -> str | None:
    """Return string value for str or concatenated str constants."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            else:
                return None
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _literal_value(node.left)
        right = _literal_value(node.right)
        if left is not None and right is not None:
            return left + right
    if isinstance(node, ast.Dict):
        lines = []
        for k, v in zip(node.keys, node.values):
            key = _literal_value(k) if k else "?"
            val = _literal_value(v)
            if val is None:
                return None
            lines.append(f"### {key}\n\n{val.strip()}\n")
        return "\n".join(lines)
    return None


def extract_from_file(path: Path, names: list[str]) -> dict[str, str]:
    """Parse a Python file and pull named top-level string constants."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    found: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                val = _literal_value(node.value)
                if val is not None:
                    found[target.id] = val
    return found


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    index_lines = [
        "# TTD Prompt Catalog",
        "",
        "Standalone copies of all LLM system/user prompts used in the TTD toolkit.",
        "Canonical definitions live in the Python modules under `scripts/`; re-run",
        "`python3 extract_prompts.py` after editing prompts to refresh this folder.",
        "",
        "## Index",
        "",
    ]

    for rel, names in PROMPT_SOURCES:
        src = ROOT / rel
        if not src.exists():
            continue
        prompts = extract_from_file(src, names)
        if not prompts:
            continue
        stem = src.stem
        out_path = OUT / f"{stem}.md"
        body = [f"# Prompts from `{rel}`", ""]
        for name, content in prompts.items():
            body.append(f"## `{name}`")
            body.append("")
            body.append("```")
            body.append(content.strip())
            body.append("```")
            body.append("")
            index_lines.append(f"- [{stem} — {name}]({stem}.md#{name.lower()})")
        out_path.write_text("\n".join(body), encoding="utf-8")

    index_lines.extend([
        "",
        "## Annotation prompts",
        "",
        "Per-item annotation questions are in `Dataset/annotation/items.json` "
        "under each record's `\"prompt\"` field.",
        "",
    ])
    (OUT / "README.md").write_text("\n".join(index_lines), encoding="utf-8")
    print(f"Wrote prompts to {OUT}")


if __name__ == "__main__":
    main()
