"""
Audit real-world corpus for existing human-authored paired text.

Run before generating synthetic channel text — genuine (T, G) pairs are
the primary evaluation tier.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class AuditResult:
    """Result of human-text audit across the 827-record corpus."""

    total_real_world: int = 0
    with_human_text: int = 0
    with_reverse_nl: int = 0
    with_synthetic_only: int = 0
    human_text_ids: List[str] = field(default_factory=list)
    synthetic_on_real_graph_ids: List[str] = field(default_factory=list)
    no_text_ids: List[str] = field(default_factory=list)
    sidecar_text_files: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total_real_world": self.total_real_world,
            "with_human_text": self.with_human_text,
            "with_reverse_nl": self.with_reverse_nl,
            "human_text_tier_count": self.with_human_text,
            "synthetic_on_real_graph_tier_count": len(self.synthetic_on_real_graph_ids),
            "human_text_ids": self.human_text_ids,
            "synthetic_on_real_graph_ids": self.synthetic_on_real_graph_ids[:20],
            "sidecar_text_files_found": self.sidecar_text_files,
            "recommendation": (
                "No genuine human NL paired with real diagrams was found. "
                "Use synthetic_on_real_graph tier for robustness; reserve headline "
                "numbers for human-authored text once collected."
                if self.with_human_text == 0
                else "Human-text tier available — use for headline evaluation."
            ),
        }


def _find_sidecar_text(root: Path) -> List[str]:
    """Scan for .txt/.md sidecars near diagram JSON."""
    found = []
    for ext in ("*.txt", "*.md", "*.caption"):
        found.extend(str(p) for p in root.rglob(ext))
    return found


def audit_corpus(
    index_path: Optional[Path] = None,
    real_world_root: Optional[Path] = None,
) -> AuditResult:
    """
    Audit the unified corpus for human-text vs synthetic-text tiers.

    Human text = instruction field populated from genuine source (not generated_text).
    """
    index_path = index_path or PROJECT_ROOT / "Dataset" / "unified" / "index.json"
    real_world_root = real_world_root or PROJECT_ROOT / "Dataset" / "Real-world"

    result = AuditResult()
    result.sidecar_text_files = _find_sidecar_text(real_world_root)

    if not index_path.exists():
        return result

    with open(index_path, encoding="utf-8") as f:
        data = json.load(f)

    for rec in data.get("records", []):
        source = rec.get("source", "")
        if source not in ("books", "internet", "benchmark"):
            continue

        result.total_real_world += 1
        rid = rec["id"]
        has_instruction = bool(rec.get("instruction"))
        has_generated = bool(rec.get("generated_text"))
        text_tier = rec.get("text_tier", "")

        if text_tier == "human_text" or (has_instruction and not has_generated):
            result.with_human_text += 1
            result.human_text_ids.append(rid)
        elif has_generated:
            result.with_reverse_nl += 1
            result.synthetic_on_real_graph_ids.append(rid)
        else:
            result.no_text_ids.append(rid)

    return result


def save_audit(result: AuditResult, path: Optional[Path] = None) -> Path:
    path = path or PROJECT_ROOT / "Dataset" / "unified" / "audit_human_text.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)
    return path
