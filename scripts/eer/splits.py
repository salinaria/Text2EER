"""
Train / validation / test splits for the unified Text-to-EERD dataset.

Split policy (as designed):
Split policy (as designed; internal keys unchanged):
  - Instructional, web, and real-world published records
    (books + internet + case_studies): 70% train / 15% val / 15% test.
    Graph-derived texts on instructional/web diagrams are LLM-generated;
    case_studies texts are verbatim published requirements.
  - Production schemas (benchmark): train only (for text generation / reverse-NL pairs)
  - Synthetic hard / synthetic instructions: train only
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

from .dataset import DatasetRecord, UnifiedDataset, PROJECT_ROOT


def _stable_hash(record_id: str, seed: int = 42) -> float:
    """Deterministic hash in [0, 1) for reproducible splits."""
    h = hashlib.md5(f"{seed}:{record_id}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def assign_split(record: DatasetRecord, seed: int = 42) -> str:
    """
    Assign a record to train, val, or test.

    Human-authored *diagrams* (instructional/web) plus real-world published
    texts get a stratified random split; production and synthetic-hard go to train.
    """
    if record.source in ("books", "internet", "case_studies"):
        h = _stable_hash(record.id, seed)
        if h < 0.15:
            return "test"
        if h < 0.30:
            return "val"
        return "train"
    return "train"


def build_splits(dataset: UnifiedDataset, seed: int = 42) -> Dict[str, List[str]]:
    """Build split index mapping split name → list of record IDs."""
    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for rec in dataset:
        split = assign_split(rec, seed)
        splits[split].append(rec.id)
        rec.complexity_axes = rec.complexity_axes or {}
        rec.complexity_axes["split"] = split
    return splits


def save_splits(
    splits: Dict[str, List[str]],
    path: Optional[Path] = None,
) -> Path:
    """Persist split assignments to JSON."""
    path = path or PROJECT_ROOT / "Dataset" / "splits.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        split: {
            "count": len(ids),
            "ids": ids,
        }
        for split, ids in splits.items()
    }
    summary["total"] = sum(len(v) for v in splits.values())
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return path


def load_splits(path: Optional[Path] = None) -> Dict[str, List[str]]:
    """Load split assignments from JSON."""
    path = path or PROJECT_ROOT / "Dataset" / "splits.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {k: v["ids"] for k, v in data.items() if k in ("train", "val", "test")}


def filter_by_split(
    dataset: UnifiedDataset,
    split: str,
    splits: Optional[Dict[str, List[str]]] = None,
) -> List[DatasetRecord]:
    """Return records belonging to a given split."""
    splits = splits or load_splits()
    ids = set(splits.get(split, []))
    return [r for r in dataset if r.id in ids]
