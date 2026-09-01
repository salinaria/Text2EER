"""Canonical on-disk layout for NL texts keyed by gold source."""

from __future__ import annotations

from pathlib import Path


def source_from_id(record_id: str) -> str:
    """Return the stable internal source key for a record id.

    Display names (instructional / web / production / synthetic hard /
    real-world published) live in ``source_names.display_name``.
    """
    if record_id.startswith("books-"):
        return "books"
    if record_id.startswith("internet-"):
        return "internet"
    if record_id.startswith("benchmark-"):
        return "benchmark"
    if record_id.startswith("case_studies-"):
        return "case_studies"
    if record_id.startswith("generated-hard-") or record_id.startswith("synthetic-"):
        return "generated_hard" if record_id.startswith("generated-hard-") else "synthetic"
    return "other"


def text_relpath(record_id: str, channel: str = "technical") -> str:
    """Dataset-relative path, e.g. texts/technical/books/books-elmasri_1.txt."""
    return f"texts/{channel}/{source_from_id(record_id)}/{record_id}.txt"


def text_abspath(dataset_root: Path, record_id: str, channel: str = "technical") -> Path:
    """Absolute path under Dataset/ for a text file."""
    return dataset_root / text_relpath(record_id, channel)
