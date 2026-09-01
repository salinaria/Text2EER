"""
Unified dataset registry for Text-to-EERD (v2 noisy-channel).

Text tiers (never blended in headline numbers):
  - human_text              : genuine or human-authored (T, G) pairs
                              (real-world published requirements)
  - synthetic_on_real_graph : LLM-generated text on educational diagrams
                              (instructional/books + web/internet)
  - benchmark_synthetic     : LLM-generated text on production schemas
  - synthetic_only          : synthetic hard diagrams / instructions.csv

"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .canonicalize import LabelCanonicalizer
from .ir import EERGraph, from_dict, to_dict
from .normalize import normalize_ground_truth
from .schema_convert import detect_format, to_canonical
from .text_pool import generate_text_pool
from .validator import validate_eer


# Research root: Codes/eer/ → Codes/ → Research/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DatasetRecord:
    """Single unified dataset entry."""

    id: str
    source: str  # books (instructional) | internet (web) | benchmark (production) | generated_hard | case_studies
    subsource: str = ""  # e.g. ElMasri, spider_concert_singer
    format: str = ""  # conceptual | relational
    ground_truth_path: str = ""
    ground_truth: Optional[Dict[str, Any]] = None
    instruction: Optional[str] = None
    refinements: List[str] = field(default_factory=list)
    generated_text: Optional[str] = None
    text_tier: str = ""  # human_text | synthetic_on_real_graph | benchmark_synthetic | synthetic_only
    text_pool: Optional[Dict[str, Any]] = None
    channel_params: Dict[str, Any] = field(default_factory=dict)
    complexity_axes: Dict[str, Any] = field(default_factory=dict)
    diagram_paths: Dict[str, str] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    validation: Dict[str, Any] = field(default_factory=dict)
    unresolved: List[str] = field(default_factory=list)

    def display_name(self, *, family: bool = False) -> str:
        """Paper-facing source label (instructional, web, production, ...)."""
        from .source_names import display_name as _display_name

        return _display_name(self.source, family=family)

    def is_real_world_text(self) -> bool:
        """True for verbatim published requirements; False for LLM-generated texts."""
        from .source_names import is_real_world_text as _is_real

        return _is_real(self.source)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "subsource": self.subsource,
            "format": self.format,
            "ground_truth_path": self.ground_truth_path,
            "ground_truth": self.ground_truth,
            "instruction": self.instruction,
            "refinements": self.refinements,
            "generated_text": self.generated_text,
            "text_tier": self.text_tier,
            "text_pool": self.text_pool,
            "channel_params": self.channel_params,
            "complexity_axes": self.complexity_axes,
            "diagram_paths": self.diagram_paths,
            "metrics": self.metrics,
            "validation": self.validation,
            "unresolved": self.unresolved,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DatasetRecord":
        return cls(
            id=data["id"],
            source=data["source"],
            subsource=data.get("subsource", ""),
            format=data.get("format", ""),
            ground_truth_path=data.get("ground_truth_path", ""),
            ground_truth=data.get("ground_truth"),
            instruction=data.get("instruction"),
            refinements=data.get("refinements", []),
            generated_text=data.get("generated_text"),
            text_tier=data.get("text_tier", ""),
            text_pool=data.get("text_pool"),
            channel_params=data.get("channel_params", {}),
            complexity_axes=data.get("complexity_axes", {}),
            diagram_paths=data.get("diagram_paths", {}),
            metrics=data.get("metrics", {}),
            validation=data.get("validation", {}),
            unresolved=data.get("unresolved", []),
        )

    def to_graph(self) -> EERGraph:
        """Load the canonical EERGraph for this record."""
        if self.ground_truth:
            return from_dict(self.ground_truth)
        path = self._resolve_schema_path()
        if path and path.exists():
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            if self.source in ("books", "internet", "case_studies"):
                return normalize_ground_truth(raw, source=self.source, source_id=self.id)
            return to_canonical(raw, source=self.source, source_id=self.id)
        raise ValueError(f"Record {self.id} has no ground truth.")

    def _resolve_schema_path(self) -> Optional[Path]:
        """Resolve schema JSON path (absolute or relative to project root)."""
        if not self.ground_truth_path:
            return None
        p = Path(self.ground_truth_path)
        if p.is_absolute():
            return p
        return PROJECT_ROOT / p

    def load_text(self, root: Optional[Path] = None, variant: str = "technical") -> Optional[str]:
        """Load NL text from text_path (technical) or text_path_human (layperson)."""
        root = root or PROJECT_ROOT
        if variant == "human":
            human_path = getattr(self, "_text_path_human", None)
            if human_path:
                return _resolve_dataset_text(root, human_path, self.id, channel="human")
            return None
        if self.generated_text:
            return self.generated_text
        if self.instruction:
            return self.instruction
        text_path = getattr(self, "_text_path", None)
        if text_path:
            return _resolve_dataset_text(root, text_path, self.id, channel="technical")
        return None


def _resolve_dataset_text(
    root: Path,
    text_path: str,
    record_id: str,
    channel: str,
) -> Optional[str]:
    """
    Resolve a dataset-relative text path, with fallbacks for pre-reorg layouts.

    Preferred layout::
        Dataset/texts/technical/{books,internet,benchmark,generated_hard}/<id>.txt
        Dataset/texts/human/{books,internet,benchmark,generated_hard}/<id>.txt
    Internal folder names are unchanged; display names are instructional / web /
    production / synthetic hard (see ``source_names``).
    """
    from .text_layout import source_from_id

    candidates: List[Path] = [root / "Dataset" / text_path]
    source = source_from_id(record_id)
    name = f"{record_id}.txt"
    candidates.extend(
        [
            root / "Dataset" / "texts" / channel / source / name,
            root / "Dataset" / "texts" / name,  # legacy flat technical
            root / "Dataset" / "texts_human" / name,  # legacy flat human
        ]
    )
    seen = set()
    for tp in candidates:
        key = str(tp)
        if key in seen:
            continue
        seen.add(key)
        if tp.exists():
            return tp.read_text(encoding="utf-8").strip()
    return None


class UnifiedDataset:
    """
    Registry over all unified schema sources.

    Usage::

        ds = UnifiedDataset.load()
        for rec in ds.with_gold():
            print(rec.id, rec.metrics)
    """

    def __init__(self, records: List[DatasetRecord], root: Path = PROJECT_ROOT):
        self.records = records
        self.root = root
        self._by_id = {r.id: r for r in records}

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[DatasetRecord]:
        return iter(self.records)

    def get(self, record_id: str) -> Optional[DatasetRecord]:
        return self._by_id.get(record_id)

    def filter(self, source: Optional[str] = None) -> List[DatasetRecord]:
        if source is None:
            return self.records
        return [r for r in self.records if r.source == source]

    def with_gold(self) -> List[DatasetRecord]:
        """Records that have a ground-truth EER graph."""
        return [
            r for r in self.records
            if r.ground_truth or (r.ground_truth_path and r._resolve_schema_path() and r._resolve_schema_path().exists())
        ]

    def with_text(self) -> List[DatasetRecord]:
        """Records that have NL text (any tier)."""
        return [r for r in self.records if r.instruction or r.generated_text]

    def human_text_tier(self) -> List[DatasetRecord]:
        """Genuine or human-authored (T, G) pairs — headline evaluation tier."""
        return [r for r in self.records if r.text_tier == "human_text"]

    def synthetic_on_real_graph_tier(self) -> List[DatasetRecord]:
        """Channel-generated text on real diagram gold — robustness tier."""
        return [r for r in self.records if r.text_tier == "synthetic_on_real_graph"]

    def benchmark_synthetic_tier(self) -> List[DatasetRecord]:
        """Channel-generated text on SQL/Spider gold."""
        return [r for r in self.records if r.text_tier == "benchmark_synthetic"]

    def fit_canonicalizer(self) -> LabelCanonicalizer:
        """Train label canonicalizer on human-authored (books + internet + case_studies) graphs."""
        human = [
            r.to_graph()
            for r in self.filter("books") + self.filter("internet") + self.filter("case_studies")
        ]
        return LabelCanonicalizer().fit(human)

    def save(self, path: Optional[Path] = None) -> Path:
        """Persist the unified index to JSON."""
        path = path or self.root / "Dataset" / "unified" / "index.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0",
            "framework": "noisy_channel",
            "total_records": len(self.records),
            "text_tiers": {
                "human_text": len(self.human_text_tier()),
                "synthetic_on_real_graph": len(self.synthetic_on_real_graph_tier()),
                "benchmark_synthetic": len(self.benchmark_synthetic_tier()),
                "synthetic_only": len([r for r in self.records if r.text_tier == "synthetic_only"]),
            },
            "sources": {
                src: len(self.filter(src))
                for src in ("books", "internet", "case_studies", "benchmark", "synthetic")
            },
            "records": [r.to_dict() for r in self.records],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path: Optional[Path] = None, root: Optional[Path] = None) -> "UnifiedDataset":
        """Load dataset index (v3 minimal or legacy v2 unified)."""
        root = root or PROJECT_ROOT
        candidates = [
            path,
            root / "Dataset" / "index.json",
            root / "Dataset" / "unified" / "index.json",
        ]
        for candidate in candidates:
            if candidate and candidate.exists():
                path = candidate
                break
        else:
            raise FileNotFoundError("No dataset index found under Dataset/")

        with open(path, encoding="utf-8") as f:
            payload = json.load(f)

        version = str(payload.get("version", "2.0"))
        if version.startswith("3"):
            records = [cls._from_v3_entry(e, root) for e in payload["records"]]
        else:
            records = [DatasetRecord.from_dict(e) for e in payload["records"]]
        return cls(records, root=root)

    @staticmethod
    def _from_v3_entry(entry: dict, root: Path) -> DatasetRecord:
        """Build a DatasetRecord from the slim v3 index entry."""
        source = entry.get("source", "")
        rid = entry["id"]
        schema_path = entry.get("schema_path") or ""
        gt_path = str(root / schema_path) if schema_path else ""

        text_path = entry.get("text_path", "")
        text = None
        if text_path:
            text = _resolve_dataset_text(root, text_path, rid, channel="technical")

        if source in ("books", "internet"):
            text_tier = "synthetic_on_real_graph"
            subsource = re.sub(r"^books-", "", rid).rsplit("_", 1)[0] if source == "books" else "web"
        elif source == "case_studies":
            # Verbatim published requirement narratives paired with transcribed gold IR.
            text_tier = "human_text"
            subsource = entry.get("slug") or entry.get("source_type") or "case_studies"
        elif source == "benchmark":
            text_tier = "benchmark_synthetic"
            subsource = "spider" if "spider" in rid else "classic_db"
        else:
            text_tier = "synthetic_only"
            subsource = "instructions"

        rec = DatasetRecord(
            id=rid,
            source=source,
            subsource=subsource,
            ground_truth_path=gt_path,
            generated_text=text if source != "synthetic" else None,
            instruction=text if source == "synthetic" else None,
            text_tier=text_tier,
        )
        rec._text_path = text_path  # type: ignore[attr-defined]
        rec._text_path_human = entry.get("text_path_human", "")  # type: ignore[attr-defined]
        return rec

    @classmethod
    def build(
        cls,
        root: Optional[Path] = None,
        generate_nl: bool = True,
        pool_size: int = 6,
        use_nli: bool = False,
        use_llm_rag: bool = True,
        load_pools: bool = True,
        legacy_templates: bool = False,
    ) -> "UnifiedDataset":
        """Scan all sources and build the unified dataset (v2 noisy-channel).

        Text generation defaults to LLM+RAG (``use_llm_rag=True``). Pre-generated
        pools under ``Dataset/unified/text_pools/`` are loaded when ``load_pools=True``.
        Run ``generate_dataset_texts.py`` on SERC305 before building if pools are empty.
        """
        root = root or PROJECT_ROOT
        records: List[DatasetRecord] = []

        nl_kwargs = dict(
            generate_nl=generate_nl,
            pool_size=pool_size,
            use_nli=use_nli,
            use_llm_rag=use_llm_rag and not legacy_templates,
            load_pools=load_pools,
        )
        records.extend(_load_books(root, **nl_kwargs))
        records.extend(_load_internet(root, **nl_kwargs))
        records.extend(_load_benchmarks(root, **nl_kwargs))
        records.extend(_load_synthetic(root))

        return cls(records, root=root)


POOL_DIR_NAME = "text_pools"


def _pool_path(root: Path, record_id: str) -> Path:
    return root / "Dataset" / "unified" / POOL_DIR_NAME / f"{record_id}.json"


def _load_pool_from_disk(root: Path, record_id: str) -> Optional[Dict[str, Any]]:
    """Load pre-generated LLM+RAG text pool if present."""
    path = _pool_path(root, record_id)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _apply_pool_to_record(
    pool_dict: Dict[str, Any],
) -> tuple:
    """Extract generated_text, channel_params, complexity_axes from a pool dict."""
    generated_text = pool_dict.get("selected_text")
    channel_params = pool_dict.get("selected_channel", {})
    best = None
    for cand in pool_dict.get("candidates", []):
        if cand.get("text") == generated_text:
            best = cand
            break
    if not best and pool_dict.get("candidates"):
        valid = [c for c in pool_dict["candidates"] if "text" in c]
        if valid:
            best = min(valid, key=lambda c: c.get("style_score", {}).get("llm_likeness", 1.0))
            generated_text = best["text"]
            channel_params = best.get("channel", {})
    complexity_axes = {
        **channel_params,
        "variant": (best or {}).get("register", (best or {}).get("variant", "")),
        "style_score": (best or {}).get("style_score", {}),
        "generation_method": pool_dict.get("generation_method", "llm_rag"),
    }
    return generated_text, pool_dict, channel_params, complexity_axes


def _process_graph_file(
    path: Path,
    record_id: str,
    source: str,
    subsource: str,
    diagram_paths: Dict[str, str],
    generate_nl: bool,
    pool_size: int,
    use_nli: bool,
    text_tier: str,
    use_llm_rag: bool = True,
    load_pools: bool = True,
    root: Optional[Path] = None,
) -> DatasetRecord:
    """Load graph, generate text pool, measure channel θ — no pre-assigned noise tier."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    fmt = detect_format(raw)
    if source in ("books", "internet"):
        graph = normalize_ground_truth(raw, source=source, source_id=record_id)
    else:
        graph = to_canonical(raw, source=source, source_id=record_id)

    report = validate_eer(graph)
    canonical = to_dict(graph)

    generated_text = None
    text_pool_dict = None
    channel_params: Dict[str, Any] = {}
    complexity_axes: Dict[str, Any] = {}

    if generate_nl:
        root = root or PROJECT_ROOT
        pool_dict = _load_pool_from_disk(root, record_id) if load_pools else None
        if pool_dict:
            generated_text, text_pool_dict, channel_params, complexity_axes = _apply_pool_to_record(
                pool_dict
            )
        else:
            pool = generate_text_pool(
                graph, record_id, pool_size=pool_size, use_nli=use_nli, use_llm=use_llm_rag
            )
            text_pool_dict = pool.to_dict()
            best = pool.best_human_style()
            if best:
                generated_text = best.text
                channel_params = best.channel
                complexity_axes = {
                    **channel_params,
                    "variant": best.variant,
                    "style_score": best.style_score,
                    "generation_method": "llm_rag" if use_llm_rag else "template",
                }

    return DatasetRecord(
        id=record_id,
        source=source,
        subsource=subsource,
        format=fmt,
        ground_truth_path=str(path),
        ground_truth=canonical,
        generated_text=generated_text,
        text_tier=text_tier,
        text_pool=text_pool_dict,
        channel_params=channel_params,
        complexity_axes=complexity_axes,
        diagram_paths=diagram_paths,
        metrics=canonical.get("metrics", {}),
        validation=report.to_dict(),
        unresolved=list(set(report.unresolved + graph.unresolved)),
    )


def _diagram_paths_for(root: Path, source: str, stem: str) -> Dict[str, str]:
    """Resolve linked diagram image paths for a record."""
    paths: Dict[str, str] = {}
    if source == "books":
        for variant, subdir in [
            ("original", "Books"),
            ("silber", "Books-Silber"),
            ("graphviz", "Books-Graphviz"),
        ]:
            for ext in (".jpg", ".jpeg", ".png"):
                p = root / "Real-world" / "Diagrams" / subdir / f"{stem}{ext}"
                if p.exists():
                    paths[variant] = str(p)
                    break
    elif source == "internet":
        num = stem
        for variant, subdir in [
            ("original", "Internet"),
            ("silber", "Internet-Silber"),
            ("graphviz", "Internet-Graphviz"),
        ]:
            for ext in (".jpg", ".jpeg", ".png"):
                p = root / "Real-world" / "Diagrams" / subdir / f"{num}{ext}"
                if p.exists():
                    paths[variant] = str(p)
                    break
    return paths


def _load_books(
    root: Path,
    generate_nl: bool,
    pool_size: int,
    use_nli: bool,
    use_llm_rag: bool = True,
    load_pools: bool = True,
) -> List[DatasetRecord]:
    """Load 48 textbook ERD ground-truth graphs."""
    json_dir = root / "Real-world" / "JSON" / "Books-JSON"
    if not json_dir.exists():
        json_dir = root / "Dataset" / "Real-world" / "JSON" / "Books-JSON"

    records = []
    for path in sorted(json_dir.glob("*.json")):
        stem = path.stem
        # Preserve full author name (e.g. "Garcia Molina", "Rob Coronel")
        subsource = re.sub(r"\s+\d+$", "", stem).strip() if " " in stem else stem
        record_id = f"books-{stem.replace(' ', '_').lower()}"
        diagrams = _diagram_paths_for(root, "books", stem)
        records.append(
            _process_graph_file(
                path, record_id, "books", subsource, diagrams,
                generate_nl, pool_size, use_nli, "synthetic_on_real_graph",
                use_llm_rag=use_llm_rag, load_pools=load_pools, root=root,
            )
        )
    return records


def _load_internet(
    root: Path,
    generate_nl: bool,
    pool_size: int,
    use_nli: bool,
    use_llm_rag: bool = True,
    load_pools: bool = True,
) -> List[DatasetRecord]:
    """Load 100 internet-sourced ERD ground-truth graphs."""
    json_dir = root / "Real-world" / "JSON" / "Internet-JSON"
    if not json_dir.exists():
        json_dir = root / "Dataset" / "Real-world" / "JSON" / "Internet-JSON"

    records = []
    for path in sorted(json_dir.glob("*.json"), key=lambda p: int(p.stem)):
        stem = path.stem
        record_id = f"internet-{stem}"
        diagrams = _diagram_paths_for(root, "internet", stem)
        records.append(
            _process_graph_file(
                path, record_id, "internet", "web", diagrams,
                generate_nl, pool_size, use_nli, "synthetic_on_real_graph",
                use_llm_rag=use_llm_rag, load_pools=load_pools, root=root,
            )
        )
    return records


def _load_benchmarks(
    root: Path,
    generate_nl: bool,
    pool_size: int,
    use_nli: bool,
    use_llm_rag: bool = True,
    load_pools: bool = True,
) -> List[DatasetRecord]:
    """Load SQL/Spider/BIRD benchmark schemas (deduplicated)."""
    candidates = [
        root / "erd_outputs" / "erd_outputs",
        root / "Dataset" / "erd_outputs" / "erd_outputs",
        root / "erd_outputs",
    ]
    seen_stems: set = set()
    records = []

    for directory in candidates:
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*_erd.json")):
            stem = path.stem.replace("_erd", "")
            if stem in seen_stems:
                continue
            seen_stems.add(stem)

            # Classify subsource
            if stem.startswith("spider_"):
                subsource = "spider"
            elif stem.startswith("bird_"):
                subsource = "bird"
            elif stem.startswith("cypher"):
                subsource = "cypher"
            else:
                subsource = "classic_db"

            record_id = f"benchmark-{stem}"
            records.append(
                _process_graph_file(
                    path, record_id, "benchmark", subsource, {},
                    generate_nl, pool_size, use_nli, "benchmark_synthetic",
                    use_llm_rag=use_llm_rag, load_pools=load_pools, root=root,
                )
            )
    return records


def _load_synthetic(root: Path) -> List[DatasetRecord]:
    """Load 500 synthetic NL instructions (no gold graph)."""
    csv_path = root / "instructions.csv"
    if not csv_path.exists():
        return []

    records = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row.get("id", "")
            records.append(
                DatasetRecord(
                    id=f"synthetic-{rid}",
                    source="synthetic",
                    subsource="instructions",
                    format="none",
                    text_tier="synthetic_only",
                    instruction=row.get("instruction", ""),
                    refinements=[
                        row.get("refinement_1", ""),
                        row.get("refinement_2", ""),
                        row.get("refinement_3", ""),
                    ],
                )
            )
    return records
