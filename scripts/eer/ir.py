"""
Canonical EER intermediate representation (IR).

Every downstream renderer (Chen, Crow's Foot, Graphviz) and evaluator consumes
this single typed graph.  Optional ``unresolved`` flags mark constraints that
are required for well-formed EER but were not stated in source text.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Union


@dataclass
class Attribute:
    """Single attribute with optional key / role metadata."""

    name: str
    role: str = "simple"  # simple | multivalued | derived | composite
    composite_of: Optional[List[str]] = None
    data_type: Optional[str] = None


@dataclass
class Entity:
    """Entity set in the EER model."""

    name: str
    attributes: List[Attribute] = field(default_factory=list)
    primary_keys: List[str] = field(default_factory=list)
    weak: bool = False
    unresolved: List[str] = field(default_factory=list)


@dataclass
class BinaryRelationship:
    """Binary or n-ary relationship with cardinality and participation."""

    name: str
    entities: List[str]
    cardinality: List[str] = field(default_factory=list)
    participation: List[str] = field(default_factory=list)
    attributes: List[str] = field(default_factory=list)
    weak: bool = False
    unresolved: List[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return "binary"


@dataclass
class ISARelationship:
    """ISA (specialization / generalization) hierarchy."""

    superclass: str
    subclasses: List[str]
    rel_name: str = "IsA"
    disjoint: Optional[bool] = None
    total: Optional[bool] = None
    unresolved: List[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return "isa"


Relationship = Union[BinaryRelationship, ISARelationship]


@dataclass
class GraphMetrics:
    """Graph-theoretic complexity axes (all numeric, reportable)."""

    entity_count: int = 0
    relationship_count: int = 0
    isa_count: int = 0
    weak_entity_count: int = 0
    attribute_count: int = 0
    relationship_density: float = 0.0
    max_isa_depth: int = 0
    n_ary_relationship_count: int = 0


@dataclass
class EERGraph:
    """Top-level canonical EER graph."""

    entities: Dict[str, Entity] = field(default_factory=dict)
    relationships: List[Relationship] = field(default_factory=list)
    source: str = ""
    source_id: str = ""
    unresolved: List[str] = field(default_factory=list)
    metrics: Optional[GraphMetrics] = None

    def compute_metrics(self) -> GraphMetrics:
        """Compute graph-theoretic complexity axes from structure."""
        n = len(self.entities)
        binary = [r for r in self.relationships if isinstance(r, BinaryRelationship)]
        isa = [r for r in self.relationships if isinstance(r, ISARelationship)]
        weak = sum(1 for e in self.entities.values() if e.weak)
        attrs = sum(len(e.attributes) for e in self.entities.values())
        n_ary = sum(1 for r in binary if len(r.entities) > 2)

        max_pairs = n * (n - 1) / 2 if n > 1 else 1
        density = len(binary) / max_pairs if max_pairs else 0.0

        # ISA depth via BFS over superclass -> subclass edges
        child_map: Dict[str, Set[str]] = {}
        for rel in isa:
            child_map.setdefault(rel.superclass, set()).update(rel.subclasses)

        def depth(node: str, seen: Set[str]) -> int:
            if node in seen:
                return 0
            children = child_map.get(node, set())
            if not children:
                return 0
            return 1 + max(depth(c, seen | {node}) for c in children)

        roots = set(child_map) - {c for kids in child_map.values() for c in kids}
        max_depth = max((depth(r, set()) for r in roots), default=0)

        self.metrics = GraphMetrics(
            entity_count=n,
            relationship_count=len(binary),
            isa_count=len(isa),
            weak_entity_count=weak,
            attribute_count=attrs,
            relationship_density=round(density, 4),
            max_isa_depth=max_depth,
            n_ary_relationship_count=n_ary,
        )
        return self.metrics


def to_dict(graph: EERGraph) -> Dict[str, Any]:
    """Serialize an EERGraph to a JSON-compatible dictionary."""
    graph.compute_metrics()
    entities_out: Dict[str, Any] = {}
    for name, ent in graph.entities.items():
        entities_out[name] = {
            "attributes": [asdict(a) for a in ent.attributes],
            "primary_keys": ent.primary_keys,
            "weak": ent.weak,
            "unresolved": ent.unresolved,
        }

    rels_out: List[Dict[str, Any]] = []
    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            rels_out.append(
                {
                    "kind": "binary",
                    "name": rel.name,
                    "entities": rel.entities,
                    "cardinality": rel.cardinality,
                    "participation": rel.participation,
                    "attributes": rel.attributes,
                    "weak": rel.weak,
                    "unresolved": rel.unresolved,
                }
            )
        elif isinstance(rel, ISARelationship):
            rels_out.append(
                {
                    "kind": "isa",
                    "rel_name": rel.rel_name,
                    "superclass": rel.superclass,
                    "subclasses": rel.subclasses,
                    "disjoint": rel.disjoint,
                    "total": rel.total,
                    "unresolved": rel.unresolved,
                }
            )

    return {
        "entities": entities_out,
        "relationships": rels_out,
        "source": graph.source,
        "source_id": graph.source_id,
        "unresolved": graph.unresolved,
        "metrics": asdict(graph.metrics) if graph.metrics else {},
    }


def from_dict(data: Dict[str, Any]) -> EERGraph:
    """Deserialize a canonical IR dictionary into an EERGraph."""
    graph = EERGraph(
        source=data.get("source", ""),
        source_id=data.get("source_id", ""),
        unresolved=list(data.get("unresolved", [])),
    )

    for name, ent_data in (data.get("entities") or {}).items():
        attrs = []
        for a in ent_data.get("attributes", []):
            if isinstance(a, str):
                attrs.append(Attribute(name=a))
            elif isinstance(a, dict):
                attrs.append(
                    Attribute(
                        name=a.get("name", ""),
                        role=a.get("role", "simple"),
                        composite_of=a.get("composite_of"),
                        data_type=a.get("data_type"),
                    )
                )
        graph.entities[name] = Entity(
            name=name,
            attributes=attrs,
            primary_keys=list(ent_data.get("primary_keys", [])),
            weak=bool(ent_data.get("weak", False)),
            unresolved=list(ent_data.get("unresolved", [])),
        )

    for rel in data.get("relationships", []):
        kind = rel.get("kind")
        if kind == "isa" or "superclass" in rel and "subclasses" in rel and "entities" not in rel:
            graph.relationships.append(
                ISARelationship(
                    rel_name=rel.get("rel_name", "IsA"),
                    superclass=rel["superclass"],
                    subclasses=list(rel.get("subclasses") or []),
                    disjoint=rel.get("disjoint"),
                    total=rel.get("total"),
                    unresolved=list(rel.get("unresolved", [])),
                )
            )
        else:
            graph.relationships.append(
                BinaryRelationship(
                    name=rel.get("name", rel.get("rel_name", "")),
                    entities=list(rel.get("entities", [])),
                    cardinality=list(rel.get("cardinality", [])),
                    participation=list(rel.get("participation", [])),
                    attributes=list(rel.get("attributes", [])),
                    weak=bool(rel.get("weak", False)),
                    unresolved=list(rel.get("unresolved", [])),
                )
            )

    graph.compute_metrics()
    return graph
