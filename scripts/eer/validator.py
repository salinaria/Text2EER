"""
Symbolic EER well-formedness validator.

Deterministic pass/fail checks aligned with the ERClass / Diagramnesia structural
error taxonomy (shape S1–S6, connection C1–C5).  Does not invent missing
constraints — marks them unresolved instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from .ir import BinaryRelationship, EERGraph, ISARelationship


# Structural error codes (shape)
S1_ORPHAN_ENTITY = "S1_orphan_entity"
S2_WEAK_NO_IDENTIFYING = "S2_weak_entity_no_identifying_relationship"
S3_WEAK_MULTIPLE_IDENTIFYING = "S3_weak_entity_multiple_identifying_relationships"
S4_ISA_MISSING_SUBCLASS = "S4_isa_missing_subclass"
S5_ISA_UNSPECIFIED_CONSTRAINTS = "S5_isa_unspecified_disjoint_or_total"
S6_EMPTY_RELATIONSHIP = "S6_empty_relationship"

# Connection error codes
C1_MISSING_CARDINALITY = "C1_missing_cardinality"
C2_INCOMPLETE_CARDINALITY = "C2_incomplete_cardinality"
C3_MISSING_PARTICIPATION = "C3_missing_participation"
C4_DANGLING_RELATIONSHIP_ENTITY = "C4_dangling_relationship_entity"
C5_WEAK_KEY_UNDEFINED = "C5_weak_entity_key_undefined"


@dataclass
class ValidationReport:
    """Result of symbolic EER validation."""

    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    unresolved: List[str] = field(default_factory=list)
    error_codes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "unresolved": self.unresolved,
            "error_codes": self.error_codes,
            "constraint_satisfaction_rate": self.constraint_satisfaction_rate,
        }

    @property
    def constraint_satisfaction_rate(self) -> float:
        """Fraction of checks passed (1.0 = fully well-formed)."""
        total_checks = len(self.errors) + len(self.warnings) + len(self.unresolved)
        if total_checks == 0:
            return 1.0
        return 1.0 - len(self.errors) / max(total_checks, 1)


def validate_eer(graph: EERGraph, strict: bool = False) -> ValidationReport:
    """
    Run deterministic EER well-formedness checks on a canonical graph.

    Parameters
    ----------
    graph : EERGraph
        Canonical graph to validate.
    strict : bool
        When True, unresolved constraints count as errors (not warnings).

    Returns
    -------
    ValidationReport
        Pass/fail with structured error codes and unresolved flags.
    """
    report = ValidationReport(valid=True)
    entity_names = set(graph.entities.keys())
    connected: Set[str] = set()

    # --- Entity checks ---
    for name, ent in graph.entities.items():
        if ent.weak and not ent.primary_keys:
            report.errors.append(f"Weak entity '{name}' has no primary key / partial key.")
            report.error_codes.append(C5_WEAK_KEY_UNDEFINED)
            report.valid = False

        for u in ent.unresolved:
            msg = f"Entity '{name}': unresolved '{u}'"
            if strict:
                report.errors.append(msg)
                report.valid = False
            else:
                report.warnings.append(msg)
            report.unresolved.append(u)

    # --- Relationship checks ---
    weak_id_count: Dict[str, int] = {n: 0 for n in entity_names if graph.entities[n].weak}

    for rel in graph.relationships:
        if isinstance(rel, BinaryRelationship):
            if not rel.entities:
                report.errors.append(f"Relationship '{rel.name}' has no connected entities.")
                report.error_codes.append(S6_EMPTY_RELATIONSHIP)
                report.valid = False
                continue

            for ent in rel.entities:
                connected.add(ent)
                if ent not in entity_names:
                    report.errors.append(
                        f"Relationship '{rel.name}' references unknown entity '{ent}'."
                    )
                    report.error_codes.append(C4_DANGLING_RELATIONSHIP_ENTITY)
                    report.valid = False

            if not rel.cardinality:
                msg = f"Relationship '{rel.name}' missing cardinality."
                if strict:
                    report.errors.append(msg)
                    report.valid = False
                else:
                    report.warnings.append(msg)
                report.error_codes.append(C1_MISSING_CARDINALITY)
                report.unresolved.append("cardinality")
            elif len(rel.cardinality) < len(rel.entities):
                report.errors.append(
                    f"Relationship '{rel.name}' has incomplete cardinality "
                    f"({len(rel.cardinality)} for {len(rel.entities)} entities)."
                )
                report.error_codes.append(C2_INCOMPLETE_CARDINALITY)
                report.valid = False

            if rel.cardinality and not rel.participation:
                report.warnings.append(f"Relationship '{rel.name}' missing participation constraints.")
                report.error_codes.append(C3_MISSING_PARTICIPATION)
                report.unresolved.append("participation")

            if rel.weak:
                for ent in rel.entities:
                    if ent in weak_id_count:
                        weak_id_count[ent] += 1

            for u in rel.unresolved:
                report.unresolved.append(f"{rel.name}:{u}")

        elif isinstance(rel, ISARelationship):
            if rel.superclass not in entity_names:
                report.errors.append(
                    f"ISA hierarchy references unknown superclass '{rel.superclass}'."
                )
                report.error_codes.append(C4_DANGLING_RELATIONSHIP_ENTITY)
                report.valid = False

            for sub in rel.subclasses:
                connected.add(sub)
                if sub not in entity_names:
                    report.errors.append(
                        f"ISA hierarchy references unknown subclass '{sub}'."
                    )
                    report.error_codes.append(C4_DANGLING_RELATIONSHIP_ENTITY)
                    report.valid = False

            connected.add(rel.superclass)

            if not rel.subclasses:
                report.errors.append(
                    f"ISA hierarchy for '{rel.superclass}' has no subclasses."
                )
                report.error_codes.append(S4_ISA_MISSING_SUBCLASS)
                report.valid = False

            if rel.disjoint is None or rel.total is None:
                report.warnings.append(
                    f"ISA '{rel.superclass}' → {rel.subclasses}: "
                    f"disjoint/total not specified."
                )
                report.error_codes.append(S5_ISA_UNSPECIFIED_CONSTRAINTS)
                report.unresolved.append("isa_disjoint_total")

    # Orphan entities (not in any relationship or ISA)
    orphans = entity_names - connected
    if orphans and graph.relationships:
        for o in sorted(orphans):
            report.warnings.append(f"Orphan entity '{o}' not connected to any relationship.")
            report.error_codes.append(S1_ORPHAN_ENTITY)

    # Weak entity identifying relationship rules
    for wname, count in weak_id_count.items():
        if count == 0:
            report.errors.append(
                f"Weak entity '{wname}' has no identifying relationship."
            )
            report.error_codes.append(S2_WEAK_NO_IDENTIFYING)
            report.valid = False
        elif count > 1:
            report.errors.append(
                f"Weak entity '{wname}' has {count} identifying relationships (expected 1)."
            )
            report.error_codes.append(S3_WEAK_MULTIPLE_IDENTIFYING)
            report.valid = False

    for u in graph.unresolved:
        report.unresolved.append(u)

    return report
