"""Evidence-backed numerical domains for GF180 primitive parameters.

P2 intentionally models only primitive-local domains.  Circuit-level ranges and
electrical-to-geometry conversions belong to later milestones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping


class EvidenceKind(str, Enum):
    MODEL_SUPPORTED_RANGE = "MODEL_SUPPORTED_RANGE"
    MODEL_RECOMMENDED_RANGE = "MODEL_RECOMMENDED_RANGE"
    DRC_LEGAL_RANGE = "DRC_LEGAL_RANGE"
    DRC_MINIMUM = "DRC_MINIMUM"
    DRC_MAXIMUM = "DRC_MAXIMUM"
    SUBCKT_EXPLICIT_CONSTRAINT = "SUBCKT_EXPLICIT_CONSTRAINT"
    DEFAULT_ONLY = "DEFAULT_ONLY"
    DOCUMENTED_DISCRETE_SET = "DOCUMENTED_DISCRETE_SET"
    UNKNOWN = "UNKNOWN"


class NumericalDomainStatus(str, Enum):
    EXTRACTED = "EXTRACTED"
    PARTIAL = "PARTIAL"
    DEFAULT_ONLY = "DEFAULT_ONLY"
    UNKNOWN = "UNKNOWN"
    CONFLICT = "CONFLICT"


@dataclass(frozen=True)
class NumericalEvidence:
    evidence_kind: EvidenceKind
    source_kind: str
    source_path: str
    locator: str
    bound: str | None = None
    raw_value: str | None = None
    raw_unit: str | None = None
    normalized_value: float | int | str | None = None
    note: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NumericalEvidence":
        return cls(
            evidence_kind=EvidenceKind(str(data["evidence_kind"])),
            source_kind=str(data["source_kind"]),
            source_path=str(data["source_path"]),
            locator=str(data["locator"]),
            bound=str(data["bound"]) if data.get("bound") is not None else None,
            raw_value=str(data["raw_value"]) if data.get("raw_value") is not None else None,
            raw_unit=str(data["raw_unit"]) if data.get("raw_unit") is not None else None,
            normalized_value=data.get("normalized_value"),
            note=str(data.get("note", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_kind": self.evidence_kind.value,
            "source_kind": self.source_kind,
            "source_path": self.source_path,
            "locator": self.locator,
            "bound": self.bound,
            "raw_value": self.raw_value,
            "raw_unit": self.raw_unit,
            "normalized_value": self.normalized_value,
            "note": self.note,
        }


@dataclass(frozen=True)
class ConditionalConstraint:
    constraint_id: str
    expression: str
    applies_to: tuple[str, ...]
    evidence: tuple[NumericalEvidence, ...]
    note: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConditionalConstraint":
        return cls(
            constraint_id=str(data["constraint_id"]),
            expression=str(data["expression"]),
            applies_to=tuple(str(x) for x in data.get("applies_to", ())),
            evidence=tuple(NumericalEvidence.from_dict(x) for x in data.get("evidence", ())),
            note=str(data.get("note", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "expression": self.expression,
            "applies_to": list(self.applies_to),
            "evidence": [x.to_dict() for x in self.evidence],
            "note": self.note,
        }

    def validate(self) -> None:
        if not self.constraint_id or not self.expression or not self.evidence:
            raise ValueError("Conditional constraints require id, expression and provenance")


@dataclass(frozen=True)
class NumericalDomain:
    parameter_name: str
    value_type: str
    unit: str | None
    status: NumericalDomainStatus
    lower: float | int | None = None
    upper: float | int | None = None
    default: float | int | str | None = None
    allowed_values: tuple[float | int | str, ...] = ()
    evidence: tuple[NumericalEvidence, ...] = ()
    conditional_constraints: tuple[ConditionalConstraint, ...] = ()
    diagnostic_codes: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NumericalDomain":
        domain = cls(
            parameter_name=str(data["parameter_name"]),
            value_type=str(data["value_type"]),
            unit=str(data["unit"]) if data.get("unit") is not None else None,
            status=NumericalDomainStatus(str(data["status"])),
            lower=data.get("lower"), upper=data.get("upper"), default=data.get("default"),
            allowed_values=tuple(data.get("allowed_values", ())),
            evidence=tuple(NumericalEvidence.from_dict(x) for x in data.get("evidence", ())),
            conditional_constraints=tuple(
                ConditionalConstraint.from_dict(x) for x in data.get("conditional_constraints", ())
            ),
            diagnostic_codes=tuple(str(x) for x in data.get("diagnostic_codes", ())),
        )
        domain.validate()
        return domain

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_name": self.parameter_name,
            "value_type": self.value_type,
            "unit": self.unit,
            "status": self.status.value,
            "lower": self.lower,
            "upper": self.upper,
            "default": self.default,
            "allowed_values": list(self.allowed_values),
            "evidence": [x.to_dict() for x in self.evidence],
            "conditional_constraints": [x.to_dict() for x in self.conditional_constraints],
            "diagnostic_codes": list(self.diagnostic_codes),
        }

    def validate(self) -> None:
        if not self.parameter_name:
            raise ValueError("Numerical domain requires a parameter name")
        if self.status is NumericalDomainStatus.EXTRACTED:
            if self.allowed_values:
                if not self.evidence:
                    raise ValueError("Discrete EXTRACTED domain lacks provenance")
            else:
                if self.lower is None or self.upper is None:
                    raise ValueError("Continuous EXTRACTED domain requires lower and upper")
                if self.unit is None:
                    raise ValueError("Continuous EXTRACTED domain requires a known unit")
                if not (math.isfinite(float(self.lower)) and math.isfinite(float(self.upper))):
                    raise ValueError("EXTRACTED bounds must be finite")
                if not float(self.lower) < float(self.upper):
                    raise ValueError("EXTRACTED lower bound must be less than upper")
        if self.status is NumericalDomainStatus.PARTIAL and self.lower is None and self.upper is None:
            raise ValueError("PARTIAL domain must contain at least one bound")
        if self.status is NumericalDomainStatus.DEFAULT_ONLY:
            if self.default is None or self.lower is not None or self.upper is not None:
                raise ValueError("DEFAULT_ONLY is not a legal range")
        if self.unit == "m" and self.lower is not None and float(self.lower) <= 0:
            raise ValueError("Geometry lower bounds must be positive")
        facts = {
            "lower": self.lower, "upper": self.upper, "default": self.default,
            "allowed_values": self.allowed_values if self.allowed_values else None,
        }
        for bound, value in facts.items():
            if value is not None and not any(item.bound == bound for item in self.evidence):
                raise ValueError(f"{self.parameter_name}.{bound} lacks provenance")
        for item in self.conditional_constraints:
            item.validate()


_UNIT_TO_SI = {
    "m": 1.0,
    "um": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
    "unitless": 1.0,
    "count": 1.0,
}


def normalize_to_si(value: float | int, unit: str) -> float:
    """Normalize a supported scalar to SI without guessing unknown units."""
    try:
        factor = _UNIT_TO_SI[unit]
    except KeyError as exc:
        raise ValueError(f"Unknown unit: {unit}") from exc
    return float(value) * factor


def resolve_numerical_domain(
    parameter_name: str,
    value_type: str,
    unit: str | None,
    evidence: Iterable[NumericalEvidence],
) -> NumericalDomain:
    """Resolve independent evidence; contradictory facts become CONFLICT."""
    items = tuple(evidence)
    facts: dict[str, list[Any]] = {"lower": [], "upper": [], "default": [], "allowed_values": []}
    for item in items:
        if item.bound in facts and item.normalized_value is not None:
            facts[item.bound].append(item.normalized_value)
    conflicts = [name for name, values in facts.items() if len({repr(x) for x in values}) > 1]
    if conflicts:
        return NumericalDomain(
            parameter_name, value_type, unit, NumericalDomainStatus.CONFLICT,
            evidence=items,
            diagnostic_codes=("GF180_NUMERICAL_DOMAIN_SOURCE_CONFLICT",),
        )
    lower = facts["lower"][0] if facts["lower"] else None
    upper = facts["upper"][0] if facts["upper"] else None
    default = facts["default"][0] if facts["default"] else None
    allowed = tuple(facts["allowed_values"])
    if allowed or (lower is not None and upper is not None):
        status = NumericalDomainStatus.EXTRACTED
    elif lower is not None or upper is not None:
        status = NumericalDomainStatus.PARTIAL
    elif default is not None:
        status = NumericalDomainStatus.DEFAULT_ONLY
    else:
        status = NumericalDomainStatus.UNKNOWN
    return NumericalDomain(
        parameter_name, value_type, unit, status, lower, upper, default, allowed, items
    )
