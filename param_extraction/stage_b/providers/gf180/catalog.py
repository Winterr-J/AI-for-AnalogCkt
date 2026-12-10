"""Machine-readable GF180 device catalog used by Stage B P1."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .derived_parameterization import DerivedParameterization
from .numerical_domain import ConditionalConstraint, NumericalDomain


@dataclass(frozen=True)
class Provenance:
    source_kind: str
    source_path: str
    locator: str
    note: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Provenance":
        return cls(
            source_kind=str(data.get("source_kind", "")),
            source_path=str(data.get("source_path", "")),
            locator=str(data.get("locator", "")),
            note=str(data.get("note", "")),
        )


@dataclass(frozen=True)
class InstanceParameter:
    name: str
    role: str
    unit: str | None = None
    default: float | int | str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InstanceParameter":
        return cls(
            name=str(data["name"]), role=str(data["role"]),
            unit=str(data["unit"]) if data.get("unit") is not None else None,
            default=data.get("default"),
        )


@dataclass(frozen=True)
class CompatibilityRequirements:
    requires_operating_rails: bool = False
    max_abs_supply_v: float | None = None
    supported_technologies: tuple[str, ...] = ("GF180MCU",)
    notes: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CompatibilityRequirements":
        maximum = data.get("max_abs_supply_v")
        return cls(
            requires_operating_rails=bool(data.get("requires_operating_rails", False)),
            max_abs_supply_v=float(maximum) if maximum is not None else None,
            supported_technologies=tuple(data.get("supported_technologies", ("GF180MCU",))),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class GF180Primitive:
    primitive_id: str
    model_name: str
    simulator_primitive: str
    device_family: str
    polarity: str | None
    technology: str
    voltage_class: str
    support_status: str
    terminals: tuple[str, ...]
    instance_parameters: tuple[InstanceParameter, ...]
    compatibility_requirements: CompatibilityRequirements
    provenance: tuple[Provenance, ...]
    project_aliases: tuple[str, ...] = ()
    numerical_domains: tuple[NumericalDomain, ...] = ()
    conditional_constraints: tuple[ConditionalConstraint, ...] = ()
    derived_parameterization: DerivedParameterization | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GF180Primitive":
        return cls(
            primitive_id=str(data["primitive_id"]), model_name=str(data["model_name"]),
            simulator_primitive=str(data["simulator_primitive"]),
            device_family=str(data["device_family"]),
            polarity=str(data["polarity"]) if data.get("polarity") is not None else None,
            technology=str(data["technology"]), voltage_class=str(data["voltage_class"]),
            support_status=str(data["support_status"]), terminals=tuple(data.get("terminals", ())),
            instance_parameters=tuple(InstanceParameter.from_dict(x) for x in data.get("instance_parameters", ())),
            compatibility_requirements=CompatibilityRequirements.from_dict(data.get("compatibility_requirements", {})),
            provenance=tuple(Provenance.from_dict(x) for x in data.get("provenance", ())),
            project_aliases=tuple(data.get("project_aliases", ())),
            numerical_domains=tuple(NumericalDomain.from_dict(x) for x in data.get("numerical_domains", ())),
            conditional_constraints=tuple(
                ConditionalConstraint.from_dict(x) for x in data.get("conditional_constraints", ())
            ),
            derived_parameterization=(
                DerivedParameterization.from_dict(
                    data["derived_parameterization"],
                    primitive_id=str(data["primitive_id"]),
                )
                if data.get("derived_parameterization") is not None
                else None
            ),
        )

    def identifiers(self) -> tuple[str, ...]:
        return (self.primitive_id, self.model_name, self.simulator_primitive, *self.project_aliases)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["terminals"] = list(self.terminals)
        data["project_aliases"] = list(self.project_aliases)
        data["instance_parameters"] = [asdict(x) for x in self.instance_parameters]
        data["compatibility_requirements"]["supported_technologies"] = list(self.compatibility_requirements.supported_technologies)
        data["provenance"] = [asdict(x) for x in self.provenance]
        data["numerical_domains"] = [x.to_dict() for x in self.numerical_domains]
        data["conditional_constraints"] = [x.to_dict() for x in self.conditional_constraints]
        data["derived_parameterization"] = (
            self.derived_parameterization.to_dict()
            if self.derived_parameterization is not None
            else None
        )
        return data


@dataclass(frozen=True)
class GF180DeviceCatalog:
    schema_version: str
    technology: str
    catalog_sources: tuple[Provenance, ...]
    primitives: tuple[GF180Primitive, ...]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GF180DeviceCatalog":
        profiles = data.get("numerical_domain_profiles", {})
        derived_profiles = data.get("derived_parameterization_profiles", {})
        primitive_rows: list[dict[str, Any]] = []
        for raw in data.get("primitives", ()):
            row = dict(raw)
            profile_name = row.pop("numerical_domain_profile", None)
            if profile_name is not None:
                try:
                    profile = profiles[profile_name]
                except KeyError as exc:
                    raise ValueError(f"Unknown numerical-domain profile: {profile_name}") from exc
                row.setdefault("numerical_domains", profile.get("numerical_domains", ()))
                row.setdefault("conditional_constraints", profile.get("conditional_constraints", ()))
            derived_profile_name = row.pop("derived_parameterization_profile", None)
            if derived_profile_name is not None:
                try:
                    derived_profile = derived_profiles[derived_profile_name]
                except KeyError as exc:
                    raise ValueError(
                        f"Unknown derived-parameterization profile: {derived_profile_name}"
                    ) from exc
                row.setdefault("derived_parameterization", derived_profile)
            primitive_rows.append(row)
        catalog = cls(
            schema_version=str(data["schema_version"]), technology=str(data["technology"]),
            catalog_sources=tuple(Provenance.from_dict(x) for x in data.get("catalog_sources", ())),
            primitives=tuple(GF180Primitive.from_dict(x) for x in primitive_rows),
        )
        catalog.validate()
        return catalog

    @classmethod
    def load(cls, path: str | Path) -> "GF180DeviceCatalog":
        # JSON is a strict YAML subset and needs no extra runtime dependency.
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> None:
        identifiers: set[str] = set()
        for primitive in self.primitives:
            if primitive.technology != self.technology:
                raise ValueError(f"Technology mismatch for {primitive.primitive_id}")
            if primitive.primitive_id in identifiers:
                raise ValueError(f"Duplicate primitive_id: {primitive.primitive_id}")
            identifiers.add(primitive.primitive_id)
            if not primitive.provenance:
                raise ValueError(f"Missing provenance: {primitive.primitive_id}")
            domain_names: set[str] = set()
            for domain in primitive.numerical_domains:
                if domain.parameter_name in domain_names:
                    raise ValueError(
                        f"Duplicate numerical domain: {primitive.primitive_id}.{domain.parameter_name}"
                    )
                domain_names.add(domain.parameter_name)
                domain.validate()
            for constraint in primitive.conditional_constraints:
                constraint.validate()
            derived = primitive.derived_parameterization
            if derived is not None:
                if derived.primitive_id != primitive.primitive_id:
                    raise ValueError(
                        f"Derived primitive mismatch: {primitive.primitive_id}"
                    )
                if derived.mapping_type != "DERIVED":
                    raise ValueError(
                        f"Non-derived P4A mapping: {primitive.primitive_id}"
                    )
                domain_names = {domain.parameter_name for domain in primitive.numerical_domains}
                missing_domains = set(derived.geometry_domains) - domain_names
                if missing_domains:
                    raise ValueError(
                        f"Missing P2 geometry domain for {primitive.primitive_id}: "
                        f"{sorted(missing_domains)}"
                    )

    def find(self, annotation: str) -> GF180Primitive | None:
        needle = annotation.strip().casefold()
        hits = [p for p in self.primitives if needle in {x.casefold() for x in p.identifiers()}]
        if len(hits) > 1:
            raise ValueError(f"Ambiguous GF180 primitive annotation: {annotation!r}")
        return hits[0] if hits else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "technology": self.technology,
            "catalog_sources": [asdict(x) for x in self.catalog_sources],
            "primitives": [x.to_dict() for x in self.primitives],
        }


DEFAULT_CATALOG_PATH = Path(__file__).with_name("gf180_device_catalog.yaml")


def load_default_catalog() -> GF180DeviceCatalog:
    return GF180DeviceCatalog.load(DEFAULT_CATALOG_PATH)
