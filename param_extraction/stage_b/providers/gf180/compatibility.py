"""GF180 P1 compatibility filtering and categorical-domain construction."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping

from .catalog import GF180DeviceCatalog, GF180Primitive, load_default_catalog
from .mapping import ParameterMapping, mappings_for_family


class CompatibilityStatus(str, Enum):
    VALID = "VALID"
    UNCERTAIN = "UNCERTAIN"
    CONFLICT = "CONFLICT"
    UNSUPPORTED_V1 = "UNSUPPORTED_V1"


@dataclass(frozen=True)
class GF180CompatibilityRequest:
    generic_device_id: str
    generic_device_type: str
    technology: str | None = "GF180MCU"
    vdd: float | None = None
    vss: float | None = None
    explicit_primitive: str | None = None
    explicit_requirements: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PrimitiveCandidate:
    primitive_id: str
    model_name: str
    simulator_primitive: str
    voltage_class: str
    polarity: str | None
    instance_parameters: tuple[str, ...]
    compatibility_requirements: Mapping[str, Any]
    provenance: tuple[Mapping[str, Any], ...]

    @classmethod
    def from_primitive(cls, primitive: GF180Primitive) -> "PrimitiveCandidate":
        requirements = asdict(primitive.compatibility_requirements)
        requirements["supported_technologies"] = list(
            primitive.compatibility_requirements.supported_technologies
        )
        return cls(
            primitive_id=primitive.primitive_id,
            model_name=primitive.model_name,
            simulator_primitive=primitive.simulator_primitive,
            voltage_class=primitive.voltage_class,
            polarity=primitive.polarity,
            instance_parameters=tuple(x.name for x in primitive.instance_parameters),
            compatibility_requirements=requirements,
            provenance=tuple(asdict(x) for x in primitive.provenance),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["instance_parameters"] = list(self.instance_parameters)
        data["provenance"] = [dict(x) for x in self.provenance]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PrimitiveCandidate":
        return cls(
            primitive_id=str(data["primitive_id"]), model_name=str(data["model_name"]),
            simulator_primitive=str(data["simulator_primitive"]),
            voltage_class=str(data["voltage_class"]),
            polarity=str(data["polarity"]) if data.get("polarity") is not None else None,
            instance_parameters=tuple(data.get("instance_parameters", ())),
            compatibility_requirements=dict(data.get("compatibility_requirements", {})),
            provenance=tuple(dict(x) for x in data.get("provenance", ())),
        )


@dataclass(frozen=True)
class CompatibilityResult:
    schema_version: str
    generic_device_id: str
    normalized_device_family: str
    technology: str | None
    status: CompatibilityStatus
    reason: str
    domain_type: str
    compatible_primitives: tuple[PrimitiveCandidate, ...]
    parameter_mappings: tuple[ParameterMapping, ...]
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generic_device_id": self.generic_device_id,
            "normalized_device_family": self.normalized_device_family,
            "technology": self.technology,
            "status": self.status.value,
            "reason": self.reason,
            "domain_type": self.domain_type,
            "compatible_primitives": [x.to_dict() for x in self.compatible_primitives],
            "parameter_mappings": [x.to_dict() for x in self.parameter_mappings],
            "diagnostics": list(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CompatibilityResult":
        return cls(
            schema_version=str(data["schema_version"]),
            generic_device_id=str(data["generic_device_id"]),
            normalized_device_family=str(data["normalized_device_family"]),
            technology=str(data["technology"]) if data.get("technology") else None,
            status=CompatibilityStatus(str(data["status"])), reason=str(data["reason"]),
            domain_type=str(data["domain_type"]),
            compatible_primitives=tuple(PrimitiveCandidate.from_dict(x) for x in data.get("compatible_primitives", ())),
            parameter_mappings=tuple(ParameterMapping.from_dict(x) for x in data.get("parameter_mappings", ())),
            diagnostics=tuple(data.get("diagnostics", ())),
        )


_TYPE_ALIASES = {
    "nmos": "nmos", "nmos4": "nmos", "nfet": "nmos",
    "pmos": "pmos", "pmos4": "pmos", "pfet": "pmos",
    "resistor": "resistor", "res": "resistor", "r": "resistor",
    "mim_capacitor": "mim_capacitor", "mim capacitor": "mim_capacitor",
    "capacitor": "mim_capacitor", "cap": "mim_capacitor", "c": "mim_capacitor",
    "bias_voltage": "bias_voltage", "voltage_bias": "bias_voltage",
    "bias_current": "bias_current", "current_bias": "bias_current",
}


def _normalized_family(generic_device_type: str) -> str:
    raw = generic_device_type.strip().lower()
    return _TYPE_ALIASES.get(raw, raw)


def _result(
    request: GF180CompatibilityRequest,
    family: str,
    status: CompatibilityStatus,
    reason: str,
    *,
    domain_type: str,
    primitives: tuple[GF180Primitive, ...] = (),
    diagnostics: tuple[str, ...] = (),
) -> CompatibilityResult:
    return CompatibilityResult(
        schema_version="gf180-p1-1.0", generic_device_id=request.generic_device_id,
        normalized_device_family=family, technology=request.technology,
        status=status, reason=reason, domain_type=domain_type,
        compatible_primitives=tuple(PrimitiveCandidate.from_primitive(x) for x in primitives),
        parameter_mappings=mappings_for_family(family), diagnostics=diagnostics,
    )


def resolve_compatibility(
    request: GF180CompatibilityRequest,
    catalog: GF180DeviceCatalog | None = None,
) -> CompatibilityResult:
    """Return every provably compatible primitive; never choose a default."""

    catalog = catalog or load_default_catalog()
    family = _normalized_family(request.generic_device_type)

    if family in {"bias_voltage", "bias_current"}:
        if request.technology and request.technology.casefold() != catalog.technology.casefold():
            return _result(request, family, CompatibilityStatus.CONFLICT,
                           "TECHNOLOGY_MISMATCH", domain_type="continuous")
        return _result(request, family, CompatibilityStatus.VALID,
                       "DIRECT_OPERATING_OR_DESIGN_VARIABLE", domain_type="continuous")

    if family not in {"nmos", "pmos", "resistor", "mim_capacitor"}:
        return _result(request, family, CompatibilityStatus.UNSUPPORTED_V1,
                       "DEVICE_FAMILY_UNSUPPORTED_V1", domain_type="unsupported")

    if not request.technology:
        return _result(
            request, family, CompatibilityStatus.UNCERTAIN,
            "INSUFFICIENT_CONTEXT_FOR_COMPATIBILITY", domain_type="categorical",
            diagnostics=("Missing technology context.",),
        )
    if request.technology.casefold() != catalog.technology.casefold():
        return _result(request, family, CompatibilityStatus.CONFLICT,
                       "TECHNOLOGY_MISMATCH", domain_type="categorical")

    candidates = tuple(
        x for x in catalog.primitives
        if x.support_status == "SUPPORTED_V1" and x.device_family == family
    )

    if request.explicit_primitive:
        explicit = catalog.find(request.explicit_primitive)
        if explicit is None:
            return _result(request, family, CompatibilityStatus.CONFLICT,
                           "EXPLICIT_GF180_PRIMITIVE_NOT_FOUND", domain_type="categorical")
        if explicit not in candidates:
            return _result(
                request, family, CompatibilityStatus.CONFLICT,
                "EXPLICIT_GF180_PRIMITIVE_INCOMPATIBLE", domain_type="categorical",
                diagnostics=(f"Explicit primitive {explicit.primitive_id} belongs to "
                             f"{explicit.device_family}, not {family}.",),
            )
        candidates = (explicit,)

    requested_class = request.explicit_requirements.get("voltage_class")
    if requested_class is not None:
        candidates = tuple(x for x in candidates if x.voltage_class == str(requested_class))

    needs_rails = any(x.compatibility_requirements.requires_operating_rails for x in candidates)
    if needs_rails and (request.vdd is None or request.vss is None):
        return _result(
            request, family, CompatibilityStatus.UNCERTAIN,
            "INSUFFICIENT_CONTEXT_FOR_COMPATIBILITY", domain_type="categorical",
            diagnostics=("Both VDD and VSS are required for voltage-class filtering.",),
        )

    if needs_rails:
        supply = abs(float(request.vdd) - float(request.vss))
        if not math.isfinite(supply):
            return _result(
                request, family, CompatibilityStatus.UNCERTAIN,
                "INSUFFICIENT_CONTEXT_FOR_COMPATIBILITY", domain_type="categorical",
                diagnostics=("Non-finite operating rail context.",),
            )
        candidates = tuple(
            x for x in candidates
            if x.compatibility_requirements.max_abs_supply_v is None
            or supply <= x.compatibility_requirements.max_abs_supply_v
        )

    if not candidates:
        reason = ("EXPLICIT_GF180_PRIMITIVE_INCOMPATIBLE" if request.explicit_primitive
                  else "NO_COMPATIBLE_GF180_PRIMITIVE")
        return _result(request, family, CompatibilityStatus.CONFLICT,
                       reason, domain_type="categorical")

    return _result(
        request, family, CompatibilityStatus.VALID,
        "COMPATIBLE_GF180_PRIMITIVES_ENUMERATED", domain_type="categorical",
        primitives=candidates,
        diagnostics=("No default primitive was selected; all compatible choices are retained.",),
    )
