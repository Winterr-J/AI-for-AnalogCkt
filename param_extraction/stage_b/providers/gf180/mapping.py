"""GF180 P1 generic-to-PDK parameter mapping contract.

P1 deliberately describes mappings without inventing numerical bounds or
implementing passive geometry conversion. A later range provider may consume
this contract, but it must preserve the conversion status recorded here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping


class MappingType(str, Enum):
    DIRECT = "DIRECT"
    DERIVED = "DERIVED"
    CATEGORICAL = "CATEGORICAL"
    DIRECT_DESIGN_VARIABLE = "DIRECT_DESIGN_VARIABLE"
    UNSUPPORTED_V1 = "UNSUPPORTED_V1"
    UNCERTAIN = "UNCERTAIN"


class ConversionStatus(str, Enum):
    READY = "READY"
    NOT_REQUIRED = "NOT_REQUIRED"
    NOT_IMPLEMENTED_P1 = "NOT_IMPLEMENTED_P1"
    UNSUPPORTED_V1 = "UNSUPPORTED_V1"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class ParameterMapping:
    generic_parameter: str
    mapping_type: MappingType
    pdk_parameter: str | None = None
    implementation_parameters: tuple[str, ...] = ()
    conversion_status: ConversionStatus = ConversionStatus.READY
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["mapping_type"] = self.mapping_type.value
        data["conversion_status"] = self.conversion_status.value
        data["implementation_parameters"] = list(self.implementation_parameters)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ParameterMapping":
        return cls(
            generic_parameter=str(data["generic_parameter"]),
            mapping_type=MappingType(str(data["mapping_type"])),
            pdk_parameter=(
                str(data["pdk_parameter"])
                if data.get("pdk_parameter") is not None
                else None
            ),
            implementation_parameters=tuple(data.get("implementation_parameters", ())),
            conversion_status=ConversionStatus(str(data["conversion_status"])),
            notes=str(data.get("notes", "")),
        )


def mappings_for_family(device_family: str) -> tuple[ParameterMapping, ...]:
    """Return the frozen P1 mapping contract for one normalized family."""

    family = device_family.strip().lower()
    if family in {"nmos", "pmos"}:
        return (
            ParameterMapping("W", MappingType.DIRECT, "w"),
            ParameterMapping("L", MappingType.DIRECT, "l"),
            ParameterMapping(
                "MODEL",
                MappingType.CATEGORICAL,
                conversion_status=ConversionStatus.NOT_REQUIRED,
                notes="Domain is the compatibility-filtered primitive set.",
            ),
        )
    if family == "resistor":
        return (
            ParameterMapping(
                "R",
                MappingType.DERIVED,
                implementation_parameters=("r_length", "r_width", "par"),
                conversion_status=ConversionStatus.NOT_IMPLEMENTED_P1,
                notes="Resistance-to-geometry conversion is intentionally deferred.",
            ),
            ParameterMapping(
                "MODEL", MappingType.CATEGORICAL,
                conversion_status=ConversionStatus.NOT_REQUIRED,
            ),
        )
    if family == "mim_capacitor":
        return (
            ParameterMapping(
                "C",
                MappingType.DERIVED,
                implementation_parameters=("c_length", "c_width", "par"),
                conversion_status=ConversionStatus.NOT_IMPLEMENTED_P1,
                notes="Capacitance-to-geometry conversion is intentionally deferred.",
            ),
            ParameterMapping(
                "MODEL", MappingType.CATEGORICAL,
                conversion_status=ConversionStatus.NOT_REQUIRED,
            ),
        )
    if family == "bias_voltage":
        return (ParameterMapping(
            "V", MappingType.DIRECT_DESIGN_VARIABLE,
            conversion_status=ConversionStatus.NOT_REQUIRED,
            notes="Operating/design variable; no GF180 primitive is selected.",
        ),)
    if family == "bias_current":
        return (ParameterMapping(
            "I", MappingType.DIRECT_DESIGN_VARIABLE,
            conversion_status=ConversionStatus.NOT_REQUIRED,
            notes="Operating/design variable; no GF180 primitive is selected.",
        ),)
    return (ParameterMapping(
        "*", MappingType.UNSUPPORTED_V1,
        conversion_status=ConversionStatus.UNSUPPORTED_V1,
        notes=f"{device_family!r} is outside GF180 P1 scope.",
    ),)
