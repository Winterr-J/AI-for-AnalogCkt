"""GF180 P4A passive derived-parameterization contracts and forward models.

This module closes only the deterministic forward direction

    primitive + legal geometry + model/process context -> electrical value

for the audited GF180 poly resistors and MIM capacitors.  It deliberately does
not implement electrical-target-to-geometry inversion or an optimizer policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Mapping, Sequence


class ForwardModelType(str, Enum):
    EXACT_PDK_MODEL = "EXACT_PDK_MODEL"
    DOCUMENTED_ANALYTIC = "DOCUMENTED_ANALYTIC"
    APPROXIMATE_DOCUMENTED = "APPROXIMATE_DOCUMENTED"
    MODEL_ONLY_NUMERICAL = "MODEL_ONLY_NUMERICAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICT = "CONFLICT"


class DerivedStatus(str, Enum):
    READY = "READY"
    UNCERTAIN = "UNCERTAIN"
    CONFLICT = "CONFLICT"


class ForwardEvaluationStatus(str, Enum):
    VALID = "VALID"
    UNCERTAIN = "UNCERTAIN"
    CONFLICT = "CONFLICT"


class InverseUniqueness(str, Enum):
    UNIQUE = "UNIQUE"
    NON_UNIQUE = "NON_UNIQUE"
    DISCRETE_MULTIPLE = "DISCRETE_MULTIPLE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class DerivedParameterization:
    """Machine-readable P4A contract attached to one catalog primitive."""

    primitive_id: str
    generic_parameter: str
    mapping_type: str
    implementation_parameters: tuple[str, ...]
    forward_model_type: ForwardModelType
    forward_model_id: str
    forward_inputs: tuple[str, ...]
    forward_output: Mapping[str, str]
    process_conditions: tuple[str, ...]
    geometry_domains: tuple[str, ...]
    discrete_or_declared_parameters: tuple[Mapping[str, Any], ...]
    inverse_uniqueness: InverseUniqueness
    inverse_solver_implemented: bool
    provenance: tuple[Mapping[str, str], ...]
    status: DerivedStatus
    diagnostics: tuple[str, ...] = ()

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, primitive_id: str | None = None
    ) -> "DerivedParameterization":
        resolved_primitive = primitive_id or str(data["primitive_id"])
        return cls(
            primitive_id=resolved_primitive,
            generic_parameter=str(data["generic_parameter"]),
            mapping_type=str(data["mapping_type"]),
            implementation_parameters=tuple(str(v) for v in data["implementation_parameters"]),
            forward_model_type=ForwardModelType(str(data["forward_model_type"])),
            forward_model_id=str(data["forward_model_id"]),
            forward_inputs=tuple(str(v) for v in data["forward_inputs"]),
            forward_output=dict(data["forward_output"]),
            process_conditions=tuple(str(v) for v in data.get("process_conditions", ())),
            geometry_domains=tuple(str(v) for v in data["geometry_domains"]),
            discrete_or_declared_parameters=tuple(
                dict(v) for v in data.get("discrete_or_declared_parameters", ())
            ),
            inverse_uniqueness=InverseUniqueness(str(data["inverse_uniqueness"])),
            inverse_solver_implemented=bool(data["inverse_solver_implemented"]),
            provenance=tuple(dict(v) for v in data.get("provenance", ())),
            status=DerivedStatus(str(data["status"])),
            diagnostics=tuple(str(v) for v in data.get("diagnostics", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_id": self.primitive_id,
            "generic_parameter": self.generic_parameter,
            "mapping_type": self.mapping_type,
            "implementation_parameters": list(self.implementation_parameters),
            "forward_model_type": self.forward_model_type.value,
            "forward_model_id": self.forward_model_id,
            "forward_inputs": list(self.forward_inputs),
            "forward_output": dict(self.forward_output),
            "process_conditions": list(self.process_conditions),
            "geometry_domains": list(self.geometry_domains),
            "discrete_or_declared_parameters": [
                dict(v) for v in self.discrete_or_declared_parameters
            ],
            "inverse_uniqueness": self.inverse_uniqueness.value,
            "inverse_solver_implemented": self.inverse_solver_implemented,
            "provenance": [dict(v) for v in self.provenance],
            "status": self.status.value,
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True)
class ForwardDiagnostic:
    code: str
    message: str
    field: str | None = None

    def to_dict(self) -> dict[str, str]:
        result = {"code": self.code, "message": self.message}
        if self.field is not None:
            result["field"] = self.field
        return result


@dataclass(frozen=True)
class ForwardEvaluation:
    primitive_id: str
    value: float | None
    unit: str | None
    status: ForwardEvaluationStatus
    provenance: tuple[Mapping[str, str], ...] = field(default_factory=tuple)
    diagnostics: tuple[ForwardDiagnostic, ...] = field(default_factory=tuple)
    evaluated_terms: Mapping[str, float | str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_id": self.primitive_id,
            "value": self.value,
            "unit": self.unit,
            "status": self.status.value,
            "provenance": [dict(v) for v in self.provenance],
            "diagnostics": [v.to_dict() for v in self.diagnostics],
            "evaluated_terms": dict(self.evaluated_terms),
        }


MODEL_PATH = (
    "libraries/gf180mcu_fd_pr/globalfoundries-pdk-libs-gf180mcu_fd_pr/"
    "models/ngspice/sm141064.ngspice"
)
RES_PCELL_PATH = (
    "libraries/gf180mcu_fd_pr/globalfoundries-pdk-libs-gf180mcu_fd_pr/"
    "cells/klayout/pymacros/cells/res.py"
)
MIM_PCELL_PATH = (
    "libraries/gf180mcu_fd_pr/globalfoundries-pdk-libs-gf180mcu_fd_pr/"
    "cells/klayout/pymacros/cells/mimcap.py"
)
MIM_DOC_PATH = "docs/analog/spice/elec_specs/elec_specs_6_4.rst"


# Nominal statistical setting.  The coefficients are a literal transcription
# of the audited local PDK subcircuits and corner libraries.  Units are SI.
_RESISTOR_MODELS: dict[str, dict[str, Any]] = {
    "npolyf_u": {
        "locator": ".subckt npolyf_u lines 38547-38596; res_* lines 392-474",
        "r_dw": 0.0265e-6, "r_dl": 8.48e-11,
        "body_tc1": -1.4e-3, "body_tc2": 2.2e-6,
        "terminal_rsh": 40.0, "terminal_tc1": -0.735e-3, "terminal_tc2": -1.7e-6,
        "sheet": {"typical": 310.0, "ss": 370.0, "ff": 250.0},
    },
    "ppolyf_u": {
        "locator": ".subckt ppolyf_u lines 38599-38648; res_* lines 392-474",
        "r_dw": 2.55e-8, "r_dl": 2.0e-11,
        "body_tc1": -0.9e-4, "body_tc2": 7.0e-7,
        "terminal_rsh": 60.0, "terminal_tc1": -1.47e-3, "terminal_tc2": 0.82e-6,
        "sheet": {"typical": 350.0, "ss": 420.0, "ff": 280.0},
    },
    "npolyf_s": {
        "locator": ".subckt npolyf_s lines 38652-38693; res_* lines 392-474",
        "r_dw": 6.5e-9, "r_dl": 1.5e-11,
        "body_tc1": 3.26e-3, "body_tc2": 0.25e-6,
        "terminal_rsh": 5.5, "terminal_tc1": 1.28e-3, "terminal_tc2": -0.5e-6,
        "sheet": {"typical": 6.8, "ss": 15.0, "ff": 1.0},
    },
    "ppolyf_s": {
        "locator": ".subckt ppolyf_s lines 38697-38738; res_* lines 392-474",
        "r_dw": 7.5e-9, "r_dl": 1.5e-10,
        "body_tc1": 3.245e-3, "body_tc2": 3.6e-7,
        "terminal_rsh": 5.0, "terminal_tc1": 1.254e-3, "terminal_tc2": -0.27e-6,
        "sheet": {"typical": 7.3, "ss": 15.0, "ff": 1.0},
    },
    "ppolyf_u_1k": {
        "locator": ".subckt ppolyf_u_1k lines 38742-38784; res_* lines 392-474",
        "r_dw": 0.0148e-6, "r_dl": 3.85e-11,
        "body_tc1": -9.39e-4, "body_tc2": 2.51e-6,
        "terminal_rsh": 85.45, "terminal_tc1": -7.92e-3, "terminal_tc2": 4.25e-5,
        "sheet": {"typical": 1000.0, "ss": 1200.0, "ff": 800.0},
    },
    "ppolyf_u_2k": {
        "locator": ".subckt ppolyf_u_2k lines 38789-38831; res_* lines 392-474",
        "r_dw": 0.02256e-6, "r_dl": -0.0932e-6,
        "body_tc1": -0.001669823, "body_tc2": 3.74326e-6,
        "terminal_rsh": 33.16, "terminal_tc1": -0.003763316, "terminal_tc2": 9.81166e-6,
        "sheet": {"typical": 2000.0, "ss": 2400.0, "ff": 1600.0},
    },
    "ppolyf_u_3k": {
        "locator": ".subckt ppolyf_u_3k lines 38929-38971; res_* lines 392-474",
        "r_dw": 0.02256e-6, "r_dl": -0.0932e-6,
        "body_tc1": -0.001669823, "body_tc2": 3.74326e-6,
        "terminal_rsh": 33.16, "terminal_tc1": -0.003763316, "terminal_tc2": 9.81166e-6,
        "sheet": {"typical": 3000.0, "ss": 3750.0, "ff": 2250.0},
    },
}


_MIM_MODELS: dict[str, dict[str, Any]] = {
    "cap_mim_1p0fF": {
        "locator": ".subckt mim_1p0fF lines 39161-39177; mimcap_* lines 483-516",
        "cox": 0.987e-3, "capsw": 3.3e-10,
        "tc1": 1.302e-5, "tc2": -4.93e-9,
        "vcr1": 6.079e-6, "vcr2": 1.268e-6,
        "corner": {"typical": 1.0, "ss": 1.1, "ff": 0.9},
    },
    "cap_mim_1p5fF": {
        "locator": ".subckt mim_1p5fF lines 39141-39157; mimcap_* lines 483-516",
        "cox": 1.47e-3, "capsw": 3.79e-10,
        "tc1": 4.0604e-5, "tc2": -6.90e-8,
        "vcr1": -4.5152e-5, "vcr2": 9.748e-6,
        "corner": {"typical": 1.0, "ss": 1.155, "ff": 0.845},
    },
    "cap_mim_2p0fF": {
        "locator": ".subckt mim_2p0fF lines 39181-39198; mimcap_* lines 483-516",
        "cox": 1.99e-3, "capsw": 2.383e-10,
        "tc1": 1.46e-5, "tc2": -5.55e-8,
        "corner": {"typical": 1.0, "ss": 1.1, "ff": 0.9},
    },
}


AUDITED_DERIVED_PRIMITIVES = tuple(_RESISTOR_MODELS) + tuple(_MIM_MODELS)


def _primitive_id(value: Any) -> str:
    if isinstance(value, str):
        return value
    identifier = getattr(value, "primitive_id", None)
    if identifier:
        return str(identifier)
    raise TypeError("primitive must be a primitive id or GF180Primitive")


def _resolve_primitive(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    # Lazy import avoids catalog <-> contract import cycles.
    from .catalog import load_default_catalog

    primitive = load_default_catalog().find(value)
    if primitive is None:
        raise KeyError(value)
    return primitive


def _technology_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    model_parameters = getattr(value, "model_parameters", None)
    if isinstance(model_parameters, Mapping):
        return model_parameters
    raise TypeError("technology_context must be a mapping or TechnologyContext")


def _result(
    primitive_id: str,
    status: ForwardEvaluationStatus,
    code: str,
    message: str,
    field_name: str | None = None,
) -> ForwardEvaluation:
    return ForwardEvaluation(
        primitive_id=primitive_id,
        value=None,
        unit=None,
        status=status,
        diagnostics=(ForwardDiagnostic(code, message, field_name),),
    )


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _geometry(
    primitive: Any, parameters: Mapping[str, Any], names: Sequence[str]
) -> dict[str, float] | ForwardEvaluation:
    domains = {domain.parameter_name: domain for domain in primitive.numerical_domains}
    result: dict[str, float] = {}
    for name in names:
        value = _number(parameters.get(name))
        if value is None or value <= 0.0:
            return _result(
                primitive.primitive_id,
                ForwardEvaluationStatus.CONFLICT,
                "INVALID_IMPLEMENTATION_PARAMETER",
                f"{name} must be finite and positive",
                name,
            )
        domain = domains.get(name)
        if domain is None:
            return _result(
                primitive.primitive_id,
                ForwardEvaluationStatus.UNCERTAIN,
                "P2_GEOMETRY_DOMAIN_REQUIRED",
                f"P2 has no domain for {name}",
                name,
            )
        if domain.lower is not None and value < domain.lower:
            return _result(
                primitive.primitive_id,
                ForwardEvaluationStatus.CONFLICT,
                "GEOMETRY_OUTSIDE_GF180_DOMAIN",
                f"{name}={value} is below P2 minimum {domain.lower}",
                name,
            )
        if domain.upper is not None and value > domain.upper:
            return _result(
                primitive.primitive_id,
                ForwardEvaluationStatus.CONFLICT,
                "GEOMETRY_OUTSIDE_GF180_DOMAIN",
                f"{name}={value} is above P2 maximum {domain.upper}",
                name,
            )
        # PARTIAL with no upper bound intentionally accepts explicit finite
        # geometry.  P4A never invents an upper bound.
        result[name] = value
    return result


def _default_only(
    primitive_id: str, parameters: Mapping[str, Any], name: str, default: float
) -> ForwardEvaluation | None:
    value = _number(parameters.get(name, default))
    if value is None or not math.isclose(value, default, rel_tol=0.0, abs_tol=1e-12):
        return _result(
            primitive_id,
            ForwardEvaluationStatus.CONFLICT,
            "UNSUPPORTED_DECLARED_PARAMETER_VALUE",
            f"P4A supports {name} only at its evidenced default {default}",
            name,
        )
    return None


def _corner_temperature(
    primitive_id: str, context: Mapping[str, Any]
) -> tuple[str, float, float] | ForwardEvaluation:
    corner = str(context.get("corner", "")).strip().lower()
    corner = {"tt": "typical", "typ": "typical", "nominal": "typical"}.get(corner, corner)
    if corner not in {"typical", "ss", "ff"}:
        return _result(
            primitive_id, ForwardEvaluationStatus.UNCERTAIN,
            "MODEL_CORNER_REQUIRED", "corner must be typical/ss/ff", "corner",
        )
    temperature = _number(context.get("temperature_c"))
    if temperature is None:
        return _result(
            primitive_id, ForwardEvaluationStatus.UNCERTAIN,
            "TEMPERATURE_CONTEXT_REQUIRED", "temperature_c is required", "temperature_c",
        )
    dtemp = _number(context.get("dtemp_c", 0.0))
    if dtemp is None:
        return _result(
            primitive_id, ForwardEvaluationStatus.UNCERTAIN,
            "TEMPERATURE_CONTEXT_REQUIRED", "dtemp_c must be finite", "dtemp_c",
        )
    return corner, temperature, dtemp


def _nominal_statistics(
    primitive_id: str, context: Mapping[str, Any]
) -> ForwardEvaluation | None:
    mode = str(context.get("statistical_mode", "nominal")).lower()
    if mode not in {"nominal", "none", "off"}:
        return _result(
            primitive_id,
            ForwardEvaluationStatus.UNCERTAIN,
            "STATISTICAL_MODEL_EVALUATION_REQUIRES_SIMULATOR",
            "P4A evaluates the deterministic nominal equations only",
            "statistical_mode",
        )
    return None


def _high_rs_process(
    primitive_id: str, context: Mapping[str, Any]
) -> ForwardEvaluation | None:
    if primitive_id not in {"ppolyf_u_1k", "ppolyf_u_2k", "ppolyf_u_3k"}:
        return None
    region = context.get("layout_region")
    if region is None:
        return _result(
            primitive_id, ForwardEvaluationStatus.UNCERTAIN,
            "RESISTOR_PROCESS_CONDITION_REQUIRED",
            "layout_region is required by the frozen P2 high-Rs condition",
            "layout_region",
        )
    if str(region).strip().casefold() not in {"3.3v area", "3p3", "lv", "lv area"}:
        return _result(
            primitive_id, ForwardEvaluationStatus.CONFLICT,
            "RESISTOR_PROCESS_CONDITION_INCOMPATIBLE",
            "layout_region conflicts with frozen P2 HIGH_RS_3P3_AREA",
            "layout_region",
        )
    return None


def _resistor_forward(
    primitive: Any, parameters: Mapping[str, Any], context: Mapping[str, Any]
) -> ForwardEvaluation:
    primitive_id = primitive.primitive_id
    geometry = _geometry(primitive, parameters, ("r_length", "r_width"))
    if isinstance(geometry, ForwardEvaluation):
        return geometry
    # par is declared by the wrapper but absent from every active resistance
    # expression.  s is active, but P2 has only evidence for its default.
    for name in ("par", "s"):
        failure = _default_only(primitive_id, parameters, name, 1.0)
        if failure:
            return failure
    for failure in (
        _nominal_statistics(primitive_id, context),
        _high_rs_process(primitive_id, context),
    ):
        if failure:
            return failure
    corner_temperature = _corner_temperature(primitive_id, context)
    if isinstance(corner_temperature, ForwardEvaluation):
        return corner_temperature
    corner, temperature, dtemp = corner_temperature

    model = _RESISTOR_MODELS[primitive_id]
    delta_t = temperature + dtemp - 25.0
    effective_length = geometry["r_length"] - 2.0 * model["r_dl"]
    effective_width = geometry["r_width"] - 2.0 * model["r_dw"]
    if effective_length <= 0.0 or effective_width <= 0.0:
        return _result(
            primitive_id, ForwardEvaluationStatus.CONFLICT,
            "GEOMETRY_OUTSIDE_GF180_DOMAIN",
            "PDK effective-geometry correction produced a non-positive dimension",
        )
    body_temperature = 1.0 + model["body_tc1"] * delta_t + model["body_tc2"] * delta_t**2
    terminal_temperature = (
        1.0 + model["terminal_tc1"] * delta_t + model["terminal_tc2"] * delta_t**2
    )
    body = model["sheet"][corner] * (effective_length / effective_width) * body_temperature
    terminal_each = model["terminal_rsh"] * (1.0e-6 / effective_width) * terminal_temperature
    resistance = body + 2.0 * terminal_each
    provenance = ({"source_path": MODEL_PATH, "locator": model["locator"]},)
    return ForwardEvaluation(
        primitive_id=primitive_id,
        value=resistance,
        unit="ohm",
        status=ForwardEvaluationStatus.VALID,
        provenance=provenance,
        evaluated_terms={
            "corner": corner,
            "temperature_c": temperature,
            "dtemp_c": dtemp,
            "effective_length_m": effective_length,
            "effective_width_m": effective_width,
            "body_resistance_ohm": body,
            "terminal_resistance_each_ohm": terminal_each,
            "par_electrical_effect": "NONE_IN_OBSERVED_MODEL",
        },
    )


def _mim_process(
    primitive_id: str, context: Mapping[str, Any]
) -> ForwardEvaluation | None:
    process = context.get("mim_process")
    if not isinstance(process, Mapping):
        return _result(
            primitive_id, ForwardEvaluationStatus.UNCERTAIN,
            "MIM_PROCESS_OPTION_REQUIRED",
            "mim_process must identify stack_option, mim_option, metal_level and primitive_id",
            "mim_process",
        )
    stack = str(process.get("stack_option", "")).strip().upper()
    option = str(process.get("mim_option", "")).strip().upper()
    metal = str(process.get("metal_level", "")).strip().upper()
    selected = str(process.get("primitive_id", "")).strip()
    if not all((stack, option, metal, selected)):
        return _result(
            primitive_id, ForwardEvaluationStatus.UNCERTAIN,
            "MIM_PROCESS_OPTION_REQUIRED", "mim_process is incomplete", "mim_process",
        )
    compatible_stack = (
        stack == "A" and option == "MIM-A" and metal == "M3"
    ) or (
        stack != "A" and option == "MIM-B" and metal in {"M4", "M5", "M6"}
    )
    if not compatible_stack or selected != primitive_id:
        return _result(
            primitive_id, ForwardEvaluationStatus.CONFLICT,
            "MIM_PROCESS_OPTION_INCOMPATIBLE",
            "MIM stack/option/metal/density selection is incompatible",
            "mim_process",
        )
    return None


def _mim_forward(
    primitive: Any, parameters: Mapping[str, Any], context: Mapping[str, Any]
) -> ForwardEvaluation:
    primitive_id = primitive.primitive_id
    geometry = _geometry(primitive, parameters, ("c_length", "c_width"))
    if isinstance(geometry, ForwardEvaluation):
        return geometry
    failure = _default_only(primitive_id, parameters, "par", 1.0)
    if failure:
        return failure
    for failure in (
        _mim_process(primitive_id, context),
        _nominal_statistics(primitive_id, context),
    ):
        if failure:
            return failure
    corner_temperature = _corner_temperature(primitive_id, context)
    if isinstance(corner_temperature, ForwardEvaluation):
        return corner_temperature
    corner, temperature, dtemp = corner_temperature
    terminal_voltage = _number(context.get("terminal_voltage_v"))
    if terminal_voltage is None:
        return _result(
            primitive_id, ForwardEvaluationStatus.UNCERTAIN,
            "TERMINAL_VOLTAGE_REQUIRED",
            "terminal_voltage_v is required by the PDK voltage coefficient",
            "terminal_voltage_v",
        )

    model = _MIM_MODELS[primitive_id]
    length = geometry["c_length"]
    width = geometry["c_width"]
    area = length * width
    perimeter = 2.0 * (length + width)
    corner_factor = model["corner"][corner]
    delta_t = temperature + dtemp - 25.0
    zero_bias = corner_factor * (model["cox"] * area + model["capsw"] * perimeter)
    temperature_factor = 1.0 + model["tc1"] * delta_t + model["tc2"] * delta_t**2
    if primitive_id == "cap_mim_2p0fF":
        # Preserve the exact ngspice OR expressions.  With one dimension above
        # and one at/below 5 um both branches contribute.
        large = 1.0 if (width > 5e-6 or length > 5e-6) else 0.0
        small = 1.0 if (width <= 5e-6 or length <= 5e-6) else 0.0
        vcr1 = large * 8.742e-6 + small * (-81e-6)
        vcr2 = large * 9.188e-6 + small * 16.7e-6
    else:
        vcr1 = model["vcr1"]
        vcr2 = model["vcr2"]
    voltage_factor = 1.0 + vcr1 * terminal_voltage + vcr2 * terminal_voltage**2
    capacitance = zero_bias * temperature_factor * voltage_factor
    provenance = ({"source_path": MODEL_PATH, "locator": model["locator"]},)
    return ForwardEvaluation(
        primitive_id=primitive_id,
        value=capacitance,
        unit="F",
        status=ForwardEvaluationStatus.VALID,
        provenance=provenance,
        evaluated_terms={
            "corner": corner,
            "temperature_c": temperature,
            "dtemp_c": dtemp,
            "terminal_voltage_v": terminal_voltage,
            "area_m2": area,
            "perimeter_m": perimeter,
            "corner_factor": corner_factor,
            "vcr1": vcr1,
            "vcr2": vcr2,
            "par_electrical_effect": "NONE_IN_OBSERVED_MODEL",
        },
    )


def evaluate_forward(
    primitive: Any,
    implementation_parameters: Mapping[str, Any],
    technology_context: Any,
) -> ForwardEvaluation:
    """Evaluate one audited nominal GF180 passive forward model.

    P2 numerical bounds are checked before evaluating the electrical model.
    Missing P2 upper bounds remain open and therefore do not block a finite
    explicit geometry.
    """

    primitive_id = _primitive_id(primitive)
    try:
        resolved = _resolve_primitive(primitive)
    except KeyError:
        return _result(
            primitive_id, ForwardEvaluationStatus.UNCERTAIN,
            "DERIVED_PARAMETERIZATION_NOT_AUDITED",
            "primitive is outside the P4A audited support surface",
        )
    context = _technology_mapping(technology_context)
    if primitive_id in _RESISTOR_MODELS:
        return _resistor_forward(resolved, implementation_parameters, context)
    if primitive_id in _MIM_MODELS:
        return _mim_forward(resolved, implementation_parameters, context)
    return _result(
        primitive_id, ForwardEvaluationStatus.UNCERTAIN,
        "DERIVED_PARAMETERIZATION_NOT_AUDITED",
        "primitive is outside the P4A audited support surface",
    )

