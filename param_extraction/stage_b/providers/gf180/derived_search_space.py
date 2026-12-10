"""GF180 P4B optimizer-facing implementation spaces for derived R/C targets.

P4B exposes primitive-local geometry variables and reuses P1 compatibility,
P2 domains, and P4A forward models.  It does not invert an electrical target
into a preferred geometry and never promotes an engineering envelope to a PDK
legal maximum.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from ...core.models import Diagnostic, OperatingContext, TechnologyContext
from ...core.types import RangeStatus, Severity
from .catalog import GF180DeviceCatalog, GF180Primitive
from .derived_parameterization import (
    ForwardEvaluationStatus,
    evaluate_forward,
)


_UNIT_TO_METRE = {"m": 1.0, "um": 1e-6, "µm": 1e-6, "nm": 1e-9}


@dataclass(frozen=True)
class EngineeringGeometryEnvelope:
    """Explicit optimizer policy; never a GF180 legal-range assertion."""

    device_family: str
    parameter: str
    upper_bound: float
    unit: str
    source: str
    policy_id: str
    primitive_id: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EngineeringGeometryEnvelope":
        return cls(
            device_family=str(data["device_family"]),
            parameter=str(data["parameter"]),
            upper_bound=float(data["upper_bound"]),
            unit=str(data["unit"]),
            source=str(data["source"]),
            policy_id=str(data["policy_id"]),
            primitive_id=(
                str(data["primitive_id"])
                if data.get("primitive_id") is not None
                else None
            ),
        )

    @property
    def upper_bound_si(self) -> float:
        factor = _UNIT_TO_METRE.get(self.unit.casefold())
        if factor is None:
            raise ValueError(f"Unsupported geometry-envelope unit: {self.unit}")
        value = self.upper_bound * factor
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Engineering geometry upper bound must be finite and positive")
        return value

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_family": self.device_family,
            "parameter": self.parameter,
            "upper_bound": self.upper_bound,
            "unit": self.unit,
            "normalized_upper_bound_m": self.upper_bound_si,
            "source": self.source,
            "source_kind": "ENGINEERING_SEARCH_POLICY",
            "policy_id": self.policy_id,
            "primitive_id": self.primitive_id,
        }


@dataclass(frozen=True)
class DerivedGeometryVariable:
    variable_id: str
    parameter: str
    domain_type: str
    lower: float
    upper: float
    unit: str
    scale: str
    independent: bool
    implementation_of: str
    pdk_bound_evidence: tuple[str, ...]
    engineering_envelope: EngineeringGeometryEnvelope
    quantization_status: str = "CONTINUOUS_NO_AUTHORITATIVE_GRID"

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable_id": self.variable_id,
            "parameter": self.parameter,
            "domain_type": self.domain_type,
            "lower": self.lower,
            "upper": self.upper,
            "unit": self.unit,
            "scale": self.scale,
            "independent": self.independent,
            "implementation_of": self.implementation_of,
            "pdk_bound_evidence": list(self.pdk_bound_evidence),
            "engineering_envelope": self.engineering_envelope.to_dict(),
            "quantization_status": self.quantization_status,
        }


@dataclass(frozen=True)
class FixedImplementationParameter:
    parameter: str
    value: float | int | str
    role: str
    provenance: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter": self.parameter,
            "value": self.value,
            "role": self.role,
            "provenance": list(self.provenance),
        }


@dataclass(frozen=True)
class DerivedImplementationBranch:
    branch_id: str
    primitive_id: str
    device_id: str
    geometry_variables: tuple[DerivedGeometryVariable, ...]
    fixed_parameters: tuple[FixedImplementationParameter, ...]
    implementation_of: str
    forward_model: Mapping[str, Any]
    derived_output: Mapping[str, Any]
    process_conditions: tuple[str, ...]
    derived_range_status: str
    sanity_sample: Mapping[str, Any]
    status: RangeStatus = RangeStatus.VALID
    reason: str = "GF180_DERIVED_IMPLEMENTATION_BRANCH_CONSTRUCTED"
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "primitive_id": self.primitive_id,
            "device_id": self.device_id,
            "geometry_variables": [item.to_dict() for item in self.geometry_variables],
            "fixed_parameters": [item.to_dict() for item in self.fixed_parameters],
            "implementation_of": self.implementation_of,
            "forward_model": dict(self.forward_model),
            "derived_output": dict(self.derived_output),
            "process_conditions": list(self.process_conditions),
            "derived_range_status": self.derived_range_status,
            "sanity_sample": dict(self.sanity_sample),
            "status": self.status.value,
            "reason": self.reason,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class RejectedDerivedBranch:
    branch_id: str
    primitive_id: str
    reason: str
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "primitive_id": self.primitive_id,
            "reason": self.reason,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class DerivedImplementationSpace:
    generic_target: str
    generic_parameter: str
    mapping_type: str
    status: RangeStatus
    reason: str
    primitive_domain: Mapping[str, Any]
    branches: tuple[DerivedImplementationBranch, ...] = ()
    rejected_branches: tuple[RejectedDerivedBranch, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    @property
    def independent_optimizer_dimensions(self) -> tuple[str, ...]:
        return tuple(
            item.variable_id
            for branch in self.branches
            for item in branch.geometry_variables
            if item.independent
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "generic_target": {
                "parameter_id": self.generic_target,
                "generic_parameter": self.generic_parameter,
                "mapping_type": self.mapping_type,
                "optimizer_dimension": False,
                "role": "derived_electrical_observable",
            },
            "status": self.status.value,
            "reason": self.reason,
            "primitive_domain": dict(self.primitive_domain),
            "branches": [item.to_dict() for item in self.branches],
            "rejected_branches": [item.to_dict() for item in self.rejected_branches],
            "independent_optimizer_dimensions": list(self.independent_optimizer_dimensions),
            "diagnostics": [_diagnostic_dict(item) for item in self.diagnostics],
        }


def _diagnostic_dict(item: Diagnostic) -> dict[str, Any]:
    return {
        "code": item.code,
        "message": item.message,
        "severity": item.severity.value,
        "parameter_ids": list(item.parameter_ids),
        "evidence": list(item.evidence),
    }


def _diag(
    code: str, message: str, target: str, *, conflict: bool = False,
    evidence: Sequence[str] = (),
) -> Diagnostic:
    return Diagnostic(
        code=code,
        message=message,
        severity=Severity.ERROR if conflict else Severity.WARNING,
        parameter_ids=(target,),
        evidence=tuple(evidence),
    )


def _family(value: str) -> str:
    normalized = value.strip().casefold()
    aliases = {
        "res": "resistor", "r": "resistor",
        "capacitor": "mim_capacitor", "cap": "mim_capacitor", "c": "mim_capacitor",
    }
    return aliases.get(normalized, normalized)


def _load_envelopes(context: TechnologyContext) -> tuple[EngineeringGeometryEnvelope, ...]:
    raw = context.model_parameters.get("engineering_geometry_envelopes", ())
    if not isinstance(raw, (list, tuple)):
        raise ValueError("engineering_geometry_envelopes must be a list")
    return tuple(
        item if isinstance(item, EngineeringGeometryEnvelope)
        else EngineeringGeometryEnvelope.from_dict(item)
        for item in raw
    )


def _matching_envelope(
    envelopes: Sequence[EngineeringGeometryEnvelope],
    family: str,
    parameter: str,
    primitive_id: str,
) -> EngineeringGeometryEnvelope | None:
    matches = [
        item for item in envelopes
        if _family(item.device_family) == family
        and item.parameter == parameter
        and item.primitive_id in {None, primitive_id}
    ]
    specific = [item for item in matches if item.primitive_id == primitive_id]
    selected = specific or [item for item in matches if item.primitive_id is None]
    if not selected:
        return None
    normalized = {item.upper_bound_si for item in selected}
    if len(normalized) != 1:
        raise ValueError(f"Conflicting engineering envelopes for {primitive_id}.{parameter}")
    return selected[0]


def _forward_context(
    target_id: str,
    device_id: str,
    operating: OperatingContext,
    technology: TechnologyContext,
) -> dict[str, Any]:
    raw = technology.model_parameters
    nested = raw.get("derived_forward_context", {})
    result = dict(nested) if isinstance(nested, Mapping) else {}
    for key in (
        "corner", "temperature_c", "dtemp_c", "statistical_mode",
        "mim_process", "layout_region", "terminal_voltage_v",
    ):
        if key in raw:
            result[key] = raw[key]
    if "temperature_c" not in result and operating.temperature is not None:
        result["temperature_c"] = operating.temperature
    terminal_voltages = raw.get("terminal_voltages", {})
    if "terminal_voltage_v" not in result and isinstance(terminal_voltages, Mapping):
        if target_id in terminal_voltages:
            result["terminal_voltage_v"] = terminal_voltages[target_id]
        elif device_id in terminal_voltages:
            result["terminal_voltage_v"] = terminal_voltages[device_id]
    # P4B v1 is explicitly deterministic nominal.  A caller may state the
    # same policy, but cannot request statistical evaluation here.
    result.setdefault("statistical_mode", "nominal")
    return result


def _filter_mim_primitive_ids(
    primitive_ids: Sequence[str], context: Mapping[str, Any], target_id: str
) -> tuple[tuple[str, ...], Diagnostic | None]:
    process = context.get("mim_process")
    if not isinstance(process, Mapping):
        return (), _diag(
            "MIM_PROCESS_OPTION_REQUIRED",
            "Explicit MIM stack/metal/density process context is required.",
            target_id,
        )
    selected = str(process.get("primitive_id", ""))
    stack = str(process.get("stack_option", "")).upper()
    option = str(process.get("mim_option", "")).upper()
    metal = str(process.get("metal_level", "")).upper()
    if not all((selected, stack, option, metal)):
        return (), _diag(
            "MIM_PROCESS_OPTION_REQUIRED", "MIM process context is incomplete.", target_id,
        )
    stack_ok = (
        stack == "A" and option == "MIM-A" and metal == "M3"
    ) or (
        stack != "A" and option == "MIM-B" and metal in {"M4", "M5", "M6"}
    )
    if not stack_ok or selected not in primitive_ids:
        return (), _diag(
            "MIM_PROCESS_OPTION_INCOMPATIBLE",
            "MIM process selection is incompatible with the P1-compatible primitive domain.",
            target_id,
            conflict=True,
        )
    return (selected,), None


def _fixed_parameters(primitive: GF180Primitive) -> tuple[FixedImplementationParameter, ...]:
    contract = primitive.derived_parameterization
    assert contract is not None
    result: list[FixedImplementationParameter] = []
    for item in contract.discrete_or_declared_parameters:
        name = str(item["parameter"])
        default = item.get("default")
        if default is None:
            continue
        result.append(FixedImplementationParameter(
            parameter=name,
            value=default,
            role=(
                "fixed_declared_no_electrical_effect"
                if item.get("electrical_effect") == "NONE_IN_OBSERVED_MODEL"
                else "fixed_model_constant_default_only"
            ),
            provenance=(
                f"P4A {primitive.primitive_id}.{name}: {item.get('electrical_effect')}",
                f"optimization semantics: {item.get('optimization_semantics')}",
            ),
        ))
    return tuple(result)


def _p2_evidence(primitive: GF180Primitive, parameter: str) -> tuple[str, ...]:
    domain = next(item for item in primitive.numerical_domains if item.parameter_name == parameter)
    return tuple(
        f"{item.evidence_kind.value}: {item.source_path}#{item.locator}"
        for item in domain.evidence
        if item.bound == "lower"
    )


def construct_derived_implementation_space(
    *,
    generic_target: str,
    device_id: str,
    device_family: str,
    primitive_ids: Sequence[str],
    catalog: GF180DeviceCatalog,
    operating_context: OperatingContext,
    technology_context: TechnologyContext,
) -> DerivedImplementationSpace:
    """Construct primitive-local, bounded geometry branches for one R/C target."""

    family = _family(device_family)
    generic_parameter = "R.resistance" if family == "resistor" else "C.capacitance"
    context = _forward_context(
        generic_target, device_id, operating_context, technology_context
    )
    if str(context.get("statistical_mode", "nominal")).casefold() not in {
        "nominal", "none", "off",
    }:
        diagnostic = _diag(
            "DERIVED_FORWARD_CONTEXT_REQUIRED",
            "P4B v1 supports deterministic nominal evaluation only.",
            generic_target,
            evidence=("statistical_mode must be nominal",),
        )
        return DerivedImplementationSpace(
            generic_target, generic_parameter, "DERIVED", RangeStatus.UNCERTAIN,
            diagnostic.code,
            {"type": "categorical", "options": list(primitive_ids)},
            diagnostics=(diagnostic,),
        )

    filtered_ids = tuple(primitive_ids)
    if family == "mim_capacitor":
        filtered_ids, process_diagnostic = _filter_mim_primitive_ids(
            primitive_ids, context, generic_target
        )
        if process_diagnostic is not None:
            status = (
                RangeStatus.CONFLICT
                if process_diagnostic.severity is Severity.ERROR
                else RangeStatus.UNCERTAIN
            )
            return DerivedImplementationSpace(
                generic_target, generic_parameter, "DERIVED", status,
                process_diagnostic.code,
                {"type": "categorical", "options": list(primitive_ids)},
                diagnostics=(process_diagnostic,),
            )

    try:
        envelopes = _load_envelopes(technology_context)
    except (KeyError, TypeError, ValueError) as exc:
        diagnostic = _diag(
            "FINITE_GEOMETRY_BOUND_REQUIRED",
            f"Engineering geometry envelope is invalid: {exc}",
            generic_target,
        )
        return DerivedImplementationSpace(
            generic_target, generic_parameter, "DERIVED", RangeStatus.UNCERTAIN,
            diagnostic.code,
            {"type": "categorical", "options": list(filtered_ids)},
            diagnostics=(diagnostic,),
        )

    branches: list[DerivedImplementationBranch] = []
    rejected: list[RejectedDerivedBranch] = []
    pending_diagnostics: list[Diagnostic] = []
    geometry_names = (
        ("r_length", "r_width") if family == "resistor"
        else ("c_length", "c_width")
    )
    for index, primitive_id in enumerate(filtered_ids, start=1):
        primitive = catalog.find(primitive_id)
        branch_id = f"{generic_target}:derived_{index:04d}:{primitive_id}"
        if primitive is None or primitive.derived_parameterization is None:
            rejected.append(RejectedDerivedBranch(
                branch_id, primitive_id, "DERIVED_FORWARD_CONTRACT_NOT_FOUND"
            ))
            continue
        geometry_variables: list[DerivedGeometryVariable] = []
        missing_envelope: list[str] = []
        empty = False
        for parameter in geometry_names:
            domain = next(
                (item for item in primitive.numerical_domains if item.parameter_name == parameter),
                None,
            )
            if domain is None or domain.lower is None:
                rejected.append(RejectedDerivedBranch(
                    branch_id, primitive_id, "PDK_GEOMETRY_MINIMUM_REQUIRED",
                    (f"missing P2 lower bound for {parameter}",),
                ))
                empty = True
                break
            try:
                envelope = _matching_envelope(
                    envelopes, family, parameter, primitive_id
                )
            except ValueError as exc:
                diagnostic = _diag(
                    "ENGINEERING_ENVELOPE_CONFLICT", str(exc), generic_target,
                    conflict=True,
                )
                pending_diagnostics.append(diagnostic)
                empty = True
                break
            if envelope is None:
                missing_envelope.append(parameter)
                continue
            upper = envelope.upper_bound_si
            if domain.upper is not None:
                upper = min(upper, float(domain.upper))
            if upper < float(domain.lower):
                rejected.append(RejectedDerivedBranch(
                    branch_id,
                    primitive_id,
                    "ENGINEERING_ENVELOPE_EMPTY",
                    (
                        f"{parameter}: PDK lower={domain.lower} m",
                        f"engineering upper={envelope.upper_bound_si} m",
                        f"policy_id={envelope.policy_id}",
                    ),
                ))
                empty = True
                break
            geometry_variables.append(DerivedGeometryVariable(
                variable_id=f"{generic_target}.{primitive_id}.{parameter}",
                parameter=parameter,
                domain_type="continuous",
                lower=float(domain.lower),
                upper=upper,
                unit="m",
                scale="log",
                independent=True,
                implementation_of=generic_target,
                pdk_bound_evidence=_p2_evidence(primitive, parameter),
                engineering_envelope=envelope,
            ))
        if empty:
            continue
        if missing_envelope:
            pending_diagnostics.append(_diag(
                "FINITE_GEOMETRY_BOUND_REQUIRED",
                f"Missing engineering upper bound for {primitive_id}: "
                f"{', '.join(missing_envelope)}",
                generic_target,
                evidence=(f"primitive={primitive_id}",),
            ))
            continue

        fixed = _fixed_parameters(primitive)
        sample_parameters = {
            item.parameter: math.sqrt(item.lower * item.upper)
            for item in geometry_variables
        }
        sample_parameters.update({item.parameter: item.value for item in fixed})
        evaluation = evaluate_forward(primitive, sample_parameters, context)
        if evaluation.status is not ForwardEvaluationStatus.VALID:
            source_code = (
                evaluation.diagnostics[0].code
                if evaluation.diagnostics else "DERIVED_FORWARD_CONTEXT_REQUIRED"
            )
            reason = (
                source_code
                if source_code in {"MIM_PROCESS_OPTION_REQUIRED", "MIM_PROCESS_OPTION_INCOMPATIBLE"}
                else "DERIVED_FORWARD_CONTEXT_REQUIRED"
            )
            pending_diagnostics.append(_diag(
                reason,
                f"Forward sanity evaluation failed for {primitive_id}: {source_code}",
                generic_target,
                conflict=evaluation.status is ForwardEvaluationStatus.CONFLICT,
                evidence=tuple(
                    f"{item.code}: {item.message}" for item in evaluation.diagnostics
                ),
            ))
            continue
        contract = primitive.derived_parameterization
        branches.append(DerivedImplementationBranch(
            branch_id=branch_id,
            primitive_id=primitive_id,
            device_id=device_id,
            geometry_variables=tuple(geometry_variables),
            fixed_parameters=fixed,
            implementation_of=generic_target,
            forward_model={
                "type": contract.forward_model_type.value,
                "model_id": contract.forward_model_id,
                "evaluator": "stage_b.providers.gf180.evaluate_forward",
                "provenance": [dict(item) for item in contract.provenance],
            },
            derived_output={
                **dict(contract.forward_output),
                "generic_target": generic_target,
                "optimizer_dimension": False,
            },
            process_conditions=contract.process_conditions,
            derived_range_status="NOT_COMPUTED_V1",
            sanity_sample={
                "implementation_parameters": sample_parameters,
                "value": evaluation.value,
                "unit": evaluation.unit,
                "status": evaluation.status.value,
            },
            evidence=(
                f"P1-compatible primitive {primitive_id}",
                "P2 lower bounds intersected with ENGINEERING_SEARCH_POLICY upper bounds",
                f"P4A forward model {contract.forward_model_id}",
            ),
        ))

    primitive_domain = {
        "type": "categorical",
        "options": [branch.primitive_id for branch in branches],
        "source": "P1 compatibility filtered; P4A/P4B context-qualified",
    }
    if pending_diagnostics:
        # Missing context/envelopes for any still-compatible branch means the
        # categorical implementation union is incomplete; do not silently
        # drop it and claim a fully valid domain.
        conflict = any(item.severity is Severity.ERROR for item in pending_diagnostics)
        return DerivedImplementationSpace(
            generic_target, generic_parameter, "DERIVED",
            RangeStatus.CONFLICT if conflict else RangeStatus.UNCERTAIN,
            pending_diagnostics[0].code,
            primitive_domain,
            tuple(branches), tuple(rejected), tuple(pending_diagnostics),
        )
    if not branches:
        diagnostic = _diag(
            "NO_FEASIBLE_DERIVED_IMPLEMENTATION",
            "Every compatible derived primitive branch was rejected.",
            generic_target,
            conflict=True,
            evidence=tuple(f"{item.primitive_id}: {item.reason}" for item in rejected),
        )
        return DerivedImplementationSpace(
            generic_target, generic_parameter, "DERIVED", RangeStatus.CONFLICT,
            diagnostic.code,
            {"type": "categorical", "options": []},
            rejected_branches=tuple(rejected), diagnostics=(diagnostic,),
        )
    return DerivedImplementationSpace(
        generic_target, generic_parameter, "DERIVED", RangeStatus.VALID,
        "GF180_DERIVED_IMPLEMENTATION_SPACE_CONSTRUCTED",
        primitive_domain, tuple(branches), tuple(rejected),
    )

