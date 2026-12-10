"""GF180 conditional range provider (P3 DIRECT + P4B DERIVED).

The provider consumes frozen P1 compatibility and P2 numerical facts.  It
never selects a default primitive.  P4B adds bounded implementation geometry
for derived R/C targets without changing the frozen P3 DIRECT path.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import product
from typing import Any, Iterable, Mapping

from ...core.models import (
    CircuitContext,
    Diagnostic,
    NumericRange,
    OperatingContext,
    RangeDecision,
    SearchSpace,
    SearchVariable,
    StageATargetRecord,
    TargetRangeRecord,
    TargetRangeRequest,
    TechnologyContext,
)
from ...core.types import RangeStatus, Severity
from ...providers.base import RangeProvider
from ...ranges.interval import intersect_intervals, validate_interval
from ...ranges.propagation import construct_and_propagate_ranges
from ..ideal import IdealRangeProvider
from .catalog import GF180DeviceCatalog, GF180Primitive, load_default_catalog
from .compatibility import (
    CompatibilityResult,
    CompatibilityStatus,
    GF180CompatibilityRequest,
    resolve_compatibility,
)
from .mapping import MappingType, ParameterMapping
from .numerical_domain import NumericalDomain, NumericalDomainStatus
from .derived_search_space import (
    DerivedImplementationSpace, construct_derived_implementation_space,
)


@dataclass(frozen=True)
class PrimitiveAssignment:
    device_id: str
    primitive_id: str

    def to_dict(self) -> dict[str, str]:
        return {"device_id": self.device_id, "primitive_id": self.primitive_id}


@dataclass(frozen=True)
class PrimitiveImplementationDomain:
    primitive_id: str
    parameter_domains: tuple[NumericalDomain, ...]
    conditional_constraints: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_id": self.primitive_id,
            "parameter_domains": [item.to_dict() for item in self.parameter_domains],
            "conditional_constraints": [dict(item) for item in self.conditional_constraints],
        }


@dataclass(frozen=True)
class DevicePrimitiveDomain:
    """One device's categorical primitive domain after all DIRECT variables."""

    device_id: str
    device_type: str
    status: RangeStatus
    reason: str
    options: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "device_type": self.device_type,
            "domain_type": "categorical",
            "status": self.status.value,
            "reason": self.reason,
            "options": list(self.options),
        }


@dataclass(frozen=True)
class ConditionalBranch:
    branch_id: str
    primitive_assignments: tuple[PrimitiveAssignment, ...]
    range: NumericRange
    status: RangeStatus
    reason: str
    target_ranges: tuple[TargetRangeRecord, ...] = ()
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "primitive_assignments": [item.to_dict() for item in self.primitive_assignments],
            "range": _numeric_range_dict(self.range),
            "status": self.status.value,
            "reason": self.reason,
            "target_ranges": [_target_range_dict(item) for item in self.target_ranges],
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class RejectedBranch:
    branch_id: str
    primitive_assignments: tuple[PrimitiveAssignment, ...]
    reason: str
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "primitive_assignments": [item.to_dict() for item in self.primitive_assignments],
            "reason": self.reason,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class GF180ConditionalVariable:
    variable_id: str
    generic_parameter: str
    mapping_type: str
    status: RangeStatus
    reason: str
    compatible_primitives: tuple[str, ...]
    branches: tuple[ConditionalBranch, ...] = ()
    rejected_branches: tuple[RejectedBranch, ...] = ()
    implementation_domains: tuple[PrimitiveImplementationDomain, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    derived_implementation: DerivedImplementationSpace | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "variable_id": self.variable_id,
            "generic_parameter": self.generic_parameter,
            "mapping_type": self.mapping_type,
            "status": self.status.value,
            "reason": self.reason,
            "compatible_primitives": list(self.compatible_primitives),
            "branches": [item.to_dict() for item in self.branches],
            "rejected_branches": [item.to_dict() for item in self.rejected_branches],
            "implementation_domains": [item.to_dict() for item in self.implementation_domains],
            "diagnostics": [_diagnostic_dict(item) for item in self.diagnostics],
        }
        if self.derived_implementation is not None:
            result["derived_implementation"] = self.derived_implementation.to_dict()
        return result


@dataclass(frozen=True)
class GF180ConditionalSearchSpace:
    schema_version: str
    circuit_id: str
    circuit_type: str
    technology: str
    status: RangeStatus
    device_domains: tuple[DevicePrimitiveDomain, ...]
    variables: tuple[GF180ConditionalVariable, ...]
    diagnostics: tuple[Diagnostic, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "circuit_id": self.circuit_id,
            "circuit_type": self.circuit_type,
            "technology": self.technology,
            "status": self.status.value,
            "device_domains": [item.to_dict() for item in self.device_domains],
            "variables": [item.to_dict() for item in self.variables],
            "diagnostics": [_diagnostic_dict(item) for item in self.diagnostics],
        }


class GF180RangeProvider(RangeProvider):
    """Build primitive-conditional ranges for DIRECT GF180 parameters."""

    provider_name = "gf180_direct_p3"

    def __init__(self, catalog: GF180DeviceCatalog | None = None) -> None:
        self.catalog = catalog or load_default_catalog()

    def construct_target_range(
        self,
        target: TargetRangeRequest,
        circuit_context: CircuitContext,
        operating_context: OperatingContext,
        technology_context: TechnologyContext,
    ) -> RangeDecision:
        """RangeProvider-compatible single-target path.

        Multi-primitive cases deliberately abstain here and must use
        :meth:`construct_conditional_space`.
        """

        if technology_context.technology.casefold() != self.catalog.technology.casefold():
            return self._decision(target, RangeStatus.CONFLICT, "TECHNOLOGY_MISMATCH")
        if _is_bias_target(target):
            return self._generic_bias_decision(
                target, circuit_context, operating_context, technology_context
            )
        family = target.device_type or ""
        mapping = _mapping_for_target(family, target.parameter_kind)
        if mapping is None:
            return self._decision(target, RangeStatus.UNCERTAIN, "GF180_DIRECT_MAPPING_NOT_FOUND")
        if mapping.mapping_type is MappingType.DERIVED:
            return self._decision(
                target, RangeStatus.UNCERTAIN, "DERIVED_PARAMETERIZATION_NOT_IMPLEMENTED_V1"
            )
        explicit = _explicit_primitive(target.device_id, circuit_context, technology_context)
        compatibility = self._compatibility(
            target.device_id or target.parameter_id,
            family,
            explicit,
            circuit_context,
            operating_context,
            technology_context,
        )
        if compatibility.status is not CompatibilityStatus.VALID:
            status = (
                RangeStatus.CONFLICT
                if compatibility.status is CompatibilityStatus.CONFLICT
                else RangeStatus.UNCERTAIN
            )
            return self._decision(target, status, compatibility.reason)
        if len(compatibility.compatible_primitives) != 1:
            return self._decision(
                target,
                RangeStatus.UNCERTAIN,
                "CONDITIONAL_PRIMITIVE_DOMAIN_REQUIRES_BRANCH_CONSTRUCTION",
            )
        primitive = self.catalog.find(compatibility.compatible_primitives[0].primitive_id)
        assert primitive is not None
        return self._direct_domain_decision(target, mapping, primitive)

    def construct_conditional_space(
        self,
        generic_space: SearchSpace,
        stage_a_rows: Iterable[object | Mapping[str, Any]],
        *,
        circuit_context: CircuitContext,
        operating_context: OperatingContext,
        technology_context: TechnologyContext,
    ) -> GF180ConditionalSearchSpace:
        targets = tuple(
            row if isinstance(row, StageATargetRecord) else StageATargetRecord.from_row(row)
            for row in stage_a_rows
        )
        target_by_id = {row.parameter_id: row for row in targets}
        results: list[GF180ConditionalVariable] = []
        diagnostics: list[Diagnostic] = []
        for variable in generic_space.variables:
            result = self._construct_conditional_variable(
                variable,
                target_by_id,
                circuit_context,
                operating_context,
                technology_context,
            )
            results.append(result)
            diagnostics.extend(result.diagnostics)
        device_domains = _construct_device_domains(
            targets,
            results,
            self,
            circuit_context,
            operating_context,
            technology_context,
        )
        results = list(_filter_to_device_domains(results, device_domains))
        status = _aggregate_status(
            (*[item.status for item in results], *[item.status for item in device_domains])
        )
        if generic_space.unresolved_targets:
            unresolved_conflict = any(
                item.relation_status.value == "CONFLICT"
                for item in generic_space.unresolved_targets
            )
            status = RangeStatus.CONFLICT if unresolved_conflict else (
                RangeStatus.UNCERTAIN if status is RangeStatus.VALID else status
            )
        if not results and status is RangeStatus.VALID:
            status = RangeStatus.UNCERTAIN
        has_derived = any(item.derived_implementation is not None for item in results)
        return GF180ConditionalSearchSpace(
            schema_version=(
                "gf180_conditional_search_space_p4b_v1"
                if has_derived else "gf180_conditional_search_space_p3_v1"
            ),
            circuit_id=generic_space.circuit_id,
            circuit_type=generic_space.circuit_type,
            technology=technology_context.technology,
            status=status,
            device_domains=device_domains,
            variables=tuple(results),
            diagnostics=tuple(diagnostics),
        )

    def _construct_conditional_variable(
        self,
        variable: SearchVariable,
        target_by_id: Mapping[str, StageATargetRecord],
        circuit_context: CircuitContext,
        operating_context: OperatingContext,
        technology_context: TechnologyContext,
    ) -> GF180ConditionalVariable:
        target_ids = (*variable.members, *(item.parameter_id for item in variable.dependent_targets))
        variable_targets = tuple(target_by_id[item] for item in target_ids if item in target_by_id)
        if len(variable_targets) != len(target_ids):
            return self._conditional_error(
                variable, "UNKNOWN", "MISSING_TARGET_METADATA", conflict=True
            )
        exemplar = variable_targets[0]
        generic_parameter = _generic_parameter(exemplar.parameter_kind)
        if _is_bias_record(exemplar):
            request = _target_request(exemplar, variable)
            decision = self._generic_bias_decision(
                request, circuit_context, operating_context, technology_context
            )
            branch = ConditionalBranch(
                branch_id=f"{variable.variable_id}:generic_operating",
                primitive_assignments=(),
                range=decision.range,
                status=decision.status,
                reason=decision.reason,
                evidence=decision.evidence,
            )
            return GF180ConditionalVariable(
                variable.variable_id,
                generic_parameter,
                MappingType.DIRECT_DESIGN_VARIABLE.value,
                decision.status,
                decision.reason,
                (),
                branches=(branch,) if decision.status is RangeStatus.VALID else (),
                diagnostics=decision.diagnostics,
            )

        family = exemplar.device_type or ""
        mapping = _mapping_for_target(family, exemplar.parameter_kind)
        if mapping is None:
            return self._conditional_error(
                variable, generic_parameter, "GF180_DIRECT_MAPPING_NOT_FOUND"
            )
        device_targets = _targets_by_device(variable_targets)
        compatibility_by_device: dict[str, CompatibilityResult] = {}
        for device_id, rows in device_targets.items():
            row = rows[0]
            explicit = _explicit_primitive(device_id, circuit_context, technology_context)
            result = self._compatibility(
                device_id,
                row.device_type or "",
                explicit,
                circuit_context,
                operating_context,
                technology_context,
            )
            compatibility_by_device[device_id] = result
            if result.status is not CompatibilityStatus.VALID:
                return self._conditional_error(
                    variable,
                    generic_parameter,
                    result.reason,
                    conflict=result.status is CompatibilityStatus.CONFLICT,
                    compatible=_compatible_ids(compatibility_by_device.values()),
                )

        compatible = _compatible_ids(compatibility_by_device.values())
        implementation = _implementation_metadata(compatible, self.catalog)
        if mapping.mapping_type is MappingType.DERIVED:
            if (
                technology_context.model_parameters.get("derived_search_space_policy")
                != "P4B_V1"
            ):
                return GF180ConditionalVariable(
                    variable.variable_id,
                    generic_parameter,
                    mapping.mapping_type.value,
                    RangeStatus.UNCERTAIN,
                    "DERIVED_PARAMETERIZATION_NOT_IMPLEMENTED_V1",
                    compatible,
                    implementation_domains=implementation,
                    diagnostics=(
                        Diagnostic(
                            code="DERIVED_PARAMETERIZATION_NOT_IMPLEMENTED_V1",
                            message=(
                                "Frozen P3 mode preserves primitive geometry metadata; "
                                "set derived_search_space_policy=P4B_V1 to construct "
                                "the bounded implementation space."
                            ),
                            severity=Severity.WARNING,
                            parameter_ids=tuple(sorted(target_ids)),
                        ),
                    ),
                )
            if len(device_targets) != 1 or len(variable_targets) != 1:
                return GF180ConditionalVariable(
                    variable.variable_id,
                    generic_parameter,
                    mapping.mapping_type.value,
                    RangeStatus.UNCERTAIN,
                    "DERIVED_SHARED_BINDING_NOT_IMPLEMENTED_V1",
                    compatible,
                    implementation_domains=implementation,
                    diagnostics=(
                        Diagnostic(
                            code="DERIVED_SHARED_BINDING_NOT_IMPLEMENTED_V1",
                            message=(
                                "P4B v1 does not invent a geometry-coupling policy for "
                                "one electrical target shared by multiple physical passives."
                            ),
                            severity=Severity.WARNING,
                            parameter_ids=tuple(sorted(target_ids)),
                        ),
                    ),
                )
            device_id = next(iter(device_targets))
            derived = construct_derived_implementation_space(
                generic_target=exemplar.parameter_id,
                device_id=device_id,
                device_family=family,
                primitive_ids=compatible,
                catalog=self.catalog,
                operating_context=operating_context,
                technology_context=technology_context,
            )
            derived_compatible = tuple(
                derived.primitive_domain.get("options", compatible)
            )
            return GF180ConditionalVariable(
                variable.variable_id,
                generic_parameter,
                mapping.mapping_type.value,
                derived.status,
                derived.reason,
                derived_compatible,
                implementation_domains=implementation,
                diagnostics=derived.diagnostics,
                derived_implementation=derived,
            )

        choices = [
            tuple(item.primitive_id for item in compatibility_by_device[device].compatible_primitives)
            for device in sorted(device_targets)
        ]
        combination_count = 1
        for items in choices:
            combination_count *= len(items)
        if combination_count > 256:
            return self._conditional_error(
                variable,
                generic_parameter,
                "CONDITIONAL_SHARED_BINDING_NOT_REPRESENTABLE",
                compatible=compatible,
            )

        branches: list[ConditionalBranch] = []
        rejected: list[RejectedBranch] = []
        uncertain: list[RejectedBranch] = []
        devices = tuple(sorted(device_targets))
        for index, primitive_ids in enumerate(product(*choices), start=1):
            assignments = tuple(
                PrimitiveAssignment(device, primitive)
                for device, primitive in zip(devices, primitive_ids)
            )
            branch_id = f"{variable.variable_id}:branch_{index:04d}"
            pinned = _PinnedPrimitiveRangeProvider(self.catalog, dict(zip(devices, primitive_ids)))
            propagation = construct_and_propagate_ranges(
                (variable,),
                variable_targets,
                provider=pinned,
                circuit_context=circuit_context,
                operating_context=operating_context,
                technology_context=technology_context,
            )
            branch_variable = propagation.variables[0]
            final_range = branch_variable.range
            branch_status = branch_variable.range_status
            branch_reason = branch_variable.range_reason
            generic_constraint = _generic_constraint(variable, technology_context)
            if branch_status is RangeStatus.VALID and generic_constraint is not None:
                intersection = intersect_intervals(final_range, generic_constraint)
                if intersection.status is RangeStatus.VALID:
                    final_range = intersection.range
                else:
                    branch_status = intersection.status
                    branch_reason = "PRIMITIVE_RANGE_INTERSECTION_EMPTY"
            evidence = _branch_evidence(
                variable,
                mapping,
                assignments,
                pinned,
                generic_constraint,
                final_range,
            )
            if branch_status is RangeStatus.VALID:
                branches.append(
                    ConditionalBranch(
                        branch_id,
                        assignments,
                        replace(final_range, scale="log"),
                        RangeStatus.VALID,
                        "GF180_PRIMITIVE_LOCAL_RANGE_CONSTRUCTED",
                        branch_variable.target_ranges,
                        evidence,
                    )
                )
            else:
                item = RejectedBranch(branch_id, assignments, branch_reason, evidence)
                if branch_status is RangeStatus.CONFLICT:
                    rejected.append(item)
                else:
                    uncertain.append(item)

        if uncertain:
            return GF180ConditionalVariable(
                variable.variable_id,
                generic_parameter,
                mapping.mapping_type.value,
                RangeStatus.UNCERTAIN,
                uncertain[0].reason,
                compatible,
                tuple(branches),
                tuple((*rejected, *uncertain)),
                diagnostics=(
                    Diagnostic(
                        code=uncertain[0].reason,
                        message="At least one compatible primitive branch lacks a complete direct numerical domain.",
                        severity=Severity.WARNING,
                        parameter_ids=tuple(sorted(target_ids)),
                    ),
                ),
            )
        if not branches:
            return GF180ConditionalVariable(
                variable.variable_id,
                generic_parameter,
                mapping.mapping_type.value,
                RangeStatus.CONFLICT,
                "NO_FEASIBLE_GF180_PRIMITIVE_RANGE",
                compatible,
                rejected_branches=tuple(rejected),
                diagnostics=(
                    Diagnostic(
                        code="NO_FEASIBLE_GF180_PRIMITIVE_RANGE",
                        message="Every compatible primitive branch has an empty numerical intersection.",
                        severity=Severity.ERROR,
                        parameter_ids=tuple(sorted(target_ids)),
                    ),
                ),
            )
        return GF180ConditionalVariable(
            variable.variable_id,
            generic_parameter,
            mapping.mapping_type.value,
            RangeStatus.VALID,
            "GF180_CONDITIONAL_DIRECT_DOMAIN_CONSTRUCTED",
            compatible,
            tuple(branches),
            tuple(rejected),
        )

    def _compatibility(
        self,
        device_id: str,
        device_type: str,
        explicit: str | None,
        circuit_context: CircuitContext,
        operating_context: OperatingContext,
        technology_context: TechnologyContext,
    ) -> CompatibilityResult:
        requirements = technology_context.model_parameters.get("device_requirements", {})
        return resolve_compatibility(
            GF180CompatibilityRequest(
                generic_device_id=device_id,
                generic_device_type=device_type,
                technology=technology_context.technology,
                vdd=operating_context.vdd,
                vss=operating_context.vss,
                explicit_primitive=explicit,
                explicit_requirements=dict(requirements.get(device_id, {})),
                metadata=circuit_context.metadata,
            ),
            self.catalog,
        )

    def _direct_domain_decision(
        self,
        target: TargetRangeRequest,
        mapping: ParameterMapping,
        primitive: GF180Primitive,
    ) -> RangeDecision:
        pdk_name = mapping.pdk_parameter
        numerical = next(
            (item for item in primitive.numerical_domains if item.parameter_name == pdk_name),
            None,
        )
        if numerical is None:
            return self._decision(target, RangeStatus.UNCERTAIN, "GF180_DIRECT_DOMAIN_NOT_FOUND")
        if numerical.status is not NumericalDomainStatus.EXTRACTED:
            status = (
                RangeStatus.CONFLICT
                if numerical.status is NumericalDomainStatus.CONFLICT
                else RangeStatus.UNCERTAIN
            )
            reason = (
                "GF180_NUMERICAL_DOMAIN_SOURCE_CONFLICT"
                if status is RangeStatus.CONFLICT
                else f"GF180_DIRECT_DOMAIN_{numerical.status.value}"
            )
            return self._decision(target, status, reason)
        assert numerical.lower is not None and numerical.upper is not None
        return RangeDecision(
            range=NumericRange(numerical.lower, numerical.upper, scale="log"),
            status=RangeStatus.VALID,
            reason="GF180_P2_EXTRACTED_DIRECT_DOMAIN",
            provider=self.provider_name,
            evidence=tuple(
                dict.fromkeys(
                    (
                        f"generic target {target.parameter_id}",
                        f"mapping {mapping.generic_parameter} -> {pdk_name} ({mapping.mapping_type.value})",
                        f"primitive {primitive.primitive_id}",
                        *(f"P2 {item.evidence_kind.value}: {item.source_path}#{item.locator}" for item in numerical.evidence),
                        "optimizer transform: log (Stage B sizing convention, not a PDK rule)",
                    )
                )
            ),
        )

    def _generic_bias_decision(
        self,
        target: TargetRangeRequest,
        circuit_context: CircuitContext,
        operating_context: OperatingContext,
        technology_context: TechnologyContext,
    ) -> RangeDecision:
        common = IdealRangeProvider().construct_target_range(
            target,
            circuit_context,
            operating_context,
            TechnologyContext("ideal"),
        )
        reason = common.reason.replace("IDEAL_", "GENERIC_")
        return replace(
            common,
            reason=reason,
            provider="generic_operating_v1",
            evidence=tuple(
                dict.fromkeys(
                    (
                        "range source: GENERIC/OPERATING",
                        "not GF180_PDK_GEOMETRY",
                        *common.evidence,
                    )
                )
            ),
        )

    def _decision(
        self,
        target: TargetRangeRequest,
        status: RangeStatus,
        reason: str,
    ) -> RangeDecision:
        return RangeDecision(
            status=status,
            reason=reason,
            provider=self.provider_name,
            diagnostics=(
                Diagnostic(
                    code=reason,
                    message=f"GF180 P3 range construction: {reason}.",
                    severity=Severity.ERROR if status is RangeStatus.CONFLICT else Severity.WARNING,
                    parameter_ids=(target.parameter_id,),
                ),
            ),
        )

    def _conditional_error(
        self,
        variable: SearchVariable,
        generic_parameter: str,
        reason: str,
        *,
        conflict: bool = False,
        compatible: tuple[str, ...] = (),
    ) -> GF180ConditionalVariable:
        status = RangeStatus.CONFLICT if conflict else RangeStatus.UNCERTAIN
        return GF180ConditionalVariable(
            variable.variable_id,
            generic_parameter,
            "UNKNOWN",
            status,
            reason,
            compatible,
            diagnostics=(
                Diagnostic(
                    code=reason,
                    message=f"GF180 P3 conditional construction: {reason}.",
                    severity=Severity.ERROR if conflict else Severity.WARNING,
                    parameter_ids=tuple((*variable.members, *(x.parameter_id for x in variable.dependent_targets))),
                ),
            ),
        )


class _PinnedPrimitiveRangeProvider(RangeProvider):
    """Adapter that lets frozen relation propagation run inside one branch."""

    provider_name = "gf180_direct_p3_branch"

    def __init__(self, catalog: GF180DeviceCatalog, assignments: Mapping[str, str]) -> None:
        self.catalog = catalog
        self.assignments = dict(assignments)
        self._outer = GF180RangeProvider(catalog)

    def construct_target_range(
        self,
        target: TargetRangeRequest,
        circuit_context: CircuitContext,
        operating_context: OperatingContext,
        technology_context: TechnologyContext,
    ) -> RangeDecision:
        if target.device_id is None or target.device_id not in self.assignments:
            return self._outer._decision(target, RangeStatus.UNCERTAIN, "MISSING_BRANCH_PRIMITIVE_ASSIGNMENT")
        primitive = self.catalog.find(self.assignments[target.device_id])
        if primitive is None:
            return self._outer._decision(target, RangeStatus.CONFLICT, "EXPLICIT_GF180_PRIMITIVE_NOT_FOUND")
        mapping = _mapping_for_target(target.device_type or "", target.parameter_kind)
        if mapping is None or mapping.mapping_type is not MappingType.DIRECT:
            return self._outer._decision(target, RangeStatus.UNCERTAIN, "GF180_DIRECT_MAPPING_NOT_FOUND")
        return self._outer._direct_domain_decision(target, mapping, primitive)


def _mapping_for_target(device_type: str, parameter_kind: str) -> ParameterMapping | None:
    family = device_type.strip().lower()
    aliases = {
        "nmos4": "nmos", "nfet": "nmos", "pmos4": "pmos", "pfet": "pmos",
        "res": "resistor", "r": "resistor", "capacitor": "mim_capacitor",
        "cap": "mim_capacitor", "c": "mim_capacitor",
    }
    family = aliases.get(family, family)
    generic = _generic_parameter(parameter_kind)
    from .mapping import mappings_for_family

    return next(
        (item for item in mappings_for_family(family) if item.generic_parameter == generic),
        None,
    )


def _generic_parameter(parameter_kind: str) -> str:
    kind = parameter_kind.strip().lower()
    if kind in {"width", "w"}:
        return "W"
    if kind in {"length", "l"}:
        return "L"
    if kind in {"resistance", "resistor", "r"}:
        return "R"
    if kind in {"capacitance", "capacitor", "c"}:
        return "C"
    if kind in {"voltage", "bias_voltage"}:
        return "V"
    if kind in {"current", "bias_current"}:
        return "I"
    return parameter_kind


def _is_bias_record(target: StageATargetRecord) -> bool:
    return target.semantic_category == "bias_parameter" and _generic_parameter(target.parameter_kind) in {"V", "I"}


def _is_bias_target(target: TargetRangeRequest) -> bool:
    return target.semantic_category == "bias_parameter" and _generic_parameter(target.parameter_kind) in {"V", "I"}


def _target_request(target: StageATargetRecord, variable: SearchVariable) -> TargetRangeRequest:
    return TargetRangeRequest(
        target.parameter_id,
        target.parameter_name,
        target.device_id,
        target.device_type,
        target.parameter_kind,
        target.semantic_category,
        variable.domain_type,
        variable.unit,
        variable.nominal_value,
    )


def _explicit_primitive(
    device_id: str | None,
    circuit_context: CircuitContext,
    technology_context: TechnologyContext,
) -> str | None:
    if device_id is None:
        return None
    explicit = technology_context.model_parameters.get("explicit_primitives", {})
    if device_id in explicit:
        return str(explicit[device_id])
    fallback = circuit_context.metadata.get("explicit_primitives", {})
    return str(fallback[device_id]) if device_id in fallback else None


def _targets_by_device(
    targets: Iterable[StageATargetRecord],
) -> dict[str, tuple[StageATargetRecord, ...]]:
    grouped: dict[str, list[StageATargetRecord]] = {}
    for target in targets:
        key = target.device_id or target.parameter_id
        grouped.setdefault(key, []).append(target)
    return {key: tuple(value) for key, value in grouped.items()}


def _compatible_ids(results: Iterable[CompatibilityResult]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            item.primitive_id
            for result in results
            for item in result.compatible_primitives
        )
    )


def _implementation_metadata(
    primitive_ids: Iterable[str], catalog: GF180DeviceCatalog
) -> tuple[PrimitiveImplementationDomain, ...]:
    result: list[PrimitiveImplementationDomain] = []
    for primitive_id in primitive_ids:
        primitive = catalog.find(primitive_id)
        if primitive is None:
            continue
        result.append(
            PrimitiveImplementationDomain(
                primitive.primitive_id,
                primitive.numerical_domains,
                tuple(item.to_dict() for item in primitive.conditional_constraints),
            )
        )
    return tuple(result)


def _construct_device_domains(
    targets: tuple[StageATargetRecord, ...],
    variables: list[GF180ConditionalVariable],
    provider: GF180RangeProvider,
    circuit_context: CircuitContext,
    operating_context: OperatingContext,
    technology_context: TechnologyContext,
) -> tuple[DevicePrimitiveDomain, ...]:
    """Intersect feasible primitive choices across every DIRECT variable."""

    selected = (
        item for item in targets
        if item.optimization_eligible and not _is_bias_record(item)
    )
    rows_by_device = _targets_by_device(selected)
    domains: list[DevicePrimitiveDomain] = []
    for device_id, rows in sorted(rows_by_device.items()):
        explicit = _explicit_primitive(device_id, circuit_context, technology_context)
        compatibility = provider._compatibility(
            device_id,
            rows[0].device_type or "",
            explicit,
            circuit_context,
            operating_context,
            technology_context,
        )
        if compatibility.status is CompatibilityStatus.CONFLICT:
            domains.append(DevicePrimitiveDomain(
                device_id, rows[0].device_type or "", RangeStatus.CONFLICT,
                compatibility.reason, (),
            ))
            continue
        if compatibility.status is not CompatibilityStatus.VALID:
            domains.append(DevicePrimitiveDomain(
                device_id, rows[0].device_type or "", RangeStatus.UNCERTAIN,
                compatibility.reason, (),
            ))
            continue
        options = {
            item.primitive_id for item in compatibility.compatible_primitives
        }
        unresolved_reason: str | None = None
        for variable in variables:
            if (
                variable.mapping_type == MappingType.DERIVED.value
                and variable.derived_implementation is not None
            ):
                derived = variable.derived_implementation
                owner = next(
                    (
                        row.device_id or row.parameter_id
                        for row in rows
                        if row.parameter_id == derived.generic_target
                    ),
                    None,
                )
                if owner != device_id:
                    continue
                feasible = {
                    branch.primitive_id for branch in derived.branches
                }
                if derived.status is RangeStatus.UNCERTAIN:
                    unresolved_reason = derived.reason
                elif derived.status is RangeStatus.CONFLICT:
                    options.clear()
                else:
                    options.intersection_update(feasible)
                continue
            if variable.mapping_type != MappingType.DIRECT.value:
                continue
            mentions_device = any(
                assignment.device_id == device_id
                for branch in (*variable.branches, *variable.rejected_branches)
                for assignment in branch.primitive_assignments
            )
            if not mentions_device:
                continue
            feasible = {
                assignment.primitive_id
                for branch in variable.branches
                for assignment in branch.primitive_assignments
                if assignment.device_id == device_id
            }
            if variable.status is RangeStatus.UNCERTAIN:
                unresolved_reason = variable.reason
            else:
                options.intersection_update(feasible)
        if unresolved_reason is not None:
            domains.append(DevicePrimitiveDomain(
                device_id, rows[0].device_type or "", RangeStatus.UNCERTAIN,
                unresolved_reason, tuple(sorted(options)),
            ))
        elif not options:
            domains.append(DevicePrimitiveDomain(
                device_id, rows[0].device_type or "", RangeStatus.CONFLICT,
                "NO_FEASIBLE_GF180_PRIMITIVE_RANGE", (),
            ))
        else:
            domains.append(DevicePrimitiveDomain(
                device_id, rows[0].device_type or "", RangeStatus.VALID,
                "GF180_COMPATIBLE_CATEGORICAL_DOMAIN_CONSTRUCTED",
                tuple(sorted(options)),
            ))
    return tuple(domains)


def _filter_to_device_domains(
    variables: Iterable[GF180ConditionalVariable],
    domains: tuple[DevicePrimitiveDomain, ...],
) -> tuple[GF180ConditionalVariable, ...]:
    """Keep variable branches consistent with the device-level categories."""

    allowed = {item.device_id: set(item.options) for item in domains}
    output: list[GF180ConditionalVariable] = []
    for variable in variables:
        if variable.mapping_type != MappingType.DIRECT.value or not variable.branches:
            output.append(variable)
            continue
        retained: list[ConditionalBranch] = []
        rejected = list(variable.rejected_branches)
        for branch in variable.branches:
            if all(
                assignment.primitive_id in allowed.get(
                    assignment.device_id, {assignment.primitive_id}
                )
                for assignment in branch.primitive_assignments
            ):
                retained.append(branch)
            else:
                rejected.append(RejectedBranch(
                    branch.branch_id,
                    branch.primitive_assignments,
                    "DEVICE_OPTION_REJECTED_BY_OTHER_DIRECT_VARIABLE",
                    branch.evidence,
                ))
        if retained:
            compatible = tuple(dict.fromkeys(
                assignment.primitive_id
                for branch in retained
                for assignment in branch.primitive_assignments
            ))
            output.append(replace(
                variable,
                compatible_primitives=compatible,
                branches=tuple(retained),
                rejected_branches=tuple(rejected),
            ))
        else:
            diagnostic = Diagnostic(
                code="NO_FEASIBLE_GF180_PRIMITIVE_RANGE",
                message="No variable branch is consistent with the device-level categorical domain.",
                severity=Severity.ERROR,
            )
            output.append(replace(
                variable,
                status=RangeStatus.CONFLICT,
                reason="NO_FEASIBLE_GF180_PRIMITIVE_RANGE",
                compatible_primitives=(),
                branches=(),
                rejected_branches=tuple(rejected),
                diagnostics=tuple((*variable.diagnostics, diagnostic)),
            ))
    return tuple(output)


def _generic_constraint(
    variable: SearchVariable,
    technology_context: TechnologyContext,
) -> NumericRange | None:
    rows = technology_context.model_parameters.get("generic_ranges", {})
    raw = rows.get(variable.variable_id)
    if raw is None and variable.range.lower is not None and variable.range.upper is not None:
        return variable.range
    if raw is None:
        return None
    if isinstance(raw, NumericRange):
        value = raw
    else:
        value = NumericRange(
            lower=raw.get("lower"), upper=raw.get("upper"),
            scale=raw.get("scale"), transform=raw.get("transform"),
            fixed_sign=raw.get("fixed_sign"),
        )
    checked = validate_interval(value)
    return checked.range if checked.status is RangeStatus.VALID else value


def _branch_evidence(
    variable: SearchVariable,
    mapping: ParameterMapping,
    assignments: tuple[PrimitiveAssignment, ...],
    pinned: _PinnedPrimitiveRangeProvider,
    generic_constraint: NumericRange | None,
    final_range: NumericRange,
) -> tuple[str, ...]:
    rows = [
        f"generic variable: {variable.variable_id}",
        f"mapping: {mapping.generic_parameter} -> {mapping.pdk_parameter} ({mapping.mapping_type.value})",
    ]
    for assignment in assignments:
        primitive = pinned.catalog.find(assignment.primitive_id)
        numerical = next(
            item for item in primitive.numerical_domains
            if item.parameter_name == mapping.pdk_parameter
        )
        rows.append(f"{assignment.device_id} -> {assignment.primitive_id}")
        rows.extend(
            f"P2 {item.evidence_kind.value}: {item.source_path}#{item.locator}"
            for item in numerical.evidence
        )
    if generic_constraint is not None:
        rows.append(
            f"generic/topology intersection: [{generic_constraint.lower}, {generic_constraint.upper}]"
        )
    rows.append(f"final branch range: [{final_range.lower}, {final_range.upper}]")
    rows.append("optimizer transform: log (not a PDK rule)")
    return tuple(dict.fromkeys(rows))


def _aggregate_status(statuses: Iterable[RangeStatus]) -> RangeStatus:
    values = tuple(statuses)
    if RangeStatus.CONFLICT in values:
        return RangeStatus.CONFLICT
    if RangeStatus.UNCERTAIN in values:
        return RangeStatus.UNCERTAIN
    return RangeStatus.VALID


def _numeric_range_dict(value: NumericRange) -> dict[str, Any]:
    return {
        "lower": value.lower,
        "upper": value.upper,
        "scale": value.scale,
        "transform": value.transform,
        "fixed_sign": value.fixed_sign,
    }


def _diagnostic_dict(value: Diagnostic) -> dict[str, Any]:
    return {
        "code": value.code,
        "message": value.message,
        "severity": value.severity.value,
        "parameter_ids": list(value.parameter_ids),
        "evidence": list(value.evidence),
    }


def _target_range_dict(value: TargetRangeRecord) -> dict[str, Any]:
    data = asdict(value)
    data["local_range"] = _numeric_range_dict(value.local_range)
    data["mapped_to_root"] = _numeric_range_dict(value.mapped_to_root)
    data["local_status"] = value.local_status.value
    data["mapping_status"] = value.mapping_status.value
    data["evidence"] = list(value.evidence)
    data["diagnostics"] = [_diagnostic_dict(item) for item in value.diagnostics]
    return data
