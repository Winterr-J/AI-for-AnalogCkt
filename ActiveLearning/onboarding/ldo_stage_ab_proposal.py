"""Inspect circuit_0512's unapproved Stage A/B proposal without enabling AutoConfig.

The only new binding is a candidate-boundary expansion of one normalized M4/M5
width scale. Stage A and Stage B remain the source of physical eligibility and
admissible intervals; this module does not run a simulator or grant approval.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Mapping

import yaml

from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters
from param_extraction.stage_a import parse_pyspice_file, resolve_bindings, validate_candidates
from param_extraction.stage_a.integration.pipeline import build_stage_a_output_rows
from param_extraction.stage_b import construct_admissible_search_space
from param_extraction.stage_b.core import CircuitContext, OperatingContext, TechnologyContext
from param_extraction.stage_b.core.models import ConstraintRecord, NumericRange
from param_extraction.stage_b.providers import IdealRangeProvider

from .auto_config import (
    _build_opamp_param_template,
    _load_topology_factory,
    _model_definitions,
    _runtime_parameters,
    _topology_arguments,
    resolve_nominal_values,
)
from .errors import AutoConfigError, BindingValidationError
from .generic_adapter import GenericPySpiceBuilder
from .models import ActiveLearningCircuitConfig, RuntimeParameter


_ROOT = Path(__file__).resolve().parents[2]
_REVIEWED_PASSIVES = frozenset({"R1.resistance", "R2.resistance", "C0.capacitance"})
_SCALE_NAME = "K_W_M4_M5"
_APPROVAL_PATH = Path(__file__).resolve().parents[1] / "circuit_types/LDO/circuit_0512_stage_ab_approval.yaml"
_PROPOSAL_RELATIVE_PATH = "dataset/circuit_0512/parameters/stage_ab_ideal_proposal.yaml"
_CANDIDATE_EXPANSION_SCHEMA = "ldo_shared_width_candidate_v1"


def _same(left: float, right: float) -> bool:
    return math.isfinite(float(left)) and math.isfinite(float(right)) and math.isclose(
        float(left), float(right), rel_tol=1e-9, abs_tol=0.0
    )


class LDOSharedWidthCandidateBuilder:
    """Present 22 optimizer inputs, expand to 23 bound physical topology inputs."""

    def __init__(
        self,
        *,
        parameter_template: Mapping[str, Any],
        runtime_parameters: tuple[RuntimeParameter, ...],
        physical_builder: GenericPySpiceBuilder,
        physical_template: Mapping[str, Any],
        nominal_widths: Mapping[str, float],
    ) -> None:
        self.name = "circuit_0512"
        self._parameter_template = parameter_template
        self._runtime_parameters = runtime_parameters
        self._physical_builder = physical_builder
        self._physical_template = physical_template
        self._nominal_widths = dict(nominal_widths)

    @property
    def runtime_parameters(self) -> tuple[RuntimeParameter, ...]:
        return self._runtime_parameters

    def expand_candidate(self, params: Mapping[str, float]) -> dict[str, float]:
        if any(isinstance(value, bool) for value in params.values()):
            raise BindingValidationError("Boolean values are not LDO sizing candidates")
        result = validate_parameters(params, self._parameter_template)
        if not result["parameter_valid"]:
            raise BindingValidationError("; ".join(result["violations"]))
        scale = float(params[_SCALE_NAME])
        physical = {name: float(value) for name, value in params.items() if name != _SCALE_NAME}
        for name, nominal in self._nominal_widths.items():
            physical[name] = scale * nominal
        if len(physical) != 23:
            raise BindingValidationError("LDO coupled candidate must expand to 23 physical values")
        physical_result = validate_parameters(physical, self._physical_template)
        if not physical_result["parameter_valid"]:
            raise BindingValidationError("; ".join(physical_result["violations"]))
        return physical

    def build_circuit(
        self,
        params: Mapping[str, float],
        *,
        argument_overrides: Mapping[str, Any] | None = None,
        stimulus_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> Any:
        if argument_overrides:
            raise BindingValidationError("Unreviewed LDO argument overrides are prohibited")
        return self._physical_builder.build_circuit(
            self.expand_candidate(params), stimulus_overrides=stimulus_overrides
        )

    def validate_nominal_bindings(self) -> Any:
        return self.build_circuit({item.name: item.nominal for item in self._runtime_parameters})


@dataclass(frozen=True)
class StagedLDOParameterSpace:
    proposal: Mapping[str, Any]
    stage_a_rows: tuple[Any, ...]
    reviewed_stage_a_rows: tuple[Any, ...]
    physical_stage_b_space: Any
    optimizer_search_space: Any
    runtime_parameters: tuple[RuntimeParameter, ...]
    param_template: dict[str, Any]
    candidate_builder: LDOSharedWidthCandidateBuilder
    nominal_candidate: dict[str, float]
    admissible_scale_bounds: tuple[float, float]


@dataclass(frozen=True)
class LDOSemanticMapping:
    """Reviewed, circuit-specific LDO port identities for AutoConfig summaries."""

    ports: Mapping[str, Any]
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return {"ports": dict(self.ports), "evidence": self.evidence}


def build_staged_ldo_parameter_space(
    *, repository_root: str | Path | None = None,
    proposal_path: str | Path | None = None,
) -> StagedLDOParameterSpace:
    """Rebuild and verify the proposal; never attach it to production AutoConfig."""

    root = Path(repository_root).resolve() if repository_root else _ROOT
    dataset = root / "dataset/circuit_0512"
    topology = dataset / "topology/circuit_0512.py"
    connectivity = dataset / "topology/circuit_0512.cir"
    ideal_path = dataset / "simulation/parameter/ideal_param.yaml"
    proposal_file = Path(proposal_path) if proposal_path else dataset / "parameters/stage_ab_ideal_proposal.yaml"
    proposal = yaml.safe_load(proposal_file.read_text(encoding="utf-8"))
    if (
        proposal.get("schema_version") != "ldo_stage_ab_ideal_proposal_v2"
        or proposal.get("circuit_id") != "circuit_0512"
        or proposal.get("circuit_type") != "LDO"
        or proposal.get("technology") != "ideal"
        or proposal.get("approval_status") != "STAGE_AB_PROPOSED"
        or proposal.get("approved_by") is not None
        or proposal.get("production_autoconfig_enabled") is not False
    ):
        raise ValueError("Expected the unapproved circuit_0512 LDO proposal v2")
    for file, key in (
        (topology, "topology_python_sha256"),
        (connectivity, "original_connectivity_sha256"),
        (ideal_path, "ideal_parameter_sha256"),
    ):
        if hashlib.sha256(file.read_bytes()).hexdigest() != proposal["source_identity"][key]:
            raise ValueError(f"LDO proposal source hash mismatch: {file}")

    ir = resolve_bindings(parse_pyspice_file(topology, circuit_id="circuit_0512", circuit_type="LDO"))
    rows = build_stage_a_output_rows(ir, validity=validate_candidates(ir))
    original_eligible = {r.parameter_id for r in rows if r.optimization_eligible and r.source_kind == "device_instance"}
    stage_a = proposal["stage_a"]
    if len(rows) != 61 or sum(r.optimization_eligible for r in rows) != stage_a["raw_eligible_count"]:
        raise ValueError("LDO Stage A target universe changed")
    if original_eligible != set(stage_a["original_auto_eligible_device_targets"]):
        raise ValueError("LDO automatic Stage A eligibility changed")
    overlay = stage_a["manual_review_overlay"]
    if set(overlay) != _REVIEWED_PASSIVES:
        raise ValueError("LDO manual review overlay must contain exactly R1/R2/C0")
    for row in rows:
        if row.parameter_id in _REVIEWED_PASSIVES:
            review = overlay[row.parameter_id]
            if (
                row.binding_status != "BOUND" or row.review_status != "NEEDS_REVIEW"
                or row.optimization_eligible or review["original_status"] != "NEEDS_REVIEW"
                or review["decision"] != "INCLUDE"
                or review["provenance"] != "user_directed_topology_review"
            ):
                raise ValueError(f"Invalid LDO manual review for {row.parameter_id}")
    reviewed = tuple(replace(
        row, optimization_eligible=(row.parameter_id in original_eligible | _REVIEWED_PASSIVES)
    ) for row in rows)
    factory = _load_topology_factory(topology, "circuit_0512")
    nominals = resolve_nominal_values(
        reviewed, ideal_path, circuit_id="circuit_0512", circuit_type="LDO",
        circuit_ir=ir, topology_factory=factory,
    )
    fixed = proposal["fixed_conditions"]
    operating = {"VDD": fixed["VDD_v"], "VSS": fixed["VSS_v"],
                 "VB1": fixed["VB1_v"], "IB1": fixed["IB1_injection_a"]}
    if (operating != {"VDD": 3.3, "VSS": 0.0, "VB1": 1.2, "IB1": 2e-5}
            or fixed["temperature_c"] != 25.0
            or fixed["external_nominal_load_a"] != 1e-4):
        raise ValueError("LDO verified fixed operating conditions changed")
    space = construct_admissible_search_space(
        reviewed, circuit_ir=ir,
        circuit_context=CircuitContext("circuit_0512", "LDO", nominal_values=nominals),
        operating_context=OperatingContext(
            vdd=3.3, vss=0.0, temperature=fixed["temperature_c"], values=operating,
        ),
        technology_context=TechnologyContext("ideal"), range_provider=IdealRangeProvider(),
    )
    snapshots = proposal["stage_b"]["physical_parameters"]
    if (
        space.status.value != "VALID" or space.unresolved_targets or space.diagnostics
        or len(space.variables) != 23 or len(snapshots) != 23
        or set(snapshots) != {member for v in space.variables for member in v.members}
        or any(len(v.members) != 1 or v.constraints or v.dependent_targets for v in space.variables)
    ):
        raise ValueError("LDO reviewed physical Stage B space is not 23 independent bound targets")
    by_name = {v.variable_id: v for v in space.variables}
    for variable in space.variables:
        target = variable.members[0]
        saved = snapshots[target]
        original = next(row for row in rows if row.parameter_id == target)
        expected_status = "AUTO_ELIGIBLE" if original.optimization_eligible else "NEEDS_REVIEW"
        if (
            saved["argument"] != variable.variable_id
            or saved["device_type"] != original.device_type
            or saved["original_stage_a"] != expected_status
            or saved["unit"] != variable.unit
            or saved["range_rule"] != variable.target_ranges[0].local_reason
            or variable.range_status.value != "VALID"
            or variable.provider != "ideal_v1"
            or not _same(saved["nominal"], variable.nominal_value)
            or not _same(saved["admissible"][0], variable.range.lower)
            or not _same(saved["admissible"][1], variable.range.upper)
        ):
            raise ValueError(f"LDO Stage B snapshot mismatch: {target}")

    width4, width5 = by_name["W_M4"], by_name["W_M5"]
    k_min = max(width4.range.lower / width4.nominal_value,
                width5.range.lower / width5.nominal_value)
    k_max = min(width4.range.upper / width4.nominal_value,
                width5.range.upper / width5.nominal_value)
    coupling = proposal["coupling"]
    if (
        not (0 < k_min <= 1 <= k_max)
        or coupling["variable"] != _SCALE_NAME
        or coupling["physical_arguments"] != ["W_M4", "W_M5"]
        or coupling["physical_targets"] != ["M4.W", "M5.W"]
        or not _same(coupling["admissible_scale_bounds"][0], k_min)
        or not _same(coupling["admissible_scale_bounds"][1], k_max)
    ):
        raise ValueError("LDO M4/M5 common scale interval is invalid")

    windows = proposal["initial_optimization"]["variables"]
    if len(windows) != 22 or set(windows) != (set(by_name) - {"W_M4", "W_M5"}) | {_SCALE_NAME}:
        raise ValueError("LDO independent optimization window count must be 22")
    if proposal["initial_optimization"]["numerical_approval_status"] != "NEEDS_REVIEW":
        raise ValueError("LDO numerical windows must remain unapproved")
    physical_parameters = _runtime_parameters(space, ir, {})
    physical_by_name = {item.name: item for item in physical_parameters}
    optimized: list[RuntimeParameter] = []
    optimizer_variables: list[Any] = []
    for name, choice in windows.items():
        lower, upper = map(float, choice["window"])
        if name == _SCALE_NAME:
            if choice["targets"] != ["M4.W", "M5.W"] or choice["unit"] != "unitless":
                raise ValueError("LDO scale target mapping changed")
            nominal, a_min, a_max = 1.0, k_min, k_max
            bindings = (*physical_by_name["W_M4"].bindings, *physical_by_name["W_M5"].bindings)
            bindings = tuple(replace(item, direct_value=False) for item in bindings)
            optimized.append(RuntimeParameter(
                name=name, semantic_category="device_parameter", nominal=nominal,
                lower=lower, upper=upper, variable_type="continuous", unit="unitless",
                scale="log", transform=None, fixed_sign=None, bindings=bindings,
            ))
            optimizer_variables.append(replace(
                width4, variable_id=name, members=("M4.W", "M5.W"),
                nominal_value=1.0, unit="unitless",
                range=NumericRange(lower=lower, upper=upper, scale="log"),
                constraints=(ConstraintRecord(
                    type="NOMINAL_RATIO_PRESERVING_SCALE",
                    expression="W_M4=K*W_M4_nominal; W_M5=K*W_M5_nominal",
                    evidence=("user-directed circuit_0512 sizing strategy",),
                ),),
                target_ranges=(*width4.target_ranges, *width5.target_ranges),
                range_reason="PROPOSED_OPTIMIZATION_WINDOW_PENDING_APPROVAL",
                provider="derived_intersection_of_ideal_v1",
            ))
        else:
            source = physical_by_name[name]
            variable = by_name[name]
            if choice["target"] != variable.members[0] or choice["unit"] != variable.unit:
                raise ValueError(f"LDO optimization target changed: {name}")
            nominal, a_min, a_max = float(source.nominal), float(source.lower), float(source.upper)
            optimized.append(replace(source, lower=lower, upper=upper, scale="log"))
            optimizer_variables.append(replace(
                variable, range=NumericRange(lower=lower, upper=upper, scale="log"),
                range_reason="PROPOSED_OPTIMIZATION_WINDOW_PENDING_APPROVAL",
            ))
        if not (
            all(math.isfinite(value) for value in (lower, upper, nominal, a_min, a_max))
            and 0 < a_min <= lower < nominal < upper <= a_max
        ):
            raise ValueError(f"LDO invalid proposed optimization window: {name}")

    nominal_candidate = {item.name: float(item.nominal) for item in optimized}
    if set(nominal_candidate) != set(proposal["nominal_candidate"]) or any(
        not _same(value, proposal["nominal_candidate"][name])
        for name, value in nominal_candidate.items()
    ):
        raise ValueError("LDO proposed nominal candidate changed")

    ideal = yaml.safe_load(ideal_path.read_text(encoding="utf-8"))
    models = _model_definitions(ideal)
    _, fixed_arguments = _topology_arguments(
        factory, optimization_nominals={item.name: item.nominal for item in physical_parameters},
        all_nominals={**nominals, **operating}, output_parameter=None,
        vout_nominal=None, model_definitions=models,
    )
    rows_by_id = {row.parameter_id: row for row in rows}
    source_elements = {"VDD": "VVDD", "VB1": "VVB1", "IB1": "IIB1"}
    physical_template = _build_opamp_param_template(
        circuit_id="circuit_0512", circuit_type="LDO", ideal_payload=ideal,
        runtime_parameters=physical_parameters, fixed_arguments=fixed_arguments,
        rows_by_id=rows_by_id, source_elements=source_elements, model_definitions=models,
    )
    physical_builder = GenericPySpiceBuilder(
        name="circuit_0512", topology_factory=factory,
        parameter_template=physical_template, runtime_parameters=physical_parameters,
        fixed_arguments=fixed_arguments, model_definitions=models,
    )
    optimizer_template = _build_opamp_param_template(
        circuit_id="circuit_0512", circuit_type="LDO", ideal_payload=ideal,
        runtime_parameters=tuple(optimized), fixed_arguments=fixed_arguments,
        rows_by_id=rows_by_id, source_elements=source_elements, model_definitions=models,
    )
    optimizer_template["provenance"]["stage_ab_proposal"] = str(proposal_file)
    optimizer_template["provenance"]["numerical_approval_status"] = "NEEDS_REVIEW"
    optimizer_template["stage_b_admissible_ranges"] = {
        name: {"lower": variable.range.lower, "upper": variable.range.upper,
               "unit": variable.unit, "provider": variable.provider}
        for name, variable in by_name.items()
    }
    optimizer_template["stage_b_admissible_ranges"][_SCALE_NAME] = {
        "lower": k_min, "upper": k_max, "unit": "unitless", "provider": "derived_intersection"
    }
    for definition in optimizer_template["parameters"]:
        name = definition["name"]
        if name in windows:
            definition["range_source"] = "LDO_STAGE_AB_PROPOSAL"
            definition["optimization_range"] = {
                "lower": windows[name]["window"][0],
                "upper": windows[name]["window"][1],
                "scale": "log",
                "approval_status": "NEEDS_REVIEW",
            }
            definition["stage_b_admissible_range"] = optimizer_template[
                "stage_b_admissible_ranges"
            ][name]
    optimizer_template["constraints"].append({
        "constraint_id": "couple_M4_M5_widths",
        "type": "candidate_expansion",
        "independent": _SCALE_NAME,
        "targets": ["M4.W", "M5.W"],
        "expression": "W_M4=K*W_M4_nominal; W_M5=K*W_M5_nominal",
        "source": "user-directed circuit_0512 proposal",
    })
    builder = LDOSharedWidthCandidateBuilder(
        parameter_template=optimizer_template, runtime_parameters=tuple(optimized),
        physical_builder=physical_builder, physical_template=physical_template,
        nominal_widths={"W_M4": width4.nominal_value, "W_M5": width5.nominal_value},
    )
    builder.validate_nominal_bindings()  # Builds a circuit object only; no SPICE.
    return StagedLDOParameterSpace(
        proposal=proposal, stage_a_rows=rows, reviewed_stage_a_rows=reviewed,
        physical_stage_b_space=space,
        optimizer_search_space=replace(space, variables=tuple(optimizer_variables)),
        runtime_parameters=tuple(optimized), param_template=optimizer_template,
        candidate_builder=builder, nominal_candidate=nominal_candidate,
        admissible_scale_bounds=(k_min, k_max),
    )


def build_approved_ldo_circuit_config(
    circuit_type: str,
    circuit_id: str,
    *,
    repository_root: str | Path | None,
    runtime_provider: Any,
    approval_path: str | Path | None = None,
) -> ActiveLearningCircuitConfig:
    """Produce the normal runtime only with a separate, hash-bound user approval."""

    if (circuit_type, circuit_id) != ("LDO", "circuit_0512"):
        raise AutoConfigError(f"No reviewed LDO AutoConfig mapping for {circuit_id}")
    root = Path(repository_root).resolve() if repository_root else _ROOT
    proposal_path = root / _PROPOSAL_RELATIVE_PATH
    selected_approval = Path(approval_path) if approval_path else _APPROVAL_PATH
    if not selected_approval.is_file():
        raise AutoConfigError(
            f"{circuit_id}: reviewed Stage A/B numerical approval is missing: {selected_approval}"
        )
    try:
        approval_bytes = selected_approval.read_bytes()
        approval = yaml.safe_load(approval_bytes)
        if not isinstance(approval, Mapping):
            raise ValueError("approval record must be a mapping")
        approval_date = approval["approval_date"]
        if isinstance(approval_date, date):
            approval_date = approval_date.isoformat()
        else:
            date.fromisoformat(approval_date)
        expected_sha = hashlib.sha256(proposal_path.read_bytes()).hexdigest()
        if (
            approval.get("schema_version") != "ldo_stage_ab_approval_v1"
            or approval.get("circuit_type") != "LDO"
            or approval.get("circuit_id") != "circuit_0512"
            or approval.get("technology") != "ideal"
            or approval.get("proposal_sha256") != expected_sha
            or approval.get("numerical_bounds_approved") is not True
            or approval.get("approved_by") != "user"
            or not isinstance(approval.get("evidence"), str)
            or not approval["evidence"].strip()
        ):
            raise ValueError("approval does not match the exact LDO numerical proposal")
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        raise AutoConfigError(f"{circuit_id}: invalid numerical Stage A/B approval: {error}") from error

    try:
        staged = build_staged_ldo_parameter_space(
            repository_root=root, proposal_path=proposal_path,
        )
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        raise AutoConfigError(f"{circuit_id}: approved LDO proposal did not validate: {error}") from error
    approved_space = {
        "proposal_schema_version": staged.proposal["schema_version"],
        "window_section": "initial_optimization.variables",
        "independent_variable_count": len(staged.runtime_parameters),
        "physical_parameter_count": len(staged.physical_stage_b_space.variables),
        "ordered_variables": [item.name for item in staged.runtime_parameters],
    }
    coupling = staged.proposal["coupling"]
    approved_coupling = {
        "variable": coupling["variable"],
        "relation_type": coupling["relation_type"],
        "physical_arguments": coupling["physical_arguments"],
        "physical_targets": coupling["physical_targets"],
        "formula": coupling["formula"],
    }
    fixed_keys = (
        "VDD_v", "VSS_v", "VB1_v", "IB1_injection_a",
        "temperature_c", "external_nominal_load_a",
    )
    approved_fixed = {key: staged.proposal["fixed_conditions"][key] for key in fixed_keys}
    if (
        approval.get("proposal_path") != _PROPOSAL_RELATIVE_PATH
        or approval.get("source_identity") != staged.proposal["source_identity"]
        or approval.get("approval_scope") != "initial_ideal_22d_numerical_windows_only"
        or approval.get("parameter_space") != approved_space
        or approval.get("candidate_expansion_schema") != _CANDIDATE_EXPANSION_SCHEMA
        or approval.get("coupling") != approved_coupling
        or approval.get("fixed_conditions") != approved_fixed
    ):
        raise AutoConfigError(f"{circuit_id}: numerical Stage A/B approval metadata mismatch")
    roles_path = Path(__file__).resolve().parents[1] / "circuit_types/LDO/ldo_v1_ports.yaml"
    roles = (yaml.safe_load(roles_path.read_text(encoding="utf-8")).get("circuits") or {}).get(circuit_id)
    if not isinstance(roles, Mapping) or not isinstance(roles.get("ports"), Mapping):
        raise AutoConfigError(f"{circuit_id}: reviewed LDO ports are missing")
    ports = dict(roles["ports"])
    if (
        ports.get("main_source") != "VVDD"
        or ports.get("reference_source") != "VVB1"
        or ports.get("bias_current_sources") != ["IIB1"]
        or ports.get("vout_node") != "VOUT1"
        or roles.get("historical_fixture") != {
            "temperature_c": 25.0,
            "reference_source_dc_v": 1.2,
            "bias_source_injection_a": 2e-5,
            "nominal_external_load_a": 1e-4,
        }
    ):
        raise AutoConfigError(f"{circuit_id}: LDO port or fixed fixture review changed")
    from ActiveLearning.InitializeD0.evaluator.ldo_evaluator import LDOPorts

    LDOPorts(**ports)
    performance_template_path = runtime_provider.performance_template_path(
        Path(__file__).resolve().parents[1]
    )
    if not performance_template_path.is_file():
        raise AutoConfigError(f"LDO performance template not found: {performance_template_path}")
    fixed = staged.proposal["fixed_conditions"]
    operating = {
        "VDD": fixed["VDD_v"], "VSS": fixed["VSS_v"],
        "VB1": fixed["VB1_v"], "IB1": fixed["IB1_injection_a"],
    }
    template = staged.param_template
    template["provenance"]["stage_ab_proposal_sha256"] = expected_sha
    template["provenance"]["stage_ab_approval_path"] = str(selected_approval)
    template["provenance"]["stage_ab_approval_sha256"] = hashlib.sha256(
        approval_bytes
    ).hexdigest()
    template["provenance"]["stage_ab_approval_date"] = approval_date
    template["provenance"]["candidate_expansion_schema"] = _CANDIDATE_EXPANSION_SCHEMA
    template["provenance"]["numerical_approval_status"] = "APPROVED"
    for definition in template["parameters"]:
        if definition["name"] in staged.nominal_candidate:
            definition["range_source"] = "APPROVED_LDO_STAGE_AB_PROPOSAL"
            definition["optimization_range"]["approval_status"] = "APPROVED"
    return ActiveLearningCircuitConfig(
        circuit_id=circuit_id, circuit_type=circuit_type,
        topology_path=root / "dataset/circuit_0512/topology/circuit_0512.py",
        ideal_parameter_path=root / "dataset/circuit_0512/simulation/parameter/ideal_param.yaml",
        stage_a_rows=staged.reviewed_stage_a_rows,
        stage_b_search_space=staged.optimizer_search_space,
        runtime_parameters=staged.runtime_parameters,
        param_template=template,
        semantic_mapping=LDOSemanticMapping(ports, str(roles_path)),
        adapter=None,
        candidate_builder=staged.candidate_builder,
        runtime_provider=runtime_provider,
        operating_conditions=operating,
        testbench_config={
            "ports": ports,
            "fixed_operating_conditions": {
                **operating,
                "temperature_c": fixed["temperature_c"],
                "external_nominal_load_a": fixed["external_nominal_load_a"],
            },
        },
        performance_template_path=performance_template_path,
        auto_bound=22, unresolved=(),
    )
