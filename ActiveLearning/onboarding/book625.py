"""Explicit, unregistered Book625 nominal-evaluation configuration.

This module is deliberately outside the generic runtime-provider registry:
Profiling, D0 and AL are not enabled by this Milestone 1 selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ActiveLearning.InitializeD0.evaluator.voltage_reference_evaluator import (
    TemperatureSweepConfig,
    VoltageReferenceEvaluator,
    VoltageReferenceMeasurementConfig,
    VoltageReferencePerformanceSpec,
)
from ActiveLearning.InitializeD0.validation.voltage_reference_validator import (
    VoltageReferenceValidator,
)
from param_extraction.stage_a import parse_pyspice_file, resolve_bindings, validate_candidates
from param_extraction.stage_a.integration.pipeline import build_stage_a_output_rows
from param_extraction.stage_b import construct_admissible_search_space
from param_extraction.stage_b.core import CircuitContext, OperatingContext, TechnologyContext
from param_extraction.stage_b.providers import IdealRangeProvider

from .auto_config import (
    _build_opamp_param_template,
    _load_topology_factory,
    _load_yaml,
    _runtime_parameters,
    resolve_nominal_values,
)
from .errors import AutoConfigError, BindingValidationError
from .generic_adapter import GenericPySpiceBuilder
from .models import ActiveLearningCircuitConfig


CONFIGURATION_ID = "book625_ideal_current_core_fixed150u_v1"
S0_TARGET_PROFILE_ID = "book625_s0_1p25v_err1pct_tc100ppm_v1"
_NOMINAL = {"R0": 25_000.0, "R1": 2_250.0, "R2": 25_000.0}
_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class _ReferenceMapping:
    reference_output: str = "VOUT1"
    reference_ground: str = "0"

    def to_dict(self) -> dict[str, str]:
        return {
            "reference_output": self.reference_output,
            "reference_ground": self.reference_ground,
        }


class _Book625NominalProvider:
    """Only the configuration/evaluation interface; no generic AL registration."""

    semantic_resolver_name = "source_grounded_book625_reference_nodes"
    evaluator_name = "VoltageReferenceEvaluator"
    functional_validator_name = "VoltageReferenceValidator"
    performance_template_name = "book625_voltage_reference_v1"

    def __init__(self) -> None:
        self.target_reference_voltage_v: float | None = None
        self.target_profile_id: str | None = None

    def configure_target(self, target_v: float, target_profile_id: str) -> None:
        if target_profile_id != S0_TARGET_PROFILE_ID:
            raise AutoConfigError("Book625 requires an explicitly supported target profile")
        validated = VoltageReferencePerformanceSpec(
            target_reference_voltage_v=target_v,
        ).target_reference_voltage_v
        if (self.target_reference_voltage_v is not None
                and (self.target_reference_voltage_v != validated
                     or self.target_profile_id != target_profile_id)):
            raise AutoConfigError("Book625 target cannot change within one runtime")
        self.target_reference_voltage_v = validated
        self.target_profile_id = target_profile_id

    def create_evaluator(
        self,
        runtime: ActiveLearningCircuitConfig,
        *,
        testbench_overrides: Mapping[str, Any] | None = None,
    ) -> VoltageReferenceEvaluator:
        if testbench_overrides:
            raise AutoConfigError("Book625 V1 does not support testbench overrides")
        return VoltageReferenceEvaluator(
            name=CONFIGURATION_ID,
            candidate_builder=runtime.candidate_builder,
            measurement=VoltageReferenceMeasurementConfig(
                reference_output=runtime.semantic_mapping.reference_output,
                reference_ground=runtime.semantic_mapping.reference_ground,
                fixed_operating_conditions=runtime.operating_conditions,
                required_device_models={"NPN_IDEAL": "NPN"},
                provenance={
                    "circuit_id": runtime.circuit_id,
                    "configuration_id": CONFIGURATION_ID,
                    "builder": str(runtime.topology_path),
                    "parameter_template": str(runtime.ideal_parameter_path),
                },
            ),
            temperature=TemperatureSweepConfig(**runtime.testbench_config),
            performance_spec=VoltageReferencePerformanceSpec(
                target_reference_voltage_v=self.target_reference_voltage_v,
            ),
            parameter_template=runtime.param_template,
        )

    def create_functional_validator(
        self, runtime: ActiveLearningCircuitConfig
    ) -> VoltageReferenceValidator:
        return VoltageReferenceValidator(parameter_template=runtime.param_template)

    def evaluate_nominal(
        self,
        runtime: ActiveLearningCircuitConfig,
        *,
        target_specs: Mapping[str, Any] | None = None,
        testbench_overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if target_specs:
            raise AutoConfigError("Book625 M1 has no approved performance targets")
        x0 = {item.name: item.nominal for item in runtime.runtime_parameters}
        result = self.create_evaluator(runtime, testbench_overrides=testbench_overrides).evaluate(x0)
        validation = self.create_functional_validator(runtime).validate(x0, result)
        return {
            "circuit_id": runtime.circuit_id,
            "configuration_id": runtime.configuration_id,
            "parameters": x0,
            "evaluation": result.to_dict(),
            "validation": validation,
        }


def build_book625_config(
    *, repository_root: str | Path | None = None
) -> ActiveLearningCircuitConfig:
    root = Path(repository_root).resolve() if repository_root else _ROOT
    topology_path = root / "ActiveLearning" / "onboarding" / "circuits" / "book625_ideal_current_core.py"
    parameter_path = root / "ActiveLearning" / "onboarding" / "circuits" / "book625_ideal_current_core.yaml"
    source_path = root / "ActiveLearning" / "results" / "preflight" / "bandgap_v1" / "circuit_0489" / "book625_ideal_current_core.cir"
    for path in (topology_path, parameter_path, source_path):
        if not path.is_file():
            raise AutoConfigError(f"Book625 source/configuration not found: {path}")
    payload = _load_yaml(parameter_path)
    if (payload.get("circuit") or {}).get("configuration_id") != CONFIGURATION_ID:
        raise AutoConfigError("Book625 configuration identity mismatch")
    if (payload.get("fixed_excitation") or {}) != {
        "element": "I1", "positive_node": "0", "negative_node": "VOUT1", "dc_current_a": 0.00015
    }:
        raise AutoConfigError("Book625 fixed excitation mismatch")
    if (payload.get("reference_measurement") or {}) != {
        "reference_output": "VOUT1", "reference_ground": "0"
    }:
        raise AutoConfigError("Book625 reference measurement mismatch")
    if (payload.get("temperature_protocol") or {}) != {
        "nominal_c": 25.0, "min_c": -40.0, "max_c": 125.0, "step_c": 5.0
    }:
        raise AutoConfigError("Book625 temperature protocol mismatch")
    devices = payload.get("devices") or {}
    if {name: item.get("R_ohm") for name, item in (devices.get("R") or {}).items()} != _NOMINAL:
        raise AutoConfigError("Book625 resistor nominals mismatch")
    if {name: (item.get("model"), item.get("area"), item.get("m"))
        for name, item in (devices.get("BJT") or {}).items()} != {
            "Q0": ("NPN_IDEAL", 1.0, 1),
            "Q1": ("NPN_IDEAL", 10.0, 1),
            "Q2": ("NPN_IDEAL", 1.0, 1),
        }:
        raise AutoConfigError("Book625 BJT effective area mismatch")
    if (payload.get("models") or {}).get("npn") != {
        "name": "NPN_IDEAL", "IS": 1e-15, "BF": 100.0,
        "VAF": 100.0, "EG": 1.11, "XTI": 3.0,
    }:
        raise AutoConfigError("Book625 NPN model mismatch")
    factory = _load_topology_factory(topology_path, "circuit_0489_book625")
    circuit_ir = resolve_bindings(parse_pyspice_file(
        topology_path, circuit_id="circuit_0489", circuit_type="VoltageReference"
    ))
    rows = tuple(build_stage_a_output_rows(circuit_ir, validity=validate_candidates(circuit_ir)))
    nominal_map = resolve_nominal_values(
        rows, parameter_path, circuit_id="circuit_0489", circuit_type="VoltageReference",
        circuit_ir=circuit_ir, topology_factory=factory, stage_b_nominals=_NOMINAL,
    )
    space = construct_admissible_search_space(
        rows, circuit_ir=circuit_ir,
        circuit_context=CircuitContext("circuit_0489", "VoltageReference", nominal_values=nominal_map),
        operating_context=OperatingContext(vdd=None, vss=None, temperature=25.0, values={}),
        technology_context=TechnologyContext("ideal"),
        range_provider=IdealRangeProvider(),
    )
    variables = {item.variable_id for item in space.variables}
    if variables != set(_NOMINAL) or len(space.variables) != 3:
        raise BindingValidationError(f"Book625 requires exactly R0/R1/R2; got {sorted(variables)}")
    runtime_parameters = _runtime_parameters(space, circuit_ir, {})
    for item in runtime_parameters:
        if item.nominal != _NOMINAL[item.name] or not item.lower <= item.nominal <= item.upper:
            raise BindingValidationError(f"Book625 nominal outside Stage B range: {item.name}")
    template = _build_opamp_param_template(
        circuit_id="circuit_0489", circuit_type="VoltageReference",
        ideal_payload=payload, runtime_parameters=runtime_parameters,
        fixed_arguments={}, rows_by_id={row.parameter_id: row for row in rows},
        source_elements={}, model_definitions=(),
    )
    template["circuit"]["configuration_id"] = CONFIGURATION_ID
    template["provenance"].update({
        "source_netlist": str(source_path),
        "book625_configuration": str(parameter_path),
        "topology_builder": str(topology_path),
    })
    candidate_builder = GenericPySpiceBuilder(
        name=CONFIGURATION_ID, topology_factory=factory,
        parameter_template=template, runtime_parameters=runtime_parameters,
        fixed_arguments={},
    )
    candidate_builder.validate_nominal_bindings()
    temperature = payload["temperature_protocol"]
    TemperatureSweepConfig(**temperature)
    return ActiveLearningCircuitConfig(
        circuit_id="circuit_0489", circuit_type="VoltageReference",
        topology_path=topology_path, ideal_parameter_path=parameter_path,
        stage_a_rows=rows, stage_b_search_space=space,
        runtime_parameters=runtime_parameters, param_template=template,
        semantic_mapping=_ReferenceMapping(), adapter=None,
        candidate_builder=candidate_builder, runtime_provider=_Book625NominalProvider(),
        operating_conditions=dict(payload["fixed_excitation"]),
        testbench_config=dict(temperature),
        performance_template_path=(root / "ActiveLearning" / "circuit_types"
                                   / "VoltageReference" / "performance_template.yaml"),
        auto_bound=3, unresolved=(), configuration_id=CONFIGURATION_ID,
    )
