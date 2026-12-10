"""Opt-in, non-registered runtime preparation for corrected LDO circuit_2381.

Building a runtime constructs circuit objects for identity checks; it never
creates a simulator. The unresolved S0 current limit keeps execution disabled.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import yaml

from ActiveLearning.diagnostics import ldo_2381_parameter_domain as base
from ActiveLearning.diagnostics import ldo_2381_s0_scout_preparation as scout
from ActiveLearning.onboarding.auto_config import (
    _build_opamp_param_template, _model_definitions, _runtime_parameters,
    _topology_arguments,
)
from ActiveLearning.onboarding.errors import BindingValidationError
from ActiveLearning.onboarding.generic_adapter import GenericPySpiceBuilder
from ActiveLearning.onboarding.ldo_stage_ab_proposal import LDOSemanticMapping
from ActiveLearning.onboarding.models import ActiveLearningCircuitConfig
from ActiveLearning.onboarding.runtime_provider import resolve_runtime_provider


CONFIGURATION_ID = "LDO_2381_CORRECTED_FOUR_CONSTRAINT_S0_V1_REVIEW"
LOCAL_DOMAIN_SHA256 = "ee1970ae8b781bfa6b08b3b948ed569cb67e878369ad0fda90ba292d76c65efa"


def _verify_sources() -> None:
    base.verify_base(topology_variant=base.VARIANT, topology_path=base.CORRECTED_PY)
    if scout._sha(scout.DOMAIN) != LOCAL_DOMAIN_SHA256:
        raise ValueError("corrected local-domain hash mismatch")


class Corrected2381CandidateBuilder:
    """Validate the exact simulator-facing topology before every evaluator call."""

    def __init__(self, physical: GenericPySpiceBuilder, nominal: Mapping[str, float]):
        self.name = "circuit_2381"
        self._physical = physical
        self._nominal = dict(nominal)
        self.runtime_parameters = physical.runtime_parameters
        self._baseline = scout._device_snapshot(physical.build_circuit(self._nominal))
        expected = scout.construct_candidate(self._nominal)["expanded_circuit_sha256"]
        if scout._digest(self._baseline) != expected:
            raise BindingValidationError("corrected baseline does not match scout-qualified topology")

    def build_circuit(self, params: Mapping[str, float], *, argument_overrides=None,
                      stimulus_overrides=None) -> Any:
        if argument_overrides or stimulus_overrides:
            raise BindingValidationError("unreviewed corrected-topology overrides are prohibited")
        _verify_sources()
        vector = scout.validate_vector(params)
        circuit = self._physical.build_circuit(vector)
        observed = scout._device_snapshot(circuit)
        expected = {name: dict(item) for name, item in self._baseline.items()}
        for name in ("M1", "M3", "M4"):
            expected[name]["width_m"] = vector[f"W_{name}"]
        if observed != expected:
            raise BindingValidationError("simulator-facing corrected topology or fixed context changed")
        return circuit

    def validate_nominal_bindings(self) -> Any:
        return self.build_circuit(self._nominal)


def build_review_runtime(*, topology_variant: str,
                         repository_root: str | Path | None = None) -> ActiveLearningCircuitConfig:
    """Build an AL-shaped runtime without registering or authorizing D0/AL."""
    if topology_variant != base.VARIANT:
        raise ValueError("explicit engineering_reconstructed_topology variant is required")
    root = Path(repository_root).resolve() if repository_root else base.ROOT
    if root != base.ROOT.resolve():
        raise ValueError("corrected runtime must use its verified repository checkout")
    _verify_sources()
    scout.load_local_domain()
    ir, factory, rows, stage_b, nominals = base.stage_ab_snapshot()
    selected = {item.variable_id: item for item in stage_b.variables
                if item.variable_id in base.SELECTED}
    if set(selected) != set(base.SELECTED):
        raise ValueError("Stage B lost a corrected width binding")
    local_variables = tuple(replace(selected[name], range=replace(
        selected[name].range, lower=scout.WINDOWS[name][0],
        upper=scout.WINDOWS[name][2])) for name in scout.WINDOWS)
    extracted = _runtime_parameters(SimpleNamespace(variables=local_variables), ir, {})
    runtime_parameters = tuple(replace(item, bindings=tuple(replace(
        binding, element_name=base.SELECTED[item.name][1],
        instance=base.SELECTED[item.name][1],
    ) for binding in item.bindings)) for item in extracted)
    nominal = {item.name: float(item.nominal) for item in runtime_parameters}
    ideal = yaml.safe_load(base.IDEAL.read_text(encoding="utf-8"))
    models = _model_definitions(ideal)
    _, fixed = _topology_arguments(
        factory, optimization_nominals=nominal,
        all_nominals={**nominals, **base.FIXED_SOURCES},
        output_parameter=None, vout_nominal=None, model_definitions=models,
    )
    template = _build_opamp_param_template(
        circuit_id="circuit_2381", circuit_type="LDO", ideal_payload=ideal,
        runtime_parameters=runtime_parameters, fixed_arguments=fixed,
        rows_by_id={row.parameter_id: row for row in rows},
        source_elements={name: "V" + name for name in base.FIXED_SOURCES},
        model_definitions=models,
    )
    template["circuit"]["topology_variant"] = base.VARIANT
    template["provenance"].update({
        "corrected_cir_sha256": base.EXPECTED[base.CORRECTED_CIR],
        "corrected_py_sha256": base.EXPECTED[base.CORRECTED_PY],
        "local_domain_sha256": LOCAL_DOMAIN_SHA256,
        "numerical_approval_status": "LOCAL_DOMAIN_OFFLINE_QUALIFIED_REVIEW_ONLY",
        "production_frozen": False,
    })
    for definition in template["parameters"]:
        name = definition["name"]
        if name in scout.WINDOWS:
            # Stage B's decimal conversion can be one binary ULP below the
            # approved nominal. D0 checks nominal anchors for exact equality.
            definition["nominal_value"] = scout.WINDOWS[name][1]
            definition["range_source"] = "LDO_2381_QUALIFIED_LOCAL_DOMAIN_V1"
            definition["optimization_range"] = {
                "lower": scout.WINDOWS[name][0],
                "upper": scout.WINDOWS[name][2],
                "scale": "log",
                "approval_status": "OFFLINE_QUALIFIED_REVIEW_ONLY",
            }
            definition["stage_b_admissible_range"] = {
                "lower": selected[name].range.lower,
                "upper": selected[name].range.upper,
                "scale": selected[name].range.scale,
                "provider": selected[name].provider,
            }
    physical = GenericPySpiceBuilder(
        name="circuit_2381", topology_factory=factory,
        parameter_template=template, runtime_parameters=runtime_parameters,
        fixed_arguments=fixed, model_definitions=models,
    )
    builder = Corrected2381CandidateBuilder(physical, nominal)
    ports = {
        "main_source": "VVDD", "vin_node": "VDD", "vout_node": "VOUT1",
        "load_node": "VOUT1", "auxiliary_sources": ["VVB1", "VVB2", "VVB3",
                                                     "VVB4", "VVB5", "VVB6"],
        "reference_source": "VVREF1", "feedback_node": "net20",
        "pass_device": "M1", "pass_gate_node": "net12",
    }
    from ActiveLearning.InitializeD0.evaluator.ldo_evaluator import LDOPorts
    LDOPorts(**ports)
    measurement = {
        "target_output_voltage_v": 2.4, "nominal_vin_v": 2.8,
        "nominal_load_a": 0.0, "line_vin_range_v": [2.7, 2.9],
        "load_range_a": [0.0, 0.0005], "temperature_c": 25.0,
        "max_op_analyses": 4, "max_ac_analyses": 1,
        "max_elapsed_seconds": 180.0,
    }
    return ActiveLearningCircuitConfig(
        circuit_id="circuit_2381", circuit_type="LDO",
        topology_path=base.CORRECTED_PY, ideal_parameter_path=base.IDEAL,
        stage_a_rows=tuple(rows),
        stage_b_search_space=replace(stage_b, variables=local_variables),
        runtime_parameters=runtime_parameters, param_template=template,
        semantic_mapping=LDOSemanticMapping(ports, str(base.CORRECTED_PY)),
        adapter=None, candidate_builder=builder,
        runtime_provider=resolve_runtime_provider("LDO"),
        operating_conditions={**base.FIXED_SOURCES, "R0": 10000.0, "R1": 10000.0},
        testbench_config={"ports": ports, "measurement": measurement,
                          "topology_variant": base.VARIANT,
                          "source_sha256": {
                              "corrected_cir": base.EXPECTED[base.CORRECTED_CIR],
                              "corrected_py": base.EXPECTED[base.CORRECTED_PY],
                              "local_domain": LOCAL_DOMAIN_SHA256,
                          },
                          "production_registered": False,
                          "execution_authorized": False},
        performance_template_path=root / "ActiveLearning/circuit_types/LDO/performance_template.yaml",
        auto_bound=3, unresolved=(), configuration_id=CONFIGURATION_ID,
    )
