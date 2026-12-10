"""Read-only reviewed oscillator measurement binding and D0/AL result adapter.

This is intentionally not an execution authorization or a physical backend.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import replace
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Mapping

from ActiveLearning.InitializeD0.evaluator.oscillator_evaluator import (
    METRIC_NAMES, RING_METRIC_NAMES, OscillatorMeasurementConfig,
)
from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "ActiveLearning/circuit_types/Oscillator/measurement_configs_v1.json"


def load_oscillator_measurement(circuit_id: str) -> OscillatorMeasurementConfig:
    """Bind one reviewed fixture and topology-specific probes without running SPICE."""
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if registry.get("schema") != "oscillator_measurement_configs_v1":
        raise ValueError("unrecognized Oscillator measurement registry")
    try:
        entry = registry["circuits"][circuit_id]
    except KeyError as error:
        raise ValueError(f"Oscillator circuit not reviewed: {circuit_id}") from error
    path = (ROOT / entry["fixture_path"]).resolve(strict=True)
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Oscillator fixture escaped repository")
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["fixture_sha256"]:
        raise ValueError("Oscillator reviewed fixture hash mismatch")
    config = OscillatorMeasurementConfig.from_canary_fixture(
        path, output_nodes=tuple(entry["output_nodes"]),
        phase_nodes=tuple(entry["phase_nodes"]), feedback_node=entry["feedback_node"],
    )
    variant_name = entry.get("fixture_variant_path")
    if variant_name is not None:
        variant_path = (ROOT / variant_name).resolve(strict=True)
        if not variant_path.is_relative_to(ROOT.resolve()):
            raise ValueError("Oscillator fixture variant escaped repository")
        variant_bytes = variant_path.read_bytes()
        variant_hash = hashlib.sha256(variant_bytes).hexdigest()
        if variant_hash != entry.get("fixture_variant_sha256"):
            raise ValueError("Oscillator reviewed fixture variant hash mismatch")
        variant = json.loads(variant_bytes)
        if (variant.get("schema") != entry.get("fixture_variant_schema")
                or variant.get("base_fixture_sha256") != config.fixture_sha256):
            raise ValueError("Oscillator fixture variant/base identity mismatch")
        bias_current = variant.get("ib1_a")
        if (isinstance(bias_current, bool) or not isinstance(bias_current, (int, float))
                or not math.isfinite(bias_current)):
            raise ValueError("invalid Oscillator fixture variant bias current")
        config = replace(
            config,
            bias_conditions={**config.bias_conditions, "bias_current_a": float(bias_current)},
            fixture_sha256=variant_hash,
            fixture_provenance={**config.fixture_provenance,
                "reviewed_variant": {
                    "kind": "diagnostic_assumption",
                    "base_fixture_sha256": variant["base_fixture_sha256"],
                    "variant_fixture_sha256": variant_hash,
                    "changed_assumption": variant.get("changed_assumption"),
                    "rationale": variant.get("rationale"),
                }},
        )
    if config.circuit_id != circuit_id or config.mode != entry["mode"]:
        raise ValueError("Oscillator mode/circuit registry mismatch")
    fixture = json.loads(path.read_text(encoding="utf-8"))
    source = ROOT / "dataset" / circuit_id / "topology" / f"{circuit_id}.cir"
    builder = source.with_suffix(".py")
    ideal = ROOT / "dataset" / circuit_id / "simulation/parameter/ideal_param.yaml"
    for asset, key in ((source, "source_sha256"), (builder, "builder_sha256"),
                       (ideal, "ideal_parameters_sha256")):
        if not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest() != fixture.get(key):
            raise ValueError(f"Oscillator reviewed asset identity mismatch: {key}")
    source_nodes = set()
    for line in source.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\S+\s+\(([^)]*)\)", line)
        if match:
            source_nodes.update(node.casefold() for node in match.group(1).split())
    required = (*config.output_nodes, *config.phase_nodes)
    if config.feedback_node:
        required += (config.feedback_node,)
    missing = [node for node in required if node.casefold() not in source_nodes]
    if missing:
        raise ValueError(f"Oscillator required node absent from reviewed topology: {missing}")
    return config


def select_oscillator_measurement_window(runtime: Any, mode: str) -> None:
    """Explicitly bind the reviewed 0970 V2 analysis policy before backend creation.

    Future AL configuration validation must call this only for an approved V2
    experiment; constructing a normal runtime continues to select V1.
    """
    from .errors import AutoConfigError
    from .oscillator_parameters import OscillatorCandidateSchema

    if mode != "fixed_v2" or runtime.circuit_type != "Oscillator" or runtime.circuit_id != "circuit_0970":
        raise AutoConfigError("fixed_v2 is only approved for explicit 0970 selection")
    schema = runtime.candidate_builder
    if (not isinstance(schema, OscillatorCandidateSchema)
            or schema.circuit_id != "circuit_0970"
            or schema.measurement.measurement_window_mode != "fixed_v1"
            or schema.measurement.steady_start_s != 5e-7
            or schema.measurement.expected_end_s != 1e-6
            or runtime.testbench_config.get("_oscillator_backend") is not None):
        raise AutoConfigError("0970 V2 measurement binding must precede physical backend creation")
    from .oscillator_0970_fixed_v2 import bind_fixed_v2_config

    schema.measurement = bind_fixed_v2_config(schema.measurement)
    runtime.testbench_config["measurement_window_mode"] = "fixed_v2"
    runtime.testbench_config["measurement_window_start_s"] = 2e-7
    runtime.testbench_config["measurement_window_end_s"] = 1e-6


class OscillatorFunctionalValidator:
    """Translate the evaluator result to the existing structured D0/AL schema."""

    def __init__(self, mode: str):
        if mode not in ("lc_differential", "lc_single_ended", "ring"):
            raise ValueError("unsupported oscillator mode")
        self.metric_names = RING_METRIC_NAMES if mode == "ring" else METRIC_NAMES

    def validate(self, params: Mapping[str, Any], evaluation: Any, *,
                 target_specs: Mapping[str, Any] | None = None) -> dict[str, Any]:
        del params
        result = evaluation.to_dict() if hasattr(evaluation, "to_dict") else dict(evaluation)
        metrics = dict(result.get("metrics") or {})
        if set(metrics) != set(self.metric_names):
            raise ValueError("Oscillator metric identity mismatch")
        if target_specs and set(target_specs) - set(self.metric_names):
            raise ValueError("unsupported Oscillator target metric")
        parameter = result.get("parameter_valid") is True
        simulation = result.get("simulation_valid") is True
        measurement = result.get("measurement_valid") is True and parameter and simulation
        functional = result.get("functional_valid") is True and measurement
        meets = None if not target_specs else bool(
            functional and check_meets_spec(metrics, target_specs)["meets_spec"]
        )
        return {
            "metrics": metrics,
            "status": {
                "parameter_valid": parameter,
                "simulation_valid": simulation,
                "measurement_valid": measurement,
                "functional_valid": functional,
                "functional_status": "valid" if functional else "invalid",
                "spec_evaluated": bool(target_specs),
                "meets_spec": meets,
            },
            "functional_metrics": {},
            "functional_checks": {},
            "failure_reasons": list(result.get("failure_reasons") or []),
            "diagnostics": dict(result.get("diagnostics") or {}),
        }


__all__ = ["load_oscillator_measurement", "OscillatorFunctionalValidator"]


@dataclass(frozen=True)
class OscillatorSemanticMapping:
    mode: str
    output_nodes: tuple[str, ...]
    feedback_node: str | None
    phase_nodes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "output_nodes": list(self.output_nodes),
                "feedback_node": self.feedback_node, "phase_nodes": list(self.phase_nodes)}


def build_oscillator_circuit_config(circuit_type: str, circuit_id: str, *,
                                    repository_root: str | Path | None,
                                    runtime_provider: Any) -> Any:
    """Bind a reviewed V1 vector into the existing structured D0/AL runtime."""
    from .errors import AutoConfigError
    from .models import ActiveLearningCircuitConfig, RuntimeBinding, RuntimeParameter
    from .oscillator_parameters import OscillatorCandidateSchema

    if circuit_type != "Oscillator":
        raise AutoConfigError("Oscillator provider circuit type mismatch")
    root = Path(repository_root).resolve(strict=True) if repository_root else ROOT
    schema = OscillatorCandidateSchema(circuit_id, root)
    measurement = schema.measurement
    runtime_parameters = tuple(
        RuntimeParameter(name=item.name, semantic_category="oscillator_primitive_value",
                         nominal=item.nominal, lower=item.lower, upper=item.upper,
                         variable_type="continuous", unit=item.unit, scale="log",
                         transform=None, fixed_sign=None,
                         bindings=(RuntimeBinding(parameter_id=item.name,
                                                  instance=item.element, field=item.field,
                                                  pyspice_attribute=item.name,
                                                  element_name=item.element,
                                                  source_kind="reviewed_primitive",
                                                  direct_value=True),))
        for item in schema.variables
    )
    template_path = runtime_provider.performance_template_path(ROOT / "ActiveLearning")
    if not template_path.is_file():
        raise AutoConfigError("Oscillator performance template missing")
    testbench = {
        "oscillator_mode": measurement.mode,
        "fixture_sha256": measurement.fixture_sha256,
        "candidate_schema_sha256": schema.schema_sha256,
        "required_output_nodes": list(measurement.output_nodes),
        "frequency_target_hz": None,
        "_oscillator_backend": None,
    }
    return ActiveLearningCircuitConfig(
        circuit_id=circuit_id, circuit_type=circuit_type,
        topology_path=root / "dataset" / circuit_id / "topology" / f"{circuit_id}.py",
        ideal_parameter_path=root / "dataset" / circuit_id / "simulation/parameter/ideal_param.yaml",
        stage_a_rows=(), stage_b_search_space=None,
        runtime_parameters=runtime_parameters, param_template=schema.parameter_template,
        semantic_mapping=OscillatorSemanticMapping(measurement.mode, measurement.output_nodes,
                                                   measurement.feedback_node, measurement.phase_nodes),
        adapter=None, candidate_builder=schema, runtime_provider=runtime_provider,
        operating_conditions={"VDD": measurement.vdd_v, "VSS": measurement.vss_v,
                              **dict(measurement.bias_conditions)},
        testbench_config=testbench, performance_template_path=template_path,
        auto_bound=len(runtime_parameters), unresolved=(),
    )


__all__ += ["OscillatorSemanticMapping", "build_oscillator_circuit_config"]
