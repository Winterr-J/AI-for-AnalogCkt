"""Reviewed active 0365 and passive 0363 Mixer bindings for shared D0/AL."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml

from ActiveLearning.InitializeD0.validation import check_meets_spec, validate_parameters
from ActiveLearning.InitializeD0.evaluator.mixer_native import assert_source_topology
from ActiveLearning.InitializeD0.evaluator.mixer_passive_0363 import (
    NOMINAL_PARAMS as PASSIVE_NOMINAL, PARAM_BOUNDS as PASSIVE_BOUNDS,
    PRODUCTION_CONFIG as PASSIVE_CONFIG, assert_source_topology as assert_passive_source,
)
from .errors import AutoConfigError
from .models import ActiveLearningCircuitConfig, RuntimeBinding, RuntimeParameter


ROOT = Path(__file__).resolve().parents[2]
NOMINAL = ROOT / "ActiveLearning/experiments/Mixer/circuit_0365/nominal_regression_v1.json"
FORMAL = ROOT / "ActiveLearning/experiments/Mixer/circuit_0365/active_learning_config.yaml"
PASSIVE_FORMAL = ROOT / "ActiveLearning/experiments/Mixer/circuit_0363/active_learning_config.yaml"
PASSIVE_PERFORMANCE = ROOT / "ActiveLearning/experiments/Mixer/circuit_0363/performance_template.yaml"
NAMES = ("W_M2", "L_M2", "W_M3", "L_M3", "W_M0", "L_M0", "R1", "R0")
TARGETS = {
    "conversion_voltage_gain_db": (">=", 12.0, "dB"),
    "rf_isolation_db": (">=", 25.0, "dB"),
    "lo_isolation_db": (">=", 1.0, "dB"),
    "dc_power_w": ("<=", 7.5e-4, "W"),
}
PASSIVE_TARGETS = {
    "conversion_voltage_gain_db": (">=", -4.0, "dB"),
    "rf_isolation_db": (">=", 50.0, "dB"),
    "lo_isolation_db": (">=", 90.0, "dB"),
}


@dataclass(frozen=True)
class MixerSemanticMapping:
    circuit_id: str = "circuit_0365"
    mode: str = "active"

    def to_dict(self) -> dict[str, Any]:
        if self.mode == "passive":
            return {"circuit_id": self.circuit_id, "mode": "passive",
                    "rf_input": "VRF1-VRF2", "rf_inputs": ["VRF1", "VRF2"],
                    "lo_inputs": ["VLO1", "VLO2"],
                    "if_outputs": ["VOUT1", "VOUT2"], "if_clamp": False}
        return {"circuit_id": self.circuit_id, "mode": self.mode,
                "rf_input": "VRF1", "lo_inputs": ["VLO1", "VLO2"],
                "if_outputs": ["VIF1", "VIF2"], "if_clamp": False}


class MixerProductionEvaluator:
    """Bind each parameter vector to one immutable physical attempt directory."""

    def __init__(self, config: Mapping[str, Any], output_root: str | Path):
        specs = config.get("targets")
        passive = (config.get("circuit_id"), config.get("mixer_mode")) == (
            "circuit_0363", "passive")
        required = PASSIVE_TARGETS if passive else TARGETS
        if not isinstance(specs, Mapping) or set(specs) != set(required):
            raise AutoConfigError("Mixer evaluator requires its frozen target binding")
        if passive and any((specs[name].get("operator"), specs[name].get("value"),
                            specs[name].get("unit")) != required[name]
                           for name in required):
            raise AutoConfigError("0363 Mixer production target values are not frozen")
        self.config = dict(config)
        # The already-validated MixerEvaluator V1 uses target_* keys, while
        # shared AL/D0 uses metric-name target_specs. Translate only at this
        # adapter boundary; neither metric definitions nor evaluator change.
        self.config["targets"] = {
            "target_gain_db": specs["conversion_voltage_gain_db"]["value"],
            "target_rf_isolation_db": specs["rf_isolation_db"]["value"],
            "target_lo_isolation_db": specs["lo_isolation_db"]["value"],
        }
        if not passive:
            self.config["targets"]["target_power_w"] = specs["dc_power_w"]["value"]
        self.passive = passive
        self.output_root = Path(output_root)

    def evaluate(self, params: Mapping[str, Any]) -> dict[str, Any]:
        from ActiveLearning.InitializeD0.evaluator.mixer_evaluator import MixerEvaluator

        identity = hashlib.sha256(json.dumps(
            dict(params), sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode("utf-8")).hexdigest()[:20]
        if self.passive:
            from ActiveLearning.InitializeD0.evaluator.mixer_passive_0363 import (
                run_native_0363_production,
            )
            return MixerEvaluator(
                self.config, backend=run_native_0363_production,
                output_root=self.output_root / f"p_{identity}"
            ).evaluate(params)
        return MixerEvaluator(self.config, output_root=self.output_root / f"p_{identity}").evaluate(params)


class MixerFunctionalValidator:
    """Keep physical functionality separate from the frozen four-way spec."""

    def __init__(self, parameter_template: Mapping[str, Any]):
        self.parameter_template = parameter_template
        self.passive = parameter_template["circuit"]["circuit_id"] == "circuit_0363"

    def validate(self, params: Mapping[str, Any], evaluation: Mapping[str, Any], *,
                 target_specs: Mapping[str, Any] | None = None) -> dict[str, Any]:
        required = PASSIVE_TARGETS if self.passive else TARGETS
        if target_specs is None or set(target_specs) != set(required):
            raise ValueError("Mixer production requires its complete frozen targets")
        for name, (operator, threshold, unit) in required.items():
            spec = target_specs[name]
            if (spec.get("operator"), spec.get("value"), spec.get("unit")) != (
                    operator, threshold, unit):
                raise ValueError(f"Mixer frozen target mismatch: {name}")
        parameter_check = validate_parameters(params, self.parameter_template)
        parameter = parameter_check["parameter_valid"] is True and evaluation.get("parameter_valid") is True
        simulation = parameter and evaluation.get("simulation_valid") is True
        measurement = simulation and evaluation.get("measurement_valid") is True
        functional = measurement and evaluation.get("functional_valid") is True
        metrics = dict(evaluation.get("metrics") or {})
        if not set(required).issubset(metrics):
            raise ValueError("Mixer evaluator omitted a required metric")
        if self.passive:
            checks = {}
            for name, (_, threshold, _) in required.items():
                value = metrics[name]
                bound = metrics.get(f"{name.removesuffix('_db')}_is_lower_bound") is True
                checks[name] = ("UNRESOLVED" if value is None or
                                (bound and value < threshold) else
                                "PASS" if value >= threshold else "FAIL")
            meets = (False if not functional or "FAIL" in checks.values() else
                     None if "UNRESOLVED" in checks.values() else True)
        else:
            numeric = check_meets_spec(metrics, target_specs)["meets_spec"] is True
            meets = bool(functional and numeric)
            checks = {name: ("UNRESOLVED" if metrics[name] is None else
                     "PASS" if check_meets_spec({name: metrics[name]}, {name: target_specs[name]})["meets_spec"] is True
                     else "FAIL") for name in TARGETS}
        if evaluation.get("meets_spec") not in (None, meets):
            raise ValueError("Mixer evaluator/validator spec verdict mismatch")
        diagnostics = dict(evaluation.get("diagnostics") or {})
        diagnostics.update({"analysis_count": dict(evaluation.get("analysis_count") or {}),
                            "analysis_timings_s": dict(evaluation.get("analysis_timings_s") or {}),
                            "simulation_cost": dict(evaluation.get("simulation_cost") or {}),
                            "target_specs": dict(target_specs)})
        return {"metrics": metrics, "functional_metrics": {}, "functional_checks": {},
                "failure_reasons": list(parameter_check["violations"]) + list(evaluation.get("failure_reasons") or []),
                "diagnostics": diagnostics, "spec_checks": checks,
                "status": {"parameter_valid": parameter, "simulation_valid": simulation,
                           "measurement_valid": measurement, "functional_valid": functional,
                           "functional_status": "valid" if functional else "invalid",
                           "functional_feasible": functional, "meets_spec": meets}}


def build_mixer_circuit_config(circuit_type: str, circuit_id: str, *,
                               repository_root: str | Path | None,
                               runtime_provider: Any) -> ActiveLearningCircuitConfig:
    if (circuit_type, circuit_id) == ("Mixer", "circuit_0363"):
        return _build_passive_0363_config(repository_root, runtime_provider)
    if (circuit_type, circuit_id) != ("Mixer", "circuit_0365") or (
            repository_root is not None and Path(repository_root).resolve() != ROOT.resolve()):
        raise AutoConfigError("Mixer production binding is reviewed only for circuit_0365 in this repository")
    base = ROOT / "dataset/circuit_0365"
    stage_a_path = base / "parameters/tunable_parameters.yaml"
    stage_b_path = base / "parameters/ideal_design_space.yaml"
    ideal_path = base / "simulation/parameter/ideal_param.yaml"
    topology_path = base / "topology/circuit_0365.cir"
    with stage_a_path.open(encoding="utf-8") as stream:
        stage_a = yaml.safe_load(stream)
    with stage_b_path.open(encoding="utf-8") as stream:
        stage_b = yaml.safe_load(stream)
    nominal_config = json.loads(NOMINAL.read_text(encoding="utf-8"))
    if (stage_a.get("circuit_id"), stage_b.get("circuit_id"), nominal_config.get("circuit_id")) != (
            circuit_id, circuit_id, circuit_id) or nominal_config.get("mixer_mode") != "active" or nominal_config.get("targets") is not None:
        raise AutoConfigError("Mixer source/nominal identity mismatch")
    if set(nominal_config["nominal_params"]) != set(NAMES):
        raise AutoConfigError("Mixer approved parameter identity mismatch")
    source_hash = assert_source_topology()
    parameters = []
    runtime_parameters = []
    for name in NAMES:
        device, field = (name.split("_", 1)[1], name[0]) if name.startswith(("W_", "L_")) else (name, "R")
        declaration = stage_a["device_parameters"][device]["tunable_parameters"][field]
        entry = stage_b["device_design_space"][device]["parameters"][field]
        if declaration.get("optimizable") is not True or entry.get("data_type") != "continuous":
            raise AutoConfigError(f"Mixer approved variable unavailable: {name}")
        factor = 1e-6 if entry.get("unit") == "um" else 1.0
        lower, upper = float(entry["minimum"]) * factor, float(entry["maximum"]) * factor
        nominal = float(nominal_config["nominal_params"][name])
        expected = ((.22e-6, 100e-6) if field == "W" else
                    (.28e-6, 50e-6) if field == "L" else (1.0, 1e9))
        if not (math.isclose(lower, expected[0], rel_tol=1e-12)
                and math.isclose(upper, expected[1], rel_tol=1e-12)
                and lower <= nominal <= upper):
            raise AutoConfigError(f"Mixer Stage B/evaluator range drift: {name}")
        unit = "m" if field in {"W", "L"} else "Ohm"
        binding = RuntimeBinding(f"{device}.{field}", device, field, name,
                                 device, "device_instance", True)
        parameters.append({"name": name, "parameter_id": f"{device}.{field}",
                           "device_instance": device, "parameter_kind": field,
                           "nominal_value": nominal, "unit": unit,
                           "variable_type": "continuous", "optimization_eligible": True,
                           "admissible_range": {"lower": lower, "upper": upper,
                                                "scale": entry.get("scale")},
                           "discrete_options": []})
        runtime_parameters.append(RuntimeParameter(
            name, "device_parameter", nominal, lower, upper, "continuous",
            unit, entry.get("scale"), None, None, (binding,)))
    template = {"schema_version": "parameter_template_v1",
                "circuit": {"circuit_id": circuit_id, "circuit_type": circuit_type,
                            "mixer_mode": "active", "simulation_environment": "ideal"},
                "parameters": parameters,
                "optimization_space": {"variables": list(NAMES),
                                       "effective_dimension_after_binding": len(NAMES)},
                "bindings": [], "constraints": [],
                "provenance": {"stage_a": str(stage_a_path), "stage_b": str(stage_b_path),
                               "source_topology_sha256": source_hash,
                               "nominal_fixture_sha256": hashlib.sha256(NOMINAL.read_bytes()).hexdigest()}}
    performance = runtime_provider.performance_template_path(ROOT / "ActiveLearning")
    if not performance.is_file() or not topology_path.is_file() or not ideal_path.is_file():
        raise AutoConfigError("Mixer source or performance template is missing")
    testbench = {key: value for key, value in nominal_config.items()
                 if key not in {"nominal_params", "canary_reference", "provenance_note"}}
    testbench.update({"physical_analyses_per_candidate_max": {"tran": 1},
                      "automatic_retries": 0})
    return ActiveLearningCircuitConfig(
        circuit_id=circuit_id, circuit_type=circuit_type,
        topology_path=topology_path, ideal_parameter_path=ideal_path,
        stage_a_rows=tuple(stage_a["device_parameters"].items()),
        stage_b_search_space=stage_b, runtime_parameters=tuple(runtime_parameters),
        param_template=template, semantic_mapping=MixerSemanticMapping(), adapter=None,
        candidate_builder=None, runtime_provider=runtime_provider,
        operating_conditions={"rf_frequency_hz": 100e6, "lo_frequency_hz": 110e6,
                              "if_frequency_hz": 10e6, "fixed_fixture": str(NOMINAL)},
        testbench_config=testbench, performance_template_path=performance,
        auto_bound=len(NAMES), unresolved=(), configuration_id="mixer_0365_active_formal_al_v1")


def _build_passive_0363_config(repository_root: str | Path | None,
                               runtime_provider: Any) -> ActiveLearningCircuitConfig:
    if repository_root is not None and Path(repository_root).resolve() != ROOT.resolve():
        raise AutoConfigError("0363 Mixer binding requires this reviewed repository")
    base = ROOT / "dataset/circuit_0363"
    stage_a_path = base / "parameters/tunable_parameters.yaml"
    stage_b_path = base / "parameters/ideal_design_space.yaml"
    ideal_path = base / "simulation/parameter/ideal_param.yaml"
    topology_path = base / "topology/circuit_0363.py"
    with stage_a_path.open(encoding="utf-8") as stream:
        stage_a = yaml.safe_load(stream)
    with stage_b_path.open(encoding="utf-8") as stream:
        stage_b = yaml.safe_load(stream)
    if ((stage_a.get("circuit_id"), stage_b.get("circuit_id")) !=
            ("circuit_0363", "circuit_0363")):
        raise AutoConfigError("0363 Mixer Stage A/B identity mismatch")
    source_hash = assert_passive_source()
    parameters = []
    runtime_parameters = []
    for name, nominal in PASSIVE_NOMINAL.items():
        device, field = (name.split("_", 1)[1], name[0]) if name.startswith(("W_", "L_")) else (name, "R")
        declaration = stage_a["device_parameters"][device]["tunable_parameters"][field]
        entry = stage_b["device_design_space"][device]["parameters"][field]
        factor = 1e-6 if entry.get("unit") == "um" else 1.0
        lower, upper = float(entry["minimum"]) * factor, float(entry["maximum"]) * factor
        approved = PASSIVE_BOUNDS[name]
        if (declaration.get("optimizable") is not True or entry.get("data_type") != "continuous"
                or not math.isclose(lower, approved[0], rel_tol=1e-12)
                or not math.isclose(upper, approved[1], rel_tol=1e-12)
                or not lower <= nominal <= upper):
            raise AutoConfigError(f"0363 approved Stage B parameter drift: {name}")
        unit = "m" if field in {"W", "L"} else "Ohm"
        binding = RuntimeBinding(f"{device}.{field}", device, field, name,
                                 device, "device_instance", True)
        parameters.append({"name": name, "parameter_id": f"{device}.{field}",
                           "device_instance": device, "parameter_kind": field,
                           "nominal_value": nominal, "unit": unit,
                           "variable_type": "continuous", "optimization_eligible": True,
                           "admissible_range": {"lower": lower, "upper": upper,
                                                "scale": entry.get("scale")},
                           "discrete_options": []})
        runtime_parameters.append(RuntimeParameter(
            name, "device_parameter", nominal, lower, upper, "continuous",
            unit, entry.get("scale"), None, None, (binding,)))
    template = {"schema_version": "parameter_template_v1",
                "circuit": {"circuit_id": "circuit_0363", "circuit_type": "Mixer",
                            "mixer_mode": "passive", "simulation_environment": "ideal"},
                "parameters": parameters,
                "optimization_space": {"variables": list(PASSIVE_NOMINAL),
                                       "effective_dimension_after_binding": len(PASSIVE_NOMINAL)},
                "bindings": [], "constraints": [],
                "provenance": {"stage_a": str(stage_a_path), "stage_b": str(stage_b_path),
                               "source_topology_sha256": source_hash,
                               "nominal_fixture_sha256": hashlib.sha256(
                                   json.dumps(PASSIVE_CONFIG, sort_keys=True).encode()).hexdigest()}}
    if not topology_path.is_file() or not ideal_path.is_file() or not PASSIVE_PERFORMANCE.is_file():
        raise AutoConfigError("0363 Mixer source or passive performance template is missing")
    testbench = {**PASSIVE_CONFIG, "physical_analyses_per_candidate_max": {"tran": 1}}
    return ActiveLearningCircuitConfig(
        circuit_id="circuit_0363", circuit_type="Mixer",
        topology_path=topology_path, ideal_parameter_path=ideal_path,
        stage_a_rows=tuple(stage_a["device_parameters"].items()),
        stage_b_search_space=stage_b, runtime_parameters=tuple(runtime_parameters),
        param_template=template,
        semantic_mapping=MixerSemanticMapping("circuit_0363", "passive"),
        adapter=None, candidate_builder=None, runtime_provider=runtime_provider,
        operating_conditions={"rf_frequency_hz": 100e6, "lo_frequency_hz": 110e6,
                              "if_frequency_hz": 10e6, "fixed_fixture": "0363_passive_canary_v1"},
        testbench_config=testbench, performance_template_path=PASSIVE_PERFORMANCE,
        auto_bound=len(PASSIVE_NOMINAL), unresolved=(),
        configuration_id="mixer_0363_passive_formal_al_v1")


def validate_mixer_experiment(config: Mapping[str, Any], config_path: Path,
                              runtime: ActiveLearningCircuitConfig | None = None) -> None:
    if (config.get("circuit_info") or {}).get("circuit_id") == "circuit_0363":
        _validate_passive_0363_experiment(config, config_path, runtime)
        return
    if config_path.resolve() != FORMAL.resolve():
        raise AutoConfigError("Mixer production requires its frozen 0365 experiment config")
    specs = config.get("target_specs")
    if not isinstance(specs, Mapping) or set(specs) != set(TARGETS):
        raise AutoConfigError("Mixer frozen four-metric target identity mismatch")
    for name, (op, value, unit) in TARGETS.items():
        if not isinstance(specs[name], Mapping) or (
                specs[name].get("operator"), specs[name].get("value"), specs[name].get("unit")) != (op, value, unit):
            raise AutoConfigError(f"Mixer frozen target mismatch: {name}")
    info = config.get("circuit_info") or {}
    if (info.get("circuit_type"), info.get("circuit_id"), info.get("mode")) != (
            "Mixer", "circuit_0365", "active") or info.get("formal_target_specs") != specs:
        raise AutoConfigError("Mixer compact prompt target or mode identity mismatch")
    data = config.get("data") or {}
    settings = config.get("active_learning") or {}
    if (config.get("configuration_id") != "mixer_0365_active_formal_al_v1"
            or config.get("target_status") != "frozen_for_al"
            or config.get("performance_target_selected") is not True
            or data.get("d0_mode") != "independent"
            or data.get("d0_path_relative_to") != "config"
            or data.get("d0_path") != "d0/formal_d0_v3_seed42.jsonl"
            or data.get("initialize_if_missing") is not True
            or data.get("sampling_mode") != "v3"
            or (data.get("n_samples"), data.get("n_local"), data.get("n_global"), data.get("seed")) != (20, 10, 9, 42)
            or data.get("local_factor") != 1.25
            or data.get("initial_anchor", {}).get("source") != "nominal"
            or data.get("initial_anchor", {}).get("params") != json.loads(NOMINAL.read_text(encoding="utf-8"))["nominal_params"]
            or settings.get("max_iterations") != 5
            or settings.get("stop_on_meets_spec") is not True
            or settings.get("prediction_prompt_version") != "generic_compact_v1"
            or settings.get("acquisition_mode") != "conservative_feasibility"
            or settings.get("context_k") != 5
            or settings.get("committee_size") != 5
            or settings.get("retrieval_k") != 3
            or settings.get("data_expansion_seed") != 42
            or (config.get("circuit_info") or {}).get("prompt_version") != "generic_compact_v1"
            or (config.get("data_expansion") or {}).get("mode") != "v1"
            or (config.get("output") or {}).get("runs_root") != "ActiveLearning/runs/mixer_0365_formal_al_v1"
            or (config.get("target_provenance") or {}).get("profiling_samples_imported_as_history") is not False):
        raise AutoConfigError("Mixer formal D0/AL configuration is not frozen V1")
    if runtime is not None:
        if (runtime.circuit_type, runtime.circuit_id) != ("Mixer", "circuit_0365"):
            raise AutoConfigError("Mixer runtime identity mismatch")
        runtime.testbench_config["targets"] = dict(specs)


def _validate_passive_0363_experiment(config: Mapping[str, Any], config_path: Path,
                                      runtime: ActiveLearningCircuitConfig | None) -> None:
    if config_path.resolve() != PASSIVE_FORMAL.resolve():
        raise AutoConfigError("0363 Mixer production requires its sole frozen experiment config")
    specs = config.get("target_specs")
    if not isinstance(specs, Mapping) or set(specs) != set(PASSIVE_TARGETS):
        raise AutoConfigError("0363 Mixer requires exactly three passive targets")
    for name, (operator, threshold, unit) in PASSIVE_TARGETS.items():
        spec = specs[name]
        if not isinstance(spec, Mapping) or (
                spec.get("operator"), spec.get("value"), spec.get("unit")) != (
                operator, threshold, unit):
            raise AutoConfigError(f"0363 Mixer frozen target mismatch: {name}")
    info = config.get("circuit_info") or {}
    if (info.get("circuit_type"), info.get("circuit_id"), info.get("mode")) != (
            "Mixer", "circuit_0363", "passive") or info.get("formal_target_specs") != specs:
        raise AutoConfigError("0363 Mixer prompt target or mode mismatch")
    if info.get("operating_summary") != {
            "rf_frequency_hz": 100e6, "lo_frequency_hz": 110e6,
            "expected_if_frequency_hz": 10e6,
            "fixture": "frozen_passive_canary_v1"}:
        raise AutoConfigError("0363 Mixer prompt fixture summary mismatch")
    data = config.get("data") or {}
    settings = config.get("active_learning") or {}
    if (config.get("configuration_id") != "mixer_0363_passive_formal_al_v1"
            or config.get("target_status") != "frozen_for_al"
            or config.get("performance_target_selected") is not True
            or data.get("d0_mode") != "independent"
            or data.get("d0_path_relative_to") != "config"
            or data.get("d0_path") != "d0/formal_d0_v3_seed43.jsonl"
            or data.get("initialize_if_missing") is not True
            or data.get("sampling_mode") != "v3"
            or (data.get("n_samples"), data.get("n_local"), data.get("n_global"), data.get("seed")) != (20, 10, 9, 43)
            or data.get("local_factor") != 1.25
            or data.get("initial_anchor", {}).get("source") != "nominal"
            or data.get("initial_anchor", {}).get("params") != PASSIVE_NOMINAL
            or settings.get("max_iterations") != 5
            or settings.get("stop_on_meets_spec") is not True
            or settings.get("prediction_prompt_version") != "generic_compact_v1"
            or settings.get("acquisition_mode") != "conservative_feasibility"
            or settings.get("context_k") != 5
            or settings.get("committee_size") != 5
            or settings.get("retrieval_k") != 3
            or settings.get("data_expansion_seed") != 43
            or info.get("prompt_version") != "generic_compact_v1"
            or (config.get("data_expansion") or {}).get("mode") != "v1"
            or (config.get("output") or {}).get("runs_root") != "ActiveLearning/runs/mixer_0363_formal_al_v1"
            or (config.get("target_provenance") or {}).get("profiling_samples_imported_as_history") is not False):
        raise AutoConfigError("0363 Mixer formal D0/AL configuration is not frozen V1")
    if runtime is not None:
        if (runtime.circuit_type, runtime.circuit_id, runtime.configuration_id) != (
                "Mixer", "circuit_0363", "mixer_0363_passive_formal_al_v1"):
            raise AutoConfigError("0363 Mixer runtime identity mismatch")
        runtime.testbench_config["targets"] = dict(specs)
