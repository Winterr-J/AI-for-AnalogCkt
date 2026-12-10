"""Reviewed, circuit_0269-only SCAmplifier Stage B runtime binding."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

from ActiveLearning.InitializeD0.evaluator.sc_amplifier_backend import (
    load_canary_fixture, parameter_bindings,
)
from ActiveLearning.InitializeD0.evaluator.sc_amplifier_evaluator import (
    SCAmplifierMeasurementConfig,
)
from .errors import AutoConfigError
from .models import ActiveLearningCircuitConfig, RuntimeBinding, RuntimeParameter


_MEASUREMENT_SHA256 = "be789812d6ee40b2d99086e184f5c0538309991a4ccc2e18487a4e79981fa45c"
_D0_SHA256 = "c5838473384a091c26f22576a63c3c3f5020167c8f6ef520c3a82be2f5fd5760"
_SPECS = {"gain_error": {"operator": "<=", "value": 0.05},
          "output_headroom_v": {"operator": ">=", "value": 0.20}}
_M4C2_PROPOSALS = {"gain_0p75": 0.75, "gain_0p80": 0.80, "gain_1p35": 1.35}


def frozen_d0_plan_sha256(runtime: ActiveLearningCircuitConfig) -> str:
    from ActiveLearning.InitializeD0.sampling.initial_sampler import (
        generate_v3_physical_local_global_samples,
    )

    template = runtime.param_template
    nominal = {item["name"]: item["nominal_value"] for item in template["parameters"]}
    samples = generate_v3_physical_local_global_samples(
        template, n_local=14, n_global=5, local_factor=1.25,
        seed=42, center_params=nominal, global_scale="log",
    )
    samples[0]["sampling_source"] = "nominal"
    return hashlib.sha256(json.dumps(
        samples, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _SemanticMapping:
    fixture_path: str
    measurement_path: str

    def to_dict(self) -> dict[str, str]:
        return {"fixture_path": self.fixture_path, "measurement_path": self.measurement_path}


def validate_sc_amplifier_experiment(config: dict[str, Any], runtime: ActiveLearningCircuitConfig) -> None:
    """Bind only the reviewed first experiment; never infer a target."""
    target = config.get("sc_amplifier_target") or {}
    data = config.get("data") or {}
    al = config.get("active_learning") or {}
    limits = config.get("sc_amplifier_execution") or {}
    experiment_id = config.get("al_experiment_id")
    hybrid = experiment_id == "sc_amplifier_0269_m4c3_hybrid_al_v1"
    prompt_v1 = experiment_id in {
        "sc_amplifier_0269_m4c_prompt_v1",
        "sc_amplifier_0269_m4c2_target_review_v1",
        "sc_amplifier_0269_m4c3_al_v1",
        "sc_amplifier_0269_m4c3_hybrid_al_v1",
    }
    target_experiment = experiment_id in {
        "sc_amplifier_0269_m4c2_target_review_v1",
        "sc_amplifier_0269_m4c3_al_v1",
        "sc_amplifier_0269_m4c3_hybrid_al_v1",
    }
    final_target = experiment_id in {
        "sc_amplifier_0269_m4c3_al_v1",
        "sc_amplifier_0269_m4c3_hybrid_al_v1",
    }
    expected_identity = {"circuit_type": "SCAmplifier", "circuit_id": "circuit_0269"}
    expected_output = "ActiveLearning/runs/sc_amplifier_0269_m4a_v1"
    expected_prompt_version = "v1"
    if prompt_v1:
        from ActiveLearning.sc_amplifier_prompt_v1 import VERSION, template_hash

        expected_identity.update({
            "prompt_version": VERSION,
            "inverse_design_template_sha256": template_hash("inverse_design"),
            "performance_prediction_template_sha256": template_hash(
                "performance_prediction"
            ),
        })
        expected_output = (
            "ActiveLearning/runs/sc_amplifier_0269_m4c3_hybrid_gain1p35_v1"
            if hybrid else
            "ActiveLearning/runs/sc_amplifier_0269_m4c3_gain1p35_v1"
            if final_target else
            "ActiveLearning/runs/sc_amplifier_0269_m4c2_v1"
            if target_experiment else
            "ActiveLearning/runs/sc_amplifier_0269_m4c_prompt_v1"
        )
        expected_prompt_version = VERSION
    gain_target = target.get("gain_target")
    if (isinstance(gain_target, bool) or not isinstance(gain_target, (int, float))
            or not math.isfinite(gain_target) or gain_target == 0):
        raise AutoConfigError("SCAmplifier requires a finite nonzero signed gain target")
    if (target_experiment and gain_target not in set(_M4C2_PROPOSALS.values())):
        raise AutoConfigError("SCAmplifier M4C-2 target is outside the reviewed proposal set")
    if not target_experiment and gain_target != 1.0:
        raise AutoConfigError("SCAmplifier M4A/M4C-1 signed gain target changed")
    if (runtime.circuit_id != "circuit_0269" or config.get("schema_version") != "sc_amplifier_m4a_proposal_v1"
            or config.get("configuration_id") != "sc_amplifier_0269_20d_s0_proposal_v1"
            or config.get("circuit_info") != expected_identity
            or config.get("target_specs") != _SPECS
            or target.get("gain_target_is_signed") is not True
            or target.get("fixture_sha256") != "1422641ad0bc5b556e6c373494631156afafec89e5c2867d43acbd54de45de3e"
            or target.get("measurement_sha256") != _MEASUREMENT_SHA256
            or target.get("fixture_path") != "_sc0269_diff_canary_v1_20261027/fixture.json"
            or target.get("measurement_path") != "ActiveLearning/circuit_types/SCAmplifier/circuit_0269_measurement.json"
            or target.get("parameter_space_path") != "dataset/circuit_0269/parameters/ideal_design_space.yaml"
            or target.get("optimization_variables") != runtime.param_template["optimization_space"]["variables"]
            or target.get("parameter_count") != 20 or target.get("parameter_scale") != "log"
            or target.get("active_metrics") != ["gain_error"]
            or data.get("d0_mode") != "independent" or data.get("sampling_mode") != "v3"
            or data.get("d0_path_relative_to") != "config"
            or data.get("d0_path") != "d0/sc_amplifier_0269_v3_seed42.jsonl"
            or data.get("initialize_if_missing") is not (False if prompt_v1 else True)
            or data.get("global_sampling_scale") != "log" or data.get("seed") != 42
            or data.get("n_samples") != 20 or data.get("n_local") != 14
            or data.get("n_global") != 5 or data.get("local_factor") != 1.25
            or data.get("initial_anchor") != {"source": "nominal", "sample_id": "stage_b_nominal"}
            or data.get("profiling_samples_imported") is not False
            or al.get("max_iterations") != 5 or al.get("stop_on_meets_spec") is not True
            or al.get("prediction_prompt_version") != expected_prompt_version
            or (config.get("output") or {}).get("runs_root") != expected_output
            or (hybrid and not _valid_hybrid_expansion(config.get("data_expansion")))
            or (not hybrid and config.get("data_expansion") != {"mode": "v1"})
            or limits.get("d0_max_candidate_evaluations") != 20
            or limits.get("d0_max_physical_transient_attempts") != 40
            or limits.get("al_max_candidate_evaluations") != 5
            or limits.get("al_max_physical_transient_attempts") != 10
            or limits.get("per_transient_timeout_seconds") != 600):
        raise AutoConfigError("SCAmplifier reviewed D0/AL configuration mismatch")
    if target_experiment:
        selection = config.get("target_selection") or {}
        proposals = selection.get("proposals")
        expected_proposals = [
            {"id": proposal_id, "signed_gain_target": value,
             "complete_d0_successes": 0,
             "closest_valid_sample_id": (
                 "d0_v3_010" if proposal_id == "gain_0p75" else
                 "d0_v3_011" if proposal_id == "gain_1p35" else "d0_v3_013"
             )}
            for proposal_id, value in _M4C2_PROPOSALS.items()
        ]
        al_limits = config.get("sc_amplifier_al_execution") or {}
        selected_proposal = selection.get("selected_proposal")
        expected_selected = "gain_1p35" if final_target else None
        expected_provenance = (
            "operator_selected_after_m4c2_review"
            if final_target else "pending_operator_selection"
        )
        if (data.get("expected_d0_sha256") != _D0_SHA256
                or selection.get("analysis_version") != "sc_amplifier_m4c2_target_analysis_v1"
                or selection.get("source_d0_sha256") != _D0_SHA256
                or selection.get("gain_error_tolerance") != 0.05
                or selection.get("headroom_minimum_v") != 0.20
                or selection.get("recommendation") != "gain_0p80"
                or selected_proposal != expected_selected
                or selection.get("selection_provenance") != expected_provenance
                or proposals != expected_proposals
                or gain_target != _M4C2_PROPOSALS[
                    selected_proposal or selection.get("recommendation")
                ]
                or al_limits != {
                    "max_candidate_evaluations": 5,
                    "max_physical_transient_attempts": 10,
                    "per_transient_timeout_seconds": 600,
                    "overall_timeout_seconds": 10800,
                    "automatic_spice_retries": 0,
                    "allow_replay": False,
                }
                or config.get("target_status") != (
                    "frozen_for_al" if final_target else "proposed_for_review"
                )
                or config.get("performance_target_selected") is not final_target
                or config.get("al_execution_authorized") is not False
                or (final_target and (
                    config.get("target_source") != "operator_selected_after_m4c2_review"
                    or config.get("target_freeze") != {
                        "milestone": "M4C-3",
                        "selected_proposal": "gain_1p35",
                        "selection_basis": "reviewed_m4c2_zero_d0_success_proposal",
                        "auto_target_used": False,
                        "experimental_not_engineering_qualified": True,
                    }
                ))):
            raise AutoConfigError("SCAmplifier M4C-2 target/AL review contract mismatch")
    runtime.testbench_config["gain_target"] = float(gain_target)
    runtime.testbench_config["configuration_id"] = config["configuration_id"]
    runtime.testbench_config["d0_candidate_plan_sha256"] = frozen_d0_plan_sha256(runtime)


def _valid_hybrid_expansion(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    from ActiveLearning.sc_amplifier_hybrid_expansion import (
        MODE, QUOTAS, VERSION, generator_sha256,
    )
    return value == {
        "mode": MODE,
        "strategy_version": VERSION,
        "generator_sha256": generator_sha256(),
        "quotas": QUOTAS,
    }


def build_sc_amplifier_circuit_config(
    circuit_type: str, circuit_id: str, *, repository_root: str | Path | None = None,
    runtime_provider: Any,
) -> ActiveLearningCircuitConfig:
    if (circuit_type, circuit_id) != ("SCAmplifier", "circuit_0269"):
        raise AutoConfigError(f"No reviewed SCAmplifier runtime for {circuit_id}")
    root = (Path(repository_root) if repository_root else Path(__file__).resolve().parents[2]).resolve()
    topology = root / "dataset/circuit_0269/topology/circuit_0269.py"
    ideal = root / "dataset/circuit_0269/simulation/parameter/ideal_param.yaml"
    stage_b_path = root / "dataset/circuit_0269/parameters/ideal_design_space.yaml"
    fixture_path = root / "_sc0269_diff_canary_v1_20261027/fixture.json"
    measurement_path = root / "ActiveLearning/circuit_types/SCAmplifier/circuit_0269_measurement.json"
    for path in (topology, ideal, stage_b_path, fixture_path, measurement_path):
        if not path.is_file():
            raise AutoConfigError(f"SCAmplifier required source missing: {path}")
    if hashlib.sha256(stage_b_path.read_bytes()).hexdigest() != "958aa51cff351200641ffe7fa267f63501e7ad0a140e34f9b188ecee189ddcce":
        raise AutoConfigError("SCAmplifier Stage B source hash mismatch")
    fixture = load_canary_fixture(root, fixture_path)
    if hashlib.sha256(measurement_path.read_bytes()).hexdigest() != _MEASUREMENT_SHA256:
        raise AutoConfigError("SCAmplifier measurement source hash mismatch")
    measurement = SCAmplifierMeasurementConfig.from_json(measurement_path)
    if measurement.circuit_id != circuit_id:
        raise AutoConfigError("SCAmplifier measurement circuit identity mismatch")
    stage_b = yaml.safe_load(stage_b_path.read_text(encoding="utf-8"))
    if stage_b.get("circuit_id") != circuit_id:
        raise AutoConfigError("SCAmplifier Stage B circuit identity mismatch")
    ideal_data = yaml.safe_load(ideal.read_text(encoding="utf-8"))
    bindings = parameter_bindings()
    definitions = []
    runtime_parameters = []
    for name, (device, field, scale) in bindings.items():
        domain = stage_b["device_design_space"][device]["parameters"][field]
        if (domain.get("data_type") != "continuous" or domain.get("scale") != "log"
                or scale <= 0):
            raise AutoConfigError(f"{name}: reviewed logarithmic domain changed")
        low, high, nominal = (float(domain[key]) for key in ("minimum", "maximum", "default"))
        if not (0 < low <= nominal <= high and low < high and all(map(math.isfinite, (low, high, nominal)))):
            raise AutoConfigError(f"{name}: invalid Stage B bounds or nominal")
        if field in {"W", "L"}:
            fixture_nominal = float(fixture["devices"][
                "nmos_width_m" if field == "W" and device in {"M4", "M3", "M5", "M2"}
                else "pmos_width_m" if field == "W" else "mos_length_m"
            ]) / scale
            ideal_nominal = float(ideal_data["devices"]["MOS"][device][f"{field}_um"])
        else:
            fixture_nominal = float(fixture["devices"]["all_four_capacitances_f"])
            ideal_nominal = float(ideal_data["devices"]["C"][device]["C_f"])
        if not (math.isclose(nominal, fixture_nominal, rel_tol=1e-12, abs_tol=1e-18)
                and math.isclose(nominal, ideal_nominal, rel_tol=1e-12, abs_tol=1e-18)):
            raise AutoConfigError(f"{name}: Stage B, fixture and Ideal nominals disagree")
        definitions.append({
            "name": name, "parameter_id": f"{device}.{field}",
            "nominal_value": nominal, "variable_type": "continuous",
            "unit": domain.get("unit"),
            "admissible_range": {"lower": low, "upper": high, "scale": "log"},
        })
        binding = RuntimeBinding(f"{device}.{field}", device, field, name, device, "device_instance", True)
        runtime_parameters.append(RuntimeParameter(
            name, "device_parameter", nominal, low, high, "continuous",
            domain.get("unit"), "log", None, None, (binding,),
        ))
    if len(runtime_parameters) != 20:
        raise AutoConfigError("SCAmplifier requires exactly 20 independent variables")
    template = {
        "schema_version": "parameter_template_v1",
        "circuit": {"circuit_type": circuit_type, "circuit_id": circuit_id,
                    "simulation_environment": "ideal_device_parameters_only"},
        "parameters": definitions,
        "optimization_space": {"variables": list(bindings), "effective_dimension_after_binding": 20},
        "bindings": [], "constraints": [],
        "provenance": {"stage_b": str(stage_b_path), "fixture": str(fixture_path),
                       "measurement": str(measurement_path)},
    }
    performance = runtime_provider.performance_template_path(root / "ActiveLearning")
    if not performance.is_file():
        raise AutoConfigError("SCAmplifier performance template missing")
    return ActiveLearningCircuitConfig(
        circuit_id=circuit_id, circuit_type=circuit_type, topology_path=topology,
        ideal_parameter_path=ideal, stage_a_rows=(), stage_b_search_space=stage_b,
        runtime_parameters=tuple(runtime_parameters), param_template=template,
        semantic_mapping=_SemanticMapping(str(fixture_path), str(measurement_path)),
        adapter=None, candidate_builder=None, runtime_provider=runtime_provider,
        operating_conditions=dict(fixture["operating"]),
        testbench_config={"fixture_path": str(fixture_path), "measurement_path": str(measurement_path),
                          "gain_target": None, "native_backend_output_binding_required": True},
        performance_template_path=performance, auto_bound=20, unresolved=(),
    )
