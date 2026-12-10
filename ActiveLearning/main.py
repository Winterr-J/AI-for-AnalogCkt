"""Generic command-line entry point for Active Learning experiments."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath

import yaml

from ActiveLearning.active_learning import run_active_learning
from ActiveLearning.validity.validity_memory import VALIDITY_V1_DEFAULTS
from ActiveLearning.d0_initialization import initialize_configured_d0
from ActiveLearning.experiment_logging import (
    create_run_directory,
    write_completed_run,
    write_config_snapshot,
)
from ActiveLearning.onboarding import (
    AutoConfigError,
    build_active_learning_circuit_config,
)


_ROOT = Path(__file__).resolve().parent
_REPOSITORY_ROOT = _ROOT.parent
_EXAMPLES_ROOT = _ROOT / "InitializeD0" / "examples"
_RUNS_ROOT = _ROOT / "runs"


def _load_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _load_experiment_config(path, circuit_type, circuit_id):
    """Resolve reviewed AL overlays without duplicating frozen S0 values."""
    config = _load_yaml(path)
    if circuit_type == "LNA" and Path(path).name == "active_learning_compact_v2_pathfix_v1.yaml":
        expected = (_EXAMPLES_ROOT / "LNA" / circuit_id / "active_learning_compact_v2_pathfix_v1.yaml").resolve()
        if (circuit_id not in {"circuit_0330", "circuit_0333"}
                or Path(path).resolve() != expected
                or config != {
                    "frozen_config": "active_learning_compact_v2_al_integration.yaml",
                    "al_experiment_id": "lna_target_v2_al_integration_pathfix",
                    "output": {"runs_root":
                        f"ActiveLearning/runs/lna_target_v2_al_integration_pathfix/{circuit_id}"},
                }):
            raise AutoConfigError("LNA PathFix overlay must preserve frozen V2 target/D0/prompt")
        base = _load_yaml(expected.with_name(config["frozen_config"]))
        merged = deepcopy(base)
        merged["al_experiment_id"] = config["al_experiment_id"]
        merged["output"] = config["output"]
        return merged
    if (circuit_type, circuit_id, Path(path).name) == (
            "Oscillator", "circuit_0970", "formal_d0_v1.yaml"):
        from ActiveLearning.onboarding.oscillator_formal_d0 import effective_0970_config

        return effective_0970_config(path, config)
    if circuit_type == "SCAmplifier" and "frozen_config" in config:
        overlay_name = Path(path).name
        expected = ("ActiveLearning/experiments/SCAmplifier/circuit_0269/"
                    "m4a_d0_al_proposal_v1.yaml")
        if overlay_name == "m4c_prompt_v1.yaml":
            if (circuit_id != "circuit_0269"
                or config.get("frozen_config") != expected
                or set(config) != {
                    "frozen_config", "al_experiment_id", "circuit_info", "data",
                    "active_learning", "output",
                }
                or config.get("al_experiment_id") != "sc_amplifier_0269_m4c_prompt_v1"
                or set(config.get("circuit_info") or {}) != {
                    "prompt_version", "inverse_design_template_sha256",
                    "performance_prediction_template_sha256",
                }
                or config.get("data") != {"initialize_if_missing": False}
                or set(config.get("active_learning") or {}) != {
                    "prediction_prompt_version",
                }
                or set(config.get("output") or {}) != {"runs_root"}):
                raise AutoConfigError(
                    "SCAmplifier M4C prompt overlay must preserve frozen D0/S0 fields"
                )
            frozen = _load_yaml(_REPOSITORY_ROOT / expected)
            merged = deepcopy(frozen)
            merged["al_experiment_id"] = config["al_experiment_id"]
            merged["circuit_info"].update(config["circuit_info"])
            merged["data"].update(config["data"])
            merged["active_learning"].update(config["active_learning"])
            merged["output"].update(config["output"])
            return merged
        hybrid_sc_amp = overlay_name == "m4c3_hybrid_al_v1.yaml"
        if overlay_name not in {"m4c2_target_review_v1.yaml", "m4c3_al_v1.yaml",
                                "m4c3_hybrid_al_v1.yaml"}:
            raise AutoConfigError("unknown SCAmplifier M4C overlay")
        final_target = overlay_name in {"m4c3_al_v1.yaml", "m4c3_hybrid_al_v1.yaml"}
        expected_keys = {
            "frozen_config", "al_experiment_id", "target_status",
            "performance_target_selected", "al_execution_authorized",
            "circuit_info", "sc_amplifier_target", "data", "active_learning",
            "sc_amplifier_al_execution", "target_selection", "output",
        } | ({"target_source", "target_freeze"} if final_target else set()) | (
            {"data_expansion"} if hybrid_sc_amp else set())
        if (circuit_id != "circuit_0269"
                or config.get("frozen_config") != expected
                or set(config) != expected_keys
                or set(config.get("circuit_info") or {}) != {
                    "prompt_version", "inverse_design_template_sha256",
                    "performance_prediction_template_sha256",
                }
                or set(config.get("sc_amplifier_target") or {}) != {"gain_target"}
                or set(config.get("data") or {}) != {
                    "initialize_if_missing", "expected_d0_sha256",
                }
                or set(config.get("active_learning") or {}) != {
                    "prediction_prompt_version", "max_iterations", "stop_on_meets_spec",
                }
                or set(config.get("sc_amplifier_al_execution") or {}) != {
                    "max_candidate_evaluations", "max_physical_transient_attempts",
                    "per_transient_timeout_seconds", "overall_timeout_seconds",
                    "automatic_spice_retries", "allow_replay",
                }
                or set(config.get("output") or {}) != {"runs_root"}):
            raise AutoConfigError(
                "SCAmplifier M4C-2 overlay must preserve frozen D0/runtime fields"
            )
        frozen = _load_yaml(_REPOSITORY_ROOT / expected)
        merged = deepcopy(frozen)
        for key in ("al_experiment_id", "target_status", "performance_target_selected",
                    "al_execution_authorized", "sc_amplifier_al_execution",
                    "target_selection"):
            merged[key] = deepcopy(config[key])
        if final_target:
            merged["target_source"] = config["target_source"]
            merged["target_freeze"] = deepcopy(config["target_freeze"])
        for section in ("circuit_info", "sc_amplifier_target", "data",
                        "active_learning", "output"):
            merged[section].update(config[section])
        if hybrid_sc_amp:
            if set(config["data_expansion"]) != {"mode", "strategy_version", "generator_sha256", "quotas"}:
                raise AutoConfigError("SCAmplifier Hybrid expansion config contract mismatch")
            merged["data_expansion"] = deepcopy(config["data_expansion"])
        return merged
    if circuit_type == "SCIntegrator" and "frozen_config" in config:
        overlay_name = Path(path).name
        hybrid = overlay_name == "al5_hybrid_v1.yaml"
        v2 = overlay_name in {"al5_v2.yaml", "al5_hybrid_v1.yaml"}
        expected = (f"ActiveLearning/experiments/SCIntegrator/{circuit_id}/"
                    "s0_d0_al_v1.yaml")
        if (overlay_name not in {"al5_v1.yaml", "al5_v2.yaml", "al5_hybrid_v1.yaml"}
                or config.get("frozen_config") != expected
                or set(config) != {"frozen_config", "al_experiment_id", "data",
                                   "active_learning", "sc_integrator_execution", "output"}
                   | ({"circuit_info"} if v2 else set())
                   | ({"data_expansion"} if hybrid else set())
                or any(set(config.get(section) or {}) != fields for section, fields in {
                    "data": {"initialize_if_missing"},
                    "active_learning": ({"max_iterations", "prediction_prompt_version"}
                                        if v2 else {"max_iterations"}),
                    "sc_integrator_execution": {"al_max_physical_attempts"},
                    "output": {"runs_root"},
                }.items())
                or (v2 and set(config.get("circuit_info") or {}) != {
                    "prompt_version", "inverse_design_template_sha256",
                    "performance_prediction_template_sha256",
                })
                or (hybrid and set(config.get("data_expansion") or {}) != {
                    "mode", "strategy_version", "generator_sha256", "quotas",
                })):
            raise AutoConfigError("SCIntegrator AL5 overlay must preserve frozen S0/D0 fields")
        frozen = _load_yaml(_REPOSITORY_ROOT / expected)
        merged = deepcopy(frozen)
        merged["al_experiment_id"] = config["al_experiment_id"]
        for section in ("data", "active_learning", "sc_integrator_execution", "output"):
            merged[section].update(config[section])
        if v2:
            merged["circuit_info"].update(config["circuit_info"])
        if hybrid:
            merged["data_expansion"] = deepcopy(config["data_expansion"])
        return merged
    if (circuit_type, circuit_id) != ("LDO", "circuit_0512") or "frozen_target" not in config:
        return config
    reference = config["frozen_target"]
    if reference != "ActiveLearning/experiments/LDO/circuit_0512/s0_v1.yaml":
        raise AutoConfigError("LDO production config must reference frozen S0 V1")
    frozen = _load_yaml(_REPOSITORY_ROOT / reference)
    if set(config) & set(frozen):
        raise AutoConfigError("LDO experiment must not duplicate frozen S0 fields")
    return {**frozen, **config}


def _load_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _resolve_paths(circuit_type, circuit_id, config_path=None, runtime=None):
    topology = (
        _REPOSITORY_ROOT
        / "dataset"
        / circuit_id
        / "topology"
        / f"{circuit_id}.py"
    )
    performance_template = (
        _ROOT / "circuit_types" / circuit_type / "performance_template.yaml"
    )
    if (circuit_type, circuit_id) == ("VoltageReference", "circuit_0489"):
        topology = (_ROOT / "onboarding" / "circuits"
                    / "book625_ideal_current_core.py")
    if (circuit_type, circuit_id) == ("LDO", "circuit_2381"):
        from ActiveLearning.diagnostics.ldo_2381_corrected_al_adapter import (
            CONFIGURATION_ID, Corrected2381CandidateBuilder, _verify_sources,
        )
        from ActiveLearning.diagnostics.ldo_2381_parameter_domain import CORRECTED_PY

        if (runtime is None or runtime.configuration_id != CONFIGURATION_ID
                or runtime.topology_path.resolve() != CORRECTED_PY.resolve()
                or not isinstance(runtime.candidate_builder, Corrected2381CandidateBuilder)
                or (runtime.testbench_config or {}).get("topology_variant")
                != "engineering_reconstructed_topology"):
            raise AutoConfigError("circuit_2381 requires the explicit corrected-topology runtime")
        _verify_sources()
        topology = CORRECTED_PY
    if not topology.is_file() or not performance_template.is_file():
        raise ValueError(
            f"Unsupported Active Learning circuit: {circuit_type}/{circuit_id}"
        )

    circuit_dir = _EXAMPLES_ROOT / circuit_type / circuit_id
    default_config = circuit_dir / "active_learning_config.yaml"
    if circuit_type == "Mixer" and circuit_id in {"circuit_0365", "circuit_0363"}:
        # Reviewed Mixer production configs live under experiments/, never
        # duplicated in InitializeD0/examples/.
        from ActiveLearning.onboarding.mixer import FORMAL, PASSIVE_FORMAL, PASSIVE_PERFORMANCE

        default_config = FORMAL if circuit_id == "circuit_0365" else PASSIVE_FORMAL
        if circuit_id == "circuit_0363":
            performance_template = PASSIVE_PERFORMANCE
    return {
        "circuit_dir": circuit_dir,
        "parameter_template": circuit_dir / "parameter_template.yaml",
        "topology": topology,
        "performance_template": performance_template,
        "config": (
            Path(config_path).resolve()
            if config_path is not None
            else default_config
        ),
    }


def _load_adapter(circuit_type, circuit_id, runtime_config=None):
    """Return the generic adapter; legacy circuit adapters are reference-only."""

    runtime = runtime_config or build_active_learning_circuit_config(
        circuit_type,
        circuit_id,
        repository_root=_REPOSITORY_ROOT,
    )
    return runtime.adapter


def _relative_to_circuit(path, circuit_dir):
    resolved = Path(path)
    return resolved if resolved.is_absolute() else circuit_dir / resolved


def _configured_targets(config):
    target_specs = config.get("target_specs")
    if not target_specs:
        raise ValueError("target_specs must be configured before running")
    missing = [
        name
        for name, spec in target_specs.items()
        if spec.get("value") is None
    ]
    if missing:
        raise ValueError(
            "target_specs values must be configured before running: "
            + ", ".join(missing)
        )
    return target_specs


def _experiment_targets(config, circuit_type):
    """Allow explicitly target-free independent SampleHold D0, never AL S0."""
    if (circuit_type == "Oscillator"
            and config.get("experiment_id") == "osc_0970_formal_d0_v1"
            and config.get("target_status") == "UNSET_POST_D0_CALIBRATION_REQUIRED"
            and config.get("frequency_target_hz") is None
            and config.get("target_specs") is None):
        return None
    if (circuit_type == "SampleHold"
            and config.get("target_status") == "exploratory_unfrozen"
            and config.get("performance_target_selected") is False
            and config.get("target_specs") in (None, {})):
        return None
    return _configured_targets(config)


def _validate_sample_hold_pilot(config, runtime, config_path, d0_path,
                                target_specs, performance_template, settings):
    """Require an explicit bounded SampleHold validation without weakening S0."""
    if runtime.circuit_id not in {"circuit_0259", "circuit_0263"}:
        raise AutoConfigError("real SampleHold AL pilot supports circuit_0259/0263 only")
    pilot = config.get("sample_hold_pilot")
    data = config.get("data") or {}
    active_metrics = performance_template["performance_template"]["active_metrics"]
    if (config.get("target_status") != "experimental_selected"
            or config.get("performance_target_selected") is not True
            or set(target_specs or {}) != set(active_metrics)
            or any(
                not isinstance(spec, dict)
                or spec.get("operator") != "<="
                or type(spec.get("value")) not in (int, float)
                or not math.isfinite(spec["value"])
                or spec["value"] <= 0
                for spec in (target_specs or {}).values()
            )):
        raise AutoConfigError(
            "SampleHold pilot requires operator-selected positive <= targets "
            "for every runtime-active metric"
        )
    if (data.get("d0_mode") != "reuse"
            or data.get("initialize_if_missing") is not False
            or not isinstance(data.get("expected_d0_sha256"), str)
            or hashlib.sha256(Path(d0_path).read_bytes()).hexdigest()
            != data["expected_d0_sha256"]
            or len(_load_jsonl(d0_path)) != 20):
        raise AutoConfigError("SampleHold pilot requires the exact existing 20-record D0")
    max_iterations = settings.get("max_iterations")
    if (type(max_iterations) is not int
            or max_iterations not in {1, 5}
            or settings.get("stop_on_meets_spec") is not False
            or settings.get("prediction_prompt_version") != "compact_v1"):
        raise AutoConfigError(
            "SampleHold validation requires max_iterations in {1, 5}, "
            "stop_on_meets_spec=false, and prediction_prompt_version=compact_v1"
        )
    if not isinstance(pilot, dict) or pilot.get("enabled") is not True:
        raise AutoConfigError("SampleHold real AL requires sample_hold_pilot.enabled=true")
    pilot_budget = pilot.get("budget")
    if (not isinstance(pilot_budget, dict)
            or pilot_budget.get("physical_attempts_max") != max_iterations):
        raise AutoConfigError(
            "SampleHold validation requires physical_attempts_max=max_iterations"
        )
    from ActiveLearning.onboarding.sample_hold_batch import SampleHoldALExecutor

    # Construction is read-only. Native state begins only on evaluator invocation.
    return SampleHoldALExecutor(runtime, Path(config_path), pilot)


def _assert_ldo_0512_frozen_s0(config, circuit_type, circuit_id):
    """Reject target replacement on production and explicit config-only paths."""
    if (circuit_type, circuit_id) != ("LDO", "circuit_0512"):
        return
    frozen_path = _ROOT / "experiments/LDO/circuit_0512/s0_v1.yaml"
    frozen_sha256 = "d2c2b4bc23d354cdc8bd9cdc2b774d05eb9b5cd0b6b640c1bb1ea2414435e858"
    # The Windows checkout uses core.autocrlf; line-ending conversion is not a target edit.
    if (not frozen_path.is_file() or hashlib.sha256(
            frozen_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != frozen_sha256):
        raise AutoConfigError("LDO circuit_0512 frozen S0 target fingerprint mismatch")
    frozen = _load_yaml(frozen_path)
    for field in ("schema_version", "configuration_id", "benchmark_version",
                  "status", "circuit_info", "parameter_space_identity",
                  "performance_target_selected", "performance_requirements",
                  "measurement", "target_roles", "optimization_task",
                  "target_source", "target_frozen", "execution_authorized",
                  "target_approval", "target_provenance"):
        if config.get(field) != frozen.get(field):
            raise AutoConfigError(f"LDO circuit_0512 frozen S0 {field} mismatch")


def _configure_ldo_selection(config, paths, runtime, circuit_id):
    """Bind one experiment's selected LDO contract before D0 or AL starts."""
    from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_ldo_selection

    declared = (config.get("circuit_info") or {}).get("circuit_id")
    if declared is not None and declared != circuit_id:
        raise ValueError("LDO experiment circuit identity mismatch")
    requirements = config.get("performance_requirements")
    measurement = config.get("measurement")
    selection = compile_ldo_selection(
        requirements, measurement, _load_yaml(paths["performance_template"]),
    )
    supplied = config.get("target_specs")
    if supplied is not None and supplied != selection.target_specs:
        raise ValueError("LDO target_specs must exactly match performance_requirements")
    if runtime is not None:
        if (runtime.circuit_type, runtime.circuit_id) != ("LDO", circuit_id):
            raise ValueError("LDO runtime and experiment circuit identity mismatch")
        if not isinstance(runtime.testbench_config, dict) or not runtime.testbench_config.get("ports"):
            raise AutoConfigError("LDO runtime requires reviewed circuit-specific ports")
        runtime.testbench_config.update({
            "performance_requirements": deepcopy(requirements),
            "measurement": deepcopy(measurement),
        })
    return selection


def _runtime_for_config(circuit_type, circuit_id, config_path):
    if (circuit_type, circuit_id) == ("LDO", "circuit_2381"):
        from ActiveLearning.diagnostics.ldo_2381_corrected_al_adapter import (
            CONFIGURATION_ID, build_review_runtime,
        )
        if config_path is None or not Path(config_path).is_file():
            raise AutoConfigError("circuit_2381 requires an explicit corrected-topology config")
        candidate = _load_yaml(config_path)
        identity = candidate.get("circuit_info") or {}
        if (candidate.get("configuration_id") != CONFIGURATION_ID
                or identity.get("circuit_type") != "LDO"
                or identity.get("circuit_id") != "circuit_2381"
                or identity.get("topology_variant") != "engineering_reconstructed_topology"):
            raise AutoConfigError("circuit_2381 corrected-topology config identity mismatch")
        return build_review_runtime(
            topology_variant="engineering_reconstructed_topology",
            repository_root=_REPOSITORY_ROOT,
        )
    if (circuit_type, circuit_id) == ("VoltageReference", "circuit_0490"):
        raise AutoConfigError(
            "AG626 circuit_0490 is D0-preparation-only; generic AutoConfig/AL is not approved"
        )
    configuration_id = None
    if (circuit_type, circuit_id) == ("VoltageReference", "circuit_0489"):
        if config_path is None or not Path(config_path).is_file():
            raise AutoConfigError("Book625 requires an explicit experiment config path")
        from ActiveLearning.book625_target import validate_s0_config

        config = _load_yaml(config_path)
        validate_s0_config(config)
        configuration_id = config["configuration_id"]
    return build_active_learning_circuit_config(
        circuit_type, circuit_id, repository_root=_REPOSITORY_ROOT,
        configuration_id=configuration_id,
    )


def _resolve_experiment(circuit_type, circuit_id, config_path, runtime):
    paths = _resolve_paths(circuit_type, circuit_id, config_path, runtime)
    if not paths["config"].is_file():
        raise AutoConfigError(
            f"AutoConfig succeeded for {circuit_type}/{circuit_id}, but performance "
            f"targets are not configured: {paths['config']}"
        )
    config = _load_experiment_config(paths["config"], circuit_type, circuit_id)
    target_specs = (
        _configure_ldo_selection(config, paths, runtime, circuit_id).target_specs
        if circuit_type == "LDO" else _experiment_targets(config, circuit_type)
    )
    if circuit_type == "LNA":
        from ActiveLearning.onboarding.lna_runtime import validate_lna_experiment

        validate_lna_experiment(config, runtime, paths["config"])
    if circuit_type == "Mixer":
        from ActiveLearning.onboarding.mixer import validate_mixer_experiment

        validate_mixer_experiment(config, paths["config"], runtime)
    if circuit_type == "SCFilter" and config.get("target_schema_version") is not None:
        from ActiveLearning.onboarding.sc_filter_target_v2 import configure_two_point_runtime

        if config.get("al_experiment_id") in {
                "sc_filter_0650_limited_al_canary_v1",
                "sc_filter_0650_limited_al_hybrid_v1",
                "sc_filter_0650_limited_al_hybrid_v1_clean_run_001",
                "sc_filter_0650_limited_al_hybrid_v1_clean_run_002"} and (
                circuit_id != "circuit_0650" or paths["config"].resolve() != (
                    _REPOSITORY_ROOT / "ActiveLearning/experiments/SCFilter/circuit_0650" /
                    ("limited_al_canary_hybrid_v1_clean_run_002.yaml" if config["al_experiment_id"] ==
                     "sc_filter_0650_limited_al_hybrid_v1_clean_run_002" else
                     "limited_al_canary_hybrid_v1_clean_run_001.yaml" if config["al_experiment_id"] ==
                     "sc_filter_0650_limited_al_hybrid_v1_clean_run_001" else
                     "limited_al_canary_hybrid_v1.yaml" if config["al_experiment_id"] ==
                     "sc_filter_0650_limited_al_hybrid_v1" else "limited_al_canary_v1.yaml")
                ).resolve()):
            raise AutoConfigError("SCFilter 0650 requires its reviewed isolated config")
        if runtime is None:
            runtime = build_active_learning_circuit_config(
                circuit_type, circuit_id, repository_root=_REPOSITORY_ROOT)
        configure_two_point_runtime(runtime, config, target_specs)
        if config.get("al_experiment_id") in {"sc_filter_0647_limited_al_canary_v1",
                                              "sc_filter_0647_limited_al_hybrid_v1",
                                              "sc_filter_0650_limited_al_canary_v1",
                                              "sc_filter_0650_limited_al_hybrid_v1",
                                              "sc_filter_0650_limited_al_hybrid_v1_clean_run_001",
                                              "sc_filter_0650_limited_al_hybrid_v1_clean_run_002"}:
            from ActiveLearning.sc_filter_al_backend import frozen_measurement

            frozen_measurement(runtime, circuit_id=circuit_id)
    if circuit_type == "SCIntegrator":
        from ActiveLearning.onboarding.sc_integrator import validate_sc_integrator_s0

        experiment_id = config.get("al_experiment_id")
        config_name = ("al5_hybrid_v1.yaml" if experiment_id == f"sc_integrator_{circuit_id[-4:]}_al5_hybrid_v1"
                       else "al5_v2.yaml" if experiment_id == f"sc_integrator_{circuit_id[-4:]}_al5_v2"
                       else "al5_v1.yaml" if experiment_id is not None
                       else "s0_d0_al_v1.yaml")
        expected = (_ROOT / "experiments" / "SCIntegrator" / circuit_id
                    / config_name).resolve()
        if paths["config"].resolve() != expected:
            raise AutoConfigError("SCIntegrator D0/AL requires its isolated reviewed config")
        validate_sc_integrator_s0(config, circuit_id, runtime=runtime)
    if circuit_type == "SCAmplifier":
        from ActiveLearning.onboarding.sc_amplifier import validate_sc_amplifier_experiment

        experiment_id = config.get("al_experiment_id")
        config_name = {
            "sc_amplifier_0269_m4c_prompt_v1": "m4c_prompt_v1.yaml",
            "sc_amplifier_0269_m4c2_target_review_v1": "m4c2_target_review_v1.yaml",
            "sc_amplifier_0269_m4c3_al_v1": "m4c3_al_v1.yaml",
            "sc_amplifier_0269_m4c3_hybrid_al_v1": "m4c3_hybrid_al_v1.yaml",
        }.get(experiment_id, "m4a_d0_al_proposal_v1.yaml")
        expected = (_ROOT / "experiments/SCAmplifier/circuit_0269" / config_name).resolve()
        if circuit_id != "circuit_0269" or paths["config"].resolve() != expected:
            raise AutoConfigError("SCAmplifier requires its reviewed isolated experiment config")
        validate_sc_amplifier_experiment(config, runtime)
    if (circuit_type, circuit_id) == ("VoltageReference", "circuit_0489"):
        from ActiveLearning.book625_target import validate_s0_config

        validate_s0_config(config)
        if runtime is not None:
            if runtime.configuration_id != config["configuration_id"]:
                raise AutoConfigError("Book625 runtime and target configuration mismatch")
            runtime.runtime_provider.configure_target(
                config["reference_voltage_target_v"], config["target_profile_id"])
    data_config = config.get("data") or {}
    if not data_config.get("d0_path"):
        raise ValueError("data.d0_path must be configured before running")
    d0_mode = data_config.get("d0_mode")
    if d0_mode is not None and d0_mode not in {"reuse", "independent"}:
        raise ValueError("data.d0_mode must be reuse or independent")
    path_base = data_config.get("d0_path_relative_to", "circuit")
    if path_base not in {"circuit", "config"}:
        raise ValueError("data.d0_path_relative_to must be circuit or config")
    raw_d0_path = data_config["d0_path"]
    if d0_mode == "independent":
        if (path_base != "config" or Path(raw_d0_path).is_absolute()
                or PureWindowsPath(raw_d0_path).drive or "\\" in raw_d0_path):
            raise ValueError("independent D0 requires a config-relative path")
        if (data_config.get("initialize_if_missing") is not True
                and not (circuit_type == "SCIntegrator"
                         and config.get("al_experiment_id") is not None
                         and data_config.get("initialize_if_missing") is False)
                and not (circuit_type == "SCAmplifier"
                         and config.get("al_experiment_id") in {
                             "sc_amplifier_0269_m4c_prompt_v1",
                             "sc_amplifier_0269_m4c2_target_review_v1",
                             "sc_amplifier_0269_m4c3_al_v1",
                             "sc_amplifier_0269_m4c3_hybrid_al_v1",
                         }
                         and data_config.get("initialize_if_missing") is False)
                and not ((circuit_type, circuit_id) == ("VoltageReference", "circuit_0489")
                         and data_config.get("initialize_if_missing") is False)
                and not (circuit_type == "LNA"
                         and data_config.get("initialize_if_missing") is False)):
            raise ValueError("independent D0 requires initialize_if_missing: true")
        if not isinstance(data_config.get("initial_anchor"), dict):
            raise ValueError("independent D0 requires an explicit initial_anchor")
    if (circuit_type, circuit_id) == ("LDO", "circuit_0512") and "frozen_target" in config:
        _validate_ldo_production_config(config, runtime)
    base_dir = paths["config"].parent if path_base == "config" else paths["circuit_dir"]
    d0_path = _relative_to_circuit(raw_d0_path, base_dir)
    if d0_mode == "independent" and not d0_path.resolve().is_relative_to(
        paths["config"].parent.resolve()
    ):
        raise ValueError("independent D0 must stay inside the generated config directory")
    return paths, config, target_specs, d0_path


def _validate_ldo_production_config(config, runtime):
    _assert_ldo_0512_frozen_s0(config, "LDO", "circuit_0512")
    data = config.get("data") or {}
    settings = config.get("active_learning") or {}
    anchor = data.get("initial_anchor") or {}
    raw_runs_root = (config.get("output") or {}).get("runs_root")
    if (not isinstance(raw_runs_root, str) or not raw_runs_root
            or Path(raw_runs_root).is_absolute()
            or PureWindowsPath(raw_runs_root).drive or "\\" in raw_runs_root
            or not (_REPOSITORY_ROOT / raw_runs_root).resolve().is_relative_to(_ROOT)):
        raise AutoConfigError("LDO output.runs_root must stay inside ActiveLearning")
    if (config.get("production_integration") != "ldo_0512_l5c_v1"
            or data.get("d0_mode") != "independent"
            or data.get("initialize_if_missing") is not True
            or anchor != {"source": "nominal", "sample_id": "stage_b_nominal"}
            or any(data.get(key) != value for key, value in {
                "sampling_mode": "v3", "seed": 42, "n_samples": 20,
                "n_local": 10, "n_global": 9, "local_factor": 1.25,
            }.items())
            or settings.get("acquisition_mode") != "ldo_constrained_iq"
            or settings.get("stop_on_meets_spec") is not True
            or type(settings.get("max_iterations")) is not int
            or settings["max_iterations"] < 1
            or (settings.get("max_llm_logical_calls") is not None and (
                type(settings["max_llm_logical_calls"]) is not int
                or settings["max_llm_logical_calls"] < 1))):
        raise AutoConfigError("LDO production experiment policy mismatch")
    if runtime is not None:
        identity = config["parameter_space_identity"]
        approval = _REPOSITORY_ROOT / identity["approval_path"]
        if (not approval.is_file() or hashlib.sha256(approval.read_bytes()).hexdigest()
                != identity["approval_sha256"]):
            raise AutoConfigError("LDO approved Stage A/B fingerprint mismatch")
        variables = runtime.param_template["optimization_space"]["variables"]
        if len(variables) != 22:
            raise AutoConfigError("LDO approved 22D parameter space mismatch")
        nominal = {
            item["name"]: item["nominal_value"]
            for item in runtime.param_template["parameters"]
            if item["name"] in set(variables)
        }
        physical = runtime.candidate_builder.expand_candidate(nominal)
        if (len(physical) != 23 or physical["W_M4"] != physical["W_M5"]
                or physical["L_M4"] is None or physical["L_M5"] is None):
            raise AutoConfigError("LDO 22D-to-23-physical expansion mismatch")
        from ActiveLearning.inverse_design.prompt_builder import _get_circuit_template
        from ActiveLearning.performance_prediction.performance_predictor import (
            _CIRCUIT_TEMPLATE_FILES, _PROMPT_DIR,
        )

        if (not _get_circuit_template("LDO").strip()
                or "ldo" not in _CIRCUIT_TEMPLATE_FILES
                or not (_PROMPT_DIR / "circuit_types" /
                        _CIRCUIT_TEMPLATE_FILES["ldo"]).is_file()):
            raise AutoConfigError("LDO prompt/schema registration is incomplete")


def _check_independent_d0(config, d0_path):
    data = config.get("data") or {}
    if data.get("d0_mode") != "independent" or not d0_path.is_file():
        return
    if (config.get("circuit_info") or {}).get("circuit_type") == "SampleHold":
        from ActiveLearning.onboarding.sample_hold_batch import verify_completed_d0

        verify_completed_d0(config, d0_path)
    csv_path = d0_path.with_suffix(".csv")
    manifest = d0_path.with_name(d0_path.stem + "_initialization.json")
    if not csv_path.is_file() or not manifest.is_file():
        raise AutoConfigError(f"independent D0 is incomplete: {d0_path}")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if (config.get("circuit_info") or {}).get("circuit_type") == "Mixer":
        rows = _load_jsonl(d0_path)
        native = d0_path.parent / f"{d0_path.stem}_native"
        mixer_id = config["circuit_info"]["circuit_id"]
        expected_seed = config["data"]["seed"]
        if (metadata.get("circuit_type") != "Mixer"
                or metadata.get("circuit_id") != mixer_id
                or metadata.get("configuration_id") != config["configuration_id"]
                or metadata.get("target_specs") != config["target_specs"]
                or metadata.get("records_sha256") != hashlib.sha256(d0_path.read_bytes()).hexdigest()
                or metadata.get("physical_attempt_root") != native.name
                or not native.is_dir()
                or metadata.get("profiling_samples_imported") is not False
                or len(rows) != 20 or len({row.get("sample_id") for row in rows}) != 20
                or sum(row.get("sampling_source") == "nominal" for row in rows) != 1
                or sum(row.get("sampling_source") == "local" for row in rows) != 10
                or sum(row.get("sampling_source") == "global" for row in rows) != 9
                or any(row.get("circuit_type") != "Mixer"
                       or row.get("circuit_id") != mixer_id
                       or row.get("configuration_id") != config["configuration_id"]
                       or row.get("data_source") != "independent_d0_new_evaluation"
                       or row.get("sampling_seed") != expected_seed
                       or row.get("sampling_mode") != "v3"
                       for row in rows)):
            raise AutoConfigError("Mixer independent D0 provenance mismatch")
    if (config.get("circuit_info") or {}).get("circuit_type") == "SCAmplifier":
        from ActiveLearning.onboarding.sc_amplifier_d0 import verify_completed_d0

        verify_completed_d0(config, d0_path, metadata)
    anchor = data["initial_anchor"]
    if (metadata.get("d0_mode") != "independent"
            or metadata.get("anchor_sample_id") != str(anchor.get("sample_id"))
            or metadata.get("seed") != data.get("seed")):
        raise AutoConfigError(f"independent D0 provenance does not match config: {manifest}")
    if (config.get("circuit_info") or {}).get("circuit_type") == "LNA":
        from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec
        from ActiveLearning.onboarding.lna_runtime import (
            TARGET_RECEIPT_SHA256, load_al_target_v2, load_formal_lna,
        )

        rows = _load_jsonl(d0_path)
        cid = config["circuit_info"]["circuit_id"]
        native_root = d0_path.parent / "physical_attempts"
        source_specs = config["target_specs"]
        if config.get("al_experiment_id") in {
                "lna_target_v2_al_integration", "lna_target_v2_al_integration_pathfix"}:
            _condition, _binding, source_target = load_formal_lna(cid)
            _v2_condition, _v2_binding, v2_target = load_al_target_v2(cid)
            source_specs = source_target["targets"]
            if (config["target_specs"] != v2_target["targets"]
                    or hashlib.sha256(d0_path.read_bytes()).hexdigest()
                    != v2_target["existing_d0_jsonl_sha256"]):
                raise AutoConfigError("LNA Target V2 D0 source or target mismatch")
        if (metadata.get("circuit_type") != "LNA"
                or metadata.get("circuit_id") != cid
                or metadata.get("configuration_id") != config["configuration_id"]
                or metadata.get("target_specs") != source_specs
                or metadata.get("formal_target_receipt_sha256") != TARGET_RECEIPT_SHA256
                or metadata.get("records_sha256") != hashlib.sha256(d0_path.read_bytes()).hexdigest()
                or metadata.get("profiling_samples_imported") is not False
                or metadata.get("physical_attempt_root") != native_root.name
                or not native_root.is_dir()
                or len(rows) != data["n_samples"]
                or len({row.get("sample_id") for row in rows}) != len(rows)
                or sum(row.get("sampling_source") == "nominal" for row in rows) != 1
                or sum(row.get("sampling_source") == "local" for row in rows) != data["n_local"]
                or sum(row.get("sampling_source") == "global" for row in rows) != data["n_global"]
                or any(row.get("circuit_type") != "LNA"
                       or row.get("circuit_id") != cid
                       or row.get("configuration_id") != config["configuration_id"]
                       or row.get("data_source") != "independent_d0_new_evaluation"
                       or row.get("sampling_seed") != data["seed"]
                       or row.get("sampling_mode") != data["sampling_mode"]
                       or (row.get("status") or {}).get("meets_spec") is True and
                       check_meets_spec(row.get("metrics") or {}, source_specs)["meets_spec"] is not True
                       for row in rows)):
            raise AutoConfigError(f"LNA independent D0 provenance mismatch: {manifest}")
    if (config.get("circuit_info") or {}).get("circuit_type") == "SCIntegrator":
        from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec
        from ActiveLearning.onboarding.sc_integrator import historical_vector_overlaps

        target = config["sc_integrator_target"]
        rows = _load_jsonl(d0_path)
        if (metadata.get("circuit_type") != "SCIntegrator"
                or metadata.get("circuit_id") != config["circuit_info"]["circuit_id"]
                or metadata.get("configuration_id") != config["configuration_id"]
                or metadata.get("target_profile_id") != target["profile_id"]
                or metadata.get("K_target") != target["k_target"]
                or metadata.get("target_specs") != config["target_specs"]
                or metadata.get("fixture_sha256") != target["fixture_sha256"]
                or metadata.get("records_sha256") != hashlib.sha256(d0_path.read_bytes()).hexdigest()
                or metadata.get("profiling_samples_imported") is not False
                or metadata.get("historical_parameter_vector_overlap")
                != historical_vector_overlaps(rows, config["circuit_info"]["circuit_id"])
                or metadata.get("physical_attempt_ledger")
                != f"{d0_path.stem}_native/physical_attempt_ledger.jsonl"
                or len(rows) != data["n_samples"]
                or len({row.get("sample_id") for row in rows}) != len(rows)
                or len({json.dumps(row.get("params"), sort_keys=True) for row in rows}) != len(rows)
                or any(len(row.get("params") or {}) != (26 if config["circuit_info"]["circuit_id"] == "circuit_0662" else 30)
                       or set(row.get("normalized_params") or {}) != set(row.get("params") or {})
                       for row in rows)
                or sum(row.get("sampling_source") == "nominal" for row in rows) != 1
                or sum(row.get("sampling_source") == "local" for row in rows) != data["n_local"]
                or sum(row.get("sampling_source") == "global" for row in rows) != data["n_global"]
                or any(row.get("circuit_id") != config["circuit_info"]["circuit_id"]
                       or row.get("circuit_type") != "SCIntegrator"
                       or row.get("configuration_id") != config["configuration_id"]
                       or row.get("target_profile_id") != target["profile_id"]
                       or row.get("K_target") != target["k_target"]
                       or row.get("data_source") != "independent_d0_new_evaluation"
                       or row.get("sampling_seed") != data["seed"]
                       or row.get("sampling_mode") != data["sampling_mode"]
                       or "profil" in str(row.get("sampling_source", "")).lower()
                       or set(row.get("metrics") or {}) != set(target["measured_metrics"])
                       or (row.get("status", {}).get("meets_spec") is True and not (
                           row.get("status", {}).get("parameter_valid") is True
                           and row.get("status", {}).get("simulation_valid") is True
                           and row.get("status", {}).get("measurement_valid") is True
                           and row.get("status", {}).get("functional_valid") is True
                           and check_meets_spec(row["metrics"], config["target_specs"])["meets_spec"] is True
                       ))
                       for row in rows)):
            raise AutoConfigError(f"SCIntegrator independent D0 source closure mismatch: {manifest}")
        ledger_path = d0_path.parent / metadata["physical_attempt_ledger"]
        if not ledger_path.is_file():
            raise AutoConfigError(f"SCIntegrator D0 physical attempt ledger missing: {ledger_path}")
        events = _load_jsonl(ledger_path)
        starts = [event for event in events if event.get("event") == "physical_transient_started"]
        terminal = [event for event in events if event.get("event") in {
            "physical_transient_completed", "physical_transient_failed"}]
        if (not starts or len(starts) > config["sc_integrator_execution"]["d0_max_physical_attempts"]
                or [event.get("attempt") for event in starts] != list(range(1, len(starts) + 1))
                or len(terminal) != len(starts)
                or any(type(event.get("attempt")) is not int for event in terminal)
                or sorted(event.get("attempt") for event in terminal) != list(range(1, len(starts) + 1))
                or any(event.get("circuit_id") != config["circuit_info"]["circuit_id"]
                       or event.get("fixture_hash") != target["fixture_sha256"]
                       or event.get("execution_scope") != "production"
                       for event in starts)):
            raise AutoConfigError(f"SCIntegrator D0 physical attempt ledger mismatch: {ledger_path}")
        if not any(row.get("status", {}).get("parameter_valid") is True
                   and row.get("status", {}).get("simulation_valid") is True
                   and row.get("status", {}).get("measurement_valid") is True
                   and row.get("status", {}).get("functional_valid") is True
                   for row in rows):
            raise AutoConfigError("SCIntegrator D0 has no usable functional-valid observation for AL")
    if (config.get("circuit_info") or {}).get("circuit_type") == "LDO":
        selection = _configure_ldo_selection(
            config,
            {"performance_template": _ROOT / "circuit_types/LDO/performance_template.yaml"},
            None,
            config["circuit_info"]["circuit_id"],
        )
        selected = set(selection.plan.selected_metrics)
        rows = _load_jsonl(d0_path)
        if (metadata.get("selected_metrics") != list(selection.plan.selected_metrics)
                or metadata.get("target_specs") != selection.target_specs
                or metadata.get("measurement") != config.get("measurement")
                or any(set(row.get("metrics") or {}) != selected for row in rows)):
            raise AutoConfigError(f"LDO independent D0 selection mismatch: {manifest}")
        if config.get("production_integration") == "ldo_0512_l5c_v1":
            _assert_ldo_0512_frozen_s0(config, "LDO", "circuit_0512")
            if (metadata.get("circuit_type") != "LDO"
                    or metadata.get("circuit_id") != "circuit_0512"
                    or metadata.get("benchmark_version") != config["benchmark_version"]
                    or metadata.get("s0_sha256") !=
                    "d2c2b4bc23d354cdc8bd9cdc2b774d05eb9b5cd0b6b640c1bb1ea2414435e858"
                    or metadata.get("stage_ab_approval_sha256") !=
                    config["parameter_space_identity"]["approval_sha256"]
                    or metadata.get("records_sha256") != hashlib.sha256(
                        d0_path.read_bytes()).hexdigest()
                    or metadata.get("profiling_samples_imported") is not False
                    or len(rows) != 20
                    or len({row.get("sample_id") for row in rows}) != 20
                    or sum(row.get("sampling_source") == "nominal" for row in rows) != 1
                    or sum(row.get("sampling_source") == "local" for row in rows) != 10
                    or sum(row.get("sampling_source") == "global" for row in rows) != 9
                    or any("profil" in str(row.get("sampling_source", "")).lower()
                           or row.get("anchor_source") not in {None, "nominal"}
                           for row in rows)):
                raise AutoConfigError(f"LDO production D0 provenance mismatch: {manifest}")
            if any(row.get("data_source") != "independent_d0_new_evaluation"
                   or row.get("circuit_type") != "LDO"
                   or row.get("circuit_id") != "circuit_0512"
                   or row.get("sampling_seed") != 42
                   or row.get("sampling_mode") != "v3"
                   for row in rows):
                raise AutoConfigError(f"LDO production D0 record identity mismatch: {d0_path}")
    if (config.get("configuration_id") is not None
            and config.get("configuration_id") ==
            "book625_ideal_current_core_fixed150u_v1"):
        from ActiveLearning.book625_target import (
            PROFILE_MANIFEST_SHA256, PROFILE_RECORDS_SHA256)

        if (metadata.get("configuration_id") != config["configuration_id"]
                or metadata.get("target_profile_id") != config.get("target_profile_id")
                or metadata.get("reference_voltage_target_v") != config.get("reference_voltage_target_v")
                or metadata.get("target_specs") != _configured_targets(config)
                or metadata.get("profiling_candidate_manifest_sha256") != PROFILE_MANIFEST_SHA256
                or metadata.get("profiling_records_sha256") != PROFILE_RECORDS_SHA256
                or metadata.get("profiling_is_target_evidence_only") is not True
                or metadata.get("generated_config") != "../" +
                    config["target_provenance"]["generated_config"]
                or metadata.get("records_sha256") != hashlib.sha256(
                    d0_path.read_bytes()).hexdigest()
                or metadata.get("records_sha256") != data.get("d0_records_sha256")):
            raise AutoConfigError(f"independent D0 target identity mismatch: {manifest}")
        records = _load_jsonl(d0_path)
        if len(records) != 20 or len({row.get("sample_id") for row in records}) != 20:
            raise AutoConfigError(f"Book625 independent D0 requires 20 unique rows: {d0_path}")
        for record in records:
            if (record.get("configuration_id") != config["configuration_id"]
                    or record.get("target_profile_id") != config.get("target_profile_id")
                    or record.get("circuit_type") != "VoltageReference"
                    or record.get("circuit_id") != "circuit_0489"
                    or record.get("reference_voltage_target_v") != config["reference_voltage_target_v"]
                    or record.get("data_source") != "independent_d0_new_evaluation"
                    or record.get("sampling_seed") != 1049
                    or record.get("sampling_mode") != "v3"
                    or set(record.get("params") or {}) != {"R0", "R1", "R2"}):
                raise AutoConfigError(f"independent D0 row identity mismatch: {d0_path}")
        from ActiveLearning.book625_target import summarize_d0_feasibility
        if summarize_d0_feasibility(records, config)["s0_feasible_count"] != 0:
            raise AutoConfigError("Book625 approved independent D0 must have zero S0 passes")


def _inspect_experiment_config(circuit_type, circuit_id, config_path=None, runtime=None):
    """Load optional experiment targets for config-only inspection.

    Structural AutoConfig remains usable for circuits that have not yet received
    an experiment configuration.  When a config exists, its targets are parsed
    through the same generic schema used by D0 and Active Learning.
    """

    paths = _resolve_paths(circuit_type, circuit_id, config_path, runtime)
    if not paths["config"].is_file():
        return None
    config = _load_experiment_config(paths["config"], circuit_type, circuit_id)
    if circuit_type == "Oscillator":
        if paths["config"].name in {"al_pilot_v1.yaml", "al_pilot_v2.yaml"}:
            from ActiveLearning.onboarding.oscillator_al_pilot import validate_pilot
            validate_pilot(runtime or _runtime_for_config(circuit_type, circuit_id, config_path),
                           paths["config"])
            verify_manifest = None
        elif paths["config"].name == "formal_d0_v1.yaml":
            from ActiveLearning.onboarding.oscillator_formal_d0 import verify_manifest
        else:
            from ActiveLearning.onboarding.oscillator_limited_d0 import verify_manifest
        if verify_manifest is not None:
            verify_manifest(
                runtime or _runtime_for_config(circuit_type, circuit_id, config_path),
                paths["config"],
            )
    _assert_ldo_0512_frozen_s0(config, circuit_type, circuit_id)
    if (circuit_type, circuit_id) == ("LDO", "circuit_0512") and "frozen_target" in config:
        _validate_ldo_production_config(config, runtime)
    experiment = {
        "config_path": paths["config"].resolve(),
        "config": config,
        "target_specs": (
            _configure_ldo_selection(config, paths, None, circuit_id).target_specs
            if circuit_type == "LDO" else _experiment_targets(config, circuit_type)
        ),
    }
    if (config.get("data") or {}).get("d0_mode") is not None:
        experiment["resolved_d0_path"] = _resolve_experiment(
            circuit_type, circuit_id, config_path,
            runtime if circuit_type in {"SCIntegrator", "SCAmplifier", "SCFilter", "LNA"} else None,
        )[3].resolve()
        if config.get("production_integration") == "ldo_0512_l5c_v1":
            _check_independent_d0(config, experiment["resolved_d0_path"])
    return experiment


def initialize_experiment_d0(
    circuit_type,
    circuit_id,
    *,
    config_path=None,
    runtime_config=None,
    allow_oscillator_limited_d0=False,
    allow_oscillator_formal_d0=False,
):
    """Initialize the experiment D0 without entering the Active Learning loop."""

    if (circuit_type, circuit_id) == ("VoltageReference", "circuit_0490"):
        raise AutoConfigError("AG626 D0 requires the explicit isolated ag626_d0 workflow")
    if (circuit_type, circuit_id) == ("LDO", "circuit_2381"):
        raise AutoConfigError("circuit_2381 four-constraint S0 is review-only; D0 is not authorized")
    runtime = runtime_config or _runtime_for_config(circuit_type, circuit_id, config_path)
    paths, config, target_specs, d0_path = _resolve_experiment(
        circuit_type,
        circuit_id,
        config_path,
        runtime,
    )
    if circuit_type == "Oscillator":
        if (allow_oscillator_limited_d0 == allow_oscillator_formal_d0
                or config_path is None):
            raise AutoConfigError(
                "Oscillator physical D0 requires --d0-only, explicit --config, "
                "and exactly one of --oscillator-limited-d0-v1 or "
                "--oscillator-formal-d0-v1"
            )
        if allow_oscillator_formal_d0:
            from ActiveLearning.onboarding.oscillator_formal_d0 import bind_execution
        else:
            from ActiveLearning.onboarding.oscillator_limited_d0 import bind_execution

        runtime = bind_execution(runtime, paths["config"], d0_path)
    if circuit_type == "SCIntegrator" and config.get("al_experiment_id") is not None:
        raise AutoConfigError("SCIntegrator AL5 is reuse-only; --d0-only is forbidden")
    if circuit_type == "SCAmplifier" and not d0_path.is_file():
        from ActiveLearning.onboarding.sc_amplifier_d0 import bind_authorized_d0_backend

        bind_authorized_d0_backend(runtime, config, paths["config"], d0_path)
    if circuit_type == "SampleHold":
        from ActiveLearning.onboarding.sample_hold_batch import (
            SampleHoldBatchExecutor, verify_frozen_candidate_plan,
        )

        data = config.get("data") or {}
        if data.get("d0_mode") != "independent" or config.get("target_status") != "exploratory_unfrozen":
            raise AutoConfigError("SampleHold D0 requires explicit target-free independent configuration")
        verify_frozen_candidate_plan(runtime, paths["config"], data)
    _assert_ldo_0512_frozen_s0(config, circuit_type, circuit_id)
    if d0_path.is_file():
        if circuit_type == "Oscillator":
            csv_path = d0_path.with_suffix(".csv")
            manifest_path = d0_path.with_name(d0_path.stem + "_initialization.json")
            if not csv_path.exists() and not manifest_path.exists():
                result = initialize_configured_d0(
                    runtime, config, target_specs, d0_path)
                return {**result, "created": True, "target_specs": target_specs}
            if not csv_path.is_file() or not manifest_path.is_file():
                raise AutoConfigError("Oscillator D0 partial final artifacts are inconsistent")
        if circuit_type == "SampleHold":
            data = config["data"]
            completion = (Path(data["batch_output_root"]).resolve()
                          / data["batch_experiment_id"] / "batch_completion.json")
            if not completion.exists():
                executor = SampleHoldBatchExecutor(runtime, paths["config"], data)
                csv_path = d0_path.with_suffix(".csv")
                manifest = d0_path.with_name(d0_path.stem + "_initialization.json")
                if csv_path.is_file() and manifest.is_file():
                    # A crash after all shared artifacts were saved can be finalized
                    # only by reconciling the original per-candidate attempt ledger.
                    executor.finalize(d0_path, data["n_samples"])
                elif not csv_path.exists() and not manifest.exists():
                    runtime.testbench_config["_d0_executor"] = executor
                    result = initialize_configured_d0(
                        runtime, config, target_specs, d0_path)
                    return {**result, "created": True, "target_specs": target_specs}
                else:
                    raise AutoConfigError("partial SampleHold D0 final artifacts are inconsistent")
        _check_independent_d0(config, d0_path)
        if circuit_type == "Oscillator":
            if allow_oscillator_formal_d0:
                from ActiveLearning.onboarding.oscillator_formal_d0 import verify_completed
            else:
                from ActiveLearning.onboarding.oscillator_limited_d0 import verify_completed

            verify_completed(runtime, config, d0_path)
        manifest = d0_path.with_name(d0_path.stem + "_initialization.json")
        return {
            "records": _load_jsonl(d0_path),
            "artifacts": {
                "jsonl": d0_path.resolve(),
                **({"manifest": manifest.resolve()} if manifest.is_file() else {}),
            },
            "sampling": None,
            "created": False,
            "target_specs": target_specs,
            "d0_mode": (config.get("data") or {}).get("d0_mode", "configured"),
            "anchor_sample_id": ((config.get("data") or {}).get("initial_anchor") or {}).get("sample_id"),
        }
    if getattr(runtime, "configuration_id", None) == "book625_ideal_current_core_fixed150u_v1":
        raise AutoConfigError("Book625 approved D0 is missing; regeneration is forbidden")
    if (config.get("data") or {}).get("d0_mode") == "reuse":
        raise AutoConfigError(f"reused D0 is not available: {d0_path}")
    if circuit_type == "SampleHold":
        data = config["data"]
        completion = (Path(data["batch_output_root"]).resolve()
                      / data["batch_experiment_id"] / "batch_completion.json")
        if completion.exists():
            raise AutoConfigError("completed SampleHold batch cannot regenerate missing D0")
        runtime.testbench_config["_d0_executor"] = SampleHoldBatchExecutor(
            runtime, paths["config"], data)
    if circuit_type == "LNA":
        native_root = d0_path.parent / "physical_attempts"
        if native_root.exists():
            raise AutoConfigError("LNA prior D0 physical attempts exist; automatic replay is forbidden")
        runtime.testbench_config["physical_output_root"] = str(native_root)
    result = initialize_configured_d0(
        runtime,
        config,
        target_specs,
        d0_path,
    )
    return {**result, "created": True, "target_specs": target_specs}


def _configured_circuit_info(parameter_template, config, runtime):
    circuit_info = dict(
        parameter_template.get("circuit", {
            "circuit_type": runtime.circuit_type,
            "circuit_id": runtime.circuit_id,
        }) if runtime.circuit_type == "Oscillator" else parameter_template["circuit"]
    )
    circuit_info.update(config.get("circuit_info", {}))
    if runtime.circuit_type == "SCFilter" and config.get("target_schema_version") == "scfilter_two_point_v2":
        two_point = runtime.testbench_config["sc_filter_measurement_config"]
        circuit_info.update({
            "target_schema_version": "scfilter_two_point_v2",
            "filter_type": two_point["filter_type"],
            "reference_frequency_hz": two_point["measurement"]["reference_frequency_hz"],
            "comparison_frequency_hz": two_point["measurement"]["comparison_frequency_hz"],
            "target_status": two_point["target_status"],
        })
    if runtime.circuit_type == "SCIntegrator":
        target = config["sc_integrator_target"]
        circuit_info.update({
            "configuration_id": config["configuration_id"],
            "K_target": target["k_target"],
            "fixture_sha256": target["fixture_sha256"],
            "protocol": deepcopy(runtime.testbench_config["protocol"]),
            "diagnostic_only_metrics": list(target["diagnostic_only_metrics"]),
        })
        if circuit_info.get("prompt_version") == "sc_integrator_v2":
            circuit_info["prompt_target_specs"] = deepcopy(config["target_specs"])
    if runtime.circuit_type == "SCAmplifier":
        target = config["sc_amplifier_target"]
        circuit_info.update({
            "configuration_id": config["configuration_id"],
            "gain_target": target["gain_target"],
            "gain_target_is_signed": target["gain_target_is_signed"],
            "headroom_constraint": deepcopy(
                config["target_specs"]["output_headroom_v"]
            ),
            "active_metrics": list(target["active_metrics"]),
            "fixed_operating_conditions": deepcopy(runtime.operating_conditions),
        })
    if runtime.circuit_type == "LDO":
        if config.get("production_integration") == "ldo_0512_l5c_v1":
            circuit_info["configuration_id"] = config["configuration_id"]
        from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_runtime_ldo_selection

        selection = compile_runtime_ldo_selection(runtime)
        circuit_info["selected_performance_metrics"] = {
            name: deepcopy(selection.performance_template["performance_template"]["metrics"][name])
            for name in selection.plan.selected_metrics
        }
        circuit_info["testbench_contract"] = deepcopy(runtime.testbench_config)
    if getattr(runtime, "configuration_id", None) == "book625_ideal_current_core_fixed150u_v1":
        circuit_info.update({
            "configuration_id": runtime.configuration_id,
            "target_profile_id": config["target_profile_id"],
            "reference_voltage_target_v": config["reference_voltage_target_v"],
            "fixed_excitation": deepcopy(runtime.operating_conditions),
            "temperature_protocol": deepcopy(runtime.testbench_config),
            "reference_measurement": runtime.semantic_mapping.to_dict(),
            "fixed_device_model": "NPN_IDEAL",
            "fixed_bjt_effective_areas": {"Q0": 1, "Q1": 10, "Q2": 1},
        })
    if runtime.circuit_type == "Filter":
        # Both LLM prompt builders receive circuit_info. Pass the active
        # circuit-specific evaluator contract, not duplicated prompt constants.
        circuit_info["testbench_contract"] = deepcopy(runtime.testbench_config)
        active_names = set(parameter_template["optimization_space"]["variables"])
        circuit_info["optimization_parameter_metadata"] = {
            item["name"]: {
                "unit": item.get("unit"),
                "scale": item["admissible_range"].get("scale"),
            }
            for item in parameter_template["parameters"]
            if item["name"] in active_names
        }
    if runtime.circuit_type == "PA":
        # The reviewed fixture, not the prompt, owns these measurement roles.
        circuit_info["reviewed_measurement"] = runtime.semantic_mapping.to_dict()
    return circuit_info


def run_configured_active_learning(
    circuit_type,
    circuit_id,
    *,
    config_path=None,
    llm_client=None,
    runtime_config=None,
    runs_root=None,
    run_context_callback=None,
    require_existing_d0=False,
    expected_config_sha256=None,
    expected_d0_sha256=None,
    max_iterations_override=None,
    allow_oscillator_al_pilot=False,
    allow_oscillator_al_pilot_v2=False,
):
    """Auto-configure one circuit and delegate to the unchanged AL loop."""
    # Explicit routing only; missing algorithm preserves the legacy path.
    if config_path is not None and Path(config_path).is_file():
        from ActiveLearning.simplified.orchestrator import configured_algorithm, run_configured_simplified
        if configured_algorithm(_load_yaml(config_path)) == "simplified_v1":
            return run_configured_simplified(
                circuit_type, circuit_id, config_path=config_path, runtime_config=runtime_config,
                llm_client=llm_client, runs_root=runs_root, run_context_callback=run_context_callback,
                require_existing_d0=require_existing_d0, expected_config_sha256=expected_config_sha256,
                expected_d0_sha256=expected_d0_sha256, max_iterations_override=max_iterations_override,
                allow_oscillator_al_pilot=allow_oscillator_al_pilot,
                allow_oscillator_al_pilot_v2=allow_oscillator_al_pilot_v2)
    if circuit_type == "Oscillator":
        if (allow_oscillator_al_pilot == allow_oscillator_al_pilot_v2
                or config_path is None
                or runs_root is not None or max_iterations_override is not None
                or run_context_callback is not None or expected_config_sha256 is not None
                or expected_d0_sha256 is not None):
            raise AutoConfigError("Oscillator AL is not approved without the explicit unmodified pilot gate")
        from ActiveLearning.onboarding.oscillator_al_pilot import validate_pilot
        if (allow_oscillator_al_pilot_v2 and circuit_id not in {"circuit_0296", "circuit_0970"}) or (
                allow_oscillator_al_pilot and circuit_id not in {"circuit_0279", "circuit_0673"}):
            raise AutoConfigError("Oscillator AL pilot version/circuit mismatch")
    elif allow_oscillator_al_pilot or allow_oscillator_al_pilot_v2:
        raise AutoConfigError("Oscillator AL pilot gate cannot be used for another circuit type")
    if (circuit_type, circuit_id) == ("VoltageReference", "circuit_0490"):
        raise AutoConfigError("AG626 live AL remains disabled pending separate approval")
    if (circuit_type, circuit_id) == ("LDO", "circuit_2381"):
        raise AutoConfigError("circuit_2381 four-constraint S0 is review-only; AL is not authorized")
    if expected_config_sha256 is not None:
        if config_path is None or not Path(config_path).is_file() or hashlib.sha256(
                Path(config_path).read_bytes()).hexdigest() != expected_config_sha256:
            raise AutoConfigError("frozen AL config fingerprint mismatch")
    runtime = runtime_config or _runtime_for_config(circuit_type, circuit_id, config_path)
    if circuit_type == "Oscillator":
        oscillator_pilot_config = validate_pilot(runtime, config_path)
        from ActiveLearning.onboarding.oscillator_formal_d0 import load_plan
        _, runtime, _ = load_plan(runtime, Path(config_path).parent / "formal_d0_v1.yaml")
        if circuit_id == "circuit_0970":
            from ActiveLearning.onboarding.oscillator import select_oscillator_measurement_window

            select_oscillator_measurement_window(runtime, "fixed_v2")
            runtime.testbench_config["frequency_target_hz"] = oscillator_pilot_config["frequency_target_hz"]
    paths, config, target_specs, d0_path = _resolve_experiment(
        circuit_type,
        circuit_id,
        config_path,
        runtime,
    )
    from ActiveLearning.simplified.orchestrator import configured_algorithm, run_configured_simplified
    if configured_algorithm(config) == "simplified_v1":
        return run_configured_simplified(
            circuit_type, circuit_id, config_path=paths["config"], runtime_config=runtime,
            llm_client=llm_client, runs_root=runs_root, run_context_callback=run_context_callback,
            require_existing_d0=require_existing_d0, expected_config_sha256=expected_config_sha256,
            expected_d0_sha256=expected_d0_sha256, max_iterations_override=max_iterations_override)
    _assert_ldo_0512_frozen_s0(config, circuit_type, circuit_id)
    if (circuit_type == "LNA"
            and config.get("al_experiment_id") in {
                "lna_target_v2_al_integration", "lna_target_v2_al_integration_pathfix"}
            and (runs_root is not None or max_iterations_override is not None)):
        raise AutoConfigError("LNA Target V2 forbids output and iteration overrides")
    if circuit_type == "Mixer" and (runs_root is not None or max_iterations_override is not None):
        raise AutoConfigError("Mixer frozen AL output and five-iteration budget cannot be overridden")
    if (circuit_type, circuit_id) == ("VoltageReference", "circuit_0489"):
        if (config.get("target_frozen_for_al") is not True
                or not isinstance(config.get("target_approval"), dict)
                or not config["target_approval"].get("approved_by")
                or not config["target_approval"].get("evidence")):
            raise AutoConfigError("Book625 AL requires a separately approved frozen target")
        required_provider = config.get("llm_provider")
        selected_provider = os.getenv("AL_LLM_PROVIDER", "openai").strip().lower()
        if required_provider is not None and (
                required_provider != "openai" or selected_provider != required_provider):
            raise AutoConfigError("Book625 local AL requires the configured openai provider")
        if not d0_path.is_file():
            raise AutoConfigError("Book625 AL requires the existing approved D0; regeneration is forbidden")
    parameter_template = runtime.param_template
    performance_template = _load_yaml(paths["performance_template"])
    if circuit_type == "Oscillator":
        performance_template = _load_yaml(
            paths["config"].parent / config["performance_template"])
    if circuit_type == "LDO":
        from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_runtime_ldo_selection

        selection = compile_runtime_ldo_selection(runtime)
        if selection.target_specs != target_specs:
            raise ValueError("LDO runtime selection and experiment targets differ")
        performance_template = selection.performance_template
    if circuit_type in {"PA", "LNA"}:
        # Keep the shared measurement template intact; only approved targets
        # are prediction/acquisition metrics for this experiment.
        performance_template = deepcopy(performance_template)
        performance_template["performance_template"]["active_metrics"] = list(target_specs)
    if circuit_type == "SCIntegrator":
        # All five metrics remain measured and persisted. Only the two frozen
        # constraints are prediction/acquisition objectives.
        performance_template = deepcopy(performance_template)
        performance_template["performance_template"]["active_metrics"] = list(target_specs)
    if circuit_type == "SCFilter" and config.get("target_schema_version") == "scfilter_two_point_v2":
        performance_template = deepcopy(performance_template)
        performance_template["performance_template"]["active_metrics"] = list(target_specs)
    if not d0_path.is_file():
        if circuit_type == "SCIntegrator":
            raise AutoConfigError("SCIntegrator AL requires a completed independent D0; run --d0-only separately")
        if require_existing_d0 or expected_d0_sha256 is not None:
            raise AutoConfigError("batch AL requires the existing frozen D0")
        if ((config.get("data") or {}).get("initialize_if_missing") is True
                and (config.get("data") or {}).get("d0_mode") != "reuse"):
            initialize_configured_d0(runtime, config, target_specs, d0_path)
        else:
            raise AutoConfigError(
                f"AutoConfig succeeded for {circuit_type}/{circuit_id}, but D0 is not "
                f"available: {d0_path}"
            )
    if expected_d0_sha256 is not None and hashlib.sha256(
            d0_path.read_bytes()).hexdigest() != expected_d0_sha256:
        raise AutoConfigError("frozen D0 fingerprint mismatch")
    if circuit_type == "PA" and (config.get("data") or {}).get("expected_d0_sha256"):
        if hashlib.sha256(d0_path.read_bytes()).hexdigest() != config["data"]["expected_d0_sha256"]:
            raise AutoConfigError("PA frozen D0 fingerprint mismatch")
    _check_independent_d0(config, d0_path)
    records = _load_jsonl(d0_path)
    if circuit_type == "SCFilter" and config.get("target_schema_version") == "scfilter_two_point_v2":
        from ActiveLearning.onboarding.sc_filter_target_v2 import relabel_saved_d0

        records = relabel_saved_d0(
            records, runtime.testbench_config["sc_filter_measurement_config"], target_specs)
        if config.get("al_experiment_id") in {"sc_filter_0647_limited_al_canary_v1",
                                              "sc_filter_0647_limited_al_hybrid_v1",
                                              "sc_filter_0650_limited_al_canary_v1",
                                              "sc_filter_0650_limited_al_hybrid_v1",
                                              "sc_filter_0650_limited_al_hybrid_v1_clean_run_001",
                                              "sc_filter_0650_limited_al_hybrid_v1_clean_run_002"}:
            from ActiveLearning.sc_filter_al_backend import validate_experiment

            if (config.get("al_experiment_id") == "sc_filter_0647_limited_al_hybrid_v1"
                    and paths["config"].resolve() != (_REPOSITORY_ROOT /
                        "ActiveLearning/experiments/SCFilter/circuit_0647/limited_al_canary_hybrid_v1.yaml").resolve()):
                raise AutoConfigError("SCFilter Hybrid reviewed config path mismatch")
            if (config.get("al_experiment_id") == "sc_filter_0650_limited_al_hybrid_v1"
                    and paths["config"].resolve() != (_REPOSITORY_ROOT /
                        "ActiveLearning/experiments/SCFilter/circuit_0650/limited_al_canary_hybrid_v1.yaml").resolve()):
                raise AutoConfigError("SCFilter 0650 Hybrid reviewed config path mismatch")
            if (config.get("al_experiment_id") == "sc_filter_0650_limited_al_hybrid_v1_clean_run_001"
                    and paths["config"].resolve() != (_REPOSITORY_ROOT /
                        "ActiveLearning/experiments/SCFilter/circuit_0650/limited_al_canary_hybrid_v1_clean_run_001.yaml").resolve()):
                raise AutoConfigError("SCFilter 0650 clean Hybrid reviewed config path mismatch")
            if (config.get("al_experiment_id") == "sc_filter_0650_limited_al_hybrid_v1_clean_run_002"
                    and paths["config"].resolve() != (_REPOSITORY_ROOT /
                        "ActiveLearning/experiments/SCFilter/circuit_0650/limited_al_canary_hybrid_v1_clean_run_002.yaml").resolve()):
                raise AutoConfigError("SCFilter 0650 clean Hybrid reviewed config path mismatch")
            if runs_root is not None or max_iterations_override is not None:
                raise AutoConfigError("SCFilter limited AL run overrides are forbidden")
            validate_experiment(config, runtime, d0_path, records, require_llm=True)
        elif runtime.testbench_config.get("_sc_filter_backend") is None:
            raise AutoConfigError(
                "SCFilter AL requires a bound isolated native backend and physical ledger "
                "before LLM requests"
            )
    if circuit_type == "SCAmplifier":
        from ActiveLearning.onboarding.sc_amplifier_al import validate_al_authorization

        # This happens before creating a run directory or constructing an LLM
        # client/backend.  The review overlay is intentionally non-executable.
        validate_al_authorization(config, paths["config"], d0_path)
        from ActiveLearning.sc_amplifier_prompt_v1 import relabel_records_for_experiment

        records = relabel_records_for_experiment(
            records,
            _configured_circuit_info(runtime.param_template, config, runtime),
            target_specs,
        )
    candidate_expander = None
    if circuit_type == "SCIntegrator" and (config.get("data_expansion") or {}).get("mode") == "sc_integrator_hybrid_v1":
        from ActiveLearning.sc_integrator_hybrid_expansion import HybridCandidateExpander

        candidate_expander = HybridCandidateExpander(
            circuit_id, records,
            expected_generator_sha256=config["data_expansion"]["generator_sha256"],
        )
    if circuit_type == "SCAmplifier" and (config.get("data_expansion") or {}).get("mode") == "sc_amplifier_0269_hybrid_v1":
        from ActiveLearning.sc_amplifier_hybrid_expansion import HybridCandidateExpander as SCAmplifierHybridCandidateExpander

        candidate_expander = SCAmplifierHybridCandidateExpander(
            circuit_id, records,
            expected_generator_sha256=config["data_expansion"]["generator_sha256"],
        )
    if circuit_type == "SCFilter" and (config.get("data_expansion") or {}).get("mode") == "sc_filter_hybrid_v1":
        if circuit_id == "circuit_0650":
            from ActiveLearning.sc_filter_0650_hybrid_expansion import HybridCandidateExpander as SCFilterHybridCandidateExpander

            candidate_expander = SCFilterHybridCandidateExpander(
                circuit_id, records,
                expected_generator_sha256=config["data_expansion"]["generator_sha256"],
                expected_grouping_sha256=config["data_expansion"]["grouping_sha256"],
                d0_file_sha256=hashlib.sha256(d0_path.read_bytes()).hexdigest(),
            )
        else:
            from ActiveLearning.sc_filter_hybrid_expansion import HybridCandidateExpander as SCFilterHybridCandidateExpander

            candidate_expander = SCFilterHybridCandidateExpander(
                circuit_id, records,
                expected_generator_sha256=config["data_expansion"]["generator_sha256"],
                d0_file_sha256=hashlib.sha256(d0_path.read_bytes()).hexdigest(),
            )
    circuit_info = _configured_circuit_info(parameter_template, config, runtime)
    if circuit_type == "Oscillator":
        circuit_info.update({
            "target_frequency_hz": config["frequency_target_hz"],
            "active_objective": "minimize frequency_error",
            "target_specs": target_specs,
        })
    settings = config.get("active_learning", {})
    effective_settings = {
        "max_iterations": settings.get("max_iterations", 10),
        "stop_on_meets_spec": settings.get("stop_on_meets_spec", True),
        "beta": settings.get("beta", 0.7),
        "acquisition_mode": settings.get(
            "acquisition_mode", "conservative_feasibility"
        ),
        "kappa": settings.get("kappa", 1.0),
        "context_k": settings.get("context_k", 5),
        "retrieval_k": settings.get("retrieval_k", 3),
        "committee_size": settings.get("committee_size", 5),
        "prediction_prompt_version": settings.get("prediction_prompt_version", "v1"),
        "data_expansion_seed": settings.get("data_expansion_seed", 42),
    }
    if circuit_type == "LDO":
        effective_settings["max_llm_logical_calls"] = settings.get("max_llm_logical_calls")
    if max_iterations_override is not None:
        if not isinstance(max_iterations_override, int) or max_iterations_override < 1:
            raise ValueError("max_iterations_override must be a positive integer")
        effective_settings["max_iterations"] = max_iterations_override
    if circuit_type == "LNA" and effective_settings["max_iterations"] > 5:
        raise AutoConfigError("LNA AL iteration override exceeds the frozen five-iteration cap")
    if circuit_type == "SCIntegrator" and (
            effective_settings["max_iterations"] > settings["max_iterations"]
            or 2 * effective_settings["max_iterations"]
            > config["sc_integrator_execution"]["al_max_physical_attempts"]):
        raise AutoConfigError("SCIntegrator iteration override exceeds frozen physical budget")
    if circuit_type == "SCAmplifier" and (
            effective_settings["max_iterations"] > settings["max_iterations"]
            or 2 * effective_settings["max_iterations"]
            > config["sc_amplifier_al_execution"]["max_physical_transient_attempts"]):
        raise AutoConfigError("SCAmplifier iteration override exceeds frozen physical budget")
    if not isinstance(effective_settings["stop_on_meets_spec"], bool):
        raise ValueError("active_learning.stop_on_meets_spec must be a boolean")
    sample_hold_executor = None
    if circuit_type == "SampleHold":
        sample_hold_executor = _validate_sample_hold_pilot(
            config, runtime, paths["config"], d0_path, target_specs,
            performance_template, effective_settings,
        )
    data_expansion_config = deepcopy(config.get("data_expansion") or {"mode": "v1"})
    if data_expansion_config.get("mode", "v1") not in {"v1", "v2"} and candidate_expander is None:
        raise ValueError("data_expansion.mode must be v1 or v2, or a reviewed Hybrid V1")
    data_expansion_config.setdefault("mode", "v1")
    if candidate_expander is not None and runs_root is not None:
        raise AutoConfigError("Hybrid runs root override is forbidden")
    validity_settings = {
        **VALIDITY_V1_DEFAULTS,
        **(config.get("validity") or {}),
    }
    configured_runs_root = (config.get("output") or {}).get("runs_root")
    selected_runs_root = (
        (_REPOSITORY_ROOT / configured_runs_root).resolve()
        if runs_root is None and configured_runs_root is not None else
        (_RUNS_ROOT if runs_root is None else Path(runs_root))
    )
    if circuit_type == "Oscillator":
        selected_runs_root = paths["config"].parent / config["output"]["output_dir"]
        try:
            selected_runs_root.mkdir(parents=False, exist_ok=False)
        except FileExistsError as error:
            raise AutoConfigError("Oscillator AL pilot output already claimed; replay is not approved") from error
    run_context = create_run_directory(
        selected_runs_root,
        circuit_type,
        circuit_id,
        effective_settings["acquisition_mode"],
        data_expansion_mode=data_expansion_config["mode"],
    )
    if circuit_type == "LNA":
        from ActiveLearning.physical_runtime import (
            claim_short_physical_root, preflight_physical_runtime,
        )

        pathfix = config.get("al_experiment_id") == "lna_target_v2_al_integration_pathfix"
        physical_root = (claim_short_physical_root(
            run_context["run_directory"], _RUNS_ROOT / "_pw") if pathfix
            else run_context["run_directory"] / "physical_attempts")
        if config.get("al_experiment_id") in {
                "lna_target_v2_al_integration", "lna_target_v2_al_integration_pathfix"}:
            # This generic filesystem/Job probe must complete before the
            # first Inverse Design request, including for legacy V2 paths.
            evidence = preflight_physical_runtime(physical_root)
            runtime.testbench_config["physical_runtime_preflight"] = evidence
        runtime.testbench_config["physical_output_root"] = str(physical_root)
        if pathfix:
            runtime.testbench_config["physical_logical_run_directory"] = str(run_context["run_directory"])
    if circuit_type == "SCIntegrator":
        # D0 and successive AL runs may share a Python runtime object, but
        # never their physical backend or its attempt ledger.
        runtime.testbench_config.pop("_sc_integrator_backend", None)
        runtime.testbench_config.update({
            "_sc_integrator_output_directory": str(run_context["run_directory"] / "native"),
            "_sc_integrator_max_physical_attempts":
                config["sc_integrator_execution"]["al_max_physical_attempts"],
        })
        if circuit_info.get("prompt_version") == "sc_integrator_v2":
            circuit_info["_prompt_audit_path"] = str(
                run_context["run_directory"] / "prompt_manifest.jsonl"
            )
    if circuit_type == "Mixer":
        runtime.testbench_config["_mixer_output_root"] = str(
            run_context["run_directory"] / "native"
        )
    if circuit_type == "Oscillator":
        from ActiveLearning.onboarding.oscillator_al_pilot import bind_pilot_backend
        bind_pilot_backend(runtime, run_context["run_directory"], allow_real_spice=True)
    if run_context_callback is not None:
        run_context_callback(run_context)
    effective_config = deepcopy(config)
    effective_config.setdefault(
        "target_source",
        "auto_generated" if (config.get("target_provenance") or {}).get("source") == "automatic_profiling_llm_v1"
        else "user_specified",
    )
    effective_config["circuit_info"] = circuit_info
    effective_config["target_specs"] = target_specs
    effective_config["active_learning"] = effective_settings
    effective_config["data_expansion"] = data_expansion_config
    effective_config["validity"] = validity_settings
    effective_config["autoconfig"] = runtime.summary()
    effective_config["data"] = {
        **deepcopy(config.get("data", {})),
        "resolved_d0_path": str(d0_path.resolve()),
    }
    if candidate_expander is not None:
        effective_config["data"]["resolved_d0_sha256"] = hashlib.sha256(
            d0_path.read_bytes()).hexdigest()
    if getattr(runtime, "configuration_id", None) == "book625_ideal_current_core_fixed150u_v1":
        effective_config["data"]["resolved_d0_sha256"] = hashlib.sha256(
            d0_path.read_bytes()).hexdigest()
        effective_config["parameter_template_sha256"] = hashlib.sha256(
            json.dumps(parameter_template, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False).encode("utf-8")
        ).hexdigest()
        provider_name = os.getenv("AL_LLM_PROVIDER", "openai").strip().lower()
        effective_config["llm_runtime_identity"] = (
            {"client": "injected", "provider": None, "model": None}
            if llm_client is not None else {
                "client": "configured_provider",
                "provider": provider_name,
                "model": (
                    os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
                    if provider_name == "gemini" else os.getenv("OPENAI_MODEL")
                ),
            }
        )
        effective_config["real_evaluator_identity"] = (
            "VoltageReferenceEvaluator_V1_Book625_34_temperature_points"
        )
    effective_config["output"] = {
        "run_id": run_context["run_id"],
        "run_directory": str(run_context["run_directory"].resolve()),
    }
    write_config_snapshot(run_context["run_directory"], effective_config)
    sc_filter_guard = None
    if circuit_type == "SCFilter" and (
            (circuit_id == "circuit_0647" and config.get("al_experiment_id") in {
                "sc_filter_0647_limited_al_canary_v1", "sc_filter_0647_limited_al_hybrid_v1"})
            or (circuit_id == "circuit_0650" and config.get("al_experiment_id") in {
                "sc_filter_0650_limited_al_canary_v1",
                "sc_filter_0650_limited_al_hybrid_v1",
                "sc_filter_0650_limited_al_hybrid_v1_clean_run_001",
                "sc_filter_0650_limited_al_hybrid_v1_clean_run_002"})):
        from ActiveLearning.sc_filter_al_backend import (
            ALPointBackend, AL_ROOT, HYBRID_ROOT, AL_0650_ROOT, HYBRID_0650_ROOT,
            CLEAN_HYBRID_0650_ROOT, CLEAN_HYBRID_0650_ROOT_002,
            SCFilterExecutionGuard,
        )

        selected_al_root = (CLEAN_HYBRID_0650_ROOT_002 if config.get("al_experiment_id") ==
                            "sc_filter_0650_limited_al_hybrid_v1_clean_run_002" else
                            CLEAN_HYBRID_0650_ROOT if config.get("al_experiment_id") ==
                            "sc_filter_0650_limited_al_hybrid_v1_clean_run_001" else
                            HYBRID_0650_ROOT if config.get("al_experiment_id") ==
                            "sc_filter_0650_limited_al_hybrid_v1" else
                            AL_0650_ROOT if circuit_id == "circuit_0650" else
                            HYBRID_ROOT if config.get("al_experiment_id") ==
                            "sc_filter_0647_limited_al_hybrid_v1" else AL_ROOT)
        selected_al_root.mkdir(parents=True, exist_ok=True)
        claim_path = selected_al_root / "execution_claim.json"
        with claim_path.open("x", encoding="utf-8") as stream:
            json.dump({"run_id": run_context["run_id"],
                       "config_sha256": hashlib.sha256(paths["config"].read_bytes()).hexdigest(),
                       "d0_sha256": hashlib.sha256(d0_path.read_bytes()).hexdigest(),
                       "run_directory": str(run_context["run_directory"])}, stream,
                      sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        backend = ALPointBackend(
            selected_al_root, runtime.testbench_config["sc_filter_measurement_config"],
            circuit_id=circuit_id)
        runtime.testbench_config["_sc_filter_backend"] = backend
        sc_filter_guard = SCFilterExecutionGuard(run_context["run_directory"], backend)
    if sample_hold_executor is not None:
        runtime.testbench_config["_al_executor"] = sample_hold_executor
    execution_guard = None
    if circuit_type == "SCAmplifier":
        from ActiveLearning.onboarding.sc_amplifier_al import build_execution_guard

        execution_guard = build_execution_guard(
            runtime, config, paths["config"], d0_path, run_context, records,
        )
    if sc_filter_guard is not None:
        execution_guard = sc_filter_guard

    result = run_active_learning(
        records=records,
        circuit_info=circuit_info,
        parameter_template=parameter_template,
        performance_template=performance_template,
        target_specs=target_specs,
        adapter=_load_adapter(circuit_type, circuit_id, runtime),
        runtime=runtime,
        max_iterations=effective_settings["max_iterations"],
        stop_on_meets_spec=effective_settings["stop_on_meets_spec"],
        beta=effective_settings["beta"],
        acquisition_mode=effective_settings["acquisition_mode"],
        context_k=effective_settings["context_k"],
        retrieval_k=effective_settings["retrieval_k"],
        committee_size=effective_settings["committee_size"],
        prediction_prompt_version=effective_settings["prediction_prompt_version"],
        data_expansion_seed=effective_settings["data_expansion_seed"],
        data_expansion_config=data_expansion_config,
        **({"candidate_expander": candidate_expander} if candidate_expander is not None else {}),
        output_dir=run_context["run_directory"],
        run_id=run_context["run_id"],
        llm_client=llm_client,
        validity_config=validity_settings,
        max_llm_logical_calls=effective_settings.get("max_llm_logical_calls"),
        execution_guard=execution_guard,
        frequency_target_hz=(config["frequency_target_hz"] if circuit_type == "Oscillator" else None),
        require_full_joint_validity=(circuit_type in {"Oscillator", "Mixer"}),
    )
    if sample_hold_executor is not None:
        result["sample_hold_pilot_execution"] = (
            sample_hold_executor.execution_statistics()
        )
    if execution_guard is not None:
        result["sc_amplifier_al_execution" if circuit_type == "SCAmplifier"
               else "sc_filter_al_execution"] = execution_guard.complete(result)
    write_completed_run(
        selected_runs_root,
        run_context,
        result,
        circuit_type=circuit_type,
        circuit_id=circuit_id,
        acquisition_mode=effective_settings["acquisition_mode"],
        data_expansion_mode=data_expansion_config["mode"],
        benchmark_version=config.get("benchmark_version"),
    )
    return result


def _print_summary(circuit_type, circuit_id, result):
    if result.get("algorithm") == "simplified_v1":
        print(json.dumps({key: value for key, value in result.items()
                          if key not in {"records", "round_log"}},
                         ensure_ascii=False, default=float))
        return
    print(f"circuit_type: {circuit_type}")
    print(f"circuit_id: {circuit_id}")
    print(f"iterations_completed: {result['iterations_completed']}")
    print(f"stop_reason: {result['stop_reason']}")
    if "stop_on_meets_spec" in result:
        print(f"stop_on_meets_spec: {result['stop_on_meets_spec']}")
    if "total_timing" in result:
        print("total_timing: " + json.dumps(result["total_timing"], default=float))
        print("total_tokens: " + json.dumps(result["total_tokens"]))
        print(f"llm_calls: {result['llm_calls']}")
    final_record = result["best_or_final_record"]
    if final_record is not None:
        status = final_record["status"]
        print(f"simulation_valid: {status['simulation_valid']}")
        print(f"meets_spec: {status['meets_spec']}")
        print(
            "metrics: "
            + json.dumps(final_record["metrics"], ensure_ascii=False, default=float)
        )


def _print_autoconfig_summary(runtime):
    summary = runtime.summary()
    semantic = summary["semantic_mapping"]
    print("AutoConfig:")
    print(f"  circuit_id: {summary['circuit_id']}")
    print(f"  circuit_type: {summary['circuit_type']}")
    print(f"  parameters: {summary['parameters']}")
    print(f"  auto_bound: {summary['auto_bound']}")
    print(f"  unresolved: {summary['unresolved']}")
    print(f"  simulator: {summary['simulator']}")
    print(f"  semantic_resolver: {summary['semantic_resolver']}")
    print(f"  evaluator: {summary['evaluator']}")
    print(f"  functional_validator: {summary['functional_validator']}")
    print(f"  performance_template: {summary['performance_template']}")
    print(f"  parameter_source: {summary['parameter_source']}")
    print("  parameter_nominals:")
    for parameter in runtime.runtime_parameters:
        print(f"    {parameter.name}: {parameter.nominal}")
    print("  operating_conditions:")
    for name, value in summary["operating_conditions"].items():
        print(f"    {name}: {value}")
    print("  testbench:")
    rendered_testbench = yaml.safe_dump(
        summary["testbench"],
        sort_keys=False,
        default_flow_style=False,
    ).rstrip()
    for line in rendered_testbench.splitlines():
        print(f"    {line}")
    print("  semantic_mapping:")
    if "reference_current_measurement" in semantic:
        reference = semantic["reference_current_measurement"]
        output = semantic["output_current_measurement"]
        print("    reference_current:")
        print(f"      type: {reference['type']}")
        print(f"      element: {reference['element']}")
        print(f"      measurement: {reference['section']}/{reference['name']}")
        print("      evidence:")
        for item in reference["evidence"]:
            print(f"        - {item}")
        excitation = semantic.get("reference_excitation")
        print("    reference_excitation:")
        if excitation is None:
            print("      status: unavailable")
        else:
            print(f"      status: {excitation['status']}")
            print(f"      type: {excitation['type']}")
            print(f"      element: {excitation['element']}")
            print(f"      parameter: {excitation['parameter']}")
            print(f"      nominal: {excitation['nominal']}")
            if excitation["reason"]:
                print(f"      reason: {excitation['reason']}")
            print("      evidence:")
            for item in excitation["evidence"]:
                print(f"        - {item}")
            if excitation["candidates"]:
                print("      candidates:")
                for candidate in excitation["candidates"]:
                    print(
                        "        - "
                        f"{candidate['element']} ({candidate['type']}, "
                        f"{candidate['topology_role']})"
                    )
        print("    output_current:")
        print(f"      type: {output['type']}")
        print(f"      element: {output['element']}")
        print(f"      op_measurement: {output['op_section']}/{output['op_name']}")
        print(f"      dc_measurement: {output['dc_section']}/{output['dc_name']}")
        print(f"    output_node: {semantic['output_node']}")
        print(f"    sweep_element: {semantic['sweep_element']}")
    elif summary["circuit_type"] == "VoltageReference":
        print(f"    reference_output: {semantic['reference_output']}")
        print(f"    reference_ground: {semantic['reference_ground']}")
    elif summary["circuit_type"] == "Filter":
        print(f"    input_source: {semantic['input_source']}")
        print(f"    input_positive_node: {semantic['input_positive_node']}")
        print(f"    output_positive_node: {semantic['output_positive_node']}")
    elif summary["circuit_type"] == "LDO":
        for name, value in semantic["ports"].items():
            print(f"    {name}: {value}")
    elif summary["circuit_type"] == "SampleHold":
        print(f"    inputs: {', '.join(semantic['inputs'])}")
        print(f"    outputs: {', '.join(semantic['outputs'])}")
        print(f"    clock: {semantic['clock']}")
    elif summary["circuit_type"] == "SCIntegrator":
        print(f"    circuit_id: {semantic['circuit_id']}")
        print(f"    approval_status: {semantic['approval_status']}")
        print(f"    integration_phase: {semantic['integration_phase']}")
    elif summary["circuit_type"] == "SCAmplifier":
        print(f"    fixture_path: {semantic['fixture_path']}")
        print(f"    measurement_path: {semantic['measurement_path']}")
    elif summary["circuit_type"] == "SCFilter":
        print(f"    circuit_id: {summary['circuit_id']}")
        print("    fixture: source-locked SCFilter measurement")
    elif summary["circuit_type"] == "Oscillator":
        print(f"    mode: {semantic['mode']}")
        print(f"    output_nodes: {', '.join(semantic['output_nodes'])}")
        print(f"    feedback_node: {semantic['feedback_node']}")
    elif summary["circuit_type"] == "PA":
        print(f"    input_mode: {semantic['input_mode']}")
        print(f"    output_mode: {semantic['output_mode']}")
        print(f"    load_mode: {semantic['load_mode']}")
        print("    dc_supply_sources: " + ", ".join(
            source["name"] for source in semantic["power_sources"]
            if source["role"] == "dc_supply"
        ))
    elif summary["circuit_type"] == "LNA":
        print(f"    mode: {semantic['mode']}")
        print(f"    input_port: {semantic['input_port']}")
        print(f"    output_port: {semantic['output_port']}")
    elif summary["circuit_type"] == "Mixer":
        print(f"    mode: {semantic['mode']}")
        print(f"    rf_input: {semantic['rf_input']}")
        print(f"    lo_inputs: {', '.join(semantic['lo_inputs'])}")
        print(f"    if_outputs: {', '.join(semantic['if_outputs'])}")
    elif "input_argument" in semantic:
        print(f"    comparison: {semantic['input_argument']} - {semantic['reference_argument']}")
        print(f"    reference_v: {semantic['reference_v']}")
        print(f"    output_node: {semantic['output_node']}")
        print(f"    polarity: {semantic['polarity']}")
        print(f"    input_range_verified: {semantic['input_range_verified']}")
        print(f"    provisional_input_range_v: {semantic['provisional_input_range_v']}")
    else:
        inputs = semantic["inputs"]
        outputs = semantic["outputs"]
        feedback = semantic["feedback"]
        common_mode = semantic["common_mode_condition"]
        print(f"    input_exposure: {inputs['exposure']}")
        print(f"    polarity_status: {inputs['polarity_status']}")
        print(f"    positive_input: {inputs['positive']['node']}")
        print(f"    negative_input: {inputs['negative']['node']}")
        print(f"    output_mode: {outputs['mode']}")
        print(f"    output_node: {outputs['positive_node']}")
        print(f"    feedback_exposure: {feedback['exposure']}")
        print(f"    feedback_status: {feedback['status']}")
        print(f"    input_common_mode_v: {common_mode['input_common_mode_v']}")
        print("    measurement_modes:")
        for mode in semantic["measurement_modes"]:
            print(f"      - {mode}")


def _print_experiment_config_summary(experiment):
    config = experiment["config"]
    print("Experiment Config:")
    if config.get("benchmark_version") is not None:
        print(f"  benchmark_version: {config['benchmark_version']}")
    print("  performance_target:")
    for name, spec in (experiment["target_specs"] or {}).items():
        print(f"    {name} {spec['operator']} {spec['value']}")
    if config.get("performance_target_selected") is not None:
        print(
            "  performance_target_selected: "
            f"{str(bool(config['performance_target_selected'])).lower()}"
        )
    if (config.get("data") or {}).get("d0_mode") is not None:
        print(f"  d0_mode: {config['data']['d0_mode']}")
        print(f"  d0_path: {experiment['resolved_d0_path']}")
    if (config.get("circuit_info") or {}).get("circuit_type") == "Oscillator":
        print(f"  frequency_target_hz: {config['frequency_target_hz']}")
        if "approved_bounds" in config:
            print(f"  approved_sampling_dimensions: {len(config['approved_bounds'])}")
            print(f"  candidate_manifest: verified {config['data']['n_samples']}-point log-space V3")
        else:
            print("  pilot: frozen Formal D0 reuse")
    if config.get("production_integration") == "ldo_0512_l5c_v1":
        data = config["data"]
        settings = config["active_learning"]
        print("  approved_parameter_space: 22D -> 23 physical")
        print("  frozen_s0_sha256: d2c2b4bc23d354cdc8bd9cdc2b774d05eb9b5cd0b6b640c1bb1ea2414435e858")
        print(f"  d0_sampling: {data['n_samples']} ({1} nominal + {data['n_local']} local + {data['n_global']} global), v3 seed {data['seed']}")
        print(f"  acquisition_mode: {settings['acquisition_mode']}")
        print(f"  max_iterations: {settings['max_iterations']}")
        print(f"  committee_size: {settings['committee_size']}")
        if settings.get("max_llm_logical_calls") is not None:
            print(f"  max_llm_logical_calls: {settings['max_llm_logical_calls']}")
        print("  llm_provider: AL_LLM_PROVIDER (default openai); model: OPENAI_MODEL or GEMINI_MODEL")
        print(f"  al_runs_root: {(_REPOSITORY_ROOT / config['output']['runs_root']).resolve()}")
    print(f"  config: {experiment['config_path']}")


def _print_d0_summary(result):
    records = result["records"]
    sampling = result.get("sampling") or {}
    functional_valid_count = sum(
        item["status"].get("functional_valid") is True
        or item["status"].get("functional_feasible") is True
        for item in records
    )
    meets_spec_count = sum(
        item["status"]["meets_spec"] is True for item in records
    )
    print("D0 Initialization:")
    print(f"  created: {result['created']}")
    if result.get("d0_mode") is not None:
        print(f"  d0_mode: {result['d0_mode']}")
    if result.get("anchor_sample_id") is not None:
        print(f"  anchor_sample_id: {result['anchor_sample_id']}")
    print(f"  requested_samples: {sampling.get('n_samples', len(records))}")
    print(f"  records: {len(records)}")
    print(
        "  nominal_samples: "
        f"{sum(item['sampling_source'] == 'nominal' for item in records)}"
    )
    print(
        "  anchor_samples: "
        f"{sum(item['sampling_source'] == 'anchor' for item in records)}"
    )
    print(
        "  local_samples: "
        f"{sum(item['sampling_source'] == 'local' for item in records)}"
    )
    print(
        "  global_samples: "
        f"{sum(item['sampling_source'] == 'global' for item in records)}"
    )
    print(
        "  parameter_valid: "
        f"{sum(item['status']['parameter_valid'] is True for item in records)}"
    )
    print(
        "  simulation_valid: "
        f"{sum(item['status']['simulation_valid'] is True for item in records)}"
    )
    print(
        "  functional_valid: "
        f"{functional_valid_count}"
    )
    print(f"  meets_spec: {meets_spec_count}")
    print(f"  meets_spec_count: {meets_spec_count}")
    if result.get("complete") is not None:
        print(f"  complete: {str(bool(result['complete'])).lower()}")
    if result.get("paused_for_review"):
        print("  paused_for_review: true")
    if sampling:
        print(f"  sampling_mode: {sampling['sampling_mode']}")
        print(f"  seed: {sampling['seed']}")
        if sampling["sampling_mode"] == "v2":
            print(f"  local_radius: {sampling['local_radius']}")
    for name, spec in (result["target_specs"] or {}).items():
        print(f"  target {name}: {spec['operator']} {spec['value']}")
    print(f"  jsonl: {result['artifacts']['jsonl']}")
    if result["artifacts"].get("csv") is not None:
        print(f"  csv: {result['artifacts']['csv']}")
    if result["artifacts"].get("manifest") is not None:
        print(f"  manifest: {result['artifacts']['manifest']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Auto-configure and run an AL experiment")
    parser.add_argument("--circuit-type", required=True)
    parser.add_argument("--circuit-id", required=True)
    parser.add_argument("--config")
    parser.add_argument("--runs-root", help="separate AL run-artifact root")
    parser.add_argument("--max-iterations", type=int, help="bound AL iterations for this run")
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="inspect Stage A/B AutoConfig without D0, SPICE, or LLM execution",
    )
    parser.add_argument(
        "--d0-only",
        action="store_true",
        help="initialize or inspect configured D0 without entering Active Learning",
    )
    parser.add_argument(
        "--oscillator-limited-d0-v1",
        action="store_true",
        help="explicitly authorize the reviewed five-candidate Oscillator D0 path",
    )
    parser.add_argument(
        "--oscillator-formal-d0-v1",
        action="store_true",
        help="explicitly authorize the reviewed 20-candidate Oscillator D0 path",
    )
    parser.add_argument("--oscillator-al-pilot-v1", action="store_true")
    parser.add_argument("--oscillator-al-pilot-v2", action="store_true")
    args = parser.parse_args(argv)
    if args.oscillator_limited_d0_v1 and (
        args.circuit_type != "Oscillator" or not args.d0_only
        or args.config_only or args.config is None
    ):
        parser.error(
            "--oscillator-limited-d0-v1 requires Oscillator, --d0-only, "
            "and an explicit --config"
        )
    if args.oscillator_formal_d0_v1 and (
        args.circuit_type != "Oscillator" or not args.d0_only
        or args.config_only or args.config is None
    ):
        parser.error(
            "--oscillator-formal-d0-v1 requires Oscillator, --d0-only, "
            "and an explicit --config"
        )
    if args.oscillator_limited_d0_v1 and args.oscillator_formal_d0_v1:
        parser.error("Oscillator Limited and Formal D0 flags are mutually exclusive")
    if args.oscillator_al_pilot_v1 and (
        args.circuit_type != "Oscillator"
        or args.circuit_id not in {"circuit_0279", "circuit_0673"}
        or args.config is None or args.d0_only or args.config_only
        or args.oscillator_limited_d0_v1 or args.oscillator_formal_d0_v1
        or args.runs_root is not None or args.max_iterations is not None
    ):
        parser.error("--oscillator-al-pilot-v1 requires approved Oscillator 0279/0673 AL, explicit --config, and no overrides")
    if args.oscillator_al_pilot_v2 and (
        args.oscillator_al_pilot_v1 or args.circuit_type != "Oscillator"
        or args.circuit_id not in {"circuit_0296", "circuit_0970"} or args.config is None
        or args.d0_only or args.config_only
        or args.oscillator_limited_d0_v1 or args.oscillator_formal_d0_v1
        or args.runs_root is not None or args.max_iterations is not None
    ):
        parser.error("--oscillator-al-pilot-v2 requires approved Oscillator 0296/0970 AL, explicit --config, and no overrides")

    runtime = _runtime_for_config(args.circuit_type, args.circuit_id, args.config)
    if (args.circuit_type == "LNA" and args.config is not None
            and Path(args.config).name in {
                "active_learning_compact_v2_al_integration.yaml",
                "active_learning_compact_v2_pathfix_v1.yaml",
            }):
        # Resolve the V2 contract before printing the runtime summary; the
        # generic provider initially constructs the frozen V1 D0 fixture.
        _resolve_experiment(args.circuit_type, args.circuit_id, args.config, runtime)
    if args.circuit_type in {"SCIntegrator", "SCAmplifier", "Mixer"}:
        _resolve_experiment(args.circuit_type, args.circuit_id, args.config, runtime)
    _print_autoconfig_summary(runtime)
    if args.config_only:
        summary = runtime.summary()
        experiment = _inspect_experiment_config(
            args.circuit_type,
            args.circuit_id,
            args.config,
            runtime,
        )
        if experiment is not None:
            _print_experiment_config_summary(experiment)
            config = experiment["config"]
            summary = {
                **summary,
                "benchmark_version": config.get("benchmark_version"),
                "target_specs": experiment["target_specs"],
                "target_roles": deepcopy(config.get("target_roles")),
                "target_provenance": deepcopy(config.get("target_provenance")),
                "performance_target_selected": bool(
                    config.get("performance_target_selected", False)
                ),
                "experiment_config_path": str(experiment["config_path"]),
                "d0_mode": (config.get("data") or {}).get("d0_mode"),
                "resolved_d0_path": (
                    str(experiment["resolved_d0_path"])
                    if "resolved_d0_path" in experiment else None
                ),
            }
        return summary
    if args.d0_only:
        result = initialize_experiment_d0(
            args.circuit_type,
            args.circuit_id,
            config_path=args.config,
            runtime_config=runtime,
            allow_oscillator_limited_d0=args.oscillator_limited_d0_v1,
            allow_oscillator_formal_d0=args.oscillator_formal_d0_v1,
        )
        _print_d0_summary(result)
        return result

    result = run_configured_active_learning(
        args.circuit_type,
        args.circuit_id,
        config_path=args.config,
        runtime_config=runtime,
        runs_root=args.runs_root,
        max_iterations_override=args.max_iterations,
        allow_oscillator_al_pilot=args.oscillator_al_pilot_v1,
        allow_oscillator_al_pilot_v2=args.oscillator_al_pilot_v2,
    )
    _print_summary(args.circuit_type, args.circuit_id, result)
    return result


if __name__ == "__main__":
    main()
