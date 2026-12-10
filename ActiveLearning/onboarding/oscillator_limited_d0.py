"""Explicit, source-checked Oscillator Limited D0 V1 binding and checkpoint."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from ActiveLearning.InitializeD0.sampling.initial_sampler import (
    generate_v3_physical_local_global_samples,
)
from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters
from ActiveLearning.InitializeD0.evaluator.oscillator_native_backend import (
    OscillatorNativeTransientBackend,
)
from ActiveLearning.onboarding.oscillator_parameters import OscillatorCandidateSchema


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "ActiveLearning/experiments/Oscillator"
_BOUNDS = {
    "circuit_0673": {
        "W_um": (5.0, 20.0), "L_um": (0.5, 2.0),
        "L_h": (2.5e-7, 4e-6), "C_f": (2.5e-13, 4e-12),
    },
    "circuit_0279": {
        "W_um": (5.0, 20.0), "L_um": (0.5, 2.0),
        "R_ohm": (5000.0, 20000.0), "C_f": (5e-13, 2e-12),
    },
    "circuit_0296": {
        "W_um": (5.0, 20.0), "L_um": (0.5, 2.0),
        "L_h": (5e-7, 2e-6), "C_f": (5e-13, 2e-12),
    },
}
_TARGETS = {
    "circuit_0673": (135081268.62071303, 0.50),
    "circuit_0279": (54472060.37010577, 0.20),
    "circuit_0296": (224130145.48119283, 0.25),
}
_FROZEN = {
    "circuit_0673": ["device_model", "multiplicity_m", "passive_geometry",
                     "VDD", "VSS", "fixture_bias", "startup_ramp", "tran_duration",
                     "maximum_timestep", "measurement_nodes", "evaluator_mode"],
    "circuit_0279": ["device_model", "multiplicity_m", "passive_geometry",
                     "VDD", "VSS", "fixture_bias", "startup_ramp", "tran_duration",
                     "maximum_timestep", "measurement_nodes", "evaluator_mode"],
    "circuit_0296": ["device_model", "multiplicity_m", "passive_geometry",
                     "VDD", "VSS", "VB1", "IB1", "startup_ramp", "tran_duration",
                     "maximum_timestep", "measurement_nodes", "evaluator_mode"],
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plan(runtime: Any, config_path: str | Path) -> tuple[dict[str, Any], Any, Path]:
    """Validate approved experiment settings; never enable a physical backend here."""
    circuit_id = runtime.circuit_id
    if runtime.circuit_type == "Oscillator" and circuit_id == "circuit_0970":
        return _load_0970_plan(runtime, config_path)
    if runtime.circuit_type != "Oscillator" or circuit_id not in _BOUNDS:
        raise ValueError("unsupported Oscillator Limited D0 circuit")
    expected = EXPERIMENT_ROOT / circuit_id / "limited_d0_v1.yaml"
    path = Path(config_path).resolve(strict=True)
    if path != expected.resolve(strict=True):
        raise ValueError("Oscillator Limited D0 requires its reviewed explicit config")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("invalid Oscillator Limited D0 config")
    if set(config) != {
        "experiment_id", "circuit_info", "candidate_manifest",
        "frequency_target_hz", "target_specs", "metric_policy",
        "approved_bounds", "available_but_frozen_for_experiment",
        "data", "execution",
    }:
        raise ValueError("Oscillator Limited D0 config field set changed")
    if (config.get("experiment_id") != f"osc_{circuit_id[-4:]}_limited_d0_v1"
            or config.get("circuit_info") != {
                "circuit_type": "Oscillator", "circuit_id": circuit_id}
            or config.get("candidate_manifest") != "candidate_manifest.json"
            or config.get("frequency_target_hz") != _TARGETS[circuit_id][0]
            or config.get("target_specs") != {
                "frequency_error": {"operator": "<=", "value": 0.50},
                "output_vpp": {"operator": ">=", "value": _TARGETS[circuit_id][1]},
                "period_relative_std": {"operator": "<=", "value": 0.01},
            }
            or config.get("available_but_frozen_for_experiment") != _FROZEN[circuit_id]):
        raise ValueError("Oscillator Limited D0 experiment identity/target changed")
    policy = config.get("metric_policy") or {}
    expected_metrics = {
        "frequency_error": {"optimize": True, "direction": "minimize"},
        "output_vpp": {"optimize": False, "role": "constraint"},
        "period_relative_std": {"optimize": False, "role": "constraint"},
        "oscillation_frequency_hz": {"optimize": False, "role": "raw_measurement"},
        "amplitude_relative_std": {"optimize": False, "role": "diagnostic"},
        "startup_time_s": {"optimize": False, "role": "diagnostic"},
        "valid_cycle_count": {"optimize": False, "role": "diagnostic"},
    }
    if circuit_id == "circuit_0279":
        expected_metrics["duty_cycle"] = {"optimize": False, "role": "diagnostic"}
    if policy != expected_metrics:
        raise ValueError("Oscillator Limited D0 metric policy changed")
    data = config.get("data") or {}
    if data != {
        "d0_mode": "independent",
        "d0_path_relative_to": "config",
        "d0_path": "limited_d0_v1_output/d0_v3_seed42.jsonl",
        "initialize_if_missing": True,
        "initial_anchor": {"source": "nominal", "sample_id": "stage_b_nominal"},
        "sampling_mode": "v3", "seed": 42, "n_samples": 5,
        "n_local": 2, "n_global": 2, "local_factor": 1.25,
        "global_sampling_scale": "log",
    } or config.get("execution") != {
        "physical_attempt_timeout_s": 120,
        "max_physical_attempts": 5,
        "automatic_physical_retries": 0,
        "replacement_samples": 0,
    }:
        raise ValueError("Oscillator Limited D0 sampling/budget changed")
    schema = runtime.candidate_builder
    if not isinstance(schema, OscillatorCandidateSchema):
        raise ValueError("Oscillator candidate schema missing")
    ordered = list(runtime.param_template["optimization_space"]["variables"])
    if ordered != [item.name for item in schema.variables]:
        raise ValueError("Oscillator candidate order changed")
    bounds = config.get("approved_bounds")
    if not isinstance(bounds, dict) or list(bounds) != ordered:
        raise ValueError("Oscillator approved bounds/order changed")
    template = deepcopy(runtime.param_template)
    for item, definition in zip(schema.variables, template["parameters"]):
        suffix = item.name.split("_", 1)[1]
        lower, upper = _BOUNDS[circuit_id][suffix]
        if bounds[item.name] != {"lower": lower, "upper": upper, "scale": "log"}:
            raise ValueError(f"Oscillator approved bound changed: {item.name}")
        if not (item.lower < lower < item.nominal < upper < item.upper):
            raise ValueError(f"Oscillator bound/nominal conflict: {item.name}")
        definition["admissible_range"] = {
            "lower": lower, "upper": upper, "scale": "log",
        }
    bound_runtime = replace(
        runtime, param_template=template,
        testbench_config={**runtime.testbench_config,
                          "frequency_target_hz": config["frequency_target_hz"]},
    )
    return config, bound_runtime, path


def _load_0970_plan(runtime: Any, config_path: str | Path) -> tuple[dict[str, Any], Any, Path]:
    """Narrow, target-labelled 0970 Limited D0 gate; legacy gates are untouched."""
    path = Path(config_path).resolve(strict=True)
    expected = (EXPERIMENT_ROOT / "circuit_0970/limited_d0_v1.yaml").resolve(strict=True)
    if path != expected:
        raise ValueError("0970 Limited D0 requires its explicit reviewed config")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    frozen_path = EXPERIMENT_ROOT / "circuit_0970/formal_d0_v1.yaml"
    frozen = yaml.safe_load(frozen_path.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or set(config) != {
            "experiment_id", "circuit_info", "candidate_manifest", "target_status",
            "frequency_target_hz", "diagnostic_reference_provenance", "target_specs",
            "metric_policy", "approved_bounds", "available_but_frozen_for_experiment",
            "data", "execution"}
            or config["experiment_id"] != "osc_0970_limited_d0_v1"
            or config["circuit_info"] != {"circuit_type": "Oscillator", "circuit_id": "circuit_0970"}
            or config["candidate_manifest"] != "candidate_manifest.json"
            or config["target_status"] != "LIMITED_D0_ONBOARDING_ONLY"
            or config["frequency_target_hz"] != 55999302.0149291
            or config["diagnostic_reference_provenance"] != {
                "source": "ActiveLearning/diagnostics/osc0970_canary_v1/measurement_1.json",
                "role": "limited_d0_frequency_error_reporting_only", "AL_target_status": "unresolved"}
            or config["target_specs"] != {
                "frequency_error": {"operator": "<=", "value": 0.50},
                "output_vpp": {"operator": ">=", "value": 0.20},
                "period_relative_std": {"operator": "<=", "value": 0.02}}
            or config["metric_policy"] != {
                "frequency_error": {"optimize": False, "role": "onboarding_diagnostic"},
                "output_vpp": {"optimize": False, "role": "onboarding_constraint"},
                "period_relative_std": {"optimize": False, "role": "onboarding_constraint"},
                "oscillation_frequency_hz": {"optimize": False, "role": "raw_measurement"},
                "amplitude_relative_std": {"optimize": False, "role": "diagnostic"},
                "startup_time_s": {"optimize": False, "role": "diagnostic"},
                "valid_cycle_count": {"optimize": False, "role": "diagnostic"}}
            or config["approved_bounds"] != {
                "L0_L_h": {"lower": 5e-7, "upper": 2e-6, "scale": "log", "binding": ["L0", "L1"]},
                "C0_C_f": {"lower": 5e-13, "upper": 2e-12, "scale": "log", "binding": ["C0", "C1"]}}
            or config["available_but_frozen_for_experiment"] != [
                "R0", "R1", "R2", "R3", "R4", "C2", "C3", "BJT_model", "VDD", "VSS",
                "startup_ramp", "tran_duration", "maximum_timestep", "measurement_nodes", "evaluator_mode"]
            or config["data"] != {
                "d0_mode": "independent", "d0_path_relative_to": "config",
                "d0_path": "limited_d0_v1_output/d0_v3_seed42.jsonl",
                "initialize_if_missing": True,
                "initial_anchor": {"source": "nominal", "sample_id": "stage_b_nominal"},
                "sampling_mode": "v3", "seed": 42, "n_samples": 5, "n_local": 2,
                "n_global": 2, "local_factor": 1.25, "global_sampling_scale": "log"}
            or config["execution"] != {
                "physical_attempt_timeout_s": 120, "max_physical_attempts": 5,
                "automatic_physical_retries": 0, "replacement_samples": 0}
            or frozen["optimization_space"]["ordered_variables"] != ["L0_L_h", "C0_C_f"]
            or frozen["optimization_space"]["approved_bounds"]["L0_L_h"]["lower"] != 5e-7
            or frozen["optimization_space"]["approved_bounds"]["C0_C_f"]["upper"] != 2e-12
            or frozen["fixture_sha256"] != runtime.candidate_builder.measurement.fixture_sha256
            or frozen["frequency_target_hz"] is not None):
        raise ValueError("0970 Limited D0 frozen identity/budget/target mismatch")
    source = ROOT / config["diagnostic_reference_provenance"]["source"]
    measurement = json.loads(source.read_text(encoding="utf-8"))
    if not _contains_frequency(measurement, config["frequency_target_hz"]):
        raise ValueError("0970 diagnostic frequency does not match archived Canary")
    schema = runtime.candidate_builder
    if not isinstance(schema, OscillatorCandidateSchema) or schema.circuit_id != "circuit_0970":
        raise ValueError("0970 native candidate schema missing")
    template = deepcopy(runtime.param_template)
    template["optimization_space"]["variables"] = ["L0_L_h", "C0_C_f"]
    template["parameters"] = [item for item in template["parameters"]
                              if item["name"] in {"L0_L_h", "C0_C_f"}]
    for item in template["parameters"]:
        bounds = config["approved_bounds"][item["name"]]
        current = item["admissible_range"]
        reviewed = {"lower": bounds["lower"], "upper": bounds["upper"], "scale": "log"}
        if current != reviewed and not (
                current["lower"] < bounds["lower"] < item["nominal_value"]
                < bounds["upper"] < current["upper"]):
            raise ValueError("0970 approved bounds outside Stage A envelope")
        item["admissible_range"] = reviewed
    bound = replace(runtime, param_template=template,
                    testbench_config={**runtime.testbench_config,
                                      "frequency_target_hz": config["frequency_target_hz"]})
    return config, bound, path


def _contains_frequency(value: Any, expected: float) -> bool:
    """Read-only provenance check without depending on the diagnostic JSON layout."""
    if isinstance(value, Mapping):
        return any(_contains_frequency(item, expected) for item in value.values())
    if isinstance(value, list):
        return any(_contains_frequency(item, expected) for item in value)
    return type(value) in (int, float) and value == expected


def build_manifest(runtime: Any, config_path: str | Path) -> dict[str, Any]:
    config, bound, path = load_plan(runtime, config_path)
    schema = bound.candidate_builder
    samples = generate_v3_physical_local_global_samples(
        bound.param_template, n_local=2, n_global=2, local_factor=1.25,
        seed=42, center_params=({"L0_L_h": 1e-6, "C0_C_f": 1e-12}
                                if runtime.circuit_id == "circuit_0970"
                                else schema.nominal_candidate()), global_scale="log",
    )
    samples[0]["sampling_source"] = "nominal"
    ordered = list(bound.param_template["optimization_space"]["variables"])
    rows = []
    for index, sample in enumerate(samples):
        params = sample["params"]
        schema.validate(params)
        valid = validate_parameters(params, bound.param_template)["parameter_valid"]
        if not valid:
            raise ValueError("generated Oscillator candidate outside approved bounds")
        if runtime.circuit_id == "circuit_0970":
            # Every physical deck is constructed from the full source-bound
            # vector, but the D0 sampler/checkpoint retain the frozen 2D space.
            schema.build_circuit(params)
        row = {
            "candidate_index": index,
            "source": ("nominal" if index == 0 else
                       f"local_{index}" if index <= 2 else f"global_{index-2}"),
            "sample_id": sample["sample_id"],
            "sampling_source": sample["sampling_source"],
            "ordered_vector": [params[name] for name in ordered],
            "params": params,
            "log_vector": [math.log(params[name]) for name in ordered],
            "normalized_params": sample["normalized_params"],
            "candidate_sha256": schema.candidate_sha256(params),
            "bounds_valid": True,
            "fixture_sha256": schema.measurement.fixture_sha256,
            "config_sha256": _sha(path),
        }
        rows.append(row)
    if len(rows) != 5 or len({row["candidate_sha256"] for row in rows}) != 5:
        raise ValueError("Oscillator Limited D0 candidate identity collision")
    return {
        "schema": "oscillator_limited_d0_candidates_v1",
        "circuit_id": runtime.circuit_id,
        "experiment_id": config["experiment_id"],
        "ordered_variables": ordered,
        "candidate_schema_sha256": schema.schema_sha256,
        "fixture_sha256": schema.measurement.fixture_sha256,
        "config_sha256": _sha(path),
        "sampling": {"mode": "v3", "seed": 42, "local_factor": 1.25,
                     "global_scale": "log", "n_nominal": 1, "n_local": 2, "n_global": 2},
        "candidates": rows,
    }


def verify_manifest(runtime: Any, config_path: str | Path) -> tuple[dict[str, Any], Path]:
    expected = build_manifest(runtime, config_path)
    path = Path(config_path).parent / "candidate_manifest.json"
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != expected:
        raise ValueError("Oscillator frozen candidate manifest mismatch")
    return expected, path


class OscillatorLimitedD0Checkpoint:
    """Append-only D0 records, reconciled with the native physical ledger."""

    def __init__(self, runtime: Any, config_path: Path, d0_path: Path,
                 backend: OscillatorNativeTransientBackend):
        self.runtime = runtime
        self.config_path = config_path
        self.d0_path = d0_path
        self.backend = backend
        self.manifest, self.manifest_path = verify_manifest(runtime, config_path)
        self.rows = self.manifest["candidates"]
        self._prepare_output()

    def _prepare_output(self) -> None:
        root = self.d0_path.parent
        if root.resolve() != (self.config_path.parent / "limited_d0_v1_output").resolve():
            raise ValueError("Oscillator Limited D0 output path changed")
        root.mkdir(parents=True, exist_ok=True)
        sources = {
            "candidate_schema_sha256": self.runtime.candidate_builder.schema_sha256,
            "fixture_sha256": self.runtime.candidate_builder.measurement.fixture_sha256,
            "source_netlist_sha256": _sha(
                self.runtime.topology_path.with_suffix(".cir")),
            "topology_sha256": _sha(self.runtime.topology_path),
            "ideal_parameters_sha256": _sha(self.runtime.ideal_parameter_path),
            "performance_template_sha256": _sha(
                self.runtime.performance_template_path),
            "config_sha256": _sha(self.config_path),
            "candidate_manifest_sha256": _sha(self.manifest_path),
            "backend_source_sha256": self.backend.backend_sha256,
            "limited_d0_source_sha256": _sha(Path(__file__)),
            "d0_builder_source_sha256": _sha(
                ROOT / "ActiveLearning/InitializeD0/d0_builder.py"),
        }
        stage_ab_root = self.runtime.candidate_builder.root / "dataset" / \
            self.runtime.circuit_id / "parameters"
        for stem in ("ideal_design_space", "tunable_parameters", "operating_space"):
            sources[f"{stem}_sha256"] = _sha(stage_ab_root / f"{stem}.yaml")
        static = {
            "frozen_config.yaml": self.config_path.read_bytes(),
            "candidate_manifest.json": self.manifest_path.read_bytes(),
            "run_metadata.json": (json.dumps({
                "schema": "oscillator_limited_d0_run_metadata_v1",
                "circuit_id": self.runtime.circuit_id,
                "source_hashes": sources,
                "physical_attempt_budget": 5,
                "physical_attempt_timeout_s": 120,
                "automatic_retries": 0,
                "candidate_count": 5,
                "physical_attempt_ledger": "native/physical_attempts.jsonl",
            }, indent=2) + "\n").encode("utf-8"),
        }
        for name, content in static.items():
            dest = root / name
            if dest.exists():
                if dest.read_bytes() != content:
                    raise ValueError(f"Oscillator frozen output changed: {dest}")
            else:
                with dest.open("xb") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())

    def _check_records(self, records: Sequence[Mapping[str, Any]]) -> None:
        if len(records) > 5:
            raise ValueError("Oscillator D0 checkpoint exceeds candidate plan")
        for index, record in enumerate(records):
            row = self.rows[index]
            if (record.get("sample_id") != row["sample_id"]
                    or record.get("sampling_source") != row["sampling_source"]
                    or record.get("params") != row["params"]
                    or record.get("normalized_params") != row["normalized_params"]):
                raise ValueError("Oscillator D0 checkpoint candidate identity mismatch")
        reservations, used, _ = self.backend._reconcile()
        events = [json.loads(line) for line in self.backend.ledger.read_text(
            encoding="utf-8").splitlines()] if self.backend.ledger.is_file() else []
        reserved = [event for event in events if event.get("event") == "evaluation_reserved"]
        if (reservations != len(records) or used > 5
                or [event.get("candidate_sha256") for event in reserved]
                != [row["candidate_sha256"] for row in self.rows[:len(records)]]):
            raise ValueError("Oscillator D0 record/physical ledger mismatch")

    def validate_resume_records(self, records: Sequence[Mapping[str, Any]],
                                destination: Path) -> None:
        if Path(destination).resolve() != self.d0_path.resolve():
            raise ValueError("Oscillator D0 checkpoint path mismatch")
        self._check_records(records)

    def allowed_new_records(self, records: Sequence[Mapping[str, Any]]) -> int:
        self._check_records(records)
        return 5 - len(records)

    def persist_record(self, record: Mapping[str, Any], destination: Path) -> None:
        if Path(destination).resolve() != self.d0_path.resolve():
            raise ValueError("Oscillator D0 checkpoint path mismatch")
        existing = ([json.loads(line) for line in self.d0_path.read_text(
            encoding="utf-8").splitlines()] if self.d0_path.is_file() else [])
        if len(existing) >= 5:
            raise ValueError("Oscillator D0 checkpoint already complete")
        self._check_records([*existing, record])
        with self.d0_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        records = [*existing, record]
        progress = {
            "schema": "oscillator_limited_d0_progress_v1",
            "circuit_id": self.runtime.circuit_id,
            "completed_candidates": len(records),
            "candidate_count": len(self.rows),
            "records_sha256": _sha(self.d0_path),
            "config_sha256": _sha(self.config_path),
            "candidate_manifest_sha256": _sha(self.manifest_path),
            "candidates": [
                {
                    "sample_id": item["sample_id"],
                    "candidate_sha256": self.rows[index]["candidate_sha256"],
                    "status": item.get("status"),
                    "failure_reasons": item.get("failure_reasons"),
                    "evaluation_runtime_seconds": item.get("evaluation_runtime_seconds"),
                    "native_spice_runtime_seconds": (item.get("diagnostics") or {}).get(
                        "total_spice_runtime_seconds"),
                }
                for index, item in enumerate(records)
            ],
        }
        progress_path = self.d0_path.parent / "progress.json"
        pending_path = self.d0_path.parent / "progress.json.pending"
        with pending_path.open("w", encoding="utf-8") as stream:
            json.dump(progress, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending_path, progress_path)


def bind_execution(runtime: Any, config_path: str | Path, d0_path: Path) -> Any:
    """Only call after the explicit CLI Limited D0 authorization flag."""
    _, bound, path = load_plan(runtime, config_path)
    verify_manifest(runtime, path)
    native_root = d0_path.parent / "native"
    backend = OscillatorNativeTransientBackend(
        bound.candidate_builder, output_directory=native_root,
        max_physical_attempts=5, timeout_s=120, allow_real_spice=True,
    )
    bound.testbench_config["_oscillator_backend"] = backend
    bound.testbench_config["_d0_executor"] = OscillatorLimitedD0Checkpoint(
        bound, path, d0_path, backend,
    )
    return bound


def verify_completed(runtime: Any, config: Mapping[str, Any], d0_path: Path) -> None:
    """Read-only identity check before returning a completed Oscillator D0."""
    checkpoint = runtime.testbench_config.get("_d0_executor")
    if not isinstance(checkpoint, OscillatorLimitedD0Checkpoint):
        raise ValueError("Oscillator D0 checkpoint is not bound")
    records = [json.loads(line) for line in d0_path.read_text(
        encoding="utf-8").splitlines()]
    if len(records) != 5:
        raise ValueError("Oscillator D0 is not complete")
    checkpoint.validate_resume_records(records, d0_path)
    manifest_path = d0_path.with_name(d0_path.stem + "_initialization.json")
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (metadata.get("circuit_type") != "Oscillator"
            or metadata.get("circuit_id") != runtime.circuit_id
            or metadata.get("experiment_id") != config["experiment_id"]
            or metadata.get("target_specs") != config["target_specs"]
            or metadata.get("frequency_target_hz") != config["frequency_target_hz"]
            or metadata.get("config_sha256") != _sha(checkpoint.config_path)
            or metadata.get("candidate_manifest_sha256") != _sha(checkpoint.manifest_path)
            or metadata.get("records_sha256") != _sha(d0_path)
            or metadata.get("physical_attempt_budget") != 5
            or metadata.get("physical_attempt_ledger") != "native/physical_attempts.jsonl"):
        raise ValueError("Oscillator D0 completed provenance mismatch")
