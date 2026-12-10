"""Explicit, offline-frozen 20-point Oscillator D0 execution contract.

Importing this module never launches SPICE. The five-point Limited D0 gate is
intentionally separate and remains the source of approved bounds/targets.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

from ActiveLearning.InitializeD0.evaluator.oscillator_native_backend import (
    OscillatorNativeTransientBackend,
)
from ActiveLearning.InitializeD0.sampling.initial_sampler import (
    generate_v3_physical_local_global_samples,
)
from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters
from ActiveLearning.onboarding import oscillator_limited_d0 as limited


COUNT = 20
LOCAL = 10
GLOBAL = 9
OBSERVATION_0296 = (
    "Limited-D0 global samples demonstrated that some valid-looking late-time "
    "oscillations may start relatively late within the fixed TRAN window."
)


def effective_0970_config(config_path: str | Path, frozen: Mapping[str, Any]) -> dict[str, Any]:
    """In-memory D0 interface for the immutable, target-free 0970 freeze file."""
    path = Path(config_path).resolve(strict=True)
    root = limited.EXPERIMENT_ROOT / "circuit_0970"
    if path != (root / "formal_d0_v1.yaml").resolve(strict=True):
        raise ValueError("0970 Formal D0 requires its exact frozen config")
    from ActiveLearning.diagnostics.osc0970_formal_d0_v1.freeze_plan import build_plan

    plan = build_plan()
    manifest_path = root / "formal_d0_v1_candidate_manifest.json"
    if (json.loads(manifest_path.read_text(encoding="utf-8")) != plan
            or frozen.get("status") != "FROZEN_PARAMETER_PLAN_NONEXECUTABLE"
            or frozen.get("physical_execution_authorized") is not False
            or frozen.get("experiment_id") != "osc_0970_formal_d0_v1"
            or frozen.get("target_status") != "UNSET_POST_D0_CALIBRATION_REQUIRED"
            or frozen.get("frequency_target_hz") is not None
            or frozen.get("AL_target_status") != "unresolved"
            or frozen.get("candidate_manifest") != manifest_path.name
            or frozen.get("circuit_info") != {
                "circuit_type": "Oscillator", "circuit_id": "circuit_0970",
                "oscillator_mode": "lc_differential"}
            or frozen.get("optimization_space", {}).get("dimension") != 2
            or frozen.get("sampling") != plan["sampling"]
            or frozen.get("execution_contract_proposed") != {
                "max_evaluator_calls": 20, "max_physical_tran_attempts": 20,
                "physical_attempt_timeout_s": 120, "automatic_physical_retries": 0,
                "replacement_samples": 0, "failed_samples_persist": True,
                "output_path": "formal_d0_v1_output/d0_v3_seed42.jsonl"}):
        raise ValueError("0970 Formal D0 frozen plan/manifest mismatch")
    # This overlay is not an AL target or a rewrite of the frozen file. Only
    # the explicit Formal CLI gate may bind a physical backend after Limited D0.
    return {
        "experiment_id": frozen["experiment_id"],
        "circuit_info": {"circuit_type": "Oscillator", "circuit_id": "circuit_0970"},
        "candidate_manifest": manifest_path.name,
        "target_status": frozen["target_status"],
        "frequency_target_hz": None,
        "target_specs": None,
        "metric_policy": {"oscillation_frequency_hz": {"role": "raw_measurement"}},
        "approved_bounds": frozen["optimization_space"]["approved_bounds"],
        "available_but_frozen_for_experiment": list(
            frozen["optimization_space"]["frozen_primitives"]),
        "data": {
            "d0_mode": "independent", "d0_path_relative_to": "config",
            "d0_path": "formal_d0_v1_output/d0_v3_seed42.jsonl",
            "initialize_if_missing": True,
            "initial_anchor": {"source": "nominal", "sample_id": "stage_b_nominal"},
            "sampling_mode": "v3", "seed": 42, "n_samples": COUNT,
            "n_local": LOCAL, "n_global": GLOBAL, "local_factor": 1.25,
            "global_sampling_scale": "log",
        },
        "execution": {"physical_attempt_timeout_s": 120,
                      "max_physical_attempts": COUNT,
                      "automatic_physical_retries": 0, "replacement_samples": 0},
    }


def _load_0970_plan(runtime: Any, config_path: str | Path) -> tuple[dict[str, Any], Any, Path]:
    path = Path(config_path).resolve(strict=True)
    frozen = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = effective_0970_config(path, frozen)
    root = path.parent
    limited_path = root / "limited_d0_v1.yaml"
    limited_config, limited_runtime, _ = limited.load_plan(runtime, limited_path)
    limited.verify_manifest(runtime, limited_path)
    limited_output = root / "limited_d0_v1_output"
    required = [limited_output / name for name in (
        "frozen_config.yaml", "candidate_manifest.json", "run_metadata.json",
        "d0_v3_seed42.jsonl", "d0_v3_seed42.csv",
        "d0_v3_seed42_initialization.json", "native/physical_attempts.jsonl")]
    if not all(item.is_file() for item in required) or (limited_output / "native/physical_attempts.lock").exists():
        raise ValueError("0970 Formal D0 requires completed, unlocked Limited D0 evidence")
    backend = OscillatorNativeTransientBackend(
        limited_runtime.candidate_builder,
        output_directory=limited_output / "native", max_physical_attempts=5,
        timeout_s=120, allow_real_spice=False)
    checkpoint = limited.OscillatorLimitedD0Checkpoint(
        limited_runtime, limited_path, limited_output / "d0_v3_seed42.jsonl", backend)
    limited_runtime.testbench_config["_d0_executor"] = checkpoint
    limited.verify_completed(limited_runtime, limited_config,
                             limited_output / "d0_v3_seed42.jsonl")
    records = [json.loads(line) for line in required[3].read_text(encoding="utf-8").splitlines()]
    events = [json.loads(line) for line in required[-1].read_text(encoding="utf-8").splitlines()]
    if (sum(event.get("event") == "evaluation_reserved" for event in events) != 5
            or sum(event.get("event") == "tran_started" for event in events) != 5
            or sum(event.get("event") == "tran_returned" for event in events) != 5
            or sum(event.get("event") == "evaluation_finished" for event in events) != 5
            or any(event.get("retry_index") not in (None, 0) for event in events)):
        raise ValueError("0970 Limited D0 native attempt ledger is not five completed TRANs")
    if (len(records) != 5 or sum(row.get("status", {}).get("functional_valid") is True
                                 for row in records) < 3):
        raise ValueError("0970 Limited D0 range did not pass the functional health gate")
    bound = replace(limited_runtime,
                    testbench_config={**limited_runtime.testbench_config,
                                      "frequency_target_hz": None,
                                      "_d0_executor": None})
    return config, bound, path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic(path: Path, content: bytes) -> None:
    pending = path.with_name(path.name + ".pending")
    with pending.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def load_plan(runtime: Any, config_path: str | Path) -> tuple[dict[str, Any], Any, Path]:
    circuit_id = runtime.circuit_id
    if runtime.circuit_type == "Oscillator" and circuit_id == "circuit_0970":
        return _load_0970_plan(runtime, config_path)
    if runtime.circuit_type != "Oscillator" or circuit_id not in limited._BOUNDS:
        raise ValueError("unsupported Oscillator Formal D0 circuit")
    root = limited.EXPERIMENT_ROOT / circuit_id
    path = Path(config_path).resolve(strict=True)
    if path != (root / "formal_d0_v1.yaml").resolve(strict=True):
        raise ValueError("Oscillator Formal D0 requires its explicit reviewed config")
    baseline, bound, limited_path = limited.load_plan(
        runtime, root / "limited_d0_v1.yaml")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("invalid Oscillator Formal D0 config")
    expected = deepcopy(baseline)
    expected["experiment_id"] = f"osc_{circuit_id[-4:]}_formal_d0_v1"
    expected["candidate_manifest"] = "formal_d0_v1_candidate_manifest.json"
    expected["data"].update({
        "d0_path": "formal_d0_v1_output/d0_v3_seed42.jsonl",
        "n_samples": COUNT, "n_local": LOCAL, "n_global": GLOBAL,
    })
    expected["execution"]["max_physical_attempts"] = COUNT
    if circuit_id == "circuit_0296":
        expected["limited_d0_observation"] = OBSERVATION_0296
    if config != expected:
        raise ValueError("Oscillator Formal D0 differs from approved Limited D0 provenance")
    if not limited_path.is_file():
        raise ValueError("approved Limited D0 provenance missing")
    return config, bound, path


def build_manifest(runtime: Any, config_path: str | Path) -> dict[str, Any]:
    config, bound, path = load_plan(runtime, config_path)
    schema = bound.candidate_builder
    if runtime.circuit_id == "circuit_0970":
        from ActiveLearning.diagnostics.osc0970_formal_d0_v1.freeze_plan import build_plan

        frozen = build_plan()
        samples = generate_v3_physical_local_global_samples(
            bound.param_template, n_local=LOCAL, n_global=GLOBAL,
            local_factor=1.25, seed=42,
            center_params={"L0_L_h": 1e-6, "C0_C_f": 1e-12}, global_scale="log")
        samples[0]["sampling_source"] = "nominal"
        rows = []
        for sample, saved in zip(samples, frozen["candidates"]):
            params = sample["params"]
            if (sample["sample_id"] != saved["sample_id"]
                    or sample["sampling_source"] != saved["sampling_source"]
                    or params != saved["reduced_params"]
                    or schema.candidate_sha256(params) != saved["candidate_sha256"]
                    or not validate_parameters(params, bound.param_template)["parameter_valid"]):
                raise ValueError("0970 Formal D0 reduced/native candidate identity mismatch")
            rows.append({"sample_id": sample["sample_id"],
                         "sampling_source": sample["sampling_source"],
                         "params": params,
                         "normalized_params": sample["normalized_params"],
                         "candidate_sha256": saved["candidate_sha256"]})
        if len(rows) != COUNT:
            raise ValueError("0970 Formal D0 candidate count mismatch")
        return {"candidates": rows, "frozen_plan_sha256": _sha(
            path.parent / "formal_d0_v1_candidate_manifest.json")}
    samples = generate_v3_physical_local_global_samples(
        bound.param_template, n_local=LOCAL, n_global=GLOBAL,
        local_factor=1.25, seed=42, center_params=schema.nominal_candidate(),
        global_scale="log",
    )
    samples[0]["sampling_source"] = "nominal"
    ordered = list(bound.param_template["optimization_space"]["variables"])
    rows = []
    for index, sample in enumerate(samples):
        params = sample["params"]
        schema.validate(params)
        if not validate_parameters(params, bound.param_template)["parameter_valid"]:
            raise ValueError("formal candidate outside approved bounds")
        # Building a deck checks every physical binding and required node
        # without starting a simulator.
        schema.build_circuit(params)
        rows.append({
            "candidate_index": index,
            "source": ("nominal" if index == 0 else
                       f"local_{index}" if index <= LOCAL else
                       f"global_{index - LOCAL}"),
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
        })
    if len(rows) != COUNT or len({row["candidate_sha256"] for row in rows}) != COUNT:
        raise ValueError("Oscillator Formal D0 candidate identity collision")
    return {
        "schema": "oscillator_formal_d0_candidates_v1",
        "circuit_id": runtime.circuit_id,
        "experiment_id": config["experiment_id"],
        "ordered_variables": ordered,
        "candidate_schema_sha256": schema.schema_sha256,
        "fixture_sha256": schema.measurement.fixture_sha256,
        "config_sha256": _sha(path),
        "limited_config_sha256": _sha(path.parent / "limited_d0_v1.yaml"),
        "sampling": {"mode": "v3", "seed": 42, "local_factor": 1.25,
                     "global_scale": "log", "n_nominal": 1,
                     "n_local": LOCAL, "n_global": GLOBAL},
        "candidates": rows,
    }


def verify_manifest(runtime: Any, config_path: str | Path) -> tuple[dict[str, Any], Path]:
    expected = build_manifest(runtime, config_path)
    path = Path(config_path).parent / "formal_d0_v1_candidate_manifest.json"
    if runtime.circuit_id == "circuit_0970":
        return expected, path  # build_plan() already verified exact frozen bytes/content
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != expected:
        raise ValueError("Oscillator frozen Formal D0 candidate manifest mismatch")
    return expected, path


class OscillatorFormalD0Checkpoint:
    """Fail-closed 20-point prefix, native ledger and progress reconciliation."""

    def __init__(self, runtime: Any, config_path: Path, d0_path: Path,
                 backend: OscillatorNativeTransientBackend):
        self.runtime = runtime
        self.config_path = config_path
        self.d0_path = d0_path
        self.backend = backend
        self.manifest, self.manifest_path = verify_manifest(runtime, config_path)
        self.rows = self.manifest["candidates"]
        self.max_physical_attempts = COUNT
        self._prepare_output()

    def _prepare_output(self) -> None:
        root = self.d0_path.parent
        if root.resolve() != (self.config_path.parent / "formal_d0_v1_output").resolve():
            raise ValueError("Oscillator Formal D0 output path changed")
        root.mkdir(parents=True, exist_ok=True)
        source_hashes = {
            "candidate_schema_sha256": self.runtime.candidate_builder.schema_sha256,
            "fixture_sha256": self.runtime.candidate_builder.measurement.fixture_sha256,
            "source_netlist_sha256": _sha(self.runtime.topology_path.with_suffix(".cir")),
            "topology_sha256": _sha(self.runtime.topology_path),
            "ideal_parameters_sha256": _sha(self.runtime.ideal_parameter_path),
            "performance_template_sha256": _sha(self.runtime.performance_template_path),
            "config_sha256": _sha(self.config_path),
            "candidate_manifest_sha256": _sha(self.manifest_path),
            "limited_config_sha256": _sha(self.config_path.parent / "limited_d0_v1.yaml"),
            "backend_source_sha256": self.backend.backend_sha256,
            "formal_d0_source_sha256": _sha(Path(__file__)),
            "d0_builder_source_sha256": _sha(
                limited.ROOT / "ActiveLearning/InitializeD0/d0_builder.py"),
            "d0_initialization_source_sha256": _sha(
                limited.ROOT / "ActiveLearning/d0_initialization.py"),
            "main_source_sha256": _sha(limited.ROOT / "ActiveLearning/main.py"),
        }
        stage_ab = self.runtime.candidate_builder.root / "dataset" / \
            self.runtime.circuit_id / "parameters"
        for stem in ("ideal_design_space", "tunable_parameters", "operating_space"):
            source_hashes[f"{stem}_sha256"] = _sha(stage_ab / f"{stem}.yaml")
        metadata = {
            "schema": "oscillator_formal_d0_run_metadata_v1",
            "circuit_id": self.runtime.circuit_id,
            "source_hashes": source_hashes,
            "physical_attempt_budget": COUNT,
            "physical_attempt_timeout_s": 120,
            "automatic_retries": 0,
            "candidate_count": COUNT,
            "physical_attempt_ledger": "native/physical_attempts.jsonl",
        }
        if self.runtime.circuit_id == "circuit_0296":
            metadata["limited_d0_observation"] = OBSERVATION_0296
        static = {
            "frozen_config.yaml": self.config_path.read_bytes(),
            "candidate_manifest.json": self.manifest_path.read_bytes(),
            "run_metadata.json": (json.dumps(metadata, indent=2) + "\n").encode("utf-8"),
        }
        for name, content in static.items():
            dest = root / name
            if dest.exists():
                if dest.read_bytes() != content:
                    raise ValueError(f"Oscillator frozen Formal D0 output changed: {dest}")
            else:
                with dest.open("xb") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())

    def _check_records(self, records: Sequence[Mapping[str, Any]]) -> None:
        if len(records) > COUNT:
            raise ValueError("Oscillator Formal D0 checkpoint exceeds candidate plan")
        for index, record in enumerate(records):
            row = self.rows[index]
            if (record.get("sample_id") != row["sample_id"]
                    or record.get("sampling_source") != row["sampling_source"]
                    or record.get("params") != row["params"]
                    or record.get("normalized_params") != row["normalized_params"]):
                raise ValueError("Oscillator Formal D0 checkpoint candidate identity mismatch")
        reservations, used, _ = self.backend._reconcile()
        events = [json.loads(line) for line in self.backend.ledger.read_text(
            encoding="utf-8").splitlines()] if self.backend.ledger.is_file() else []
        reserved = [event for event in events if event.get("event") == "evaluation_reserved"]
        if (reservations != len(records) or used > COUNT
                or [event.get("candidate_sha256") for event in reserved]
                != [row["candidate_sha256"] for row in self.rows[:len(records)]]):
            raise ValueError("Oscillator Formal D0 record/physical ledger mismatch")
        for index, record in enumerate(records):
            evaluation_id = reserved[index]["evaluation_id"]
            native = (record.get("diagnostics") or {}).get("backend_diagnostics") or {}
            subset = [event for event in events
                      if event.get("evaluation_id") == evaluation_id]
            if (native.get("evaluation_id") != evaluation_id
                    or native.get("candidate_sha256") != self.rows[index]["candidate_sha256"]
                    or (record.get("diagnostics") or {}).get("native_simulator_attempts")
                    != sum(event.get("event") == "tran_started" for event in subset)
                    or (record.get("diagnostics") or {}).get("native_simulator_returns")
                    != sum(event.get("event") == "tran_returned" for event in subset)):
                raise ValueError("Oscillator Formal D0 record/native evidence mismatch")

    def validate_resume_records(self, records: Sequence[Mapping[str, Any]],
                                destination: Path) -> None:
        if Path(destination).resolve() != self.d0_path.resolve():
            raise ValueError("Oscillator Formal D0 checkpoint path mismatch")
        self._check_records(records)
        if records:
            self._reconcile_progress(records)

    def allowed_new_records(self, records: Sequence[Mapping[str, Any]]) -> int:
        self._check_records(records)
        return COUNT - len(records)

    def _progress_payload(self, records: Sequence[Mapping[str, Any]],
                          records_sha256: str) -> dict[str, Any]:
        return {
            "schema": "oscillator_formal_d0_progress_v1",
            "circuit_id": self.runtime.circuit_id,
            "completed_candidates": len(records),
            "candidate_count": COUNT,
            "records_sha256": records_sha256,
            "config_sha256": _sha(self.config_path),
            "candidate_manifest_sha256": _sha(self.manifest_path),
            "candidates": [{
                "sample_id": record["sample_id"],
                "candidate_sha256": self.rows[index]["candidate_sha256"],
                "status": record.get("status"),
                "failure_reasons": record.get("failure_reasons"),
                "evaluation_runtime_seconds": record.get("evaluation_runtime_seconds"),
                "native_spice_runtime_seconds": (record.get("diagnostics") or {}).get(
                    "total_spice_runtime_seconds"),
            } for index, record in enumerate(records)],
        }

    def _reconcile_progress(self, records: Sequence[Mapping[str, Any]]) -> None:
        path = self.d0_path.parent / "progress.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            count = saved.get("completed_candidates")
            if type(count) is not int or not 1 <= count <= len(records):
                raise ValueError("Oscillator Formal D0 progress count mismatch")
            lines = self.d0_path.read_bytes().splitlines(keepends=True)
            prefix_hash = hashlib.sha256(b"".join(lines[:count])).hexdigest()
            if saved != self._progress_payload(records[:count], prefix_hash):
                raise ValueError("Oscillator Formal D0 progress provenance mismatch")
        csv_path = self.d0_path.parent / "progress.csv"
        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8", newline="") as stream:
                saved_rows = list(csv.DictReader(stream))
            if (not saved_rows or len(saved_rows) > len(records)
                    or csv_path.read_bytes()
                    != self._csv_bytes(records[:len(saved_rows)])):
                raise ValueError("Oscillator Formal D0 CSV progress mismatch")
        if (not path.is_file() or not csv_path.is_file()
                or saved.get("completed_candidates") != len(records)
                or len(saved_rows) != len(records)):
            self._progress(records)

    def _progress(self, records: Sequence[Mapping[str, Any]]) -> None:
        root = self.d0_path.parent
        progress = self._progress_payload(records, _sha(self.d0_path))
        _atomic(root / "progress.json", (json.dumps(
            progress, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        _atomic(root / "progress.csv", self._csv_bytes(records))

    def _csv_bytes(self, records: Sequence[Mapping[str, Any]]) -> bytes:
        columns = ["sample_id", "candidate_sha256", "parameter_valid",
                   "simulation_valid", "measurement_valid", "functional_valid",
                   "meets_spec", "evaluation_runtime_seconds",
                   "native_spice_runtime_seconds", "failure_reasons"]
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        for item in self._progress_payload(records, "")["candidates"]:
            status = item["status"] or {}
            writer.writerow({
                "sample_id": item["sample_id"],
                "candidate_sha256": item["candidate_sha256"],
                **{name: status.get(name) for name in columns[2:7]},
                "evaluation_runtime_seconds": item["evaluation_runtime_seconds"],
                "native_spice_runtime_seconds": item["native_spice_runtime_seconds"],
                "failure_reasons": "|".join(item["failure_reasons"] or ()),
            })
        return buffer.getvalue().encode("utf-8")

    def persist_record(self, record: Mapping[str, Any], destination: Path) -> None:
        if Path(destination).resolve() != self.d0_path.resolve():
            raise ValueError("Oscillator Formal D0 checkpoint path mismatch")
        existing = ([json.loads(line) for line in self.d0_path.read_text(
            encoding="utf-8").splitlines()] if self.d0_path.is_file() else [])
        if len(existing) >= COUNT:
            raise ValueError("Oscillator Formal D0 checkpoint already complete")
        self._check_records([*existing, record])
        with self.d0_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._progress([*existing, record])


def bind_execution(runtime: Any, config_path: str | Path, d0_path: Path) -> Any:
    """Only call after the dedicated explicit Formal D0 CLI gate."""
    _, bound, path = load_plan(runtime, config_path)
    verify_manifest(runtime, path)
    backend = OscillatorNativeTransientBackend(
        bound.candidate_builder, output_directory=d0_path.parent / "native",
        max_physical_attempts=COUNT, timeout_s=120, allow_real_spice=True,
    )
    bound.testbench_config["_oscillator_backend"] = backend
    bound.testbench_config["_d0_executor"] = OscillatorFormalD0Checkpoint(
        bound, path, d0_path, backend)
    return bound


def verify_completed(runtime: Any, config: Mapping[str, Any], d0_path: Path) -> None:
    checkpoint = runtime.testbench_config.get("_d0_executor")
    if not isinstance(checkpoint, OscillatorFormalD0Checkpoint):
        raise ValueError("Oscillator Formal D0 checkpoint is not bound")
    records = [json.loads(line) for line in d0_path.read_text(
        encoding="utf-8").splitlines()]
    if len(records) != COUNT:
        raise ValueError("Oscillator Formal D0 is not complete")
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
            or metadata.get("physical_attempt_budget") != COUNT
            or metadata.get("physical_attempt_ledger") != "native/physical_attempts.jsonl"
            or metadata.get("limited_d0_observation")
            != config.get("limited_d0_observation")):
        raise ValueError("Oscillator Formal D0 completed provenance mismatch")
