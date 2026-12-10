"""Durable SCAmplifier D0 checkpoint and physical-attempt reconciliation."""

from __future__ import annotations

import json
import os
import hashlib
from pathlib import Path
from typing import Any, Mapping

from .errors import AutoConfigError


class SCAmplifierD0Checkpoint:
    """New-run-only checkpoint; a partial run must never replay automatically."""

    def __init__(self, destination: str | Path, backend: Any, *, candidates: int = 20,
                 max_physical_attempts: int = 40) -> None:
        self.destination = Path(destination)
        self.backend = backend
        if (type(candidates) is not int or candidates != 20
                or type(max_physical_attempts) is not int or max_physical_attempts != 40
                or getattr(backend, "max_physical_attempts", None) != max_physical_attempts):
            raise ValueError("SCAmplifier D0 requires the reviewed 20-candidate/40-TRAN budget")
        if self.destination.exists():
            raise FileExistsError("partial SCAmplifier D0 exists; automatic replay forbidden")
        if backend.physical_attempts() != 0:
            raise ValueError("new SCAmplifier D0 backend has pre-existing physical attempts")
        self.candidates = candidates
        self.max_physical_attempts = max_physical_attempts
        self.records_written = 0
        self.attempts_reported = 0

    def persist_record(self, record: Mapping[str, Any]) -> None:
        if self.records_written >= self.candidates:
            raise ValueError("SCAmplifier D0 candidate count exceeded")
        diagnostics = record.get("diagnostics") or {}
        attempts = diagnostics.get("native_simulator_attempts", 0)
        if type(attempts) is not int or not 0 <= attempts <= 2:
            raise ValueError("SCAmplifier D0 attempt count is unknown")
        observed = self.backend.physical_attempts()
        if observed != self.attempts_reported + attempts:
            raise ValueError("SCAmplifier D0 record and physical ledger disagree")
        if observed > self.max_physical_attempts:
            raise ValueError("SCAmplifier D0 physical budget exceeded")
        line = json.dumps(dict(record), ensure_ascii=False, allow_nan=False) + "\n"
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        with self.destination.open("x" if self.records_written == 0 else "a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        self.records_written += 1
        self.attempts_reported = observed
        if observed == self.max_physical_attempts and self.records_written < self.candidates:
            raise ValueError("SCAmplifier D0 physical budget exhausted; stopping before next candidate")

    def verify_complete(self) -> int:
        if self.records_written != self.candidates:
            raise ValueError("SCAmplifier D0 checkpoint incomplete")
        if self.backend.physical_attempts() != self.attempts_reported:
            raise ValueError("SCAmplifier D0 final physical ledger mismatch")
        return self.attempts_reported


def bind_authorized_d0_backend(runtime: Any, config: Mapping[str, Any],
                               config_path: str | Path, destination: str | Path) -> None:
    """Require a separate identity-bound operator record before enabling SPICE."""
    config_path = Path(config_path).resolve()
    destination = Path(destination).resolve()
    if config.get("status") != "APPROVED_D0" or config.get("execution_authorized") is not True:
        raise AutoConfigError("SCAmplifier D0 is prepared but not physically authorized")
    approval_path = config_path.with_name("d0_authorization.json")
    if not approval_path.is_file():
        raise AutoConfigError("SCAmplifier separate D0 authorization record missing")
    try:
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AutoConfigError("SCAmplifier D0 authorization unreadable") from error
    if (approval.get("approved") is not True
            or not isinstance(approval.get("operator_id"), str)
            or not approval["operator_id"].strip()
            or approval.get("circuit_id") != "circuit_0269"
            or approval.get("configuration_id") != config["configuration_id"]
            or approval.get("config_sha256") != hashlib.sha256(config_path.read_bytes()).hexdigest()
            or approval.get("candidate_plan_sha256") != runtime.testbench_config["d0_candidate_plan_sha256"]
            or approval.get("max_candidates") != 20
            or approval.get("max_physical_transient_attempts") != 40
            or approval.get("allow_replay") is not False):
        raise AutoConfigError("SCAmplifier D0 authorization identity or budget mismatch")
    if destination.exists() or destination.with_suffix(".csv").exists():
        raise AutoConfigError("SCAmplifier D0 artifacts already exist; replay forbidden")
    native = destination.parent / "native"
    if native.exists():
        raise AutoConfigError("SCAmplifier native attempt root already exists; replay forbidden")
    from ActiveLearning.InitializeD0.evaluator.sc_amplifier_backend import SCAmplifierCircuit0269Backend

    backend = SCAmplifierCircuit0269Backend(
        repository_root=config_path.parents[4],
        fixture_path=runtime.testbench_config["fixture_path"],
        output_directory=native,
        timeout_s=600,
        allow_real_spice=True,
        max_physical_attempts=40,
    )
    checkpoint = SCAmplifierD0Checkpoint(destination, backend)
    runtime.testbench_config["_sc_amplifier_backend"] = backend
    runtime.testbench_config["_sc_amplifier_d0_checkpoint"] = checkpoint


def verify_completed_d0(config: Mapping[str, Any], destination: str | Path,
                        metadata: Mapping[str, Any]) -> None:
    """Refuse partial or substituted formal D0 data."""
    from ActiveLearning.InitializeD0.evaluator.sc_amplifier_backend import (
        SCAmplifierBackendError, reconcile_physical_attempts,
    )

    destination = Path(destination)
    try:
        rows = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
        attempts = reconcile_physical_attempts(destination.parent / "native")
    except (OSError, ValueError, SCAmplifierBackendError) as error:
        raise AutoConfigError("SCAmplifier D0 records or physical ledger invalid") from error
    reported = [(row.get("diagnostics") or {}).get("native_simulator_attempts", 0)
                for row in rows]
    from ActiveLearning.InitializeD0.sampling.initial_sampler import (
        generate_v3_physical_local_global_samples,
    )
    from ActiveLearning.onboarding import build_active_learning_circuit_config
    from ActiveLearning.onboarding.sc_amplifier import frozen_d0_plan_sha256

    runtime = build_active_learning_circuit_config("SCAmplifier", "circuit_0269")
    template = runtime.param_template
    nominal = {item["name"]: item["nominal_value"] for item in template["parameters"]}
    expected = generate_v3_physical_local_global_samples(
        template, n_local=14, n_global=5, local_factor=1.25,
        seed=42, center_params=nominal, global_scale="log",
    )
    expected[0]["sampling_source"] = "nominal"
    if (any(type(value) is not int or not 0 <= value <= 2 for value in reported)
            or metadata.get("circuit_type") != "SCAmplifier"
            or metadata.get("circuit_id") != "circuit_0269"
            or metadata.get("configuration_id") != config["configuration_id"]
            or metadata.get("target_specs") != config["target_specs"]
            or metadata.get("records_sha256") != hashlib.sha256(destination.read_bytes()).hexdigest()
            or metadata.get("candidate_plan_sha256") != frozen_d0_plan_sha256(runtime)
            or not (destination.parent / "native/physical_attempt_ledger.jsonl").is_file()
            or metadata.get("physical_attempts") != attempts
            or not 0 <= attempts <= 40
            or metadata.get("physical_attempt_budget") != 40
            or metadata.get("physical_attempt_ledger") != "native/physical_attempt_ledger.jsonl"
            or metadata.get("profiling_samples_imported") is not False
            or len(rows) != 20
            or any(any(row.get(field) != sample[field]
                       for field in ("sample_id", "sampling_source", "params", "normalized_params"))
                   for row, sample in zip(rows, expected))
            or [row.get("sample_id") for row in rows] != [f"d0_v3_{i:03d}" for i in range(20)]
            or sum(row.get("sampling_source") == "nominal" for row in rows) != 1
            or sum(row.get("sampling_source") == "local" for row in rows) != 14
            or sum(row.get("sampling_source") == "global" for row in rows) != 5
            or sum(reported) != attempts
            or any(row.get("circuit_type") != "SCAmplifier"
                   or row.get("configuration_id") != config["configuration_id"]
                   or row.get("data_source") != "independent_d0_new_evaluation"
                   or len(row.get("params") or {}) != 20
                   or set(row.get("metrics") or {}) != {
                       "gain_error", "sampled_gain_signed", "output_headroom_v"}
                   for row in rows)):
        raise AutoConfigError("SCAmplifier formal D0 source closure mismatch")
