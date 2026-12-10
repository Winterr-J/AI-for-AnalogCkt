"""Fail-closed execution controls for the reviewed circuit_0269 AL experiment."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any, Mapping

from ActiveLearning.InitializeD0.evaluator.sc_amplifier_backend import (
    reconcile_physical_attempts,
)
from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters
from ActiveLearning.real_evaluation import evaluate_selected_candidate

from .errors import AutoConfigError


D0_SHA256 = "c5838473384a091c26f22576a63c3c3f5020167c8f6ef520c3a82be2f5fd5760"
MAX_ITERATIONS = 5
MAX_PHYSICAL_ATTEMPTS = 10
PER_TRANSIENT_TIMEOUT_SECONDS = 600
OVERALL_TIMEOUT_SECONDS = 10800
_EVENTS = (
    "ITERATION_STARTED", "INVERSE_DESIGN_COMPLETED", "EXPANSION_COMPLETED",
    "PREDICTION_COMPLETED", "ACQUISITION_COMPLETED", "CANDIDATE_COMMITTED",
    "REAL_SPICE_STARTED", "REAL_SPICE_COMPLETED", "DATASET_RECORD_PERSISTED",
    "ITERATION_COMPLETED",
)


class SCAmplifierALGuardError(RuntimeError):
    """An AL run can no longer prove its execution/accounting contract."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _exclusive_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(payload), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(dict(payload), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _append(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(payload), ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def physical_accounting(native_root: str | Path) -> tuple[int, int]:
    """Return durable TRAN starts/completions or reject indeterminate evidence."""
    root = Path(native_root)
    attempts = reconcile_physical_attempts(root)
    cases = sorted(root.glob("case_*")) if root.exists() else []
    completions = sum((case / "native_completed.json").is_file() for case in cases)
    if completions > attempts:
        raise SCAmplifierALGuardError("physical completion count exceeds attempts")
    return attempts, completions


def validate_al_authorization(
    config: Mapping[str, Any], config_path: str | Path, d0_path: str | Path,
) -> dict[str, Any]:
    """Validate a future target freeze and one-use operator authorization.

    M4C-3 deliberately keeps authorization outside the immutable target file.
    This function is the execution gate that the later operator record must pass.
    """
    config_path = Path(config_path).resolve()
    d0_path = Path(d0_path).resolve()
    if (config.get("target_status") != "frozen_for_al"
            or config.get("performance_target_selected") is not True
            or config.get("al_execution_authorized") is not False):
        raise AutoConfigError(
            "SCAmplifier AL target is review-only; target freeze and separate execution "
            "authorization are required"
        )
    variants = {
        "m4c3_al_v1.yaml": ("sc_amplifier_0269_m4c3_al_v1", "m4c3_al_authorization.json",
                              "sc_amplifier_m4c3_al_v1"),
        "m4c3_hybrid_al_v1.yaml": ("sc_amplifier_0269_m4c3_hybrid_al_v1",
                                     "m4c3_hybrid_al_authorization.json",
                                     "sc_amplifier_m4c3_hybrid_al_v1"),
    }
    variant = variants.get(config_path.name)
    if variant is None or config.get("al_experiment_id") != variant[0]:
        raise AutoConfigError("SCAmplifier physical AL requires the frozen M4C-3 config")
    if not d0_path.is_file() or _sha256(d0_path) != D0_SHA256:
        raise AutoConfigError("SCAmplifier AL requires the immutable formal D0 fingerprint")
    limits = config.get("sc_amplifier_al_execution") or {}
    expected_limits = {
        "max_candidate_evaluations": MAX_ITERATIONS,
        "max_physical_transient_attempts": MAX_PHYSICAL_ATTEMPTS,
        "per_transient_timeout_seconds": PER_TRANSIENT_TIMEOUT_SECONDS,
        "overall_timeout_seconds": OVERALL_TIMEOUT_SECONDS,
        "automatic_spice_retries": 0,
        "allow_replay": False,
    }
    if limits != expected_limits:
        raise AutoConfigError("SCAmplifier AL execution budget differs from the reviewed contract")
    authorization_path = config_path.with_name(variant[1])
    if not authorization_path.is_file():
        raise AutoConfigError("SCAmplifier separate AL authorization record is missing")
    try:
        authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AutoConfigError("SCAmplifier AL authorization record is unreadable") from error
    target = (config.get("sc_amplifier_target") or {}).get("gain_target")
    required = {
        "authorization_type": variant[2],
        "approved": True,
        "circuit_id": "circuit_0269",
        "al_experiment_id": config.get("al_experiment_id"),
        "config_sha256": _sha256(config_path),
        "d0_sha256": D0_SHA256,
        "signed_gain_target": target,
        "target_specs": config.get("target_specs"),
        "max_iterations": MAX_ITERATIONS,
        "max_physical_transient_attempts": MAX_PHYSICAL_ATTEMPTS,
        "allow_replay": False,
    }
    if (any(authorization.get(key) != value for key, value in required.items())
            or not isinstance(authorization.get("authorization_id"), str)
            or not authorization["authorization_id"].strip()
            or not isinstance(authorization.get("operator_id"), str)
            or not authorization["operator_id"].strip()):
        raise AutoConfigError("SCAmplifier AL authorization identity or budget mismatch")
    return {**authorization, "authorization_sha256": _sha256(authorization_path)}


class SCAmplifierALBudgetedBackend:
    """Apply the shared deadline and reconcile every physical backend return."""

    def __init__(self, backend: Any, *, native_root: Path, deadline: float,
                 clock=monotonic) -> None:
        self.backend = backend
        self.native_root = Path(native_root)
        self.deadline = float(deadline)
        self.clock = clock
        self.output_directory = self.native_root
        self.max_physical_attempts = MAX_PHYSICAL_ATTEMPTS

    def run_case(self, params, config, case):
        before = physical_accounting(self.native_root)
        remaining = self.deadline - self.clock()
        if remaining <= 0:
            raise SCAmplifierALGuardError("whole-run deadline exhausted before TRAN")
        if before[0] >= MAX_PHYSICAL_ATTEMPTS:
            raise SCAmplifierALGuardError("SCAmplifier AL physical TRAN budget exhausted")
        self.backend.timeout_s = min(PER_TRANSIENT_TIMEOUT_SECONDS, remaining)
        result = self.backend.run_case(params, config, case)
        after = physical_accounting(self.native_root)
        attempts = getattr(result, "attempted_analyses", None)
        completions = getattr(result, "completed_analyses", None)
        if (type(attempts) is not int or type(completions) is not int
                or after[0] - before[0] != attempts
                or after[1] - before[1] != completions
                or attempts not in {0, 1} or not 0 <= completions <= attempts
                or after[0] > MAX_PHYSICAL_ATTEMPTS):
            raise SCAmplifierALGuardError(
                "backend return and durable physical attempt evidence disagree"
            )
        return result


class SCAmplifierALExecutionGuard:
    """Persist one candidate/result per iteration and refuse replay or ambiguity."""

    def __init__(self, run_directory: str | Path, run_id: str, runtime: Any,
                 backend: SCAmplifierALBudgetedBackend, records: list[dict[str, Any]],
                 *, deadline: float, authorization: Mapping[str, Any], clock=monotonic) -> None:
        self.run_directory = Path(run_directory)
        self.run_id = run_id
        self.runtime = runtime
        self.backend = backend
        self.deadline = float(deadline)
        self.authorization = dict(authorization)
        self.clock = clock
        self.state_path = self.run_directory / "sc_amplifier_al_state.json"
        self.dataset_path = self.run_directory / "sc_amplifier_al_records.jsonl"
        self.ledger_path = self.run_directory / "sc_amplifier_al_ledger.jsonl"
        if len(records) != 20 or len({row.get("sample_id") for row in records}) != 20:
            raise SCAmplifierALGuardError("SCAmplifier AL requires 20 unique D0 records")
        self.state = {
            "schema_version": "sc_amplifier_al_state_v1",
            "run_id": run_id,
            "status": "running",
            "d0_sha256": D0_SHA256,
            "authorization_sha256": authorization["authorization_sha256"],
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "iterations": {},
        }
        _exclusive_json(self.state_path, self.state)
        self.ledger_path.touch(exist_ok=False)
        _atomic_jsonl(self.dataset_path, records)

    def _check(self) -> None:
        if self.clock() >= self.deadline:
            raise SCAmplifierALGuardError("SCAmplifier AL whole-run deadline exceeded")
        try:
            stored = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise SCAmplifierALGuardError("SCAmplifier AL state is unreadable") from error
        if stored != self.state or self.state.get("status") != "running":
            raise SCAmplifierALGuardError("SCAmplifier AL state changed outside guarded process")

    def transition(self, iteration: int, event: str) -> None:
        self._check()
        if type(iteration) is not int or not 1 <= iteration <= MAX_ITERATIONS or event not in _EVENTS:
            raise SCAmplifierALGuardError("unknown SCAmplifier AL transition")
        sequence = self.state["iterations"].setdefault(str(iteration), [])
        if len(sequence) >= len(_EVENTS) or event != _EVENTS[len(sequence)]:
            raise SCAmplifierALGuardError("SCAmplifier AL transition is duplicated or out of order")
        if event == "ITERATION_STARTED" and iteration != len(self.state["iterations"]):
            raise SCAmplifierALGuardError("SCAmplifier AL iteration is nonsequential")
        if event == "ITERATION_COMPLETED":
            record_path = self.run_directory / "iterations" / f"iter_{iteration:03d}" / "record.json"
            rows = [json.loads(line) for line in self.dataset_path.read_text(
                encoding="utf-8").splitlines() if line.strip()]
            if (not record_path.is_file() or len(rows) != 20 + iteration
                    or rows[-1] != json.loads(record_path.read_text(encoding="utf-8"))):
                raise SCAmplifierALGuardError("iteration lacks its durable Dt record")
        _append(self.ledger_path, {
            "run_id": self.run_id, "iteration": iteration, "event": event,
            "at_utc": datetime.now(timezone.utc).isoformat(),
        })
        sequence.append(event)
        _atomic_json(self.state_path, self.state)

    def commit_candidate(self, iteration: int, candidate: dict[str, Any]) -> None:
        self._check()
        if self.state["iterations"].get(str(iteration)) != list(_EVENTS[:5]):
            raise SCAmplifierALGuardError(
                "SCAmplifier candidate commit is duplicated or out of order"
            )
        params = candidate.get("params")
        if not isinstance(params, Mapping):
            raise SCAmplifierALGuardError("selected candidate lacks a parameter mapping")
        validation = validate_parameters(params, self.runtime.param_template)
        if (not validation["parameter_valid"]
                or len(params) != 20
                or candidate.get("candidate_id") is None):
            raise SCAmplifierALGuardError("selected candidate violates the reviewed 20D domain")
        directory = self.run_directory / "iterations" / f"iter_{iteration:03d}"
        directory.mkdir(parents=True, exist_ok=False)
        _exclusive_json(directory / "candidate.json", candidate)
        self.transition(iteration, "CANDIDATE_COMMITTED")

    def evaluate_candidate(self, iteration, candidate, adapter, target_specs, options):
        self._check()
        if adapter is not None or set(options) != {"run_functional", "runtime"}:
            raise SCAmplifierALGuardError("SCAmplifier AL evaluator arguments are not guarded")
        directory = self.run_directory / "iterations" / f"iter_{iteration:03d}"
        if json.loads((directory / "candidate.json").read_text(encoding="utf-8")) != candidate:
            raise SCAmplifierALGuardError("selected candidate changed after durable commit")
        before = physical_accounting(self.backend.native_root)
        self.transition(iteration, "REAL_SPICE_STARTED")
        started = perf_counter()
        record = evaluate_selected_candidate(
            candidate, adapter, target_specs, **options,
        )
        evaluator_seconds = perf_counter() - started
        after = physical_accounting(self.backend.native_root)
        delta_attempts = after[0] - before[0]
        delta_completions = after[1] - before[1]
        diagnostics = dict(record.get("diagnostics") or {})
        reported_attempts = diagnostics.get("native_simulator_attempts")
        reported_completions = diagnostics.get("native_simulator_returns")
        status = record.get("status") or {}
        if (type(reported_attempts) is not int or type(reported_completions) is not int
                or reported_attempts != delta_attempts
                or reported_completions != delta_completions
                or not 0 <= delta_attempts <= 2
                or not 0 <= delta_completions <= delta_attempts
                or (status.get("simulation_valid") is True
                    and (delta_attempts, delta_completions) != (2, 2))):
            raise SCAmplifierALGuardError("evaluator and physical ledger accounting are inconsistent")
        diagnostics.update({
            "physical_transient_attempts": delta_attempts,
            "completed_transient_analyses": delta_completions,
            "evaluator_wall_time_seconds": evaluator_seconds,
        })
        record["diagnostics"] = diagnostics
        record["physical_transient_attempts"] = delta_attempts
        record["completed_transient_analyses"] = delta_completions
        record["evaluator_wall_time_seconds"] = evaluator_seconds
        record["native_spice_runtime_seconds"] = diagnostics.get("total_spice_runtime_seconds")
        self.transition(iteration, "REAL_SPICE_COMPLETED")
        return record

    def commit_record(self, iteration: int, record: dict[str, Any],
                      records: list[dict[str, Any]]) -> None:
        self._check()
        if (len(records) != 20 + iteration - 1
                or record.get("iteration") != iteration
                or record.get("sample_id") in {row.get("sample_id") for row in records}):
            raise SCAmplifierALGuardError("SCAmplifier AL record is duplicated or out of order")
        directory = self.run_directory / "iterations" / f"iter_{iteration:03d}"
        _exclusive_json(directory / "record.json", record)
        _atomic_jsonl(self.dataset_path, [*records, record])
        self.transition(iteration, "DATASET_RECORD_PERSISTED")

    def complete(self, result: Mapping[str, Any]) -> dict[str, Any]:
        self._check()
        attempts, completions = physical_accounting(self.backend.native_root)
        if attempts > MAX_PHYSICAL_ATTEMPTS:
            raise SCAmplifierALGuardError("SCAmplifier AL physical budget exceeded")
        rows = [json.loads(line) for line in self.dataset_path.read_text(
            encoding="utf-8").splitlines() if line.strip()][20:]
        evaluator_seconds = sum(float(row["evaluator_wall_time_seconds"]) for row in rows)
        native_values = [row.get("native_spice_runtime_seconds") for row in rows]
        native_seconds = (
            sum(float(value) for value in native_values)
            if all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and math.isfinite(value) and value >= 0 for value in native_values)
            else None
        )
        summary = {
            "schema_version": "sc_amplifier_al_execution_summary_v1",
            "run_id": self.run_id,
            "iterations_completed": result.get("iterations_completed"),
            "stop_reason": result.get("stop_reason"),
            "physical_transient_attempts": attempts,
            "completed_transient_analyses": completions,
            "llm_calls": result.get("llm_calls"),
            "total_tokens": deepcopy(result.get("total_tokens")),
            "llm_inference_seconds": result.get("llm_inference_seconds"),
            "overall_al_wall_time_seconds": (result.get("total_timing") or {}).get("total_seconds"),
            "native_spice_runtime_seconds": native_seconds,
            "total_evaluator_runtime_seconds": evaluator_seconds,
            "authorization_sha256": self.authorization["authorization_sha256"],
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _exclusive_json(self.run_directory / "sc_amplifier_al_execution_summary.json", summary)
        self.state["status"] = "complete"
        self.state["completed_at_utc"] = summary["completed_at_utc"]
        _atomic_json(self.state_path, self.state)
        return summary


def build_execution_guard(
    runtime: Any, config: Mapping[str, Any], config_path: str | Path,
    d0_path: str | Path, run_context: Mapping[str, Any],
    records: list[dict[str, Any]], *, backend_factory=None, clock=monotonic,
) -> SCAmplifierALExecutionGuard:
    """Consume one authorization and bind a new, isolated 10-TRAN backend."""
    authorization = validate_al_authorization(config, config_path, d0_path)
    run_directory = Path(run_context["run_directory"]).resolve()
    claims = run_directory.parents[2] / "_authorization_claims"
    claim = claims / f"{authorization['authorization_sha256']}.json"
    _exclusive_json(claim, {
        "authorization_sha256": authorization["authorization_sha256"],
        "authorization_id": authorization["authorization_id"],
        "run_id": run_context["run_id"],
        "run_directory": str(run_directory),
        "status": "consumed_before_execution",
        "consumed_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    if backend_factory is None:
        from ActiveLearning.InitializeD0.evaluator.sc_amplifier_backend import (
            SCAmplifierCircuit0269Backend,
        )
        backend_factory = SCAmplifierCircuit0269Backend
    native_root = run_directory / "native"
    backend = backend_factory(
        repository_root=Path(config_path).resolve().parents[4],
        fixture_path=runtime.testbench_config["fixture_path"],
        output_directory=native_root,
        timeout_s=PER_TRANSIENT_TIMEOUT_SECONDS,
        allow_real_spice=True,
        max_physical_attempts=MAX_PHYSICAL_ATTEMPTS,
    )
    deadline = clock() + OVERALL_TIMEOUT_SECONDS
    guarded_backend = SCAmplifierALBudgetedBackend(
        backend, native_root=native_root, deadline=deadline, clock=clock,
    )
    runtime.testbench_config.update({
        "_sc_amplifier_backend": guarded_backend,
        "_sc_amplifier_target_authorized": True,
        "gain_target": config["sc_amplifier_target"]["gain_target"],
    })
    return SCAmplifierALExecutionGuard(
        run_directory, run_context["run_id"], runtime, guarded_backend, records,
        deadline=deadline, authorization=authorization, clock=clock,
    )


__all__ = [
    "D0_SHA256", "MAX_ITERATIONS", "MAX_PHYSICAL_ATTEMPTS",
    "OVERALL_TIMEOUT_SECONDS", "PER_TRANSIENT_TIMEOUT_SECONDS",
    "SCAmplifierALBudgetedBackend", "SCAmplifierALExecutionGuard",
    "SCAmplifierALGuardError", "build_execution_guard", "physical_accounting",
    "validate_al_authorization",
]
