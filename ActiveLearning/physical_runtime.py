"""Short, auditable Windows physical work roots and pre-LLM path preflight.

This module does not run a circuit.  It is usable by any native evaluator that
stores an ``attempt_<uuid>/evaluation_<uuid>`` tree beneath a work root.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys


SAFE_WINDOWS_PATH_LENGTH = 200
_PROBE_ID = "0" * 32
_LONGEST_CHILD = "physical_attempts.jsonl"


class PhysicalRuntimePreflightError(RuntimeError):
    """The native work path or supervised child cannot be used safely."""


def expected_child_path(work_root: Path) -> Path:
    return (Path(work_root).resolve() / f"attempt_{_PROBE_ID}"
            / f"evaluation_{_PROBE_ID}" / _LONGEST_CHILD)


def _durable_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def claim_short_physical_root(logical_run_dir: Path, base_root: Path) -> Path:
    """One exclusive short root per logical run; never reuse an older claim."""
    logical = Path(logical_run_dir).resolve()
    base = Path(base_root).resolve()
    identity = hashlib.sha256(str(logical).casefold().encode("utf-8")).hexdigest()[:16]
    work_root = base / identity
    if len(str(expected_child_path(work_root))) > SAFE_WINDOWS_PATH_LENGTH:
        raise PhysicalRuntimePreflightError("physical work path exceeds conservative Windows budget")
    base.mkdir(parents=True, exist_ok=True)
    try:
        work_root.mkdir(exist_ok=False)
    except FileExistsError as error:
        raise PhysicalRuntimePreflightError("physical work root already claimed; replay is forbidden") from error
    identity_record = {
        "schema": "physical_runtime_short_root_v1",
        "logical_run_directory": str(logical),
        "physical_work_root": str(work_root),
        "short_runtime_id": identity,
        "full_logical_run_sha256": hashlib.sha256(str(logical).casefold().encode("utf-8")).hexdigest(),
        "physical_work_path_length": len(str(work_root)),
        "maximum_expected_child_path_length": len(str(expected_child_path(work_root))),
        "safe_windows_path_budget": SAFE_WINDOWS_PATH_LENGTH,
    }
    _durable_json(work_root / "physical_runtime_identity.json", identity_record)
    _durable_json(logical / "physical_runtime_identity.json", identity_record)
    return work_root


def preflight_physical_runtime(work_root: Path, *, job_runner=None) -> dict:
    """Check exact nested path and Job Object before any expensive LLM call."""
    work_root = Path(work_root).resolve()
    nested = expected_child_path(work_root)
    if len(str(nested)) > SAFE_WINDOWS_PATH_LENGTH:
        raise PhysicalRuntimePreflightError(
            f"expected native child path length {len(str(nested))} exceeds "
            f"safe budget {SAFE_WINDOWS_PATH_LENGTH}: {nested}")
    attempt = nested.parent.parent
    evaluation = nested.parent
    try:
        work_root.mkdir(parents=True, exist_ok=True)
        attempt.mkdir(exist_ok=False)
        evaluation.mkdir(exist_ok=False)
        marker = evaluation / "physical_runtime_probe.txt"
        marker.write_text("physical-runtime-preflight-v1", encoding="ascii")
        if marker.read_text(encoding="ascii") != "physical-runtime-preflight-v1":
            raise PhysicalRuntimePreflightError("native work-path write/read mismatch")
        marker.unlink()
        evaluation.rmdir()
        attempt.rmdir()
        if job_runner is None:
            from ActiveLearning.windows_job_isolation import run_in_job
            job_runner = run_in_job
        completed = job_runner(
            [str(Path(sys.executable).resolve()), "-c", "print('JOB_PREFLIGHT_OK')"],
            cwd=work_root, timeout=10.0, environment=dict(os.environ))
        evidence = getattr(completed, "job_evidence", None)
        if (completed.returncode != 0 or completed.stdout.strip() != "JOB_PREFLIGHT_OK"
                or not isinstance(evidence, dict)
                or evidence.get("contained_before_resume") is not True
                or evidence.get("active_processes_at_return") != 0):
            raise PhysicalRuntimePreflightError("Windows Job Object path/containment probe failed")
    except BaseException as error:
        if isinstance(error, PhysicalRuntimePreflightError):
            raise
        raise PhysicalRuntimePreflightError(
            f"native physical-runtime preflight failed: {type(error).__name__}: {error}") from error
    return {
        "physical_work_path_length": len(str(work_root)),
        "maximum_expected_child_path_length": len(str(nested)),
        "safe_windows_path_budget": SAFE_WINDOWS_PATH_LENGTH,
        "job_evidence": evidence,
    }
