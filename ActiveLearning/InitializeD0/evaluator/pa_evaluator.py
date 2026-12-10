"""Standardized PA evaluator around the existing pure measurement core."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

from .pa_measurement_core import measure_pa_npz


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new_json(path: Path, data: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _append_event(path: Path, event: str, **fields: Any) -> None:
    row = {"utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _arrays(analysis: Any) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    if hasattr(analysis, "time"):
        result["time_s"] = np.asarray(analysis.time, dtype=float)
    for section, vectors in (("node", analysis.nodes), ("branch", analysis.branches)):
        for name, value in vectors.items():
            result[f"{section}__{str(name).casefold()}"] = np.asarray(value, dtype=float)
    return result


def _op_scalar(value: Any, name: str) -> float:
    array = np.asarray(value, dtype=float)
    if array.size != 1 or not np.isfinite(array.reshape(-1)[0]):
        raise ValueError(f"{name} is not a finite single-value OP vector: shape={array.shape}")
    return float(array.reshape(-1)[0])


def _worker(request_path: Path) -> int:
    """One fresh process, at most one OP followed by at most one TRAN."""
    from ActiveLearning.onboarding.pa_runtime import load_pa_fixture
    from ActiveLearning.ngspice_compat import (
        NgSpiceSharedNotesCompatible, NgSpiceSharedSingleRenderSimulator,
    )
    from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice

    request = json.loads(request_path.read_text(encoding="utf-8"))
    root = Path(request["repository_root"])
    run = Path(request["run_dir"])
    plan = load_pa_fixture(request["circuit_id"], repository_root=root)
    if plan.fixture_sha256 != request["fixture_sha256"]:
        raise RuntimeError("PA worker request/fixture identity mismatch")
    cycle_policy = request["cycle_policy"]
    plan = plan.with_cycle_policy(**cycle_policy)
    ledger = run / "physical_analyses.jsonl"
    configure_ngspice()

    class RecordedShared(NgSpiceSharedNotesCompatible):
        _instances = {}

        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self.deck_count = 0

        def load_circuit(self, deck: Any) -> Any:
            if self.deck_count >= 2:
                raise RuntimeError("PA physical-analysis budget exceeded")
            name = ("op_netlist.cir", "tran_netlist.cir")[self.deck_count]
            with (run / name).open("x", encoding="utf-8") as stream:
                stream.write(str(deck))
                stream.flush()
                os.fsync(stream.fileno())
            self.deck_count += 1
            return super().load_circuit(deck)

    shared = RecordedShared.new_instance()
    simulator = NgSpiceSharedSingleRenderSimulator(
        plan.build_circuit(request["params"]), temperature=plan.temperature_c,
        nominal_temperature=plan.temperature_c, ngspice_shared=shared,
    )
    timings: dict[str, float] = {}
    try:
        _append_event(ledger, "op_started", retry=0)
        start = time.perf_counter()
        op = _arrays(simulator.operating_point())
        timings["op"] = time.perf_counter() - start
        _write_new_json(run / "op_result.json", {
            "nodes": {key[6:]: _op_scalar(value, key) for key, value in op.items() if key.startswith("node__")},
            "branches": {key[8:]: _op_scalar(value, key) for key, value in op.items() if key.startswith("branch__")},
            "elapsed_s": timings["op"],
        })
        _append_event(ledger, "op_completed", elapsed_s=timings["op"],
                      netlist_sha256=_sha256(run / "op_netlist.cir"))

        _append_event(ledger, "tran_started", retry=0)
        start = time.perf_counter()
        tran = _arrays(simulator.transient(step_time=plan.step_s, max_time=plan.max_step_s,
                                            end_time=plan.end_s))
        timings["tran"] = time.perf_counter() - start
        with (run / "waveforms.npz").open("xb") as stream:
            np.savez_compressed(stream, **tran)
            stream.flush()
            os.fsync(stream.fileno())
        _append_event(ledger, "tran_completed", elapsed_s=timings["tran"],
                      netlist_sha256=_sha256(run / "tran_netlist.cir"),
                      waveforms_sha256=_sha256(run / "waveforms.npz"),
                      point_count=len(tran["time_s"]))
        _write_new_json(run / "analysis_timings.json", timings)
        return 0
    except BaseException as error:
        _append_event(ledger, "worker_failed", error_type=type(error).__name__, error=str(error))
        _write_new_json(run / "failure.json", {"error_type": type(error).__name__, "error": str(error)})
        return 1
    finally:
        with (run / "ngspice.log").open("x", encoding="utf-8") as stream:
            stream.write("STDOUT\n" + shared.stdout + "\nSTDERR\n" + shared.stderr)


class PAEvaluator:
    """Evaluator compatible with the structured D0/AL record adapter.

    The default backend creates durable evidence in one unique run directory.
    A fake backend can be injected for offline tests. No retry is implemented.
    """

    def __init__(self, plan: Any, *, backend: Any = None, output_root: str | Path | None = None):
        self.plan = plan
        self.backend = backend or self._physical_backend
        self.output_root = Path(output_root) if output_root is not None else (
            plan.fixture_path.parents[2] / "results" / "pa_runtime" / plan.circuit_id)

    @staticmethod
    def _persist_physical_evaluation(physical: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        if physical.get("persist_evaluation") is True:
            evidence_dir = Path(physical["diagnostics"]["evidence_dir"])
            _write_new_json(evidence_dir / "evaluation.json", result)

    def evaluate(self, params: Mapping[str, Any]) -> dict[str, Any]:
        problems = self.plan.validate_params(params)
        empty_metrics = dict.fromkeys(("voltage_gain", "output_power_w", "dc_supply_power_w", "efficiency", "thd"))
        common = {"parameter_valid": not problems, "simulation_valid": False,
                  "measurement_valid": False, "functional_valid": False,
                  "metrics": empty_metrics, "functional_metrics": {}, "functional_checks": {},
                  "failure_reasons": problems, "diagnostics": {},
                  "analysis_count": {"op": 0, "tran": 0}, "analysis_timings_s": {},
                  "fixture_provenance": dict(self.plan.provenance),
                  "fixture_sha256": self.plan.fixture_sha256}
        if problems:
            return common
        physical = self.backend(dict(params))
        common.update({key: physical[key] for key in
                       ("simulation_valid", "analysis_count", "analysis_timings_s")})
        common["diagnostics"] = {"physical": dict(physical.get("diagnostics") or {})}
        common["simulation_cost"] = {
            "physical_analysis_count": sum(common["analysis_count"].values()),
            "monetary_cost": None,
        }
        if not physical["simulation_valid"]:
            common["failure_reasons"] = list(physical.get("failure_reasons") or ("simulation_invalid",))
            self._persist_physical_evaluation(physical, common)
            return common
        try:
            measurement = measure_pa_npz(physical["waveform_path"], self.plan.measurement)
        except (OSError, ValueError, EOFError, BadZipFile) as error:
            common["failure_reasons"] = [f"waveform_postprocessing_failed: {type(error).__name__}: {error}"]
            self._persist_physical_evaluation(physical, common)
            return common
        common["metrics"] = measurement["metrics"]
        common["measurement_valid"] = measurement["measurement_valid"]
        common["functional_valid"] = bool(measurement["measurement_valid"])
        common["functional_checks"] = {
            "required_waveforms_and_measurements": bool(measurement["measurement_valid"]),
            "driven_output_detected": measurement["metrics"]["voltage_gain"] is not None,
            "load_and_supply_boundaries_consistent": not any(x["code"] in
                ("load_boundary_invalid", "dc_power_boundary_invalid") for x in measurement["failure_reasons"]),
        }
        common["failure_reasons"] = [f"{item['code']}: {item['detail']}" for item in measurement["failure_reasons"]]
        common["diagnostics"]["measurement"] = measurement["diagnostics"]
        common["diagnostics"]["metric_availability"] = measurement["metric_availability"]
        self._persist_physical_evaluation(physical, common)
        return common

    def _physical_backend(self, params: dict[str, Any]) -> dict[str, Any]:
        root = self.plan.fixture_path.parents[3]
        if os.environ.get("KMP_DUPLICATE_LIB_OK"):
            raise RuntimeError("KMP_DUPLICATE_LIB_OK bypass is forbidden")
        run = self.output_root / ("run_" + uuid4().hex)
        run.mkdir(parents=True, exist_ok=False)
        request = {"circuit_id": self.plan.circuit_id, "params": params,
                   "repository_root": str(root), "run_dir": str(run),
                   "fixture_sha256": self.plan.fixture_sha256,
                   "cycle_policy": {"settling_cycles": self.plan.settling_cycles,
                                    "measurement_cycles": self.plan.measurement_cycles,
                                    "samples_per_cycle": self.plan.samples_per_cycle}}
        # The immutable request itself is checked via an independent content
        # hash file; never put a self-hash inside the JSON.
        _write_new_json(run / "request.json", request)
        (run / "request.sha256").write_text(_sha256(run / "request.json") + "\n", encoding="ascii")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        command = [sys.executable, "-B", "-m", "ActiveLearning.InitializeD0.evaluator.pa_evaluator",
                   "--worker", str(run / "request.json")]
        start = time.perf_counter()
        try:
            if os.name == "nt":
                from ActiveLearning.windows_job_isolation import run_in_job

                result = run_in_job(command, cwd=root, timeout=self.plan.worker_timeout_s, environment=env)
                returncode, stdout, stderr = result.returncode, result.stdout, result.stderr
                isolation = result.job_evidence
            else:
                result = subprocess.run(command, cwd=root, env=env, capture_output=True,
                                        text=True, timeout=self.plan.worker_timeout_s, check=False)
                returncode, stdout, stderr = result.returncode, result.stdout, result.stderr
                isolation = {"mode": "subprocess", "returncode": returncode}
        except (OSError, subprocess.TimeoutExpired, TimeoutError) as error:
            _write_new_json(run / "controller_failure.json", {
                "error_type": type(error).__name__, "error": str(error),
                "controller_wall_s": time.perf_counter() - start})
            ledger = run / "physical_analyses.jsonl"
            events = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.is_file() else []
            counts = {name: sum(row.get("event") == name + "_started" for row in events) for name in ("op", "tran")}
            return {"simulation_valid": False, "analysis_count": counts, "analysis_timings_s": {},
                    "failure_reasons": [f"physical_worker_failure: {type(error).__name__}: {error}"],
                    "diagnostics": {"evidence_dir": str(run)}, "persist_evaluation": True}
        _write_new_json(run / "worker_completion.json", {"returncode": returncode,
            "controller_wall_s": time.perf_counter() - start, "process_isolation": isolation})
        (run / "worker_stdout.txt").write_text(stdout, encoding="utf-8")
        (run / "worker_stderr.txt").write_text(stderr, encoding="utf-8")
        ledger = run / "physical_analyses.jsonl"
        events = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.is_file() else []
        counts = {name: sum(row.get("event") == name + "_started" for row in events) for name in ("op", "tran")}
        timings = json.loads((run / "analysis_timings.json").read_text(encoding="utf-8")) if (run / "analysis_timings.json").is_file() else {}
        if returncode or not (run / "waveforms.npz").is_file():
            failure = json.loads((run / "failure.json").read_text(encoding="utf-8")) if (run / "failure.json").is_file() else {}
            return {"simulation_valid": False, "analysis_count": counts, "analysis_timings_s": timings,
                    "failure_reasons": [failure.get("error") or f"PA worker failed: exit {returncode}"],
                    "diagnostics": {"evidence_dir": str(run), "worker_returncode": returncode},
                    "persist_evaluation": True}
        return {"simulation_valid": True, "analysis_count": counts,
                "analysis_timings_s": timings, "waveform_path": run / "waveforms.npz",
                "diagnostics": {"evidence_dir": str(run), "waveforms_sha256": _sha256(run / "waveforms.npz"),
                                "worker_returncode": returncode}, "persist_evaluation": True}


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("usage: python -m ActiveLearning.InitializeD0.evaluator.pa_evaluator --worker REQUEST.json")
    request_path = Path(sys.argv[2])
    expected = (request_path.parent / "request.sha256").read_text(encoding="ascii").strip()
    if _sha256(request_path) != expected:
        raise RuntimeError("PA physical worker request hash mismatch")
    return _worker(request_path)


if __name__ == "__main__":
    raise SystemExit(main())
