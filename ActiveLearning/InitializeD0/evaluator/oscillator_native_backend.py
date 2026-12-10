"""Bounded Windows native TRAN adapter for the reviewed Oscillator V1 schemas.

The child uses the existing ngspice compatibility layer. Windows Job Object
containment, an exclusive experiment lock and a fsynced physical ledger ensure
that a timeout/crash cannot be interpreted as an unconsumed physical attempt.
Importing this module does not launch SPICE.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from typing import Any, Mapping

import numpy as np

from .oscillator_evaluator import OscillatorMeasurementConfig, OscillatorTransientResult
from ActiveLearning.onboarding.oscillator_parameters import OscillatorCandidateSchema


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append(path: Path, event: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(event), sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_new(path: Path, content: str) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def _events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class OscillatorNativeTransientBackend:
    def __init__(self, schema: OscillatorCandidateSchema, *, output_directory: str | Path,
                 max_physical_attempts: int, timeout_s: float,
                 allow_real_spice: bool = False):
        if type(max_physical_attempts) is not int or max_physical_attempts < 1:
            raise ValueError("positive physical attempt budget required")
        if timeout_s <= 0 or not np.isfinite(timeout_s):
            raise ValueError("positive finite timeout required")
        self.schema = schema
        self.backend_sha256 = _sha256(Path(__file__).read_bytes())
        self.directory = Path(output_directory).resolve()
        self.maximum = max_physical_attempts
        self.timeout_s = float(timeout_s)
        self.allow_real_spice = allow_real_spice
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ledger = self.directory / "physical_attempts.jsonl"
        self.lock = self.directory / "physical_attempts.lock"

    def _reconcile(self) -> tuple[int, int, set[str]]:
        events = _events(self.ledger)
        reservations = [e for e in events if e.get("event") == "evaluation_reserved"]
        seen = set()
        starts = 0
        for index, reservation in enumerate(reservations, 1):
            if reservation.get("index") != index:
                raise RuntimeError("non-sequential Oscillator evaluation ledger")
            evaluation_id = reservation["evaluation_id"]
            if evaluation_id in seen:
                raise RuntimeError("duplicate Oscillator evaluation identity")
            seen.add(evaluation_id)
            subset = [e for e in events if e.get("evaluation_id") == evaluation_id]
            begun = [e for e in subset if e.get("event") == "tran_started"]
            returned = [e for e in subset if e.get("event") == "tran_returned"]
            terminal = [e for e in subset if e.get("event") == "evaluation_finished"]
            if len(begun) > 1 or len(returned) > len(begun) or len(terminal) != 1:
                raise RuntimeError("incomplete or contradictory Oscillator attempt ledger")
            if terminal[0].get("physical_attempts") != len(begun):
                raise RuntimeError("Oscillator physical attempt count conflict")
            starts += len(begun)
        if any(e.get("event") == "tran_started" and e.get("evaluation_id") not in seen
               for e in events):
            raise RuntimeError("orphan Oscillator physical attempt")
        hashes = {e["candidate_sha256"] for e in reservations}
        return len(reservations), starts, hashes

    def run_transient(self, params: Mapping[str, float],
                      config: OscillatorMeasurementConfig) -> OscillatorTransientResult:
        # Entire preflight runs before reservation and before any physical budget is consumed.
        self.schema.validate(params)
        if config != self.schema.measurement:
            raise ValueError("Oscillator measurement/fixture identity changed")
        if not self.allow_real_spice:
            raise RuntimeError("Oscillator real SPICE is disabled by default")
        circuit = self.schema.build_circuit(params)
        deck = str(circuit)
        if any(token in deck.casefold() for token in (".ic ", ".nodeset", " uic")):
            raise ValueError("non-natural Oscillator startup refused")
        canonical = self.schema.serialize(params)
        candidate_hash = _sha256(canonical.encode("utf-8"))
        try:
            fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as error:
            raise RuntimeError("Oscillator physical lock exists; no automatic replay") from error
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(f"pid={os.getpid()}\n")
                stream.flush()
                os.fsync(stream.fileno())
            reservations, used, hashes = self._reconcile()
            if used >= self.maximum:
                raise RuntimeError("Oscillator physical budget exhausted")
            if candidate_hash in hashes:
                raise RuntimeError("duplicate Oscillator candidate evaluation refused")
            index = reservations + 1
            evaluation_id = f"osc_{self.schema.circuit_id}_{index:04d}_{candidate_hash[:12]}"
            work = self.directory / evaluation_id
            work.mkdir(exist_ok=False)
            request = {
                "evaluation_id": evaluation_id, "circuit_id": self.schema.circuit_id,
                "candidate": canonical, "candidate_sha256": candidate_hash,
                "candidate_schema_sha256": self.schema.schema_sha256,
                "backend_source_sha256": self.backend_sha256,
                "fixture_sha256": config.fixture_sha256,
                "deck_sha256": _sha256(deck.encode("utf-8")),
                "physical_attempt_count": used + 1,
                "repository_root": str(self.schema.root), "work_directory": str(work),
                "ledger_path": str(self.ledger),
            }
            _write_new(work / "request.json", json.dumps(request, indent=2, allow_nan=False))
            _append(self.ledger, {"event": "evaluation_reserved", "at_utc": _stamp(),
                                  "index": index, "evaluation_id": evaluation_id,
                                  "circuit_id": self.schema.circuit_id,
                                  "candidate_sha256": candidate_hash,
                                  "fixture_sha256": config.fixture_sha256,
                                  "candidate_schema_sha256": self.schema.schema_sha256,
                                  "backend_source_sha256": self.backend_sha256,
                                  "retry_index": 0})
            started = monotonic()
            from ActiveLearning.windows_job_isolation import run_in_job
            command = [sys.executable, "-m",
                       "ActiveLearning.InitializeD0.evaluator.oscillator_native_backend",
                       "--worker", str(work / "request.json")]
            category = None
            completed = None
            try:
                completed = run_in_job(command, cwd=self.schema.root, timeout=self.timeout_s,
                                       environment=dict(os.environ))
                _write_new(work / "child_stdout.log", completed.stdout)
                _write_new(work / "child_stderr.log", completed.stderr)
                if completed.returncode:
                    category = f"subprocess_failure:{completed.returncode}"
            except subprocess.TimeoutExpired:
                category = "timeout"
            except Exception as error:
                category = f"process_isolation_failure:{type(error).__name__}:{error}"
            subset = [e for e in _events(self.ledger) if e.get("evaluation_id") == evaluation_id]
            began = [e for e in subset if e.get("event") == "tran_started"]
            returned = [e for e in subset if e.get("event") == "tran_returned"]
            if len(began) > 1 or len(returned) > len(began):
                category = "contradictory_native_evidence"
            attempts = 1 if began else 0
            completions = 1 if returned else 0
            result_path = work / "result.json"
            result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
            if result.get("status") == "failure":
                category = result.get("category") or category or "worker_failure"
            if result.get("status") == "complete" and not completions:
                category = "missing_native_return_evidence"
            waveforms = None
            artifact = work / "waveforms.npz"
            if completions and result.get("status") == "complete" and artifact.is_file():
                try:
                    if _sha256(artifact.read_bytes()) != result.get("waveform_sha256"):
                        raise ValueError("waveform artifact hash mismatch")
                    with np.load(artifact, allow_pickle=False) as archive:
                        waveforms = {key: archive[key] for key in archive.files}
                except Exception as error:
                    category = f"waveform_artifact_invalid:{type(error).__name__}:{error}"
            # A native return remains a successful TRAN even when the child
            # later fails while extracting/persisting waveforms.
            simulation_valid = bool(completions and category != "contradictory_native_evidence")
            _append(self.ledger, {"event": "evaluation_finished", "at_utc": _stamp(),
                                  "evaluation_id": evaluation_id,
                                  "physical_attempts": attempts,
                                  "native_returns": completions,
                                  "category": category,
                                  "waveform_status": "persisted" if waveforms is not None else "unavailable",
                                  "runtime_s": result.get("native_runtime_s"),
                                  "wall_runtime_s": monotonic() - started})
            return OscillatorTransientResult(
                waveforms=waveforms, simulation_valid=simulation_valid,
                attempted_analyses=attempts, completed_analyses=completions,
                elapsed_seconds=(returned[-1].get("native_runtime_s") if returned else None),
                failure_reason=category,
                diagnostics={"evaluation_id": evaluation_id,
                             "candidate_sha256": candidate_hash,
                             "fixture_sha256": config.fixture_sha256,
                             "attempt_index": used + attempts,
                             "physical_attempt_ledger": str(self.ledger),
                             "runtime_netlist": str(work / "runtime_netlist.cir"),
                             "waveform_artifact": str(artifact) if artifact.is_file() else None,
                             "failure_category": category,
                             "retry_index": 0,
                             "job_evidence": getattr(completed, "job_evidence", None)},
            )
        finally:
            self.lock.unlink(missing_ok=True)


def _worker(request_path: Path) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    work = Path(request["work_directory"]).resolve(strict=True)
    if work != request_path.parent.resolve(strict=True):
        raise ValueError("Oscillator request/work directory mismatch")
    schema = OscillatorCandidateSchema(request["circuit_id"], request["repository_root"])
    if (schema.schema_sha256 != request["candidate_schema_sha256"]
            or schema.measurement.fixture_sha256 != request["fixture_sha256"]):
        raise ValueError("Oscillator source/fixture changed before worker execution")
    if _sha256(Path(__file__).read_bytes()) != request["backend_source_sha256"]:
        raise ValueError("Oscillator native backend source changed before worker execution")
    params = schema.deserialize(request["candidate"])
    if schema.candidate_sha256(params) != request["candidate_sha256"]:
        raise ValueError("Oscillator candidate hash mismatch")
    circuit = schema.build_circuit(params)
    if _sha256(str(circuit).encode("utf-8")) != request["deck_sha256"]:
        raise ValueError("Oscillator generated deck changed")
    from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice
    from ActiveLearning.ngspice_compat import NgSpiceSharedNotesCompatible, NgSpiceSharedSingleRenderSimulator

    configure_ngspice()
    ledger = Path(request["ledger_path"])
    evaluation_id = request["evaluation_id"]

    class RecordedShared(NgSpiceSharedNotesCompatible):
        _instances = {}

        def load_circuit(self, deck: str):
            _write_new(work / "runtime_netlist.cir", str(deck))
            return super().load_circuit(deck)

        def run(self, background=False):
            _append(ledger, {"event": "tran_started", "at_utc": _stamp(),
                             "evaluation_id": evaluation_id,
                             "circuit_id": schema.circuit_id,
                             "candidate_sha256": request["candidate_sha256"],
                             "fixture_sha256": request["fixture_sha256"],
                             "runtime_netlist_sha256": _sha256((work / "runtime_netlist.cir").read_bytes()),
                             "retry_index": 0,
                             "physical_attempt_count": request["physical_attempt_count"]})
            start = monotonic()
            try:
                response = super().run(background=False)
            except BaseException as error:
                _append(ledger, {"event": "tran_failed", "at_utc": _stamp(),
                                 "evaluation_id": evaluation_id,
                                 "category": f"ngspice_failure:{type(error).__name__}:{error}",
                                 "native_runtime_s": monotonic() - start})
                raise
            _append(ledger, {"event": "tran_returned", "at_utc": _stamp(),
                             "evaluation_id": evaluation_id,
                             "native_runtime_s": monotonic() - start})
            return response

    shared = RecordedShared.new_instance()
    config = schema.measurement
    simulator = NgSpiceSharedSingleRenderSimulator(
        circuit, temperature=float(schema.fixture.get("temperature_c", 25.0)),
        nominal_temperature=float(schema.fixture.get("temperature_c", 25.0)),
        ngspice_shared=shared,
    )
    started = monotonic()
    try:
        analysis = simulator.transient(step_time=config.transient_step_s,
                                       max_time=config.transient_max_step_s,
                                       end_time=config.expected_end_s)
        arrays = {"time_s": np.asarray(analysis.time, dtype=float)}
        for name, vector in analysis.nodes.items():
            arrays[f"node__{str(name).casefold()}"] = np.asarray(vector, dtype=float)
        with (work / "waveforms.npz").open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        _write_new(work / "result.json", json.dumps({"status": "complete",
                   "native_runtime_s": monotonic() - started,
                   "waveform_sha256": _sha256((work / "waveforms.npz").read_bytes()),
                   "point_count": len(arrays["time_s"])}, allow_nan=False))
    except BaseException as error:
        _write_new(work / "result.json", json.dumps({"status": "failure",
                   "category": f"worker_failure:{type(error).__name__}:{error}",
                   "native_runtime_s": monotonic() - started}, allow_nan=False))
        raise
    finally:
        _write_new(work / "ngspice.log", "STDOUT\n" + shared.stdout + "\nSTDERR\n" + shared.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("Oscillator native backend is worker-only")
    _worker(Path(sys.argv[2]))
