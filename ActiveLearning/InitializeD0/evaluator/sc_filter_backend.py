"""One-TRAN-per-frequency native backend for SCFilterEvaluatorV1.

The caller supplies a source-reviewed, parameterized circuit factory.  This
module deliberately does not choose bias, clocks, nodes, or topology.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping

import numpy as np


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _append_fsynced(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class SCFilterPhysicalAttemptLedger:
    """Persistent fail-closed ledger; one event pair per native frequency TRAN."""

    def __init__(self, directory: str | Path, *, maximum_attempts: int):
        if type(maximum_attempts) is not int or maximum_attempts < 1:
            raise ValueError("maximum_attempts must be positive")
        self.directory = Path(directory)
        self.maximum_attempts = maximum_attempts
        self.path = self.directory / "physical_attempts.jsonl"
        self.lock_path = self.directory / "physical_attempts.lock"

    def begin(self, *, circuit_id: str, params: Mapping[str, float],
              frequency_hz: float, fixture_sha256: str, deck: str) -> tuple[int, Path]:
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise RuntimeError("physical attempt lock exists; no automatic replay") from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as lock:
                lock.write(f"pid={os.getpid()}\n")
                lock.flush()
                os.fsync(lock.fileno())
            events = ([json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]
                      if self.path.exists() else [])
            starts = [e for e in events if e.get("event") == "attempt_started"]
            if len(starts) >= self.maximum_attempts:
                raise RuntimeError("SC Filter physical attempt budget exhausted")
            for item in starts:
                finishes = [e for e in events if e.get("attempt_index") == item["attempt_index"]
                            and e.get("event") in ("attempt_completed", "attempt_failed")]
                if len(finishes) != 1:
                    raise RuntimeError("incomplete or contradictory physical attempt ledger")
            index = len(starts) + 1
            attempt_dir = self.directory / f"attempt_{index:02d}_{circuit_id}_{int(frequency_hz)}hz"
            attempt_dir.mkdir(exist_ok=False)
            deck_path = attempt_dir / "runtime_netlist.cir"
            with deck_path.open("xb") as stream:
                stream.write(deck.encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            canonical = json.dumps(dict(sorted(params.items())), sort_keys=True, separators=(",", ":"), allow_nan=False)
            _append_fsynced(self.path, {"event": "attempt_started", "attempt_index": index,
                "at_utc": datetime.now(timezone.utc).isoformat(), "circuit_id": circuit_id,
                "frequency_hz": frequency_hz, "params_sha256": _sha256_bytes(canonical.encode()),
                "fixture_sha256": fixture_sha256, "generated_netlist_sha256": _sha256_bytes(deck.encode()),
                "runtime_netlist": str(deck_path), "retry_of": None})
            return index, attempt_dir
        except BaseException:
            self.lock_path.unlink(missing_ok=True)
            raise

    def finish(self, index: int, *, completed: bool, native_runtime_s: float | None,
               wall_runtime_s: float, category: str | None,
               waveform_path: Path | None = None) -> None:
        try:
            event: dict[str, Any] = {"event": "attempt_completed" if completed else "attempt_failed",
                "attempt_index": index, "at_utc": datetime.now(timezone.utc).isoformat(),
                "native_runtime_s": native_runtime_s, "wall_runtime_s": wall_runtime_s,
                "failure_category": category}
            if waveform_path is not None:
                event["waveform_artifact"] = str(waveform_path)
                event["waveform_sha256"] = _sha256_bytes(waveform_path.read_bytes())
            _append_fsynced(self.path, event)
        finally:
            self.lock_path.unlink(missing_ok=True)


class SCFilterNativeTransientBackend:
    def __init__(self, circuit_factory: Callable[[Mapping[str, float], float], Any],
                 measurement: Mapping[str, Any], *, step_s: float, end_s: float,
                 circuit_id: str | None = None, fixture_sha256: str | None = None,
                 ledger: SCFilterPhysicalAttemptLedger | None = None):
        if not (0 < step_s < end_s):
            raise ValueError("invalid transient duration")
        if ledger is not None and (not circuit_id or not fixture_sha256):
            raise ValueError("physical ledger requires circuit and fixture identity")
        self.circuit_factory = circuit_factory
        self.measurement = measurement
        self.step_s = step_s
        self.end_s = end_s
        self.circuit_id = circuit_id
        self.fixture_sha256 = fixture_sha256
        self.ledger = ledger

    def run_point(self, params: Mapping[str, float], frequency_hz: float) -> dict[str, Any]:
        from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice
        from ActiveLearning.ngspice_compat import NgSpiceSharedNotesCompatible, NgSpiceSharedSingleRenderSimulator

        circuit = self.circuit_factory(params, frequency_hz)
        deck = str(circuit)
        configure_ngspice()
        simulator = NgSpiceSharedSingleRenderSimulator(
            circuit, temperature=25.0, nominal_temperature=25.0,
            ngspice_shared=NgSpiceSharedNotesCompatible.new_instance(),
        )
        index = None
        attempt_dir = None
        if self.ledger is not None:
            index, attempt_dir = self.ledger.begin(circuit_id=self.circuit_id, params=params,
                frequency_hz=frequency_hz, fixture_sha256=self.fixture_sha256, deck=deck)
        wall_started = perf_counter()
        try:
            return self._execute(simulator, frequency_hz, index, attempt_dir,
                                 wall_started, deck)
        except BaseException as exc:
            if self.ledger is not None and index is not None and self.ledger.lock_path.exists():
                events = [json.loads(line) for line in self.ledger.path.read_text(encoding="utf-8").splitlines() if line]
                returned = [e for e in events if e.get("attempt_index") == index
                            and e.get("event") == "native_transient_returned"]
                category = "postprocessing_failure" if returned else "physical_transient_failure"
                self.ledger.finish(index, completed=False,
                                   native_runtime_s=returned[-1]["native_runtime_s"] if returned else None,
                                   wall_runtime_s=perf_counter() - wall_started,
                                   category=f"{category}:{type(exc).__name__}:{exc}")
            raise

    def _execute(self, simulator: Any, frequency_hz: float, index: int | None,
                 attempt_dir: Path | None, wall_started: float, deck: str) -> dict[str, Any]:
        started = perf_counter()
        analysis = simulator.transient(step_time=self.step_s, end_time=self.end_s)
        elapsed = perf_counter() - started
        # Mark native completion before waveform extraction, which can fail
        # independently (as it did in an earlier 0650 Canary process).
        if self.ledger is not None and index is not None:
            _append_fsynced(self.ledger.path, {"event": "native_transient_returned",
                "attempt_index": index, "at_utc": datetime.now(timezone.utc).isoformat(),
                "native_runtime_s": elapsed})
        nodes = {str(key).casefold(): np.asarray(value, dtype=float).reshape(-1)
                 for key, value in analysis.nodes.items()}
        wave: dict[str, Any] = {"time_s": np.asarray(analysis.time, dtype=float).reshape(-1)}
        required = set(self.measurement["input_nodes"]) | set(self.measurement["output_nodes"])
        required |= set(self.measurement.get("clock_expectations", {}))
        for source in self.measurement.get("supply_sources", []):
            required.add(source["voltage_trace"])
        for name in required:
            wave[name] = nodes[name.casefold()]
        branches = {str(key).casefold(): np.asarray(value, dtype=float).reshape(-1)
                    for key, value in getattr(analysis, "branches", {}).items()}
        missing_branches = []
        for source in self.measurement.get("supply_sources", []):
            key = source["branch_name"].casefold()
            if key in branches:
                wave[source["current_trace"]] = branches[key]
            else:
                missing_branches.append(source["branch_name"])
        provenance = {"circuit_id": self.circuit_id, "frequency_hz": frequency_hz,
                      "fixture_sha256": self.fixture_sha256,
                      "generated_netlist_sha256": _sha256_bytes(deck.encode()),
                      "attempt_index": index, "missing_supply_branches": missing_branches}
        if attempt_dir is not None:
            waveform_path = attempt_dir / "waveforms.npz"
            if waveform_path.exists():
                raise FileExistsError("native waveform artifact already exists")
            np.savez_compressed(waveform_path, **wave)
            provenance["waveform_artifact"] = str(waveform_path)
            provenance["waveform_sha256"] = _sha256_bytes(waveform_path.read_bytes())
            self.ledger.finish(index, completed=True, native_runtime_s=elapsed,
                               wall_runtime_s=perf_counter() - wall_started,
                               category="supply_branch_unavailable" if missing_branches else None,
                               waveform_path=waveform_path)
        return {"waveforms": wave, "spice_runtime_s": elapsed, "physical_attempts": 1,
                "provenance": provenance}
