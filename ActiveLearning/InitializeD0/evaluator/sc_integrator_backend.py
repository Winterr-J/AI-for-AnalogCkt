"""Windows PySpice/ngspice backend for reviewed SCIntegrator fixtures.

The backend has no retry loop and does not approve fixtures.  Its explicit
``bounded_nominal_smoke`` mode retains the one-candidate/two-transient budget;
``production`` creates an isolated artifact directory for each profiling
candidate while still enforcing one ordered A/B pair per evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from .sc_integrator_evaluator import (
    SCIntegratorFixture,
    SCIntegratorStimulusCase,
    SCIntegratorTransientResult,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pwl(points: Sequence[tuple[float, float]]) -> str:
    ordered: list[tuple[float, float]] = []
    for time_s, value in sorted((float(t), float(v)) for t, v in points):
        if ordered and abs(time_s - ordered[-1][0]) < 1e-18:
            ordered[-1] = (time_s, value)
        else:
            ordered.append((time_s, value))
    return "PWL(" + " ".join(f"{t:.12g} {v:.12g}" for t, v in ordered) + ")"


def _clock_waveform(fixture: SCIntegratorFixture, phase: str, end_time_s: float) -> str:
    conditions, semantics = fixture.operating_conditions, fixture.circuit_semantics
    low, high = float(conditions["clock_low_v"]), float(conditions["clock_high_v"])
    rise, fall = float(conditions["clock_rise_s"]), float(conditions["clock_fall_s"])
    startup = tuple(map(float, fixture.initialization["historical_startup_clock_overlap_s"]))
    if startup != (0.0, 5.0e-8):
        raise ValueError("bounded smoke requires the reviewed 0-50 ns startup overlap")
    points = [(0.0, high), (startup[1], high), (startup[1] + fall, low)]
    high_start, high_stop = map(float, semantics["phase_windows_relative_s"][phase])
    rise_start = high_start - rise
    if rise_start < 0:
        raise ValueError(f"{phase} rise begins before its cycle")
    period, cycle_zero = float(conditions["clock_period_s"]), float(conditions["cycle_zero_s"])
    for cycle in range(14):
        origin = cycle_zero + cycle * period
        points.extend([
            (origin + rise_start, low),
            (origin + high_start, high),
            (origin + high_stop, high),
            (origin + high_stop + fall, low),
        ])
    points.append((end_time_s, low))
    return _pwl(points)


def _input_waveform(fixture: SCIntegratorFixture, stimulus: SCIntegratorStimulusCase) -> str:
    zero = float(stimulus.zero_input_v)
    points = [(0.0, zero)]
    if stimulus.perturbation_time_s is not None:
        transition = float(fixture.bounded_smoke["input_transition_s"])
        points.extend([
            (float(stimulus.perturbation_time_s), zero),
            (float(stimulus.perturbation_time_s) + transition, zero + float(stimulus.delta_v)),
        ])
    points.append((float(stimulus.end_time_s), zero if stimulus.perturbation_time_s is None
                   else zero + float(stimulus.delta_v)))
    return _pwl(points)


def _parse_source(path: Path) -> list[tuple[str, tuple[str, ...], str]]:
    import re

    devices = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"(\S+)\s+\(([^)]*)\)\s+(\S+)", line.strip())
        if not match:
            raise ValueError(f"unparsed source topology line: {line}")
        name, pins, kind = match.groups()
        if kind not in {"nmos4", "pmos4", "capacitor"}:
            raise ValueError(f"unsupported source topology device: {kind}")
        devices.append((name, tuple(pins.split()), kind))
    if not devices:
        raise ValueError("source topology is empty")
    return devices


def inspect_windows_ngspice_environment(fixture: SCIntegratorFixture) -> dict[str, Any]:
    import importlib.metadata
    import PySpice
    from ActiveLearning.ngspice_compat import NgSpiceSharedNotesCompatible
    from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice

    library = Path(configure_ngspice()).resolve(strict=True)
    shared = NgSpiceSharedNotesCompatible.new_instance()
    actual = {
        "pyspice_file": str(Path(PySpice.__file__).resolve()),
        "pyspice_version": importlib.metadata.version("PySpice"),
        "ngspice_library": str(library),
        "ngspice_library_sha256": _sha256(library),
        "ngspice_interface_version": int(getattr(shared, "_ngspice_version", -1)),
    }
    expected = fixture.bounded_smoke["backend"]
    actual["identity_valid"] = (
        actual["pyspice_version"] == str(expected["pyspice_version"])
        and actual["ngspice_interface_version"] == int(expected["ngspice_version"])
        and actual["ngspice_library_sha256"] == str(expected["ngspice_library_sha256"])
    )
    return actual


class SCIntegratorWindowsNgSpiceBackend:
    """Execute ordered A/B transients and durably record the physical boundary."""

    def __init__(
        self,
        *,
        candidate_builder: Any,
        source_netlist_path: str | Path,
        output_directory: str | Path,
        execution_scope: str = "bounded_nominal_smoke",
        max_physical_attempts: int | None = None,
    ) -> None:
        if execution_scope not in {"bounded_nominal_smoke", "production"}:
            raise ValueError("execution_scope must be bounded_nominal_smoke or production")
        if max_physical_attempts is not None and max_physical_attempts < 1:
            raise ValueError("max_physical_attempts must be positive")
        self.candidate_builder = candidate_builder
        self.source_netlist_path = Path(source_netlist_path).resolve(strict=True)
        self.output_directory = Path(output_directory).resolve()
        self.output_directory.mkdir(parents=True, exist_ok=False)
        self.execution_scope = execution_scope
        self.max_physical_attempts = max_physical_attempts
        self.attempted_transients = 0
        self.completed_transients = 0
        self._candidate_sha256: str | None = None
        self._seen_cases: set[str] = set()
        self._candidate_output_directory = self.output_directory
        self._candidate_index = -1

    @property
    def ledger_path(self) -> Path:
        return self.output_directory / "physical_attempt_ledger.jsonl"

    def _ledger(self, payload: Mapping[str, Any]) -> None:
        with self.ledger_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(payload), sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _reserve_case_directory(self, case_id: str, candidate_hash: str) -> Path:
        """Reserve one case without launching ngspice.

        Production mode permits successive candidates but never a B case
        without its matching A case.  Smoke mode preserves the original
        single-candidate state machine and root-level artifact layout.
        """

        expected = ("zero_input_baseline", "small_signal_perturbation")
        if case_id not in expected:
            raise RuntimeError(f"unexpected physical case refused: {case_id}")
        if self.execution_scope == "bounded_nominal_smoke":
            if case_id in self._seen_cases:
                raise RuntimeError(f"duplicate physical case refused: {case_id}")
            if self._candidate_sha256 is not None and candidate_hash != self._candidate_sha256:
                raise RuntimeError("A/B transient candidates differ")
            if case_id == expected[1] and expected[0] not in self._seen_cases:
                raise RuntimeError("perturbation transient requires its baseline first")
            self._candidate_sha256 = candidate_hash
            self._seen_cases.add(case_id)
            return self.output_directory

        if case_id == expected[0]:
            self._candidate_index += 1
            self._candidate_sha256 = candidate_hash
            self._seen_cases = {case_id}
            self._candidate_output_directory = (
                self.output_directory
                / f"candidate_{self._candidate_index:04d}_{candidate_hash[:12]}"
            )
            self._candidate_output_directory.mkdir(parents=False, exist_ok=False)
            return self._candidate_output_directory
        if self._candidate_sha256 is None or expected[0] not in self._seen_cases:
            raise RuntimeError("perturbation transient requires its baseline first")
        if candidate_hash != self._candidate_sha256:
            raise RuntimeError("A/B transient candidates differ")
        if case_id in self._seen_cases:
            raise RuntimeError(f"duplicate physical case refused: {case_id}")
        self._seen_cases.add(case_id)
        return self._candidate_output_directory

    @staticmethod
    def _node(circuit: Any, name: str) -> Any:
        return circuit.gnd if str(name).casefold() == "vss" else str(name)

    def _build_circuit(
        self,
        params: Mapping[str, float],
        fixture: SCIntegratorFixture,
        stimulus: SCIntegratorStimulusCase,
    ) -> Any:
        from PySpice.Spice.Netlist import Circuit

        physical = self.candidate_builder.expand_candidate(params)
        circuit = Circuit(f"{fixture.circuit_id} SCIntegrator V1 {self.execution_scope}")
        nmos, pmos = fixture.models["nmos"], fixture.models["pmos"]
        circuit.model(str(nmos["name"]), "NMOS", LEVEL=nmos["level"], VTO=nmos["VTO_V"],
                      KP=nmos["KP_A_per_V2"], LAMBDA=nmos["LAMBDA_per_V"],
                      GAMMA=nmos["GAMMA_sqrt_V"], PHI=nmos["PHI_V"])
        circuit.model(str(pmos["name"]), "PMOS", LEVEL=pmos["level"], VTO=pmos["VTO_V"],
                      KP=pmos["KP_A_per_V2"], LAMBDA=pmos["LAMBDA_per_V"],
                      GAMMA=pmos["GAMMA_sqrt_V"], PHI=pmos["PHI_V"])
        conditions = fixture.operating_conditions
        circuit.V("DD", "VDD", circuit.gnd, conditions["vdd_v"])
        for source in ("VB1", "VB2", "VB3"):
            circuit.V(source[1:], source, circuit.gnd, conditions["external_bias"][source])
        bias = conditions["external_bias"]
        circuit.I("IB1_IDEAL", "IB1", circuit.gnd, bias["IB1_sink_A"])
        circuit.R("IB1_OUT", "IB1", circuit.gnd, bias["IB1_output_resistance_ohm"])
        circuit.C("IB1_OUT", "IB1", circuit.gnd, bias["IB1_output_capacitance_F"])
        circuit.V("IN", "VIN1", circuit.gnd, _input_waveform(fixture, stimulus))
        circuit.V("CLK1", "VCLK1", circuit.gnd,
                  _clock_waveform(fixture, "phi1", stimulus.end_time_s))
        circuit.V("CLK2", "VCLK2", circuit.gnd,
                  _clock_waveform(fixture, "phi2", stimulus.end_time_s))
        for name, pins, kind in _parse_source(self.source_netlist_path):
            if kind == "capacitor":
                circuit.C(name[1:], self._node(circuit, pins[0]), self._node(circuit, pins[1]),
                          physical[name])
                continue
            model = str(nmos["name"] if kind == "nmos4" else pmos["name"])
            circuit.MOSFET(
                name[1:], *(self._node(circuit, pin) for pin in pins), model=model,
                width=physical[f"W_{name}"], length=physical[f"L_{name}"],
            )
        return circuit

    @staticmethod
    def _vector(section: Any, name: str) -> np.ndarray:
        if str(name).casefold() == "vss":
            raise KeyError("ground is synthesized from the time vector")
        for key, value in section.items():
            if str(key).casefold() == str(name).casefold():
                return np.asarray(value, dtype=float).reshape(-1)
        raise KeyError(f"missing transient node: {name}")

    def run_case(
        self,
        params: Mapping[str, float],
        fixture: SCIntegratorFixture,
        stimulus: SCIntegratorStimulusCase,
    ) -> SCIntegratorTransientResult:
        if (self.execution_scope == "bounded_nominal_smoke"
                and self.attempted_transients >= int(fixture.bounded_smoke["max_logical_transients"])):
            raise RuntimeError("bounded smoke physical-attempt budget exhausted")
        if (self.max_physical_attempts is not None
                and self.attempted_transients >= self.max_physical_attempts):
            raise RuntimeError("SCIntegrator physical-attempt budget exhausted")
        candidate_json = json.dumps(dict(params), sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")
        candidate_hash = hashlib.sha256(candidate_json).hexdigest()
        case_directory = self._reserve_case_directory(stimulus.case_id, candidate_hash)
        environment = inspect_windows_ngspice_environment(fixture)
        if not environment["identity_valid"]:
            raise RuntimeError("Windows PySpice/ngspice identity mismatch")

        circuit = self._build_circuit(params, fixture, stimulus)
        from ActiveLearning.ngspice_compat import (
            NgSpiceSharedNotesCompatible,
            NgSpiceSharedSingleRenderSimulator,
        )
        solver = fixture.bounded_smoke["solver"]
        shared = NgSpiceSharedNotesCompatible.new_instance()
        simulator = NgSpiceSharedSingleRenderSimulator(
            circuit, temperature=float(solver["temperature_c"]),
            nominal_temperature=float(solver["temperature_c"]), ngspice_shared=shared,
        )
        simulator.options(method=str(solver["method"]), maxord=int(solver["max_order"]),
                          trtol=float(solver["trtol"]), chgtol=float(solver["chgtol_c"]))
        from PySpice.Spice.Simulation import CircuitSimulation
        CircuitSimulation.transient(
            simulator, step_time=float(solver["step_time_s"]),
            end_time=float(stimulus.end_time_s), start_time=0,
            max_time=float(solver["maximum_step_s"]),
            use_initial_condition=bool(solver["use_initial_condition"]),
        )
        deck_path = case_directory / f"{stimulus.case_id}_generated_netlist.cir"
        deck = str(simulator)
        deck_path.write_text(deck, encoding="utf-8")
        if deck.casefold().count(".tran ") != 1 or any(
            token in deck.casefold() for token in (".ic ", ".nodeset", " uic", "rshunt", "cshunt")
        ):
            raise RuntimeError("generated deck violates SCIntegrator transient contract")

        started = perf_counter()
        self.attempted_transients += 1
        self._ledger({
            "event": "physical_transient_started", "attempt": self.attempted_transients,
            "circuit_id": fixture.circuit_id, "case_id": stimulus.case_id,
            "fixture_schema_version": fixture.schema_version,
            "fixture_hash": fixture.fixture_hash, "candidate_sha256": candidate_hash,
            "execution_scope": self.execution_scope,
            "params": dict(params),
            "backend": environment, "deck_path": str(deck_path),
        })
        log_path = case_directory / f"{stimulus.case_id}_ngspice.log"
        try:
            simulator.native_run_attempts = 1
            shared.destroy()
            shared.load_circuit(deck)
            shared.run()
            simulator.native_run_returns = 1
            plot_name = shared.last_plot
            if plot_name == "const":
                raise RuntimeError("ngspice returned no transient plot")
            analysis = shared.plot(simulator, plot_name).to_analysis()
            elapsed = perf_counter() - started
            log_path.write_text(
                "\n".join([
                    "[stdout]", *map(str, getattr(shared, "_stdout", ())),
                    "[stderr]", *map(str, getattr(shared, "_stderr", ())),
                ]), encoding="utf-8",
            )
            time = np.asarray(analysis.time, dtype=float).reshape(-1)
            if time.size < 3 or not np.all(np.isfinite(time)) or not np.all(np.diff(time) > 0):
                raise RuntimeError("invalid transient time vector")
            if time[-1] < float(stimulus.end_time_s) * (1 - 1e-9):
                raise RuntimeError(f"transient ended early at {time[-1]:.12g}")
            semantics, traces = fixture.circuit_semantics, fixture.measurement["waveform_traces"]
            node_by_trace = {
                traces["input"]: semantics["input_node"],
                traces["output"]: semantics["output_node"],
                traces["virtual_ground_minus"]: semantics["virtual_ground_minus_node"],
                traces["virtual_ground_plus"]: semantics["virtual_ground_plus_node"],
                **{traces["clocks"][phase]: node
                   for phase, node in semantics["clock_control_nodes"].items()},
            }
            waveforms: dict[str, np.ndarray] = {"time_s": time}
            for trace_name, node_name in node_by_trace.items():
                values = (np.zeros_like(time) if str(node_name).casefold() == "vss"
                          else self._vector(analysis.nodes, str(node_name)))
                if values.size != time.size or not np.all(np.isfinite(values)):
                    raise RuntimeError(f"invalid transient waveform: {node_name}")
                waveforms[str(trace_name)] = values
            waveform_path = case_directory / f"{stimulus.case_id}_waveforms.npz"
            np.savez_compressed(waveform_path, **waveforms)
            self.completed_transients += 1
            diagnostics = {
                "case_id": stimulus.case_id, "elapsed_seconds": elapsed,
                "waveform_path": str(waveform_path), "deck_path": str(deck_path),
                "simulator_log_path": str(log_path), "converged": True,
                "accepted_points": int(time.size), "last_time_s": float(time[-1]),
                "backend_identity": environment,
            }
            self._ledger({
                "event": "physical_transient_completed", "attempt": self.attempted_transients,
                "circuit_id": fixture.circuit_id, **diagnostics,
            })
            return SCIntegratorTransientResult(
                waveforms=waveforms, simulation_valid=True, attempted_analyses=1,
                completed_analyses=1, diagnostics=diagnostics,
            )
        except Exception as error:
            elapsed = perf_counter() - started
            log_path.write_text(
                "\n".join([
                    "[stdout]", *map(str, getattr(shared, "_stdout", ())),
                    "[stderr]", *map(str, getattr(shared, "_stderr", ())),
                    "[exception]", f"{type(error).__name__}: {error}",
                ]), encoding="utf-8",
            )
            self._ledger({
                "event": "physical_transient_failed", "attempt": self.attempted_transients,
                "circuit_id": fixture.circuit_id, "case_id": stimulus.case_id,
                "elapsed_seconds": elapsed, "error": f"{type(error).__name__}: {error}",
                "simulator_log_path": str(log_path), "converged": False,
            })
            return SCIntegratorTransientResult(
                waveforms=None, simulation_valid=False, attempted_analyses=1,
                completed_analyses=0, failure_reason=f"{type(error).__name__}: {error}",
                diagnostics={"case_id": stimulus.case_id, "elapsed_seconds": elapsed},
            )


__all__ = [
    "SCIntegratorWindowsNgSpiceBackend", "inspect_windows_ngspice_environment",
]
