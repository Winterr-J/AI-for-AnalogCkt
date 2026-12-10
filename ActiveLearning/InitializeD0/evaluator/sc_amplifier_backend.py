"""Isolated, hash-checked circuit_0269 PySpice backend for SCAmplifier V1.

Importing this module and rendering a deck never run SPICE.  A real call needs
an explicit backend construction with allow_real_spice=True and a fresh output
directory.  M2A does not register this backend with AutoConfig or AL.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import monotonic, sleep
from typing import Any, Mapping

import numpy as np

from .sc_amplifier_evaluator import (
    SCAmplifierMeasurementConfig, SCAmplifierStimulusCase,
    SCAmplifierTransientResult,
)


CANARY_FIXTURE_SHA256 = "1422641ad0bc5b556e6c373494631156afafec89e5c2867d43acbd54de45de3e"
_MOS = ("M4", "M3", "M5", "M2", "M7", "M8", "M9", "M1")
_CAP = ("C0", "C1", "C3", "C2")
_TG = ("I11", "I10", "I9", "I8")
_REQUIRED_NODES = (
    "vdd", "vb1", "vcm1", "ib1", "vin1", "vin2", "vout1", "vout2",
    "vclk1", "vclk2", "net016", "net013", "net44", "net54",
)
_OPTIONAL_INTERNAL = tuple(
    f"@{name}[{quantity}]" for name in _MOS for quantity in ("id", "gm")
)


class SCAmplifierBackendError(RuntimeError):
    """Source, process containment, or persistent evidence is uncertain."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(payload), stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_canary_fixture(repository_root: str | Path, fixture_path: str | Path) -> dict[str, Any]:
    """Read the archived bytes and verify every referenced original asset."""
    root = Path(repository_root).resolve(strict=True)
    path = Path(fixture_path).resolve(strict=True)
    if _sha256(path) != CANARY_FIXTURE_SHA256:
        raise SCAmplifierBackendError("circuit_0269 Canary fixture SHA-256 mismatch")
    fixture = json.loads(path.read_text(encoding="utf-8"))
    for source_key, hash_key in (
        ("source_netlist", "source_sha256"),
        ("converted_pyspice", "converted_pyspice_sha256"),
        ("ideal_parameter_record", "ideal_parameter_record_sha256"),
        ("trusted_hierarchy_module", "trusted_hierarchy_module_sha256"),
    ):
        source = (root / fixture[source_key]).resolve(strict=True)
        if not source.is_relative_to(root) or _sha256(source) != fixture[hash_key]:
            raise SCAmplifierBackendError(f"frozen source mismatch: {source_key}")
    return fixture


def _trusted_gate(root: Path, fixture: Mapping[str, Any]) -> str:
    source = (root / fixture["trusted_hierarchy_module"]).resolve(strict=True)
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "hierarchy_definitions"]
    if len(functions) != 1:
        raise SCAmplifierBackendError("trusted hierarchy function is not unique")
    returns = [node for node in functions[0].body if isinstance(node, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0].value, ast.Constant):
        raise SCAmplifierBackendError("trusted hierarchy definition is not literal")
    definitions = returns[0].value.value
    if not isinstance(definitions, str):
        raise SCAmplifierBackendError("trusted hierarchy is not text")
    start = definitions.index(".subckt AG_TRANSMISSION_GATE ")
    end_mark = ".ends AG_TRANSMISSION_GATE"
    end = definitions.index(end_mark, start) + len(end_mark)
    gate = definitions[start:end]
    if hashlib.sha256(gate.encode("utf-8")).hexdigest() != fixture["trusted_transmission_gate_sha256"]:
        raise SCAmplifierBackendError("transmission-gate SHA-256 mismatch")
    lines = gate.splitlines()
    if (lines[0].split()[2:] != fixture["trusted_transmission_gate_pins"]
            or "BCLKB clkb vss V=V(vdd)-V(clk)" not in lines
            or not any("MNTG b clk a vss NMOS_IDEAL" in line for line in lines)
            or not any("MPTG b clkb a vdd PMOS_IDEAL" in line for line in lines)):
        raise SCAmplifierBackendError("transmission-gate polarity or pins changed")
    return gate


def _original_devices(root: Path, fixture: Mapping[str, Any]) -> list[tuple[str, tuple[str, ...], str]]:
    source = (root / fixture["source_netlist"]).resolve(strict=True)
    devices = []
    for line in source.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"(\S+)\s+\(([^)]*)\)\s+(\S+)", line.strip())
        if match is None:
            raise SCAmplifierBackendError(f"unparsed topology line: {line}")
        name, pins, kind = match.groups()
        devices.append((name, tuple(pins.split()), kind))
    if len(devices) != 16 or {name for name, _, _ in devices} != set(_MOS + _CAP + _TG):
        raise SCAmplifierBackendError("original 16-device topology changed")
    for name, pins, kind in devices:
        if (name in _MOS and (kind not in {"nmos4", "pmos4"} or len(pins) != 4)):
            raise SCAmplifierBackendError(f"invalid MOS topology: {name}")
        if (name in _CAP and (kind != "capacitor" or len(pins) != 2)):
            raise SCAmplifierBackendError(f"invalid capacitor topology: {name}")
        if (name in _TG and (kind != "TRANSMISSION_GATE" or len(pins) != 5
                            or pins[-2:] != ("VDD", "VSS"))):
            raise SCAmplifierBackendError(f"invalid transmission-gate topology: {name}")
    return devices


def parameter_bindings() -> dict[str, tuple[str, str, float]]:
    """The source dataset's W/L are in µm; capacitors' C is in farads."""
    return {
        **{f"{name}_{field}_um": (name, field, 1e-6)
           for name in _MOS for field in ("W", "L")},
        **{f"{name}_C_f": (name, "C", 1.0) for name in _CAP},
    }


def _parameter_values(params: Mapping[str, float], fixture: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    bindings = parameter_bindings()
    if set(params) - set(bindings):
        raise SCAmplifierBackendError("unmapped circuit_0269 optimization parameter")
    devices = fixture["devices"]
    values = {
        name: {
            "W": float(devices["nmos_width_m" if name in _MOS[:4] else "pmos_width_m"]),
            "L": float(devices["mos_length_m"]),
        } for name in _MOS
    }
    values.update({name: {"C": float(devices["all_four_capacitances_f"])} for name in _CAP})
    for parameter, raw in params.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw <= 0:
            raise SCAmplifierBackendError(f"invalid physical candidate parameter: {parameter}")
        device, field, scale = bindings[parameter]
        values[device][field] = float(raw) * scale
    return values


def _clock_pulse(fixture: Mapping[str, Any], phase: int) -> str:
    clock = fixture["clock"]
    return (f"PULSE({clock['low_v']:.12g} {clock['high_v']:.12g} "
            f"{clock[f'phi{phase}_delay_s']:.12g} {clock['rise_s']:.12g} "
            f"{clock['fall_s']:.12g} {clock['high_width_s']:.12g} "
            f"{clock['period_s']:.12g})")


def build_circuit(
    repository_root: str | Path, fixture: Mapping[str, Any],
    params: Mapping[str, float], case: SCAmplifierStimulusCase,
):
    """Render exact original connectivity with parameterized geometry/C values."""
    from PySpice.Spice.Netlist import Circuit

    root = Path(repository_root).resolve(strict=True)
    gate = _trusted_gate(root, fixture)
    devices = _original_devices(root, fixture)
    values = _parameter_values(params, fixture)
    operating = fixture["operating"]
    if case.case_id not in {"baseline", "perturbed"}:
        raise SCAmplifierBackendError("unknown A/B stimulus")
    circuit = Circuit("SC0269 differential canary V1")
    for name, model in fixture["models"].items():
        circuit.model(name, model["type"], LEVEL=model["LEVEL"],
                      VTO=model["VTO"], KP=model["KP"], LAMBDA=model["LAMBDA"])
    circuit.raw_spice += gate + "\n"
    for name, voltage in (
        ("VDD", operating["VDD_v"]), ("VB1", operating["VB1_v"]),
        ("VCM1", operating["VCM1_v"]), ("VIN1", case.vin1_v),
        ("VIN2", case.vin2_v),
    ):
        circuit.V(name, name, circuit.gnd, voltage)
    # Positive current leaves IB1 and enters VSS, exactly as in the Canary.
    circuit.I("IB1", "IB1", circuit.gnd, operating["IB1_sink_a"])
    circuit.V("CLK1", "VCLK1", circuit.gnd, _clock_pulse(fixture, 1))
    circuit.V("CLK2", "VCLK2", circuit.gnd, _clock_pulse(fixture, 2))
    for name, pins, kind in devices:
        mapped = tuple(circuit.gnd if pin.upper() == "VSS" else pin for pin in pins)
        if kind == "capacitor":
            circuit.C(name[1:], *mapped, values[name]["C"])
        elif kind == "TRANSMISSION_GATE":
            circuit.X(name, "AG_TRANSMISSION_GATE", *mapped)
        else:
            circuit.MOSFET(name[1:], *mapped,
                           model="NMOS_IDEAL" if kind == "nmos4" else "PMOS_IDEAL",
                           width=values[name]["W"], length=values[name]["L"])
    circuit.raw_spice += fixture["numeric_options"]["netlist_line"] + "\n"
    return circuit


def render_deck(
    repository_root: str | Path, fixture_path: str | Path,
    params: Mapping[str, float], case: SCAmplifierStimulusCase,
) -> str:
    fixture = load_canary_fixture(repository_root, fixture_path)
    return str(build_circuit(repository_root, fixture, params, case))


def _snapshot_analysis(analysis: Any, directory: Path, identity: Mapping[str, Any]) -> dict[str, Any]:
    """Persist every readable node/branch/internal vector before selecting metrics."""
    arrays: dict[str, np.ndarray] = {}
    inventory = {"vectors": [], "conversion_errors": []}
    for group in ("time", "nodes", "branches", "internal_parameters"):
        try:
            mapping = {"time_s": analysis.time} if group == "time" else getattr(analysis, group)
            entries = list(mapping.items())
        except Exception as error:
            inventory["conversion_errors"].append({
                "group": group, "error": f"{type(error).__name__}: {error}",
            })
            continue
        for name, value in entries:
            try:
                array = np.asarray(value, dtype=float).reshape(-1)
            except Exception as error:
                inventory["conversion_errors"].append({
                    "group": group, "name": str(name), "error": f"{type(error).__name__}: {error}",
                })
                continue
            key = f"v{len(arrays):04d}"
            arrays[key] = array
            inventory["vectors"].append({
                "group": group, "name": str(name), "storage_key": key,
                "length": int(array.size), "finite": bool(np.all(np.isfinite(array))),
            })
    raw_path = directory / "raw_waveforms.npz"
    with raw_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    manifest = {
        "schema_version": "sc_amplifier_0269_raw_v1",
        "identity": dict(identity), "raw_file": raw_path.name,
        "raw_sha256": _sha256(raw_path), "inventory": inventory,
    }
    _write_json_exclusive(directory / "raw_manifest.json", manifest)
    return manifest


def reload_required_waveforms(directory: Path) -> dict[str, np.ndarray]:
    manifest = json.loads((directory / "raw_manifest.json").read_text(encoding="utf-8"))
    raw_path = directory / manifest["raw_file"]
    if _sha256(raw_path) != manifest["raw_sha256"]:
        raise SCAmplifierBackendError("raw waveform SHA-256 mismatch")
    wave = {}
    with np.load(raw_path, allow_pickle=False) as archive:
        for item in manifest["inventory"]["vectors"]:
            if item["group"] not in {"time", "nodes"}:
                continue
            name = item["name"].casefold()
            if name not in {"time_s", *_REQUIRED_NODES}:
                continue
            if name in wave:
                raise SCAmplifierBackendError(f"duplicate required waveform: {name}")
            wave[name] = np.array(archive[item["storage_key"]], dtype=float, copy=True)
    required = {"time_s", *_REQUIRED_NODES}
    if set(wave) != required:
        raise SCAmplifierBackendError("missing required waveform: " + ", ".join(sorted(required - set(wave))))
    size = wave["time_s"].size
    if (size < 3 or any(vector.size != size or not np.all(np.isfinite(vector))
                      for vector in wave.values())
            or np.any(np.diff(wave["time_s"]) <= 0)):
        raise SCAmplifierBackendError("required waveform invalid")
    return wave


def _process_group_empty(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


def _run_isolated(command: list[str], *, cwd: Path, timeout_s: float) -> subprocess.CompletedProcess:
    """Contain a child process tree on Windows or POSIX; never retry."""
    if os.name == "nt":
        from ActiveLearning.windows_job_isolation import run_in_job

        result = run_in_job(command, cwd=cwd, timeout=timeout_s,
                            environment=dict(os.environ))
        if result.job_evidence["active_processes_at_return"] != 0:
            raise SCAmplifierBackendError("Windows child tree not reaped")
        return result
    if os.name != "posix":
        raise SCAmplifierBackendError("unsupported process-isolation platform")
    child = subprocess.Popen(command, cwd=cwd, start_new_session=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = child.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.communicate()
        for _ in range(100):
            if _process_group_empty(child.pid):
                break
            sleep(.05)
        if not _process_group_empty(child.pid):
            raise SCAmplifierBackendError("POSIX child tree termination unconfirmed")
        raise
    if not _process_group_empty(child.pid):
        os.killpg(child.pid, signal.SIGKILL)
        child.communicate()
        raise SCAmplifierBackendError("POSIX child exited with descendants still active")
    return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)


def _arm_parent_lifetime(expected_parent_pid: int) -> None:
    """Linux worker dies with its supervisor; ngspice runs in this same process."""
    if os.name != "posix":
        return  # Windows owns the suspended worker through a Job Object.
    if not sys.platform.startswith("linux"):
        raise SCAmplifierBackendError("parent-death containment unavailable on this POSIX host")
    if os.getppid() != expected_parent_pid:
        raise SCAmplifierBackendError("worker supervisor already exited")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise SCAmplifierBackendError(f"PR_SET_PDEATHSIG failed: errno {ctypes.get_errno()}")
    if os.getppid() != expected_parent_pid:
        raise SCAmplifierBackendError("worker supervisor exited during containment")


def _worker(request_path: Path) -> int:
    """The sole physical execution boundary, invoked only as an isolated child."""
    request = json.loads(request_path.read_text(encoding="utf-8"))
    directory = request_path.parent
    stage = "source_preflight"
    simulator = None
    started = monotonic()
    native_elapsed = None
    try:
        stage = "process_containment"
        _arm_parent_lifetime(request["parent_pid"])
        stage = "source_preflight"
        root = Path(request["repository_root"])
        fixture_path = Path(request["fixture_path"])
        fixture = load_canary_fixture(root, fixture_path)
        case = SCAmplifierStimulusCase(**request["case"])
        circuit = build_circuit(root, fixture, request["params"], case)
        if hashlib.sha256(str(circuit).encode("utf-8")).hexdigest() != request["deck_sha256"]:
            raise SCAmplifierBackendError("worker deck differs from reviewed parent deck")
        from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice
        from ActiveLearning.ngspice_compat import (
            NgSpiceSharedNotesCompatible, NgSpiceSharedSingleRenderSimulator,
        )
        from PySpice.Spice.Simulation import CircuitSimulation

        library = configure_ngspice()
        tran = fixture["transient"]
        shared = NgSpiceSharedNotesCompatible.new_instance()
        simulator = NgSpiceSharedSingleRenderSimulator(
            circuit, temperature=tran["temperature_c"],
            nominal_temperature=tran["temperature_c"],
            ngspice_shared=shared,
        )
        simulator.save_internal_parameters(*_OPTIONAL_INTERNAL)
        CircuitSimulation.transient(
            simulator, step_time=tran["step_time_s"], end_time=tran["end_time_s"],
            max_time=tran["maximum_step_s"], use_initial_condition=False,
        )
        physical_deck = str(simulator)
        if physical_deck.casefold().count(".tran ") != 1 or any(
            token in physical_deck.casefold() for token in (".ic ", ".nodeset", " uic")
        ):
            raise SCAmplifierBackendError("physical deck violates natural-startup contract")
        executed_path = directory / "executed_netlist.cir"
        executed_path.write_text(physical_deck, encoding="utf-8")
        executed_sha = _sha256(executed_path)
        stage = "load_circuit"
        shared.destroy()
        shared.load_circuit(physical_deck)
        _write_json_exclusive(directory / "native_started.json", {
            "event": "native_transient_started", "case_id": case.case_id,
            "deck_sha256": request["deck_sha256"],
            "executed_deck_sha256": executed_sha,
            "automatic_retries": 0,
        })
        stage = "native_transient"
        native_started = monotonic()
        try:
            shared.run()
        finally:
            native_elapsed = monotonic() - native_started
        _write_json_exclusive(directory / "native_completed.json", {
            "event": "native_transient_completed", "case_id": case.case_id,
            "native_elapsed_seconds": native_elapsed,
        })
        plot_name = shared.last_plot
        if plot_name == "const":
            raise SCAmplifierBackendError("ngspice returned no transient plot")
        analysis = shared.plot(simulator, plot_name).to_analysis()
        stage = "raw_acquisition"
        identity = {
            "fixture_sha256": CANARY_FIXTURE_SHA256,
            "source_sha256": fixture["source_sha256"],
            "model_record_sha256": fixture["ideal_parameter_record_sha256"],
            "transmission_gate_sha256": fixture["trusted_transmission_gate_sha256"],
            "deck_sha256": request["deck_sha256"],
            "executed_deck_sha256": executed_sha,
        }
        manifest = _snapshot_analysis(analysis, directory, identity)
        waveforms = reload_required_waveforms(directory)
        if waveforms["time_s"][-1] < tran["end_time_s"] * (1 - 1e-9):
            raise SCAmplifierBackendError("transient ended before configured end time")
        load_canary_fixture(root, fixture_path)
        _write_json_exclusive(directory / "worker_result.json", {
            "status": "complete", "stage": stage, "elapsed_seconds": monotonic() - started,
            "native_elapsed_seconds": native_elapsed,
            "raw_sha256": manifest["raw_sha256"], "library": str(library),
            "executed_deck_sha256": identity["executed_deck_sha256"],
        })
        return 0
    except Exception as error:
        _write_json_exclusive(directory / "worker_result.json", {
            "status": "failed", "stage": stage, "elapsed_seconds": monotonic() - started,
            "native_elapsed_seconds": native_elapsed,
            "error": f"{type(error).__name__}: {error}",
        })
        return 1
    finally:
        if simulator is not None:
            (directory / "ngspice.log").write_text(
                "STDOUT\n" + str(getattr(simulator.ngspice, "stdout", ""))
                + "\nSTDERR\n" + str(getattr(simulator.ngspice, "stderr", "")),
                encoding="utf-8",
            )


def reconcile_physical_attempts(output_directory: str | Path) -> int:
    """Count actual native starts, rejecting missing or contradictory ledger events."""
    output_directory = Path(output_directory)
    ledger = output_directory / "physical_attempt_ledger.jsonl"
    directories = sorted(output_directory.glob("case_*"))
    if not directories:
        if ledger.exists():
            raise SCAmplifierBackendError("physical ledger exists without case directories")
        return 0
    if not ledger.is_file():
        raise SCAmplifierBackendError("physical ledger missing")
    try:
        events = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError) as error:
        raise SCAmplifierBackendError("physical ledger unreadable") from error
    if len(events) != 2 * len(directories):
        raise SCAmplifierBackendError("incomplete physical ledger; candidate replay forbidden")
    attempts = 0
    for index, directory in enumerate(directories):
        reserved, finished = events[2 * index:2 * index + 2]
        native_started = (directory / "native_started.json").is_file()
        try:
            request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
            digest = hashlib.sha256(json.dumps(
                request["params"], sort_keys=True, allow_nan=False,
            ).encode()).hexdigest()
            case_id = request["case"]["case_id"]
            started_evidence = (json.loads((directory / "native_started.json").read_text(encoding="utf-8"))
                                if native_started else None)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise SCAmplifierBackendError("physical request evidence invalid") from error
        if (reserved.get("event") != "case_reserved"
                or finished.get("event") not in {"case_completed", "case_failed"}
                or reserved.get("case_id") != finished.get("case_id")
                or reserved.get("case_id") != case_id
                or reserved.get("candidate_sha256") != digest
                or reserved.get("deck_sha256") != request.get("deck_sha256")
                or (native_started and (
                    started_evidence.get("event") != "native_transient_started"
                    or started_evidence.get("case_id") != case_id
                    or started_evidence.get("deck_sha256") != request.get("deck_sha256")
                ))
                or directory.name != f"case_{index + 1:06d}_{case_id}"
                or finished.get("physical_attempts") != int(native_started)
                ):
            raise SCAmplifierBackendError("physical ledger and native evidence disagree")
        attempts += int(native_started)
    return attempts


class SCAmplifierCircuit0269Backend:
    """Fail-closed A/B backend; only an explicit later call can launch SPICE."""

    def __init__(
        self, *, repository_root: str | Path, fixture_path: str | Path,
        output_directory: str | Path, timeout_s: float = 600,
        allow_real_spice: bool = False,
        max_physical_attempts: int | None = None,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("positive finite timeout_s required")
        if max_physical_attempts is not None and (
            type(max_physical_attempts) is not int or max_physical_attempts < 1
        ):
            raise ValueError("max_physical_attempts must be a positive integer")
        self.repository_root = Path(repository_root).resolve(strict=True)
        self.fixture_path = Path(fixture_path).resolve(strict=True)
        self.fixture = load_canary_fixture(self.repository_root, self.fixture_path)
        self.output_directory = Path(output_directory).resolve()
        self.output_directory.mkdir(parents=True, exist_ok=False)
        self.timeout_s = timeout_s
        self.allow_real_spice = allow_real_spice
        self.max_physical_attempts = max_physical_attempts
        self._case_index = 0
        self._pending_candidate: str | None = None

    def physical_attempts(self) -> int:
        return reconcile_physical_attempts(self.output_directory)

    def _append_ledger(self, payload: Mapping[str, Any]) -> None:
        path = self.output_directory / "physical_attempt_ledger.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(payload), sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def run_case(
        self, params: Mapping[str, float], config: SCAmplifierMeasurementConfig,
        case: SCAmplifierStimulusCase,
    ) -> SCAmplifierTransientResult:
        if not self.allow_real_spice:
            raise SCAmplifierBackendError("real SPICE execution is disabled by default")
        if (self.max_physical_attempts is not None
                and self.physical_attempts() >= self.max_physical_attempts):
            raise SCAmplifierBackendError("SCAmplifier physical TRAN budget exhausted")
        if config.circuit_id != "circuit_0269" or case != config.case(case.case_id):
            raise SCAmplifierBackendError("case does not match circuit_0269 measurement contract")
        fixture = load_canary_fixture(self.repository_root, self.fixture_path)
        expected = {
            "baseline_vin1_v": fixture["operating"]["VCM_IN_v"],
            "baseline_vin2_v": fixture["operating"]["VCM_IN_v"],
            "perturbed_vin1_v": fixture["operating"]["VCM_IN_v"]
                                + fixture["operating"]["differential_step_v"] / 2,
            "perturbed_vin2_v": fixture["operating"]["VCM_IN_v"]
                                - fixture["operating"]["differential_step_v"] / 2,
            "vdd_v": fixture["operating"]["VDD_v"],
            "vss_v": fixture["operating"]["VSS_v"],
            "clock_high_v": fixture["clock"]["high_v"],
            "clock_low_v": fixture["clock"]["low_v"],
            "clock_period_s": fixture["clock"]["period_s"],
        }
        if any(not math.isclose(getattr(config, key), value, rel_tol=0, abs_tol=1e-12)
               for key, value in expected.items()):
            raise SCAmplifierBackendError("measurement config differs from frozen stimulus")
        if max(config.measurement_cycles) * config.clock_period_s + config.sample_offset_s >= (
            fixture["transient"]["end_time_s"]
        ):
            raise SCAmplifierBackendError("measurement window exceeds frozen transient")
        digest = hashlib.sha256(json.dumps(dict(params), sort_keys=True, allow_nan=False).encode()).hexdigest()
        if case.case_id == "baseline":
            if self._pending_candidate is not None:
                raise SCAmplifierBackendError("previous A/B candidate not complete")
            self._pending_candidate = digest
        elif case.case_id != "perturbed" or self._pending_candidate != digest:
            raise SCAmplifierBackendError("B requires the matching A candidate")
        deck = str(build_circuit(self.repository_root, fixture, params, case))
        if any(token in deck.casefold() for token in (".ic ", ".nodeset", " uic")):
            raise SCAmplifierBackendError("non-natural transient startup refused")
        self._case_index += 1
        directory = self.output_directory / f"case_{self._case_index:06d}_{case.case_id}"
        directory.mkdir(exist_ok=False)
        deck_path = directory / "generated_netlist.cir"
        deck_path.write_text(deck, encoding="utf-8")
        request = {
            "repository_root": str(self.repository_root),
            "parent_pid": os.getpid(),
            "fixture_path": str(self.fixture_path), "params": dict(params),
            "case": {"case_id": case.case_id, "vin1_v": case.vin1_v, "vin2_v": case.vin2_v},
            "deck_sha256": hashlib.sha256(deck.encode("utf-8")).hexdigest(),
            "timeout_s": self.timeout_s,
        }
        _write_json_exclusive(directory / "request.json", request)
        self._append_ledger({"event": "case_reserved", "case_id": case.case_id,
                             "candidate_sha256": digest, "deck_sha256": request["deck_sha256"]})
        command = [sys.executable, "-m", "ActiveLearning.InitializeD0.evaluator.sc_amplifier_backend",
                   "--worker", str(directory / "request.json")]
        started = monotonic()
        try:
            completed = _run_isolated(command, cwd=self.repository_root, timeout_s=self.timeout_s)
            directory.joinpath("child_stdout.log").write_text(completed.stdout, encoding="utf-8")
            directory.joinpath("child_stderr.log").write_text(completed.stderr, encoding="utf-8")
            timed_out = False
        except subprocess.TimeoutExpired:
            completed = None
            timed_out = True
        elapsed = monotonic() - started
        native_started = (directory / "native_started.json").is_file()
        attempts = int(native_started)
        worker_result_path = directory / "worker_result.json"
        worker_result = (json.loads(worker_result_path.read_text(encoding="utf-8"))
                         if worker_result_path.is_file() else {})
        native_completed = (directory / "native_completed.json").is_file()
        complete = (
            not timed_out and completed is not None and completed.returncode == 0
            and worker_result.get("status") == "complete" and attempts == 1
            and native_completed
        )
        evidence_error = None
        if complete:
            try:
                waveforms = reload_required_waveforms(directory)
                load_canary_fixture(self.repository_root, self.fixture_path)
                executed = directory / "executed_netlist.cir"
                if _sha256(executed) != worker_result["executed_deck_sha256"]:
                    raise SCAmplifierBackendError("executed deck SHA-256 mismatch")
            except Exception as error:
                evidence_error = f"completed worker evidence invalid: {type(error).__name__}: {error}"
                complete = False
                waveforms = None
        else:
            waveforms = None
        if native_completed:
            completed_count = 1
        elif attempts == 0 or (worker_result.get("status") == "failed"
                               and worker_result.get("stage") == "native_transient"):
            completed_count = 0
        else:
            completed_count = None
        self._append_ledger({
            "event": "case_completed" if complete else "case_failed",
            "case_id": case.case_id, "physical_attempts": attempts,
            "completed_analyses": completed_count, "elapsed_seconds": elapsed,
            "timeout": timed_out, "worker_status": worker_result.get("status"),
            "evidence_error": evidence_error,
            "native_elapsed_seconds": worker_result.get("native_elapsed_seconds"),
        })
        self._pending_candidate = None if case.case_id == "perturbed" or not complete else digest
        return SCAmplifierTransientResult(
            waveforms=waveforms, simulation_valid=complete,
            attempted_analyses=attempts, completed_analyses=completed_count,
            elapsed_seconds=elapsed,
            failure_reason=(evidence_error or ("timeout" if timed_out else
                            worker_result.get("error", "worker_failed")))
            if not complete else None,
            diagnostics={
                "case_id": case.case_id, "case_directory": str(directory),
                "deck_sha256": request["deck_sha256"],
                "raw_sha256": worker_result.get("raw_sha256"),
                "executed_deck_sha256": worker_result.get("executed_deck_sha256"),
                "native_elapsed_seconds": worker_result.get("native_elapsed_seconds"),
                "worker_stage": worker_result.get("stage"),
                "physical_attempt_count_known": True,
            },
        )


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    return _worker(parser.parse_args().worker)


if __name__ == "__main__":
    raise SystemExit(_main())
