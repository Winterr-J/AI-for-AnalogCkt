"""One-shot, source-locked passive Mixer 0363 native TRAN adapter."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import numpy as np


SOURCE_LINES = (
    "M2 (VOUT1 VLO2 VRF2 VSS) nmos4",
    "M0 (VOUT1 VLO1 VRF1 VSS) nmos4",
    "M3 (VOUT2 VLO1 VRF2 VSS) nmos4",
    "M1 (VOUT2 VLO2 VRF1 VSS) nmos4",
    "R3 (VSS VOUT2) resistor",
    "R2 (VSS VOUT1) resistor",
)
SOURCE = Path(__file__).resolve().parents[3] / "dataset/circuit_0363/topology/circuit_0363.cir"
PORTS = {"rf": ["VRF1", "VRF2"], "lo": ["VLO1", "VLO2"],
         "if": ["VOUT1", "VOUT2"]}
NOMINAL_PARAMS = {
    "W_M2": 10e-6, "L_M2": 1e-6, "W_M0": 10e-6, "L_M0": 1e-6,
    "W_M3": 10e-6, "L_M3": 1e-6, "W_M1": 10e-6, "L_M1": 1e-6,
    "R3": 10000.0, "R2": 10000.0,
}
PARAM_BOUNDS = {
    name: ((0.22e-6, 100e-6) if name.startswith("W_") else
           (0.28e-6, 50e-6) if name.startswith("L_") else (1.0, 1e9))
    for name in NOMINAL_PARAMS
}
CANARY_CONFIG = {
    "schema": "mixer_0363_passive_diagnostic_canary_v1",
    "circuit_id": "circuit_0363", "mixer_mode": "passive",
    "waveform_ports": PORTS,
    "model": {"name": "NMOS_IDEAL", "level": 1, "vto_v": 0.7,
              "kp_a_per_v2": 200e-6, "lambda_per_v": 0.02},
    "rf_frequency_hz": 100e6, "lo_frequency_hz": 110e6,
    "rf_common_mode_v": 0.8, "rf_leg_peak_v": 0.02,
    "lo_common_mode_v": 1.65, "lo_leg_peak_v": 1.6,
    "rf_phase_difference_degrees": 180,
    "lo_phase_difference_degrees": 180,
    "step_s": 2e-10, "analysis_start_s": 1e-6, "analysis_stop_s": 2e-6,
    "targets": None,
    "automatic_retries": 0, "physical_tran_budget": 1,
    "extra_output_load": None,
}
PROFILE_CONFIG = {**CANARY_CONFIG,
    "schema": "mixer_0363_passive_diagnostic_profiling_v1"}
PRODUCTION_CONFIG = {**CANARY_CONFIG,
    "schema": "mixer_0363_passive_formal_al_v1"}


def validate_profile_params(params: Mapping[str, Any]) -> None:
    if set(params) != set(NOMINAL_PARAMS):
        raise ValueError("0363 profiling requires its complete ten-parameter vector")
    for name, (lower, upper) in PARAM_BOUNDS.items():
        value = params[name]
        if isinstance(value, bool) or not math.isfinite(float(value)) or not lower <= float(value) <= upper:
            raise ValueError(f"0363 profiling parameter outside approved bounds: {name}")


def assert_source_topology() -> str:
    raw = SOURCE.read_bytes()
    if tuple(line.strip() for line in raw.decode("utf-8").splitlines()
             if line.strip()) != SOURCE_LINES:
        raise RuntimeError("0363 source core differs from reviewed four-MOS/two-R topology")
    return hashlib.sha256(raw).hexdigest()


def build_0363_circuit(config: Mapping[str, Any], params: Mapping[str, Any]):
    """Build the unchanged six-element core plus four external voltage drives."""
    if dict(config) != CANARY_CONFIG or dict(params) != NOMINAL_PARAMS:
        raise ValueError("0363 Canary fixture/model/nominal parameter freeze mismatch")
    return _build_0363_circuit(config, params)


def build_0363_profile_circuit(config: Mapping[str, Any], params: Mapping[str, Any]):
    if dict(config) != PROFILE_CONFIG:
        raise ValueError("0363 profiling fixture/model freeze mismatch")
    validate_profile_params(params)
    return _build_0363_circuit(config, params)


def build_0363_production_circuit(config: Mapping[str, Any], params: Mapping[str, Any]):
    # AL/D0 binds target specs and a physical output root at runtime. They do
    # not participate in the source-locked physical fixture identity.
    allowed_dynamic = {"targets", "_mixer_output_root", "physical_analyses_per_candidate_max"}
    physical = {key: value for key, value in config.items() if key not in allowed_dynamic}
    expected = {key: value for key, value in PRODUCTION_CONFIG.items() if key != "targets"}
    if (physical != expected or
            config.get("physical_analyses_per_candidate_max") != {"tran": 1} or
            not isinstance(config.get("_mixer_output_root"), str) or
            not config["_mixer_output_root"] or
            config.get("targets") != {
                "target_gain_db": -4.0,
                "target_rf_isolation_db": 50.0,
                "target_lo_isolation_db": 90.0}):
        raise ValueError("0363 production physical fixture identity mismatch")
    validate_profile_params(params)
    return _build_0363_circuit(config, params)


def _build_0363_circuit(config: Mapping[str, Any], params: Mapping[str, Any]):
    from PySpice.Spice.Netlist import Circuit

    assert_source_topology()
    circuit = Circuit("circuit_0363 passive mixer diagnostic Canary")
    model = config["model"]
    circuit.model(model["name"], "NMOS", LEVEL=model["level"], VTO=model["vto_v"],
                  KP=model["kp_a_per_v2"], LAMBDA=model["lambda_per_v"])
    for kind, names in (("rf", PORTS["rf"]), ("lo", PORTS["lo"])):
        dc = float(config[f"{kind}_common_mode_v"])
        peak = float(config[f"{kind}_leg_peak_v"])
        freq = float(config[f"{kind}_frequency_hz"])
        for index, name in enumerate(names):
            phase = 0 if index == 0 else 180
            circuit.V(name, name, circuit.gnd,
                      f"DC {dc:.12g} SIN({dc:.12g} {peak:.12g} {freq:.12g} 0 0 {phase})")
    circuit.MOSFET("2", "VOUT1", "VLO2", "VRF2", circuit.gnd,
                   model=model["name"], width=float(params["W_M2"]), length=float(params["L_M2"]))
    circuit.MOSFET("0", "VOUT1", "VLO1", "VRF1", circuit.gnd,
                   model=model["name"], width=float(params["W_M0"]), length=float(params["L_M0"]))
    circuit.MOSFET("3", "VOUT2", "VLO1", "VRF2", circuit.gnd,
                   model=model["name"], width=float(params["W_M3"]), length=float(params["L_M3"]))
    circuit.MOSFET("1", "VOUT2", "VLO2", "VRF1", circuit.gnd,
                   model=model["name"], width=float(params["W_M1"]), length=float(params["L_M1"]))
    circuit.R("3", circuit.gnd, "VOUT2", float(params["R3"]))
    circuit.R("2", circuit.gnd, "VOUT1", float(params["R2"]))
    deck = str(circuit)
    lines = deck.splitlines()
    if (sum(line.startswith("M") for line in lines) != 4
            or sum(line.startswith("R") for line in lines) != 2
            or any(line.lstrip().upper().startswith(("VVOUT1 ", "VVOUT2 "))
                   for line in lines)):
        raise RuntimeError("0363 output clamp or core device-count mismatch")
    return circuit


def run_native_0363(config: Mapping[str, Any], params: Mapping[str, Any], *,
                    output_root: str | Path | None = None) -> dict[str, Any]:
    """Original nominal Canary entry remains source- and parameter-locked."""
    return _run_native_0363(config, params, output_root=output_root,
                            builder=build_0363_circuit)


def run_native_0363_profile(config: Mapping[str, Any], params: Mapping[str, Any], *,
                            output_root: str | Path | None = None) -> dict[str, Any]:
    """One parameterized diagnostic TRAN; not a production D0/AL backend."""
    return _run_native_0363(config, params, output_root=output_root,
                            builder=build_0363_profile_circuit)


def run_native_0363_production(config: Mapping[str, Any], params: Mapping[str, Any], *,
                               output_root: str | Path | None = None) -> dict[str, Any]:
    """Source-locked, parameterized one-TRAN production backend."""
    return _run_native_0363(config, params, output_root=output_root,
                            builder=build_0363_production_circuit)


def _run_native_0363(config: Mapping[str, Any], params: Mapping[str, Any], *,
                     output_root: str | Path | None, builder) -> dict[str, Any]:
    """Consume at most one native TRAN; an existing attempt blocks replay."""
    if output_root is None:
        raise ValueError("0363 Canary requires an explicit isolated output root")
    from ActiveLearning.ngspice_compat import (NgSpiceSharedNotesCompatible,
        NgSpiceSharedSingleRenderSimulator)
    from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice

    source_hash = assert_source_topology()
    circuit = builder(config, params)
    deck = str(circuit)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    attempt = root / "attempt_001"
    attempt.mkdir(exist_ok=False)
    (attempt / "runtime_netlist.cir").write_text(deck, encoding="utf-8")
    request = {"circuit_id": "circuit_0363", "mixer_mode": "passive",
               "params": dict(params), "config": dict(config),
               "source_topology_sha256": source_hash,
               "runtime_netlist_sha256": hashlib.sha256(deck.encode()).hexdigest(),
               "retry": 0, "physical_tran_budget": 1}
    (attempt / "request.json").write_text(
        json.dumps(request, indent=2, allow_nan=False), encoding="utf-8")
    ledger = attempt / "physical_attempts.jsonl"
    with ledger.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "tran_started", "attempt": 1, "retry": 0}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    started = perf_counter()
    try:
        configure_ngspice()
        simulator = NgSpiceSharedSingleRenderSimulator(
            circuit, temperature=27.0, nominal_temperature=27.0,
            ngspice_shared=NgSpiceSharedNotesCompatible.new_instance())
        analysis = simulator.transient(step_time=float(config["step_s"]),
                                       end_time=float(config["analysis_stop_s"]))
        elapsed = perf_counter() - started
        nodes = {str(name).casefold(): np.asarray(values, dtype=float).reshape(-1)
                 for name, values in analysis.nodes.items()}
        wave = {"time_s": np.asarray(analysis.time, dtype=float).reshape(-1)}
        for name in (*PORTS["rf"], *PORTS["lo"], *PORTS["if"]):
            wave[name] = nodes[name.casefold()]
        if (any(not np.all(np.isfinite(values)) for values in wave.values())
                or not np.all(np.diff(wave["time_s"]) > 0)):
            raise ValueError("0363 Canary waveform is nonfinite or time is invalid")
        np.savez_compressed(attempt / "waveforms.npz", **wave)
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "tran_completed", "attempt": 1,
                                     "elapsed_s": elapsed,
                                     "point_count": len(wave["time_s"])}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return {"simulation_valid": True, "waveforms": wave,
                "analysis_count": {"tran": 1}, "analysis_timings_s": {"tran": elapsed},
                "diagnostics": {"evidence_dir": str(attempt),
                                "source_topology_sha256": source_hash,
                                "if_nodes_externally_driven": False}}
    except BaseException as exc:
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "tran_failed", "attempt": 1,
                                     "error_type": type(exc).__name__, "error": str(exc),
                                     "elapsed_s": perf_counter() - started}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return {"simulation_valid": False, "analysis_count": {"tran": 1},
                "analysis_timings_s": {"tran": perf_counter() - started},
                "failure_reasons": [f"TRAN failure: {type(exc).__name__}: {exc}"],
                "diagnostics": {"evidence_dir": str(attempt),
                                "source_topology_sha256": source_hash}}
