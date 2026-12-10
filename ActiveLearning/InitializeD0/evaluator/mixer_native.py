"""Frozen active circuit_0365 physical representation: one TRAN, no retry."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import numpy as np


_SOURCE_LINES = (
    "M2 (VIF2 VLO2 net4 VSS) nmos4",
    "M3 (VIF1 VLO1 net4 VSS) nmos4",
    "M0 (net4 VRF1 VSS VSS) nmos4",
    "R1 (VDD VIF2) resistor",
    "R0 (VDD VIF1) resistor",
)


def _source_path() -> Path:
    return Path(__file__).resolve().parents[3] / "dataset/circuit_0365/topology/circuit_0365.cir"


def assert_source_topology() -> str:
    source = _source_path()
    raw = source.read_bytes()
    if tuple(line.strip() for line in raw.decode("utf-8").splitlines() if line.strip()) != _SOURCE_LINES:
        raise RuntimeError("0365 source topology differs from reviewed 3-MOS/2-R core")
    return hashlib.sha256(raw).hexdigest()


def build_0365_circuit(config: Mapping[str, Any], params: Mapping[str, float]):
    from PySpice.Spice.Netlist import Circuit

    assert_source_topology()
    circuit = Circuit("circuit_0365 active mixer, unclamped IF")
    circuit.model("NMOS_IDEAL", "NMOS", LEVEL=1, VTO=0.7, KP=200e-6, LAMBDA=0.02)
    circuit.V("DD", "VDD", circuit.gnd, float(config["vdd_v"]))
    circuit.V("RF", "VRF1", circuit.gnd,
              f"DC {float(config['rf_dc_v']):.12g} SIN({float(config['rf_dc_v']):.12g} "
              f"{float(config['rf_source_peak_v']):.12g} {float(config['rf_frequency_hz']):.12g})")
    lo_dc = float(config["lo_common_mode_v"])
    lo_amp = float(config["lo_source_peak_v"])
    lo_freq = float(config["lo_frequency_hz"])
    circuit.V("LO1", "VLO1", circuit.gnd,
              f"DC {lo_dc:.12g} SIN({lo_dc:.12g} {lo_amp:.12g} {lo_freq:.12g} 0 0 0)")
    circuit.V("LO2", "VLO2", circuit.gnd,
              f"DC {lo_dc:.12g} SIN({lo_dc:.12g} {lo_amp:.12g} {lo_freq:.12g} 0 0 180)")
    circuit.MOSFET("2", "VIF2", "VLO2", "net4", circuit.gnd,
                   model="NMOS_IDEAL", width=float(params["W_M2"]), length=float(params["L_M2"]))
    circuit.MOSFET("3", "VIF1", "VLO1", "net4", circuit.gnd,
                   model="NMOS_IDEAL", width=float(params["W_M3"]), length=float(params["L_M3"]))
    circuit.MOSFET("0", "net4", "VRF1", circuit.gnd, circuit.gnd,
                   model="NMOS_IDEAL", width=float(params["W_M0"]), length=float(params["L_M0"]))
    circuit.R("1", "VDD", "VIF2", float(params["R1"]))
    circuit.R("0", "VDD", "VIF1", float(params["R0"]))
    deck = str(circuit)
    if any(line.lstrip().upper().startswith(("VVIF1 ", "VVIF2 ")) for line in deck.splitlines()):
        raise RuntimeError("IF output voltage-source clamp detected")
    return circuit


def run_native_0365(config: Mapping[str, Any], params: Mapping[str, Any], *,
                    output_root: Path | None = None) -> dict[str, Any]:
    """Consume exactly one physical TRAN and persist pre-attempt claim.

    With an explicit output root, a pre-existing attempt_001 blocks any replay.
    This function is not a D0/AL runner and has no fallback or retry path.
    """
    from ActiveLearning.ngspice_compat import (NgSpiceSharedNotesCompatible,
        NgSpiceSharedSingleRenderSimulator)
    from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice

    root = Path(output_root) if output_root is not None else (
        Path(__file__).resolve().parents[3] / "ActiveLearning/diagnostics/mixer_0365_nominal_v1")
    root.mkdir(parents=True, exist_ok=True)
    attempt = root / "attempt_001"
    attempt.mkdir(exist_ok=False)
    source_hash = assert_source_topology()
    circuit = build_0365_circuit(config, params)
    deck = str(circuit)
    (attempt / "runtime_netlist.cir").write_text(deck, encoding="utf-8")
    request = {"circuit_id": "circuit_0365", "mixer_mode": "active", "params": dict(params),
               "config": dict(config), "source_topology_sha256": source_hash,
               "runtime_netlist_sha256": hashlib.sha256(deck.encode()).hexdigest(),
               "retry": 0, "physical_tran_budget": 1}
    (attempt / "request.json").write_text(json.dumps(request, indent=2, allow_nan=False), encoding="utf-8")
    ledger = attempt / "physical_attempts.jsonl"
    with ledger.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "tran_started", "attempt": 1, "retry": 0}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    started = perf_counter()
    try:
        configure_ngspice()
        simulator = NgSpiceSharedSingleRenderSimulator(circuit, temperature=27.0,
            nominal_temperature=27.0, ngspice_shared=NgSpiceSharedNotesCompatible.new_instance())
        analysis = simulator.transient(step_time=float(config["step_s"]),
                                       end_time=float(config["analysis_stop_s"]))
        elapsed = perf_counter() - started
        nodes = {str(k).casefold(): np.asarray(v, dtype=float).reshape(-1)
                 for k, v in analysis.nodes.items()}
        wave = {"time_s": np.asarray(analysis.time, dtype=float).reshape(-1)}
        for name in ("VRF1", "VLO1", "VLO2", "VIF1", "VIF2"):
            wave[name] = nodes[name.casefold()]
        branches = {str(k).casefold(): np.asarray(v, dtype=float).reshape(-1)
                    for k, v in analysis.branches.items()}
        supply = branches.get("vdd")
        if supply is None:
            supply = branches.get("vvdd")
        if supply is None:
            raise ValueError(f"VDD branch current absent; available={sorted(branches)}")
        wave["I_VDD"] = supply
        np.savez_compressed(attempt / "waveforms.npz", **wave)
        t = wave["time_s"]
        mask = (t >= float(config["analysis_start_s"])) & (t <= float(config["analysis_stop_s"]))
        if np.count_nonzero(mask) < 16:
            raise ValueError("no settled VDD current samples")
        pdc = -float(config["vdd_v"]) * float(np.mean(supply[mask]))
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "tran_completed", "attempt": 1,
                                     "elapsed_s": elapsed, "point_count": len(t)}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return {"simulation_valid": True, "waveforms": wave, "dc_power_w": pdc,
                "analysis_count": {"tran": 1}, "analysis_timings_s": {"tran": elapsed},
                "diagnostics": {"evidence_dir": str(attempt), "source_topology_sha256": source_hash,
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
                "diagnostics": {"evidence_dir": str(attempt), "source_topology_sha256": source_hash}}
