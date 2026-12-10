"""One-evaluation LNA OP/AC/NOISE backend; no retry or circuit-specific RF targets."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping
from uuid import uuid4

import numpy as np
import yaml

from .lna_measurement_core import usable_bandwidth, voltage_gain_db

ROOT = Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _event(path: Path, kind: str, **details: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(),
                                 "event": kind, **details}, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _node(mapping: Any, name: str, *, complex_value: bool) -> np.ndarray:
    matches = [value for key, value in mapping.items() if str(key).casefold() == name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"expected one node/branch {name}, found {len(matches)}")
    return np.array(matches[0], dtype=complex if complex_value else float, copy=True).reshape(-1)


def _build(config: Mapping[str, Any], params: Mapping[str, float]) -> tuple[Any, dict[str, Any], dict[str, str]]:
    cid = config["circuit_id"]
    base = ROOT / "dataset" / cid
    source = base / "topology" / f"{cid}.cir"
    builder = base / "topology" / f"{cid}.py"
    ideal = base / "simulation" / "parameter" / "ideal_param.yaml"
    for path in (source, builder, ideal):
        if not path.is_file():
            raise FileNotFoundError(path)
    nominal = yaml.safe_load(ideal.read_text(encoding="utf-8"))
    if nominal["circuit_id"] != cid:
        raise ValueError("ideal parameter circuit identity mismatch")
    operating = dict(nominal["operating_parameters"])
    devices = {name: dict(item) for name, item in nominal["device_instances"].items()}
    allowed = {key for key in operating if key != "VSS"}
    for name, item in devices.items():
        allowed.update((f"W_{name}", f"L_{name}") if name.startswith("M") else (name,))
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"unknown LNA parameter(s): {sorted(unknown)}")
    for name, value in params.items():
        value = float(value)
        if name in operating:
            operating[name] = value
        elif name.startswith("W_"):
            devices[name[2:]]["W_um"] = value * 1e6
        elif name.startswith("L_"):
            devices[name[2:]]["L_um"] = value * 1e6
        else:
            item = devices[name]
            field = {"R": "R_ohm", "C": "C_f", "L": "L_h"}[name[0]]
            item[field] = value
    source_condition = config["source_condition"]
    if source_condition["kind"] == "native_resistor":
        resistor = source_condition["resistor"]
        if resistor not in devices or not resistor.startswith("R"):
            raise ValueError("native source resistor is absent")
        actual = float(devices[resistor]["R_ohm"])
        if not math.isclose(actual, float(source_condition["resistance_ohm"]), rel_tol=1e-12):
            raise ValueError("candidate changed frozen native source resistance")
    spec = importlib.util.spec_from_file_location(f"lna_v1_{cid}", builder)
    if spec is None or spec.loader is None:
        raise RuntimeError("LNA builder cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kwargs: dict[str, Any] = {"VDD": operating["VDD"], "VIN1": f"DC {operating['VIN1']} AC 1"}
    for name, value in operating.items():
        if name.startswith(("VB", "IB")):
            kwargs[name] = value
    for name, item in devices.items():
        if name.startswith("M"):
            kwargs[f"W_{name}"] = item["W_um"] * 1e-6
            kwargs[f"L_{name}"] = item["L_um"] * 1e-6
            kwargs["PMOS_MODEL" if item["model"].startswith("PMOS") else "NMOS_MODEL"] = item["model"]
        else:
            kwargs[name] = item[{"R": "R_ohm", "C": "C_f", "L": "L_h"}[name[0]]]
    circuit = module.build_circuit(**kwargs)
    if source_condition["kind"] == "external_series_resistor":
        source_v = circuit["VVIN1"]
        circuit._remove_element(source_v)
        circuit.V("VIN1", "VIN_SOURCE", circuit.gnd, f"DC {operating['VIN1']} AC 1")
        circuit.R("SOURCE", "VIN_SOURCE", config["input_port"],
                  float(source_condition["resistance_ohm"]))
    for name, model in nominal["model_parameters"].items():
        if not any(item.get("model") == name for item in devices.values()):
            continue
        circuit.model(name, "PMOS" if name.startswith("PMOS") else "NMOS",
                      LEVEL=int(model["level"]), VTO=float(model["VTO_V"]),
                      KP=float(model["KP_uA_per_V2"]) * 1e-6,
                      LAMBDA=float(model["LAMBDA_per_V"]))
    deck = str(circuit).casefold()
    expected_nodes = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(\w+)\s+\(([^)]+)\)", line.strip())
        if match:
            expected_nodes[match.group(1).casefold()] = [
                "0" if node.casefold() == "vss" else node.casefold()
                for node in match.group(2).split()]
    actual_nodes = {}
    for line in str(circuit).splitlines():
        words = line.split()
        if words and words[0].casefold() in expected_nodes:
            actual_nodes[words[0].casefold()] = [node.casefold() for node in
                words[1:1 + len(expected_nodes[words[0].casefold()])]]
    if not expected_nodes or actual_nodes != expected_nodes:
        raise ValueError("generated core device/node connectivity differs from original topology")
    if config["input_port"].casefold() not in deck or config["output_port"].casefold() not in deck:
        raise ValueError("configured ports missing from circuit")
    if source_condition["input_source"].casefold() != "vvin1":
        raise ValueError("configured input source does not match verified circuit source")
    if "IB1" in operating:
        raise ValueError("IB1 direction has not been approved for production LNA evaluation")
    return circuit, operating, {str(path.relative_to(ROOT)): _sha(path) for path in (source, builder, ideal)}


def _plot_vector(plot: Any, name: str) -> np.ndarray:
    matches = [value for key, value in plot.items() if str(key).casefold() == name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"NOISE vector {name} missing or ambiguous")
    # Do not coerce PySpice Vector directly: the verified path owns a copy of
    # Vector.to_waveform() before ngspice may release the plot.
    return np.array(np.asarray(matches[0].to_waveform()), dtype=float, copy=True).reshape(-1)


def _new_noise_plot(shared: Any, simulator: Any, before: set[str]) -> Any:
    for name in shared.plot_names:
        if name in before or not str(name).casefold().startswith("noise"):
            continue
        plot = shared.plot(simulator, name)
        if {"frequency", "inoise_spectrum"}.issubset({str(key).casefold() for key in plot.keys()}):
            return plot
    raise ValueError("new NOISE spectrum plot unavailable")


def _merge(old_f: np.ndarray, old_values: tuple[np.ndarray, ...], new_f: np.ndarray,
           new_values: tuple[np.ndarray, ...]) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    frequency = np.concatenate((old_f, new_f))
    order = np.argsort(frequency)
    frequency = frequency[order]
    keep = np.concatenate(([True], np.diff(frequency) > np.maximum(
        frequency[1:], frequency[:-1]) * 1e-10))
    values = tuple(np.concatenate((a, b))[order][keep] for a, b in zip(old_values, new_values))
    return frequency[keep], values


def run_lna_physical(config: Mapping[str, Any], params: Mapping[str, float],
                     *, output_root: Path | None = None) -> dict[str, Any]:
    from ActiveLearning.ngspice_compat import NgSpiceSharedNotesCompatible, NgSpiceSharedSingleRenderSimulator
    from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice

    circuit, operating, hashes = _build(config, params)
    cid = config["circuit_id"]
    run = (output_root or ROOT / "ActiveLearning" / "results" / "lna_evaluator_v1" / cid) / (
        "evaluation_" + uuid4().hex)
    run.mkdir(parents=True, exist_ok=False)
    ledger = run / "physical_attempts.jsonl"
    _write(run / "request.json", {"config": dict(config), "params": dict(params),
                                  "input_sha256": hashes, "retries": 0})
    fcfg = config["frequency_condition"]
    ac_cap = 1 + (1 + int(fcfg["max_sweep_expansions"]) if config["mode"] == "tuned" else 0)
    noise_cap = 2 if config["mode"] == "tuned" else 1
    caps = {"op": 1, "ac": ac_cap, "noise": noise_cap}
    counts = dict.fromkeys(caps, 0)
    returned = dict.fromkeys(caps, 0)
    timings: dict[str, float] = {}
    _event(ledger, "claimed", caps=caps, retries=0)
    configure_ngspice()

    class RecordedShared(NgSpiceSharedNotesCompatible):
        _instances = {}

        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self.stage = None
            self.last_run_failed = False

        def run(self, background: bool = False):
            stage = self.stage
            if stage not in caps or counts[stage] >= caps[stage]:
                raise RuntimeError("LNA physical analysis cap exceeded or unknown stage")
            counts[stage] += 1
            _event(ledger, "physical_started", stage=stage, attempt=counts[stage])
            start = time.perf_counter()
            try:
                value = super().run(background=False)
            except BaseException as error:
                self.last_run_failed = True
                _event(ledger, "physical_failed", stage=stage, elapsed_s=time.perf_counter()-start,
                       error_type=type(error).__name__, error=str(error))
                raise
            _event(ledger, "physical_returned", stage=stage, elapsed_s=time.perf_counter()-start)
            returned[stage] += 1
            return value

    shared = RecordedShared.new_instance()
    simulator = NgSpiceSharedSingleRenderSimulator(circuit, temperature=config["temperature_c"],
        nominal_temperature=config["temperature_c"], ngspice_shared=shared)
    payload: dict[str, Any] = {}

    def ac_call(start_hz: float, stop_hz: float, *, variation: str, points: int):
        shared.stage = "ac"
        start = time.perf_counter()
        data = simulator.ac(start_frequency=start_hz, stop_frequency=stop_hz,
                            number_of_points=points, variation=variation)
        timings["ac"] = timings.get("ac", 0.0) + time.perf_counter() - start
        frequency = np.array(data.frequency, dtype=float, copy=True).reshape(-1)
        return frequency, _node(data.nodes, config["input_port"], complex_value=True), _node(
            data.nodes, config["output_port"], complex_value=True)

    def noise_call(start_hz: float, stop_hz: float, *, variation: str, points: int):
        shared.stage = "noise"
        before = set(shared.plot_names)
        start = time.perf_counter()
        simulator.noise(output_node=config["output_port"], ref_node="0",
                        src=config["source_condition"]["input_source"], variation=variation,
                        points=points, start_frequency=start_hz, stop_frequency=stop_hz)
        timings["noise"] = timings.get("noise", 0.0) + time.perf_counter() - start
        plot = _new_noise_plot(shared, simulator, before)
        return _plot_vector(plot, "frequency"), _plot_vector(plot, "inoise_spectrum")

    try:
        shared.stage = "op"
        start = time.perf_counter()
        op = simulator.operating_point()
        timings["op"] = time.perf_counter() - start
        pdc = 0.0
        for name, voltage in operating.items():
            if name.startswith("V") and name not in {"VSS", "VIN1"}:
                branch = _node(op.branches, "v" + name, complex_value=False)
                if len(branch) != 1 or not np.isfinite(branch[0]):
                    raise ValueError(f"DC supply/bias branch {name} invalid")
                pdc += -float(voltage) * float(branch[0])
        if not math.isfinite(pdc):
            raise ValueError("DC supply power nonfinite")
        if config["mode"] == "tuned":
            f, vin, vout = ac_call(float(fcfg["sweep_start_hz"]), float(fcfg["sweep_stop_hz"]),
                variation="dec", points=int(fcfg["points_per_decade"]))
            target = float(fcfg["target_frequency_hz"])
            if not np.any(np.isclose(f, target, rtol=1e-9, atol=0)):
                pf, pi, po = ac_call(target, target, variation="lin", points=1)
                f, (vin, vout) = _merge(f, (vin, vout), pf, (pi, po))
            targets = config.get("targets")
            if targets is not None:
                gmin = float(targets["min_voltage_gain_at_target_db"])
                limit = fcfg["absolute_frequency_limit"]
                for _ in range(int(fcfg["max_sweep_expansions"])):
                    af, gain = voltage_gain_db(f, vin, vout)
                    bw = usable_bandwidth(af, gain, target, gmin)
                    if bw["bandwidth_status"] == "exact":
                        break
                    if bw["left_open"] and f[0] > float(limit["min_hz"]):
                        start_hz, stop_hz = max(float(limit["min_hz"]), f[0] / 10), f[0]
                    elif bw["right_open"] and f[-1] < float(limit["max_hz"]):
                        start_hz, stop_hz = f[-1], min(float(limit["max_hz"]), f[-1] * 10)
                    else:
                        break
                    pf, pi, po = ac_call(start_hz, stop_hz, variation="dec",
                        points=int(fcfg["points_per_decade"]))
                    f, (vin, vout) = _merge(f, (vin, vout), pf, (pi, po))
            nf_f, inoise = noise_call(float(fcfg["sweep_start_hz"]), float(fcfg["sweep_stop_hz"]),
                variation="dec", points=int(fcfg["points_per_decade"]))
            if not np.any(np.isclose(nf_f, target, rtol=1e-9, atol=0)):
                pf, pn = noise_call(target, target, variation="lin", points=1)
                nf_f, (inoise,) = _merge(nf_f, (inoise,), pf, (pn,))
        else:
            low, high = float(fcfg["band_low_hz"]), float(fcfg["band_high_hz"])
            points = int(fcfg["points"])
            f, vin, vout = ac_call(low, high, variation="lin", points=points)
            nf_f, inoise = noise_call(low, high, variation="lin", points=points)
        payload = {"pdc_w": pdc, "ac_frequency_hz": f, "ac_vin_v": vin,
                   "ac_vout_v": vout, "noise_frequency_hz": nf_f,
                   "input_noise_density_v_per_sqrt_hz": inoise}
        with (run / "measurements.npz").open("xb") as stream:
            np.savez_compressed(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        _event(ledger, "measurements_persisted", sha256=_sha(run / "measurements.npz"))
        return {"simulation_valid": True, "analysis_count": counts, "analysis_timings_s": timings,
                "diagnostics": {"evidence_dir": str(run), "input_sha256": hashes,
                                "measurement_sha256": _sha(run / "measurements.npz")}, **payload}
    except BaseException as error:
        _event(ledger, "evaluation_failed", error_type=type(error).__name__, error=str(error),
               stage=shared.stage)
        _write(run / "failure.json", {"type": type(error).__name__, "error": str(error),
                                      "stage": shared.stage})
        required_returned = returned["op"] >= 1 and returned["ac"] >= 1 and returned["noise"] >= 1
        return {"simulation_valid": not shared.last_run_failed and required_returned,
                "analysis_count": counts, "analysis_timings_s": timings,
                "failure_reasons": [f"{type(error).__name__}: {error}"],
                "diagnostics": {"evidence_dir": str(run), "failure_stage": shared.stage,
                                "physical_returned": returned}}
    finally:
        with (run / "ngspice.log").open("x", encoding="utf-8") as stream:
            stream.write("STDOUT\n" + shared.stdout + "\nSTDERR\n" + shared.stderr)
