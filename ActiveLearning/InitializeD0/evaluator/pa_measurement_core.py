"""Pure, offline PA waveform measurements; no SPICE setup or target evaluation.

All voltage signals and physical power boundaries are supplied by the caller.
The module can be run in a separate Python process after a SPICE worker exits.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class VoltageSignal:
    positive: str
    negative: str | None = None  # None is the SPICE ground reference.

    def __post_init__(self) -> None:
        if not self.positive or self.positive == self.negative:
            raise ValueError("voltage signal needs distinct configured terminals")


@dataclass(frozen=True)
class ResistiveLoad:
    name: str
    voltage: VoltageSignal  # Actual voltage across the resistor, not a topology output proxy.
    resistance_ohm: float

    def __post_init__(self) -> None:
        if not self.name or not math.isfinite(self.resistance_ohm) or self.resistance_ohm <= 0:
            raise ValueError("load needs a name and positive finite resistance")


@dataclass(frozen=True)
class PowerSource:
    name: str
    voltage: VoltageSignal
    current: str  # ngspice branch current, from voltage-source + to -.
    role: str  # dc_supply, rf_stimulus, or diagnostic_only

    def __post_init__(self) -> None:
        if not self.name or not self.current or self.role not in ("dc_supply", "rf_stimulus", "diagnostic_only"):
            raise ValueError("source needs a name, branch current and explicit role")


@dataclass(frozen=True)
class PAMeasurementConfig:
    frequency_hz: float
    window_start_s: float
    window_end_s: float
    input_mode: str
    input_signal: VoltageSignal
    output_mode: str
    output_signal: VoltageSignal
    load_mode: str
    loads: tuple[ResistiveLoad, ...]
    power_sources: tuple[PowerSource, ...]
    minimum_samples: int = 100
    minimum_cycles: float = 10.0
    include_thd: bool = False

    def __post_init__(self) -> None:
        if (not math.isfinite(self.frequency_hz) or self.frequency_hz <= 0
                or not math.isfinite(self.window_start_s) or not math.isfinite(self.window_end_s)
                or self.window_start_s < 0 or self.window_end_s <= self.window_start_s):
            raise ValueError("invalid frequency or measurement window")
        if self.minimum_samples < 3 or not math.isfinite(self.minimum_cycles) or self.minimum_cycles <= 0:
            raise ValueError("invalid minimum sample or cycle count")
        for mode, signal in ((self.input_mode, self.input_signal), (self.output_mode, self.output_signal)):
            if mode not in ("single_ended", "differential") or (signal.negative is not None) != (mode == "differential"):
                raise ValueError("signal mode does not match its configured terminals")
        expected = {"single_resistor": 1, "differential_resistor": 1, "two_independent_resistors": 2}
        if self.load_mode not in expected or len(self.loads) != expected[self.load_mode]:
            raise ValueError("load mode does not match configured resistor count")
        if self.load_mode == "differential_resistor" and self.loads[0].voltage.negative is None:
            raise ValueError("differential resistor needs two physical terminals")
        if self.load_mode == "two_independent_resistors" and any(load.voltage.negative is not None for load in self.loads):
            raise ValueError("two independent resistors must each be ground referenced")
        if self.load_mode == "single_resistor" and self.loads[0].voltage.negative is not None:
            raise ValueError("single resistor must be ground referenced")
        if len({load.name for load in self.loads}) != len(self.loads):
            raise ValueError("duplicate load names")
        if not any(source.role == "dc_supply" for source in self.power_sources):
            raise ValueError("DC power boundary needs at least one explicit source")
        if len({source.name for source in self.power_sources}) != len(self.power_sources) or len({source.current for source in self.power_sources}) != len(self.power_sources):
            raise ValueError("duplicate source names or branch currents")

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PAMeasurementConfig:
        def signal(item: Mapping[str, object]) -> VoltageSignal:
            return VoltageSignal(**item)

        return cls(
            frequency_hz=data["frequency_hz"], window_start_s=data["window_start_s"],
            window_end_s=data["window_end_s"], input_mode=data["input_mode"],
            input_signal=signal(data["input_signal"]), output_mode=data["output_mode"],
            output_signal=signal(data["output_signal"]), load_mode=data["load_mode"],
            loads=tuple(ResistiveLoad(name=x["name"], voltage=signal(x["voltage"]), resistance_ohm=x["resistance_ohm"]) for x in data["loads"]),
            power_sources=tuple(PowerSource(name=x["name"], voltage=signal(x["voltage"]), current=x["current"], role=x["role"]) for x in data["power_sources"]),
            minimum_samples=data.get("minimum_samples", 100), minimum_cycles=data.get("minimum_cycles", 10.0),
            include_thd=data.get("include_thd", False),
        )


def _fit(time_s: np.ndarray, voltage: np.ndarray, frequency_hz: float) -> dict[str, float]:
    """Same sine/cosine/constant least-squares convention as the four PA Canaries."""
    angle = 2.0 * math.pi * frequency_hz * time_s
    basis = np.column_stack((np.sin(angle), np.cos(angle), np.ones(len(time_s))))
    sine, cosine, offset = np.linalg.lstsq(basis, voltage, rcond=None)[0]
    reconstructed = basis @ np.array((sine, cosine, offset))
    peak = math.hypot(float(sine), float(cosine))
    return {
        "offset_v": float(offset), "sin_coefficient_v": float(sine),
        "cos_coefficient_v": float(cosine), "peak_v": peak,
        "rms_v": peak / math.sqrt(2.0),
        "phase_deg": math.degrees(math.atan2(float(cosine), float(sine))),
        "fit_residual_rms_v": float(np.sqrt(np.mean(np.square(voltage - reconstructed)))),
    }


def _thd(time_s: np.ndarray, voltage: np.ndarray, frequency_hz: float) -> dict[str, object]:
    """Joint H1-H5 fit; diagnostic only and never a validity gate."""
    angle = 2.0 * math.pi * frequency_hz * time_s
    columns = [np.ones_like(time_s)]
    for order in range(1, 6):
        columns.extend((np.sin(order * angle), np.cos(order * angle)))
    basis = np.column_stack(columns)
    coeff, _, _, _ = np.linalg.lstsq(basis, voltage, rcond=None)
    reconstructed = basis @ coeff
    harmonics = {str(order): math.hypot(float(coeff[2 * order - 1]), float(coeff[2 * order])) / math.sqrt(2.0) for order in range(1, 6)}
    ac_rms = float(np.sqrt(np.mean(np.square(voltage - np.mean(voltage)))))
    residual = float(np.sqrt(np.mean(np.square(voltage - reconstructed))))
    h1 = harmonics["1"]
    return {
        "harmonic_rms_v": harmonics,
        "thd": math.sqrt(sum(harmonics[str(order)] ** 2 for order in range(2, 6))) / h1 if h1 > 0 else None,
        "window_start_s": float(time_s[0]), "window_end_s": float(time_s[-1]),
        "sample_count": len(time_s), "fit_residual_rms_v": residual,
        "fit_explained_power_fraction": 1.0 - (residual / ac_rms) ** 2 if ac_rms > 0 else None,
    }


def measure_pa_waveforms(waveforms: Mapping[str, np.ndarray], config: PAMeasurementConfig) -> dict[str, object]:
    """Return available metrics, structured failures, and diagnostic fits.

    No simulator is imported. A caller may persist waveforms in one process and
    invoke this function via ``python -m ...pa_measurement_core`` in another.
    """
    metrics = dict.fromkeys(("voltage_gain", "output_power_w", "dc_supply_power_w", "efficiency", "thd"))
    diagnostics: dict[str, object] = {"load_mode": config.load_mode, "input_mode": config.input_mode, "output_mode": config.output_mode}
    failures: list[dict[str, str]] = []

    def result(valid: bool) -> dict[str, object]:
        return {"metrics": metrics, "metric_availability": {name: value is not None for name, value in metrics.items()},
                "measurement_status": "valid" if valid else "invalid", "measurement_valid": valid,
                "failure_reasons": failures, "diagnostics": diagnostics}

    def fail(code: str, detail: str) -> None:
        failures.append({"code": code, "detail": detail})

    try:
        time_s = np.asarray(waveforms["time_s"], dtype=float)
        if time_s.ndim != 1 or len(time_s) < config.minimum_samples or not np.all(np.isfinite(time_s)) or not np.all(np.diff(time_s) > 0):
            raise ValueError("time vector is short, nonfinite, nonmonotonic or not one-dimensional")
        if time_s[-1] < config.window_end_s * (1 - 1e-9):
            raise ValueError("saved waveform ends before configured window")
        mask = (time_s >= config.window_start_s) & (time_s <= config.window_end_s)
        time = time_s[mask]
        cycles = float((time[-1] - time[0]) * config.frequency_hz) if len(time) >= 2 else 0.0
        if len(time) < config.minimum_samples or cycles < config.minimum_cycles:
            raise ValueError(f"insufficient measurement window: samples={len(time)}, cycles={cycles}")
    except (KeyError, TypeError, ValueError, IndexError) as error:
        fail("invalid_time_window", str(error))
        return result(False)
    diagnostics["measurement_window"] = {"start_s": float(time[0]), "end_s": float(time[-1]), "cycles": cycles, "sample_count": len(time), "frequency_hz": config.frequency_hz}

    def trace(key: str | None) -> np.ndarray:
        if key is None:
            return np.zeros_like(time)
        if key not in waveforms:
            raise KeyError(f"missing waveform: {key}")
        full = np.asarray(waveforms[key], dtype=float)
        if full.ndim != 1 or len(full) != len(time_s):
            raise ValueError(f"invalid waveform shape: {key}")
        selected = full[mask]
        if not np.all(np.isfinite(selected)):
            raise ValueError(f"nonfinite waveform: {key}")
        return selected

    def voltage(signal: VoltageSignal) -> np.ndarray:
        return trace(signal.positive) - trace(signal.negative)

    def fitted(signal: VoltageSignal) -> tuple[np.ndarray, dict[str, float]]:
        value = voltage(signal)
        return value, _fit(time, value, config.frequency_hz)

    input_fit = output_fit = None
    output_voltage = None
    try:
        _, input_fit = fitted(config.input_signal)
        floor = max(1e-12, 5.0 * input_fit["fit_residual_rms_v"] / math.sqrt(len(time)))
        diagnostics["input_fit"] = input_fit
        diagnostics["input_detection_floor_rms_v"] = floor
        if input_fit["rms_v"] <= floor:
            fail("input_fundamental_unavailable", f"input RMS {input_fit['rms_v']} <= numerical floor {floor}")
            input_fit = None
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        fail("input_waveform_invalid", str(error))
    try:
        output_voltage, output_fit = fitted(config.output_signal)
        floor = max(1e-12, 5.0 * output_fit["fit_residual_rms_v"] / math.sqrt(len(time)))
        diagnostics["output_fit"] = output_fit
        diagnostics["output_detection_floor_rms_v"] = floor
        if output_fit["rms_v"] <= floor:
            fail("output_fundamental_unavailable", f"output RMS {output_fit['rms_v']} <= numerical floor {floor}")
            output_fit = None
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        fail("output_waveform_invalid", str(error))
    if input_fit is not None and output_fit is not None:
        metrics["voltage_gain"] = output_fit["rms_v"] / input_fit["rms_v"]

    load_details: list[dict[str, float | str]] = []
    load_ok = True
    for load in config.loads:
        try:
            load_voltage, fit = fitted(load.voltage)
            fundamental = fit["rms_v"] ** 2 / load.resistance_ohm
            total = float(np.mean(np.square(load_voltage)) / load.resistance_ohm)
            if fundamental > total * (1 + 1e-3) + 1e-18:
                raise ValueError("fitted fundamental power exceeds total load power")
            load_details.append({"name": load.name, "resistance_ohm": load.resistance_ohm,
                                 "fundamental_rms_v": fit["rms_v"], "fundamental_power_w": fundamental,
                                 "total_power_w": total})
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            load_ok = False
            fail("load_boundary_invalid", f"{load.name}: {error}")
    diagnostics["loads"] = load_details
    if load_ok:
        metrics["output_power_w"] = sum(load["fundamental_power_w"] for load in load_details)
        diagnostics["total_load_power_w"] = sum(load["total_power_w"] for load in load_details)

    source_details: list[dict[str, float | str]] = []
    dc_ok = True
    for source in config.power_sources:
        try:
            source_voltage = voltage(source.voltage)
            source_current = trace(source.current)
            if source.role == "dc_supply":
                mean_voltage = float(np.mean(source_voltage))
                tolerance = max(1e-9, 1e-6 * abs(mean_voltage))
                if float(np.max(np.abs(source_voltage - mean_voltage))) > tolerance:
                    raise ValueError("configured DC supply voltage varies within the measurement window")
            delivered_power = float(np.mean(-source_voltage * source_current))
            source_details.append({"name": source.name, "role": source.role,
                                   "mean_branch_current_a": float(np.mean(source_current)),
                                   "signed_delivered_power_w": delivered_power})
        except (KeyError, TypeError, ValueError) as error:
            if source.role == "dc_supply":
                dc_ok = False
                fail("dc_power_boundary_invalid", f"{source.name}: {error}")
            else:
                fail("optional_source_unavailable", f"{source.name}: {error}")
    diagnostics["power_sources"] = source_details
    if dc_ok:
        dc_power = sum(source["signed_delivered_power_w"] for source in source_details if source["role"] == "dc_supply")
        if not math.isfinite(dc_power) or dc_power <= 0:
            fail("dc_power_boundary_invalid", f"total signed DC delivered power is {dc_power}")
        else:
            metrics["dc_supply_power_w"] = dc_power
    if metrics["dc_supply_power_w"] is not None and metrics["output_power_w"] is not None:
        metrics["efficiency"] = metrics["output_power_w"] / metrics["dc_supply_power_w"]

    if config.include_thd and output_fit is not None and output_voltage is not None:
        try:
            diagnostic = _thd(time, output_voltage, config.frequency_hz)
            if diagnostic["thd"] is not None and not math.isfinite(diagnostic["thd"]):
                raise ValueError("nonfinite THD estimate")
            diagnostics["thd"] = diagnostic
            metrics["thd"] = diagnostic["thd"]
        except (ValueError, np.linalg.LinAlgError) as error:
            diagnostics["thd_unavailable_reason"] = str(error)

    required_codes = {"invalid_time_window", "input_waveform_invalid", "input_fundamental_unavailable",
                      "output_waveform_invalid", "output_fundamental_unavailable", "load_boundary_invalid",
                      "dc_power_boundary_invalid"}
    valid = not any(reason["code"] in required_codes for reason in failures) and all(metrics[key] is not None for key in ("voltage_gain", "output_power_w", "dc_supply_power_w", "efficiency"))
    return result(valid)


def measure_pa_npz(path: str | Path, config: PAMeasurementConfig) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as archive:
        return measure_pa_waveforms({name: archive[name] for name in archive.files}, config)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline PA measurement; starts no SPICE analysis")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--waveforms", type=Path, required=True)
    args = parser.parse_args()
    config = PAMeasurementConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    print(json.dumps(measure_pa_npz(args.waveforms, config), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
