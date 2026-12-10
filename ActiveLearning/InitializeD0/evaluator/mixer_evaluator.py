"""One-TRAN, two-mode Mixer measurement. No AL/D0 execution is performed here.

The active circuit_0365 backend is kept separate from the generated PySpice
conversion: VIF1/VIF2 are *observations*, never independent sources.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np


_METRICS = ("conversion_voltage_gain_db", "rf_isolation_db", "lo_isolation_db",
            "dc_power_w", "if_amplitude_v", "rf_leakage_v", "lo_leakage_v",
            "sum_frequency_amplitude_v", "rf_isolation_is_lower_bound",
            "lo_isolation_is_lower_bound", "rf_leakage_is_upper_bound",
            "lo_leakage_is_upper_bound")
_TARGETS = {"target_gain_db": ("conversion_voltage_gain_db", ">="),
            "target_rf_isolation_db": ("rf_isolation_db", ">="),
            "target_lo_isolation_db": ("lo_isolation_db", ">="),
            "target_power_w": ("dc_power_w", "<=")}


def _finite_positive(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def targeted_peak_amplitude(time_s: Any, voltage_v: Any, frequency_hz: float) -> float:
    """Peak amplitude from DC-removed targeted quadrature on the settled window."""
    t = np.asarray(time_s, dtype=float).reshape(-1)
    v = np.asarray(voltage_v, dtype=float).reshape(-1)
    if len(t) != len(v) or len(t) < 16 or not np.all(np.isfinite(t)) or not np.all(np.isfinite(v)):
        raise ValueError("invalid or missing waveform")
    if not np.all(np.diff(t) > 0):
        raise ValueError("time vector must be strictly increasing")
    f = _finite_positive(frequency_hz, "frequency_hz")
    if (t[-1] - t[0]) * f < 2:
        raise ValueError("analysis window contains fewer than two target cycles")
    phase = 2 * np.pi * f * (t - t[0])
    intervals = np.diff(t)
    duration = float(t[-1] - t[0])
    dc = float(np.sum((v[:-1] + v[1:]) * intervals * .5) / duration)
    centered = v - dc
    # The frozen 0365 window spans exactly ten IF cycles and integer RF/LO
    # cycles. Direct quadrature avoids linking another BLAS/OpenMP runtime in
    # the Windows process that already loaded ngspice's OpenMP DLL.
    cosine = np.cos(phase)
    sine = np.sin(phase)
    product_cosine = centered * cosine
    product_sine = centered * sine
    real = float(np.sum((product_cosine[:-1] + product_cosine[1:]) * intervals) / duration)
    imaginary = float(np.sum((product_sine[:-1] + product_sine[1:]) * intervals) / duration)
    amplitude = math.hypot(real, imaginary)
    if not math.isfinite(amplitude):
        raise ValueError("non-finite targeted DFT amplitude")
    return amplitude


def _safe_ratio_db(numerator: float, denominator: float, *, floor_v: float) -> float | None:
    if not all(math.isfinite(x) for x in (numerator, denominator, floor_v)):
        return None
    if numerator <= floor_v or denominator <= floor_v:
        return None
    return 20 * math.log10(numerator / denominator)


def _censored_isolation(input_v: float, leakage_v: float, floor_v: float):
    """Return a conservative isolation value and its measurement-bound flag."""
    if (not all(math.isfinite(x) for x in (input_v, leakage_v, floor_v))
            or input_v <= floor_v or leakage_v < 0 or floor_v <= 0):
        return None, None, None
    is_lower_bound = leakage_v < floor_v
    effective_leakage = max(leakage_v, floor_v)
    return (20 * math.log10(input_v / effective_leakage),
            effective_leakage, is_lower_bound)


class MixerEvaluator:
    """Unified active/passive evaluator; backend may be injected for offline tests.

    `targets=None` is metrics-only and yields `meets_spec=None` rather than
    inventing a threshold. The built-in physical backend is intentionally
    restricted to the one source-reviewed active representative, 0365.
    """

    def __init__(self, config: Mapping[str, Any], *, backend: Callable[..., Mapping[str, Any]] | None = None,
                 output_root: str | Path | None = None):
        self.config = dict(config)
        self.backend = backend
        self.output_root = Path(output_root) if output_root is not None else None

    def evaluate(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        begun = perf_counter()
        c = self.config
        result: dict[str, Any] = {"configuration_valid": False, "parameter_valid": False,
            "simulation_valid": False, "measurement_valid": False, "functional_valid": False,
            "meets_spec": None, "metrics": dict.fromkeys(_METRICS), "constraints": {},
            "operating_conditions": {}, "failure_reasons": [], "diagnostics": {},
            "analysis_count": {"tran": 0}, "analysis_timings_s": {}, "timing": {},
            "simulation_cost": {"physical_analysis_count": 0, "monetary_cost": None}}
        try:
            mode = c["mixer_mode"]
            if mode not in ("active", "passive"):
                raise ValueError("mixer_mode must be active or passive")
            rf = _finite_positive(c["rf_frequency_hz"], "rf_frequency_hz")
            lo = _finite_positive(c["lo_frequency_hz"], "lo_frequency_hz")
            fif = abs(rf - lo)
            if fif <= 0 or fif in (rf, lo):
                raise ValueError("IF frequency must be positive and distinct from RF/LO")
            start = float(c["analysis_start_s"])
            stop = float(c["analysis_stop_s"])
            if not math.isfinite(start) or not math.isfinite(stop) or start < 0 or stop <= start:
                raise ValueError("invalid steady-state window")
            if (stop - start) * fif < 2:
                raise ValueError("steady-state window requires at least two IF cycles")
            targets = c.get("targets")
            required = set(_TARGETS) if mode == "active" else set(_TARGETS) - {"target_power_w"}
            if targets is not None:
                if not isinstance(targets, Mapping) or set(targets) != required:
                    raise ValueError(f"{mode} targets require exactly {sorted(required)}")
                for key, value in targets.items():
                    if isinstance(value, bool) or not math.isfinite(float(value)):
                        raise ValueError(f"{key} target must be finite")
                    if key == "target_power_w" and float(value) < 0:
                        raise ValueError("target_power_w cannot be negative")
            if self.backend is None and (c.get("circuit_id"), mode) != ("circuit_0365", "active"):
                raise ValueError("native Mixer V1 currently supports only circuit_0365 active")
            if self.backend is None:
                for name in ("vdd_v", "rf_source_peak_v", "lo_source_peak_v", "step_s"):
                    _finite_positive(c[name], name)
                for name in ("rf_dc_v", "lo_common_mode_v"):
                    value = float(c[name])
                    if not math.isfinite(value) or not 0 <= value <= float(c["vdd_v"]):
                        raise ValueError(f"{name} must lie within the supply rails")
                if float(c["lo_phase_difference_degrees"]) != 180:
                    raise ValueError("0365 requires 180-degree differential LO")
                if float(c["step_s"]) * (rf + lo) > 0.1:
                    raise ValueError("transient timestep is too coarse for mixer frequencies")
            result["configuration_valid"] = True
            p = dict(params or {})
            expected = {"W_M2", "L_M2", "W_M3", "L_M3", "W_M0", "L_M0", "R1", "R0"}
            if self.backend is None and set(p) != expected:
                raise ValueError(f"0365 requires complete parameter set {sorted(expected)}")
            if mode == "passive" and c.get("circuit_id") == "circuit_0363":
                from .mixer_passive_0363 import validate_profile_params
                validate_profile_params(p)
            for name, value in p.items():
                number = _finite_positive(value, name)
                if self.backend is None:
                    low, high = ((.22e-6, 100e-6) if name.startswith("W_") else
                                 (.28e-6, 50e-6) if name.startswith("L_") else
                                 (1.0, 1e9))
                    if not low <= number <= high:
                        raise ValueError(f"{name} outside archived ideal design-space bounds")
            result["parameter_valid"] = True
            backend = self.backend
            if backend is None:
                from .mixer_native import run_native_0365
                backend = run_native_0365
            physical = backend(c, p, output_root=self.output_root)
            result["analysis_count"] = dict(physical.get("analysis_count") or {"tran": 0})
            result["analysis_timings_s"] = dict(physical.get("analysis_timings_s") or {})
            result["simulation_cost"]["physical_analysis_count"] = sum(result["analysis_count"].values())
            result["diagnostics"] = dict(physical.get("diagnostics") or {})
            result["simulation_valid"] = bool(physical.get("simulation_valid"))
            if not result["simulation_valid"]:
                result["failure_reasons"] = list(physical.get("failure_reasons") or ["TRAN failed"])
                return result
            wave = physical["waveforms"]
            t = np.asarray(wave["time_s"], dtype=float).reshape(-1)
            if len(t) < 16 or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
                raise ValueError("invalid time vector")
            mask = (t >= start) & (t <= stop)
            if np.count_nonzero(mask) < 16:
                raise ValueError("missing steady-state samples")
            def node(name: str) -> np.ndarray:
                values = np.asarray(wave[name], dtype=float).reshape(-1)
                if len(values) != len(t) or not np.all(np.isfinite(values)):
                    raise ValueError(f"{name} waveform missing/nonfinite")
                return values[mask]
            tw = t[mask]
            if mode == "passive" and c.get("circuit_id") == "circuit_0363":
                ports = c.get("waveform_ports")
                if (not isinstance(ports, Mapping) or set(ports) != {"rf", "lo", "if"}
                        or any(not isinstance(ports[k], (list, tuple))
                               or len(ports[k]) != 2
                               or not all(isinstance(n, str) and n for n in ports[k])
                               or ports[k][0] == ports[k][1]
                               for k in ("rf", "lo", "if"))):
                    raise ValueError("0363 passive requires explicit differential RF/LO/IF ports")
                vrf = node(ports["rf"][0]) - node(ports["rf"][1])
                vlo = node(ports["lo"][0]) - node(ports["lo"][1])
                vif = node(ports["if"][0]) - node(ports["if"][1])
            else:
                vrf = node("VRF1")
                vlo = node("VLO1") - node("VLO2")
                vif = node("VIF1") - node("VIF2")
            ar = targeted_peak_amplitude(tw, vrf, rf)
            al = targeted_peak_amplitude(tw, vlo, lo)
            ai = targeted_peak_amplitude(tw, vif, fif)
            leak_rf = targeted_peak_amplitude(tw, vif, rf)
            leak_lo = targeted_peak_amplitude(tw, vif, lo)
            asum = targeted_peak_amplitude(tw, vif, rf + lo)
            # An absolute numerical floor plus a tiny measured-input-relative
            # floor detects IF without promoting floating-point noise.
            floor = max(1e-8, 1e-5 * ar)
            if ar <= floor or al <= floor:
                raise ValueError("measured RF/LO input amplitude below numerical floor")
            rf_isolation, rf_leakage, rf_bound = _censored_isolation(ar, leak_rf, floor)
            lo_isolation, lo_leakage, lo_bound = _censored_isolation(al, leak_lo, floor)
            result["operating_conditions"] = {"rf_frequency_hz": rf, "lo_frequency_hz": lo,
                "if_frequency_hz": fif, "sum_frequency_hz": rf + lo,
                "rf_input_amplitude_v": ar, "lo_input_amplitude_v": al}
            metrics = result["metrics"]
            metrics.update({"if_amplitude_v": ai, "rf_leakage_v": rf_leakage,
                "lo_leakage_v": lo_leakage, "sum_frequency_amplitude_v": asum,
                "conversion_voltage_gain_db": _safe_ratio_db(ai, ar, floor_v=floor),
                "rf_isolation_db": rf_isolation, "lo_isolation_db": lo_isolation,
                "rf_isolation_is_lower_bound": rf_bound,
                "lo_isolation_is_lower_bound": lo_bound,
                "rf_leakage_is_upper_bound": rf_bound,
                "lo_leakage_is_upper_bound": lo_bound})
            if mode == "active":
                power = physical.get("dc_power_w")
                if power is None or not math.isfinite(float(power)) or float(power) < 0:
                    raise ValueError("active mixer DC power missing/nonfinite/negative")
                metrics["dc_power_w"] = float(power)
            result["measurement_valid"] = True
            result["functional_valid"] = ai > floor
            if not result["functional_valid"]:
                result["failure_reasons"] = ["expected IF component below numerical detection floor"]
            if targets is not None:
                for key, threshold in targets.items():
                    metric, op = _TARGETS[key]
                    value = metrics[metric]
                    bound_name = {
                        "rf_isolation_db": "rf_isolation_is_lower_bound",
                        "lo_isolation_db": "lo_isolation_is_lower_bound",
                    }.get(metric)
                    bound = bound_name is not None and metrics[bound_name] is True
                    if value is None:
                        verdict = "UNRESOLVED"
                    elif bound and op == ">=" and value < float(threshold):
                        verdict = "UNRESOLVED"
                    else:
                        verdict = ("PASS" if (value >= float(threshold) if op == ">=" else
                                               value <= float(threshold)) else "FAIL")
                    result["constraints"][key] = verdict
                result["meets_spec"] = (
                    False if not result["functional_valid"] or
                    "FAIL" in result["constraints"].values()
                    else True if all(v == "PASS" for v in result["constraints"].values())
                    else None)
            result["diagnostics"].update({"dft_method": "DC-removed targeted cos/sin quadrature peak amplitude",
                "analysis_window_s": [float(tw[0]), float(tw[-1])], "detection_floor_v": floor,
                "raw_rf_leakage_v": leak_rf, "raw_lo_leakage_v": leak_lo})
            return result
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            result["failure_reasons"] = [f"measurement_or_configuration_invalid: {type(exc).__name__}: {exc}"]
            return result
        finally:
            result["timing"]["evaluator_total_seconds"] = perf_counter() - begun
