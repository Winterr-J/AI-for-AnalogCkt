"""Pure, mode-specific LNA measurements from owned OP/AC/NOISE arrays."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

K_B = 1.380649e-23


def _curve(frequency: Any, values: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(frequency, dtype=float).reshape(-1)
    v = np.asarray(values).reshape(-1)
    if len(f) < 2 or len(f) != len(v) or not np.isfinite(f).all() or not np.isfinite(v).all():
        raise ValueError(f"{name}: incomplete or nonfinite frequency curve")
    if f[0] <= 0 or not np.all(np.diff(f) > 0):
        raise ValueError(f"{name}: frequency must be positive and increasing")
    return f, v


def voltage_gain_db(frequency: Any, vin: Any, vout: Any) -> tuple[np.ndarray, np.ndarray]:
    f, input_v = _curve(frequency, vin, "AC input")
    other_f, output_v = _curve(frequency, vout, "AC output")
    if len(other_f) != len(f) or np.any(np.abs(input_v) <= 1e-15):
        raise ValueError("AC input is zero or output is incomplete")
    ratio = np.abs(output_v / input_v)
    if np.any(ratio <= 0) or not np.isfinite(ratio).all():
        raise ValueError("AC gain is zero or nonfinite")
    return f, 20 * np.log10(ratio)


def noise_figure_db(frequency: Any, input_noise: Any, *, source_ohm: float,
                    temperature_c: float) -> tuple[np.ndarray, np.ndarray]:
    f, density = _curve(frequency, input_noise, "input-referred NOISE")
    if source_ohm <= 0 or temperature_c <= -273.15 or np.any(density < 0):
        raise ValueError("invalid source thermal-noise reference")
    reference = math.sqrt(4 * K_B * (temperature_c + 273.15) * source_ohm)
    factor = (density / reference) ** 2
    if not np.isfinite(factor).all() or np.any(factor < 1 - 1e-6):
        raise ValueError("noise factor below source thermal reference or nonfinite")
    return f, 10 * np.log10(factor)


def _at_observed(f: np.ndarray, values: np.ndarray, target: float) -> float:
    indices = np.flatnonzero(np.isclose(f, target, rtol=1e-9, atol=0))
    if len(indices) != 1:
        raise ValueError(f"target frequency {target:g} Hz was not explicitly sampled")
    return float(values[int(indices[0])])


def usable_bandwidth(f: np.ndarray, gain_db: np.ndarray, target_hz: float,
                     min_gain_db: float) -> dict[str, Any]:
    """Largest sampled connected gain-above-threshold island containing target.

    A crossing bracket is linearly resolved between measured samples.  `exact`
    means both crossings are bracketed (or gain fails at target), not an
    analytic guarantee about unsampled response between AC points.
    """
    index = int(np.flatnonzero(np.isclose(f, target_hz, rtol=1e-9, atol=0))[0])
    if gain_db[index] < min_gain_db:
        return {"usable_bandwidth_hz": 0.0, "bandwidth_status": "exact",
                "usable_bandwidth_lower_bound_hz": 0.0}
    left = right = index
    while left > 0 and gain_db[left - 1] >= min_gain_db:
        left -= 1
    while right + 1 < len(f) and gain_db[right + 1] >= min_gain_db:
        right += 1
    lower = float(f[left])
    upper = float(f[right])
    left_open = left == 0
    right_open = right == len(f) - 1
    if not left_open:
        lower = float(np.interp(min_gain_db, [gain_db[left - 1], gain_db[left]],
                                [f[left - 1], f[left]])) if gain_db[left - 1] < gain_db[left] else float(
                                    f[left - 1] + (min_gain_db - gain_db[left - 1]) *
                                    (f[left] - f[left - 1]) / (gain_db[left] - gain_db[left - 1]))
    if not right_open:
        upper = float(f[right] + (min_gain_db - gain_db[right]) *
                      (f[right + 1] - f[right]) / (gain_db[right + 1] - gain_db[right]))
    width = max(0.0, upper - lower)
    status = "lower_bound" if left_open or right_open else "exact"
    return {"usable_bandwidth_hz": width if status == "exact" else None,
            "usable_bandwidth_lower_bound_hz": width,
            "bandwidth_status": status, "frequency_interval_hz": [lower, upper],
            "left_open": left_open, "right_open": right_open}


def tuned_metrics(ac_f: Any, vin: Any, vout: Any, noise_f: Any, input_noise: Any,
                  *, target_hz: float, min_gain_db: float | None, source_ohm: float,
                  temperature_c: float, pdc_w: float) -> dict[str, Any]:
    f, gain = voltage_gain_db(ac_f, vin, vout)
    nf_f, nf = noise_figure_db(noise_f, input_noise, source_ohm=source_ohm,
                               temperature_c=temperature_c)
    result = {"voltage_gain_at_target_db": _at_observed(f, gain, target_hz),
              "noise_figure_at_target_db": _at_observed(nf_f, nf, target_hz),
              "dc_supply_power_w": float(pdc_w), "peak_voltage_gain_db": float(np.max(gain)),
              "peak_frequency_hz": float(f[int(np.argmax(gain))])}
    if min_gain_db is None:
        result.update(usable_bandwidth_hz=None, usable_bandwidth_lower_bound_hz=None,
                      bandwidth_status="not_applicable_without_gain_threshold")
    else:
        result.update(usable_bandwidth(f, gain, target_hz, min_gain_db))
    return result


def broadband_metrics(ac_f: Any, vin: Any, vout: Any, noise_f: Any, input_noise: Any,
                      *, band_low_hz: float, band_high_hz: float, source_ohm: float,
                      temperature_c: float, pdc_w: float) -> dict[str, Any]:
    f, gain = voltage_gain_db(ac_f, vin, vout)
    nf_f, nf = noise_figure_db(noise_f, input_noise, source_ohm=source_ohm,
                               temperature_c=temperature_c)
    if f[0] > band_low_hz or f[-1] < band_high_hz or nf_f[0] > band_low_hz or nf_f[-1] < band_high_hz:
        raise ValueError("AC/NOISE does not cover complete operating band")
    def covered_values(freq: np.ndarray, values: np.ndarray) -> np.ndarray:
        inside = values[(freq >= band_low_hz) & (freq <= band_high_hz)]
        return np.concatenate(([np.interp(band_low_hz, freq, values)], inside,
                               [np.interp(band_high_hz, freq, values)]))
    band_gain = covered_values(f, gain)
    band_nf = covered_values(nf_f, nf)
    return {"min_in_band_voltage_gain_db": float(np.min(band_gain)),
            "max_in_band_noise_figure_db": float(np.max(band_nf)),
            "dc_supply_power_w": float(pdc_w),
            "max_in_band_voltage_gain_db": float(np.max(band_gain)),
            "mean_in_band_voltage_gain_db": float(np.mean(band_gain)),
            "gain_ripple_db": float(np.max(band_gain) - np.min(band_gain))}
