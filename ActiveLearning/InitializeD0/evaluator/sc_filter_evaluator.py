"""Sampled-frequency SC filter evaluator (V1, provisional quality thresholds).

The backend owns the circuit-specific fixture and performs exactly one native
periodic TRAN per requested frequency.  It returns ``{"waveforms": ...,
"spice_runtime_s": ...}``; the evaluator never retries a failed attempt.
"""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any, Mapping

import numpy as np

from .sc_filter_two_point import (METRICS as TWO_POINT_METRICS, SCHEMA_VERSION,
                                  same_frequency, two_point_metrics, validate_two_point_config)


METRIC_NAMES = (
    "passband_gain_db", "cutoff_frequency_hz", "cutoff_frequency_error",
    "stopband_attenuation_db", "average_power_w",
)


def configured_metric_names(config: Mapping[str, Any]) -> tuple[str, ...]:
    return METRIC_NAMES + TWO_POINT_METRICS if config.get("target_schema_version") == SCHEMA_VERSION else METRIC_NAMES


def _positive(value: Any) -> bool:
    return isinstance(value, (float, int)) and math.isfinite(value) and value > 0


def _fit(t: np.ndarray, y: np.ndarray, frequency_hz: float) -> dict[str, float | None]:
    """Same sin/cos/DC fit and machine-resolution denominator as quality audit."""
    if len(t) < 6 or len(t) != len(y) or not np.isfinite(t).all() or not np.isfinite(y).all():
        raise ValueError("sampled_sequence_invalid")
    a = np.column_stack((np.sin(2 * np.pi * frequency_hz * t),
                         np.cos(2 * np.pi * frequency_hz * t), np.ones(len(t))))
    if np.linalg.matrix_rank(a) != 3:
        raise ValueError("sampled_sequence_rank_deficient")
    coeff, *_ = np.linalg.lstsq(a, y, rcond=None)
    amplitude = float(math.hypot(coeff[0], coeff[1]))
    residual = float(np.sqrt(np.mean((y - a @ coeff) ** 2)))
    floor = np.finfo(float).eps * max(1.0, float(np.max(np.abs(y))))
    return {"amplitude_v": amplitude, "offset_v": float(coeff[2]),
            "phase_rad": float(math.atan2(coeff[1], coeff[0])),
            "residual_rms_v": residual,
            "residual_ratio": residual / amplitude if amplitude > floor else None}


def _gain_db(gain: float | None) -> float | None:
    return 20 * math.log10(gain) if gain is not None and _positive(gain) else None


def _signal(wave: Mapping[str, np.ndarray], names: list[str]) -> np.ndarray:
    if len(names) not in (1, 2) or any(name not in wave for name in names):
        raise ValueError("required_signal_trace_missing")
    return wave[names[0]] if len(names) == 1 else wave[names[0]] - wave[names[1]]


def measure_frequency_point(waveforms: Mapping[str, Any], frequency_hz: float,
                            measurement: Mapping[str, Any]) -> dict[str, Any]:
    """Extract one fixed-clock-phase response from an already completed TRAN."""
    wave = {name: np.asarray(value, dtype=float).reshape(-1)
            for name, value in waveforms.items()}
    required = {"time_s", *measurement["input_nodes"], *measurement["output_nodes"],
                *measurement.get("clock_expectations", {})}
    if not required.issubset(wave):
        raise ValueError("required_waveform_trace_missing")
    lengths = {len(wave[name]) for name in required}
    if len(lengths) != 1 or min(lengths) < 2 or any(not np.isfinite(wave[name]).all() for name in required):
        raise ValueError("waveform_nonfinite_or_length_mismatch")
    time = wave["time_s"]
    if np.any(np.diff(time) <= 0):
        raise ValueError("time_vector_not_strictly_increasing")
    period = float(measurement["clock_period_s"])
    start, stop = map(float, measurement["sample_window_relative_s"])
    warmup = int(measurement["warmup_cycles"])
    if not (_positive(period) and 0 <= start < stop <= period and warmup >= 0):
        raise ValueError("sample_window_configuration_invalid")
    ncycles = int(math.floor((time[-1] + 1e-15) / period))
    if ncycles - warmup < 12:
        raise ValueError("insufficient_settled_cycles")
    inp = _signal(wave, list(measurement["input_nodes"]))
    out = _signal(wave, list(measurement["output_nodes"]))
    times: list[float] = []
    inputs: list[float] = []
    outputs: list[float] = []
    clock_good = True
    for cycle in range(warmup, ncycles):
        mask = (time >= cycle * period + start) & (time <= cycle * period + stop)
        if not np.any(mask):
            raise ValueError("sample_window_missing")
        times.append(float(np.mean(time[mask])))
        inputs.append(float(np.mean(inp[mask])))
        outputs.append(float(np.mean(out[mask])))
        for name, expectation in measurement.get("clock_expectations", {}).items():
            value = float(np.mean(wave[name][mask]))
            if expectation["state"] == "high":
                clock_good &= value > float(expectation["threshold_v"])
            else:
                clock_good &= value < float(expectation["threshold_v"])
    t, x, y = np.asarray(times), np.asarray(inputs), np.asarray(outputs)
    fi, fo = _fit(t, x, frequency_hz), _fit(t, y, frequency_hz)
    mid = len(t) // 2
    fif, fib = _fit(t[:mid], x[:mid], frequency_hz), _fit(t[mid:], x[mid:], frequency_hz)
    fof, fob = _fit(t[:mid], y[:mid], frequency_hz), _fit(t[mid:], y[mid:], frequency_hz)
    def ratio(a: Mapping[str, Any], b: Mapping[str, Any]) -> float | None:
        return float(a["amplitude_v"] / b["amplitude_v"]) if a["residual_ratio"] is not None and b["residual_ratio"] is not None else None
    gain = ratio(fo, fi)
    front, back = ratio(fof, fif), ratio(fob, fib)
    front_db, back_db = _gain_db(front), _gain_db(back)
    db_difference = abs(front_db - back_db) if front_db is not None and back_db is not None else None
    quality = measurement.get("measurement_quality", {})
    residual_limit = float(quality.get("residual_ratio_max", 0.05))
    consistency_limit = float(quality.get("front_back_gain_difference_db_max", 0.1))
    reasons = []
    if not clock_good:
        reasons.append("sampling_clock_invalid")
    if fi["residual_ratio"] is None or fo["residual_ratio"] is None:
        reasons.append("fitted_amplitude_unresolvable")
    elif fi["residual_ratio"] > residual_limit or fo["residual_ratio"] > residual_limit:
        reasons.append("normalized_residual_exceeds_provisional_limit")
    if db_difference is None or db_difference > consistency_limit:
        reasons.append("front_back_gain_difference_exceeds_provisional_limit")
    return {
        "frequency_hz": float(frequency_hz), "input_fitted_amplitude_v": fi["amplitude_v"],
        "output_fitted_amplitude_v": fo["amplitude_v"],
        "gain_v_per_v": gain if not reasons else None,
        "gain_db": _gain_db(gain) if not reasons else None,
        "phase_rad": float((fo["phase_rad"] - fi["phase_rad"] + math.pi) % (2 * math.pi) - math.pi) if not reasons else None,
        "input_residual_ratio": fi["residual_ratio"], "output_residual_ratio": fo["residual_ratio"],
        "front_gain_v_per_v": front, "back_gain_v_per_v": back,
        "front_back_gain_difference_db": db_difference,
        "steady_state_valid": bool(db_difference is not None and db_difference <= consistency_limit),
        "clock_valid": bool(clock_good), "measurement_valid": not reasons,
        "failure_reason": ";".join(reasons) if reasons else None,
        "settled_cycles": len(t),
    }


def estimate_passband(points: list[Mapping[str, Any]], filter_type: str,
                      target_hz: float, tolerance_db: float) -> dict[str, Any]:
    """Choose the longest valid contiguous plateau on the configured passband side."""
    side = sorted((p for p in points if (p["frequency_hz"] < target_hz if filter_type == "lowpass"
                   else p["frequency_hz"] > target_hz)), key=lambda p: p["frequency_hz"])
    segments: list[list[Mapping[str, Any]]] = []
    current: list[Mapping[str, Any]] = []
    for point in side:
        if not point["measurement_valid"]:
            if current:
                segments.append(current)
            current = []
        else:
            current.append(point)
    if current:
        segments.append(current)
    best: list[Mapping[str, Any]] = []
    for segment in segments:
        for i in range(len(segment)):
            for j in range(i + 2, len(segment) + 1):
                candidate = segment[i:j]
                gains = [p["gain_db"] for p in candidate]
                if max(gains) - min(gains) <= tolerance_db and len(candidate) > len(best):
                    best = candidate
    if not best:
        return {"valid": False, "gain_db": None, "frequencies_hz": [], "spread_db": None}
    gains = [p["gain_db"] for p in best]
    return {"valid": True, "gain_db": float(np.median(gains)),
            "frequencies_hz": [p["frequency_hz"] for p in best],
            "spread_db": max(gains) - min(gains)}


def crossing_bracket(points: list[Mapping[str, Any]], filter_type: str,
                     level_db: float) -> tuple[float, float] | None:
    ordered = sorted(points, key=lambda p: p["frequency_hz"])
    for low, high in zip(ordered, ordered[1:]):
        if not low["measurement_valid"] or not high["measurement_valid"]:
            continue  # An invalid frequency may not be bridged as measured evidence.
        a, b = low["gain_db"] - level_db, high["gain_db"] - level_db
        if (a >= 0 >= b if filter_type == "lowpass" else a <= 0 <= b):
            return float(low["frequency_hz"]), float(high["frequency_hz"])
    return None


def _power(waveforms: Mapping[str, Any], measurement: Mapping[str, Any]) -> tuple[float | None, dict[str, Any]]:
    sources = measurement.get("supply_sources", [])
    if not sources:
        return None, {"reason": "supply_source_current_traces_not_configured"}
    time = np.asarray(waveforms["time_s"], dtype=float)
    period = float(measurement["clock_period_s"])
    cycles = int(measurement.get("power_cycles", 20))
    end_cycle = int(math.floor((time[-1] + 1e-15) / period))
    start_cycle = end_cycle - cycles
    if start_cycle < int(measurement["warmup_cycles"]):
        return None, {"reason": "insufficient_integer_power_cycles"}
    mask = (time >= start_cycle * period) & (time <= end_cycle * period)
    if np.count_nonzero(mask) < 2:
        return None, {"reason": "power_window_missing"}
    power = np.zeros(np.count_nonzero(mask))
    for source in sources:
        vname, iname = source["voltage_trace"], source["current_trace"]
        if vname not in waveforms or iname not in waveforms:
            return None, {"reason": "supply_trace_missing", "source": source["name"]}
        voltage = np.asarray(waveforms[vname], dtype=float)[mask]
        current = np.asarray(waveforms[iname], dtype=float)[mask]
        if not np.isfinite(voltage).all() or not np.isfinite(current).all():
            return None, {"reason": "supply_trace_nonfinite"}
        power += -voltage * current  # SPICE source current enters positive terminal.
    # Explicit trapezoids work with both the NumPy 1.x base and 2.x analog
    # environments (the latter removed np.trapz).
    power_time = time[mask]
    integral = np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(power_time))
    value = float(integral / (power_time[-1] - power_time[0]))
    if not math.isfinite(value):
        return None, {"reason": "power_nonfinite"}
    if value < 0:
        return None, {"reason": "net_power_export_or_source_polarity_review_required", "signed_w": value}
    return value, {"window_s": [start_cycle * period, end_cycle * period],
                   "included_supply_sources": [s["name"] for s in sources]}


def check_targets(metrics: Mapping[str, Any], targets: Mapping[str, Any]) -> tuple[bool, list[str]]:
    reasons = []
    for name, bounds in targets.items():
        value = metrics.get(name)
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            reasons.append(f"required_target_metric_unavailable:{name}")
            continue
        if "min" in bounds and value < bounds["min"] or "max" in bounds and value > bounds["max"]:
            reasons.append(f"target_not_met:{name}")
    return not reasons, reasons


class SCFilterEvaluatorV1:
    """Generic measurement engine; backend/fixture and parameter domains injected."""

    def __init__(self, config: Mapping[str, Any], backend: Any):
        self.config = dict(config)
        self.backend = backend

    def _validate(self, params: Mapping[str, Any]) -> None:
        cfg = self.config
        version = cfg.get("target_schema_version")
        if version not in (None, SCHEMA_VERSION):
            raise ValueError("unsupported_sc_filter_target_schema")
        if cfg.get("filter_type") not in ("lowpass", "highpass"):
            raise ValueError("unsupported_or_missing_filter_type")
        domains = cfg.get("parameter_bounds")
        if not domains or set(params) != set(domains):
            raise ValueError("optimization_parameter_identity_mismatch")
        for name, bounds in domains.items():
            value = params[name]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                raise ValueError(f"optimization_parameter_out_of_bounds:{name}")
        measure = cfg["measurement"]
        if not (_positive(measure["clock_period_s"]) and len(measure["input_nodes"]) in (1, 2)
                and len(measure["output_nodes"]) in (1, 2)):
            raise ValueError("measurement_config_invalid")
        target = cfg.get("target_cutoff_frequency_hz")
        if not _positive(target):
            raise ValueError("target_cutoff_frequency_invalid")
        safe = float(measure["alias_safe_max_frequency_hz"])
        if not (_positive(safe) and safe < 0.5 / measure["clock_period_s"]):
            raise ValueError("alias_safe_limit_invalid")
        probes = measure["required_probe_frequencies_hz"]
        if not probes or any(not _positive(f) or f >= safe for f in probes):
            raise ValueError("required_probe_frequency_invalid")
        if version == SCHEMA_VERSION:
            validate_two_point_config(cfg)
        search = measure.get("frequency_search_range_hz") or {}
        lower = search.get("min") or 0.1 * target
        upper = search.get("max") or 10 * target
        if not (_positive(lower) and _positive(upper) and lower < upper and lower < safe):
            raise ValueError("frequency_search_range_invalid")
        stop = measure.get("stopband_frequency_hz")
        if stop is not None and (not _positive(stop) or stop >= safe):
            raise ValueError("stopband_frequency_alias_invalid")
        quality = measure.get("measurement_quality", {})
        if not (_positive(quality.get("residual_ratio_max", 0.05))
                and _positive(quality.get("front_back_gain_difference_db_max", 0.1))
                and _positive(measure.get("passband_plateau_tolerance_db", 0.5))
                and _positive(measure.get("cutoff_relative_tolerance", 0.05))):
            raise ValueError("measurement_threshold_invalid")
        max_refine = measure.get("max_cutoff_refinement_points", 4)
        if not isinstance(max_refine, int) or not 0 <= max_refine <= 32:
            raise ValueError("cutoff_refinement_budget_invalid")
        for frequency in measure.get("coarse_frequencies_hz", []):
            if not _positive(frequency) or frequency >= safe:
                raise ValueError("coarse_frequency_alias_invalid")
        for expectation in measure.get("clock_expectations", {}).values():
            if expectation.get("state") not in ("high", "low") or not math.isfinite(float(expectation["threshold_v"])):
                raise ValueError("clock_expectation_invalid")
        for name, bounds in cfg.get("targets", {}).items():
            if name not in configured_metric_names(cfg) or not isinstance(bounds, Mapping) or not bounds or any(
                key not in ("min", "max") or not isinstance(value, (int, float)) or not math.isfinite(value)
                for key, value in bounds.items()):
                raise ValueError(f"target_structurally_invalid:{name}")

    def evaluate(self, params: Mapping[str, Any]) -> dict[str, Any]:
        started = perf_counter()
        cfg = self.config
        result: dict[str, Any] = {"parameter_valid": False, "simulation_valid": False,
            "functional_valid": False, "meets_spec": None,
            "metrics": {name: None for name in configured_metric_names(cfg)}, "frequency_response": [],
            "diagnostics": {"configured_filter_type": cfg.get("filter_type"),
                "measurement_quality_threshold_status": "PROVISIONAL"},
            "failure_reasons": [], "cost": {"physical_tran_attempts": 0,
                "successful_tran": 0, "failed_tran": 0, "retry_count": 0,
                "native_spice_runtime_s": 0.0, "coarse_probes": 0, "refinement_probes": 0,
                "replayed_waveform_points": 0}}
        if cfg.get("target_schema_version") == SCHEMA_VERSION:
            result["diagnostics"].update({"target_schema_version": SCHEMA_VERSION,
                "target_status": cfg.get("target_status", "experimental"),
                "reference_gain_valid": False, "comparison_gain_valid": False,
                "gain_separation_valid": False})
        try:
            self._validate(params)
        except (KeyError, TypeError, ValueError) as exc:
            result["failure_reasons"].append(f"parameter_or_config_invalid:{exc}")
            result["cost"]["evaluator_wall_s"] = perf_counter() - started
            return result
        result["parameter_valid"] = True
        measure = cfg["measurement"]
        v2 = cfg.get("target_schema_version") == SCHEMA_VERSION
        target = float(cfg["target_cutoff_frequency_hz"])
        safe = float(measure["alias_safe_max_frequency_hz"])
        requested = measure.get("frequency_search_range_hz") or {}
        requested_min = float(requested.get("min") or 0.1 * target)
        requested_max = float(requested.get("max") or 10 * target)
        effective_min, effective_max = max(requested_min, 1e-30), min(requested_max, safe * (1 - 1e-9))
        diag = result["diagnostics"]
        diag["requested_search_range_hz"] = [requested_min, requested_max]
        diag["effective_search_range_hz"] = [effective_min, effective_max]
        diag["search_range_truncation_reason"] = "alias_safe_max" if requested_max > effective_max else None
        points: dict[float, dict[str, Any]] = {}
        wave_by_frequency: dict[float, Mapping[str, Any]] = {}
        def run(frequency: float, role: str) -> dict[str, Any]:
            frequency = float(frequency)
            if v2:
                frequency = next((saved for saved in points if same_frequency(saved, frequency)), frequency)
            if frequency in points:
                points[frequency]["roles"].append(role)
                return points[frequency]
            result["cost"]["refinement_probes" if role == "refinement" else "coarse_probes"] += 1
            point: dict[str, Any] = {"frequency_hz": frequency, "roles": [role],
                                     "measurement_valid": False, "failure_reason": None}
            attempts_accounted = False
            try:
                raw = self.backend.run_point(params, frequency)
                attempts = int(raw.get("physical_attempts", 1))
                if attempts not in (0, 1):
                    raise ValueError("backend physical_attempts must be zero or one")
                result["cost"]["physical_tran_attempts"] += attempts
                attempts_accounted = True
                if attempts == 0:
                    result["cost"]["replayed_waveform_points"] += 1
                result["cost"]["native_spice_runtime_s"] += float(raw.get("spice_runtime_s", 0.0))
                result["cost"]["successful_tran"] += attempts
                point["spice_runtime_s"] = float(raw.get("spice_runtime_s", 0.0))
                point["provenance"] = raw.get("provenance")
                wave = raw["waveforms"]
                point.update(measure_frequency_point(wave, frequency, measure))
                wave_by_frequency[frequency] = wave
            except Exception as exc:
                # A thrown native call may already have entered SPICE; count it
                # conservatively unless this is an explicitly replay-only backend.
                if not attempts_accounted and not getattr(self.backend, "replay_only", False):
                    result["cost"]["physical_tran_attempts"] += 1
                if not attempts_accounted and not getattr(self.backend, "replay_only", False):
                    result["cost"]["failed_tran"] += 1
                point["failure_reason"] = f"simulation_or_waveform_invalid:{type(exc).__name__}:{exc}"
                point["simulation_failed"] = True
            points[frequency] = point
            return point
        required_frequencies = list(map(float, measure["required_probe_frequencies_hz"]))
        if v2:
            for frequency in (measure["reference_frequency_hz"], measure["comparison_frequency_hz"]):
                if not any(same_frequency(frequency, existing) for existing in required_frequencies):
                    required_frequencies.append(float(frequency))
        unique_required = []
        for frequency in required_frequencies:
            if not any(same_frequency(frequency, existing) for existing in unique_required):
                unique_required.append(frequency)
        for frequency in unique_required:
            run(frequency, "required")
        required = [points[float(f)] for f in unique_required]
        result["simulation_valid"] = all(not p.get("simulation_failed") for p in required)
        result["functional_valid"] = result["simulation_valid"] and all(p["measurement_valid"] for p in required)
        if not result["functional_valid"]:
            result["failure_reasons"].append("required_frequency_measurement_invalid")
        search_grid = measure.get("coarse_frequencies_hz")
        if search_grid is None:
            search_grid = [target * ratio for ratio in (0.5, 1, 2, 0.25, 4, 0.1, 10)]
        search_grid = [float(f) for f in search_grid if effective_min <= float(f) <= effective_max]
        tolerance = float(measure.get("passband_plateau_tolerance_db", 0.5))
        plateau = {"valid": False, "gain_db": None, "frequencies_hz": [], "spread_db": None}
        bracket = None
        for frequency in search_grid:
            run(frequency, "coarse_search")
            plateau = estimate_passband(list(points.values()), cfg["filter_type"], target, tolerance)
            if plateau["valid"]:
                bracket = crossing_bracket(list(points.values()), cfg["filter_type"], plateau["gain_db"] - 3.0103)
                if bracket:
                    break
        diag["passband_reference_valid"] = plateau["valid"]
        diag["passband_reference_frequencies_hz"] = plateau["frequencies_hz"]
        diag["passband_gain_spread_db"] = plateau["spread_db"]
        result["metrics"]["passband_gain_db"] = plateau["gain_db"]
        cutoff_reason = None
        if not plateau["valid"]:
            cutoff_reason = "no_valid_passband_reference"
        elif any(not p["measurement_valid"] for p in points.values()
                 if "coarse_search" in p["roles"] and "required" not in p["roles"]):
            cutoff_reason = "adaptive_point_measurement_invalid"
        elif not bracket:
            cutoff_reason = "no_crossing_within_search_range"
        else:
            rel_tol = float(measure.get("cutoff_relative_tolerance", 0.05))
            max_refine = int(measure.get("max_cutoff_refinement_points", 4))
            for _ in range(max_refine):
                low, high = bracket
                mid = math.sqrt(low * high)
                if (high - low) / mid <= rel_tol:
                    break
                point = run(mid, "refinement")
                if not point["measurement_valid"]:
                    cutoff_reason = "adaptive_point_measurement_invalid"
                    break
                updated = crossing_bracket(list(points.values()), cfg["filter_type"], plateau["gain_db"] - 3.0103)
                if updated is None:
                    cutoff_reason = "crossing_lost_during_refinement"
                    break
                bracket = updated
            if cutoff_reason is None:
                low, high = bracket
                if (high - low) / math.sqrt(low * high) > rel_tol:
                    cutoff_reason = "refinement_budget_exhausted_without_tolerance"
                else:
                    fc = math.sqrt(low * high)
                    result["metrics"]["cutoff_frequency_hz"] = fc
                    result["metrics"]["cutoff_frequency_error"] = abs(fc - target) / target
        diag["cutoff_extraction_valid"] = cutoff_reason is None
        diag["cutoff_failure_reason"] = cutoff_reason
        diag["cutoff_bracket_hz"] = list(bracket) if bracket else None
        stop = measure.get("stopband_frequency_hz")
        if stop is not None and _positive(stop) and stop < safe:
            point = run(float(stop), "stopband")
            if plateau["valid"] and point["measurement_valid"]:
                result["metrics"]["stopband_attenuation_db"] = plateau["gain_db"] - point["gain_db"]
        diag["stopband_measurement_valid"] = result["metrics"]["stopband_attenuation_db"] is not None
        if measure.get("average_power_enabled", False):
            for frequency in measure["required_probe_frequencies_hz"]:
                if float(frequency) in wave_by_frequency:
                    power, power_diag = _power(wave_by_frequency[float(frequency)], measure)
                    diag["power_details"] = power_diag
                    if power is not None:
                        result["metrics"]["average_power_w"] = power
                    break
        diag["power_measurement_valid"] = result["metrics"]["average_power_w"] is not None
        if measure.get("power_interpretation"):
            diag["power_interpretation"] = measure["power_interpretation"]
        ordered = sorted(points.values(), key=lambda p: p["frequency_hz"])
        result["frequency_response"] = ordered
        if v2:
            values, flags = two_point_metrics(ordered, measure["reference_frequency_hz"],
                                              measure["comparison_frequency_hz"])
            result["metrics"].update(values)
            diag.update(flags)
            diag.update({"target_schema_version": SCHEMA_VERSION,
                         "target_status": cfg.get("target_status", "experimental"),
                         "reference_frequency_hz": float(measure["reference_frequency_hz"]),
                         "comparison_frequency_hz": float(measure["comparison_frequency_hz"])})
        diag["cutoff_search_points_hz"] = [p["frequency_hz"] for p in ordered if "coarse_search" in p["roles"] or "refinement" in p["roles"]]
        diag["required_probe_results"] = [p for p in ordered if "required" in p["roles"]]
        valid = [p for p in ordered if p["measurement_valid"]]
        if len(valid) >= 2:
            diffs = [b["gain_db"] - a["gain_db"] for a, b in zip(valid, valid[1:])]
            diag["observed_response_trend"] = ("highpass_like" if all(d >= 0 for d in diffs) else
                "lowpass_like" if all(d <= 0 for d in diffs) else "non_monotonic")
        else:
            diag["observed_response_trend"] = "inconclusive"
        if any(p.get("simulation_failed") for p in ordered):
            # A failed adaptive probe does not invalidate completed required probes.
            diag["adaptive_simulation_failures"] = [p["frequency_hz"] for p in ordered if p.get("simulation_failed")]
        meets, reasons = check_targets(result["metrics"], cfg.get("targets", {}))
        result["meets_spec"] = bool(result["functional_valid"] and meets) if cfg.get("targets") else None
        result["failure_reasons"].extend(reasons)
        result["cost"]["evaluator_wall_s"] = perf_counter() - started
        return result
