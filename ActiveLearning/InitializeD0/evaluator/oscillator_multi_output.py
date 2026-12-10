"""Thin two-pair LC measurement adapter; no simulation or independent oscillator math."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping

import numpy as np

from ActiveLearning.InitializeD0.evaluator.oscillator_evaluator import (
    METRIC_NAMES, OscillatorEvaluationResult, OscillatorMeasurementConfig,
    OscillatorMeasurementError, OscillatorWaveformUnavailable,
    _vector, measure_oscillator_waveforms,
)


def _wrapped_degrees(value: float) -> float:
    return float((value + 180.0) % 360.0 - 180.0)


def _phase_difference(t: np.ndarray, first: np.ndarray, second: np.ndarray,
                      frequency_hz: float) -> float | None:
    # A diagnostic sinusoidal projection, matching the differential core's
    # phase convention; it never participates in functional validity.
    omega = 2 * math.pi * frequency_hz
    basis = np.column_stack((np.sin(omega * (t - t[0])),
                             np.cos(omega * (t - t[0])), np.ones(len(t))))
    fit_a, fit_b = (np.linalg.lstsq(basis, trace, rcond=None)[0]
                    for trace in (first, second))
    if min(np.hypot(*fit_a[:2]), np.hypot(*fit_b[:2])) <= np.finfo(float).eps:
        return None
    return _wrapped_degrees(math.degrees(
        math.atan2(fit_a[1], fit_a[0]) - math.atan2(fit_b[1], fit_b[0])
    ))


def measure_multi_output(
    waveforms: Mapping[str, Any], config: OscillatorMeasurementConfig,
    *, frequency_target_hz: float | None = None,
) -> OscillatorEvaluationResult:
    """Measure both configured pairs with the unchanged LC differential core."""
    if not isinstance(waveforms, Mapping):
        raise OscillatorWaveformUnavailable("required waveforms missing")
    t = _vector(waveforms, "time_s")
    nodes = [_vector(waveforms, f"node__{name.casefold()}") for name in config.output_nodes]
    if any(len(node) != len(t) for node in nodes) or np.any(np.diff(t) <= 0):
        raise OscillatorMeasurementError("multi-output waveform lengths or time ordering invalid")
    pair_results = []
    for pair in config.differential_pairs:
        pair_config = replace(config, mode="lc_differential", output_nodes=tuple(pair),
                              differential_pairs=())
        pair_results.append(measure_oscillator_waveforms(
            waveforms, pair_config, frequency_target_hz=frequency_target_hz,
        ))
    first, second = pair_results
    f1 = first.metrics["oscillation_frequency_hz"]
    f2 = second.metrics["oscillation_frequency_hz"]
    mismatch = (abs(f1 - f2) / ((f1 + f2) / 2)
                if f1 is not None and f2 is not None else None)
    # Reuse the existing per-period stability tolerance for inter-pair
    # agreement; this is a numerical credibility gate, not an AL target.
    tolerance = config.policy.period_relative_std_max
    consistent = mismatch is not None and mismatch <= tolerance
    frequency = (float((f1 + f2) / 2) if consistent else None)
    vpp1, vpp2 = first.metrics["output_vpp"], second.metrics["output_vpp"]
    startup1, startup2 = first.metrics["startup_time_s"], second.metrics["startup_time_s"]
    metrics = {
        "oscillation_frequency_hz": frequency,
        "output_vpp": min(vpp1, vpp2),
        "period_relative_std": max(first.metrics["period_relative_std"],
                                   second.metrics["period_relative_std"])
        if all(result.metrics["period_relative_std"] is not None for result in pair_results) else None,
        "amplitude_relative_std": max(first.metrics["amplitude_relative_std"],
                                      second.metrics["amplitude_relative_std"])
        if all(result.metrics["amplitude_relative_std"] is not None for result in pair_results) else None,
        "startup_time_s": max(startup1, startup2)
        if startup1 is not None and startup2 is not None else None,
        "valid_cycle_count": min(first.metrics["valid_cycle_count"],
                                 second.metrics["valid_cycle_count"]),
        "frequency_error": (abs(frequency - frequency_target_hz) / frequency_target_hz
                            if frequency is not None and frequency_target_hz is not None else None),
    }
    mask = (t >= config.steady_start_s) & (t <= config.expected_end_s)
    ta = t[mask]
    diff1, diff2 = (nodes[0] - nodes[1])[mask], (nodes[2] - nodes[3])[mask]
    phase = None
    phase_drift = None
    if frequency is not None and len(ta) >= 6:
        phase = _phase_difference(ta, diff1, diff2, frequency)
        midpoint = len(ta) // 2
        early = _phase_difference(ta[:midpoint], diff1[:midpoint], diff2[:midpoint], frequency)
        late = _phase_difference(ta[midpoint:], diff1[midpoint:], diff2[midpoint:], frequency)
        if early is not None and late is not None:
            phase_drift = abs(_wrapped_degrees(late - early))
    diagnostics = {
        "measurement_mode": "lc_multi_output",
        "differential_pairs": [list(pair) for pair in config.differential_pairs],
        "pair_1": {"metrics": dict(first.metrics), "diagnostics": dict(first.diagnostics),
                   "measurement_valid": first.measurement_valid,
                   "functional_valid": first.functional_valid,
                   "failure_reasons": list(first.failure_reasons)},
        "pair_2": {"metrics": dict(second.metrics), "diagnostics": dict(second.diagnostics),
                   "measurement_valid": second.measurement_valid,
                   "functional_valid": second.functional_valid,
                   "failure_reasons": list(second.failure_reasons)},
        "frequency_relative_mismatch": mismatch,
        "frequency_consistency_max_relative_mismatch": tolerance,
        "pair_frequency_consistent": consistent,
        "differential_vpp_balance": min(vpp1, vpp2) / max(vpp1, vpp2)
        if max(vpp1, vpp2) > 0 else None,
        "inter_pair_phase_difference_deg": phase,
        "inter_pair_phase_drift_deg": phase_drift,
        "inter_pair_phase_method": "sinusoidal least-squares projection, full and half steady windows",
        "inter_pair_phase_role": "diagnostic_only",
        "per_node_vpp": {name: float(np.ptp(node[mask]))
                         for name, node in zip(config.output_nodes, nodes)},
        "supply_range_violation": bool(first.diagnostics["supply_range_violation"]
                                       or second.diagnostics["supply_range_violation"]),
        "supply_range_v": [config.vss_v, config.vdd_v],
        "aggregate_frequency_rule": "mean of both measured frequencies only when consistent",
        "aggregate_vpp_rule": "minimum differential Vpp across both pairs",
    }
    reasons = tuple(f"pair_{index}:{reason}" for index, result in enumerate(pair_results, 1)
                    for reason in result.failure_reasons)
    if mismatch is not None and not consistent:
        reasons += ("pair_frequency_mismatch",)
    return OscillatorEvaluationResult(
        metrics=metrics,
        metric_status={name: "measured" if metrics[name] is not None else "not_evaluated"
                       for name in METRIC_NAMES},
        diagnostics=diagnostics, parameter_valid=None, simulation_valid=None,
        measurement_valid=first.measurement_valid and second.measurement_valid,
        functional_valid=first.functional_valid and second.functional_valid and consistent,
        meets_spec=None, failure_reasons=reasons,
    )
