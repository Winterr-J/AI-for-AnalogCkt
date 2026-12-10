"""Oscillator Core V1: one scalar-waveform core and an injected TRAN backend.

LC differential, LC multi-output, LC single-ended and Ring measurement modes are implemented. The backend owns the
physical fixture, execution and attempt ledger; importing this module runs no
simulation. The policy values are diagnostic inputs, not production thresholds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters
from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec


METRIC_NAMES = (
    "oscillation_frequency_hz", "output_vpp", "period_relative_std",
    "amplitude_relative_std", "startup_time_s", "valid_cycle_count",
    "frequency_error",
)
RING_METRIC_NAMES = METRIC_NAMES + ("duty_cycle",)

# Measurement-credibility limits, deliberately independent of target_specs.
# A complete cycle is a rising-to-rising interval under the existing LC rule.
_ADAPTIVE_MIN_STABLE_CYCLES = 20
_ADAPTIVE_PERIOD_RELATIVE_STD_MAX = 0.01
_ADAPTIVE_AMPLITUDE_RELATIVE_STD_MAX = 0.02


class OscillatorMeasurementError(ValueError):
    """A returned waveform cannot support the requested measurement."""


class OscillatorWaveformUnavailable(OscillatorMeasurementError):
    """A required trace or requested TRAN interval was not returned."""


@dataclass(frozen=True)
class OscillatorAnalysisPolicy:
    minimum_vpp_v: float
    minimum_cycles: int
    period_relative_std_max: float
    amplitude_relative_std_max: float
    last_to_first_amplitude_ratio_min: float
    rail_near_fraction_of_vdd: float
    rail_clamp_min_periods: int
    minimum_samples_per_period: int

    def __post_init__(self) -> None:
        positive = (self.minimum_vpp_v, self.period_relative_std_max,
                    self.amplitude_relative_std_max,
                    self.last_to_first_amplitude_ratio_min,
                    self.rail_near_fraction_of_vdd)
        if any(not math.isfinite(x) or x <= 0 for x in positive):
            raise ValueError("oscillator diagnostic limits must be finite and positive")
        if any(type(x) is not int or x <= 0 for x in (
            self.minimum_cycles, self.rail_clamp_min_periods,
            self.minimum_samples_per_period,
        )):
            raise ValueError("oscillator diagnostic counts must be positive integers")


@dataclass(frozen=True)
class OscillatorMeasurementConfig:
    circuit_id: str
    mode: str
    output_nodes: tuple[str, ...]
    vdd_v: float
    vss_v: float
    steady_start_s: float
    expected_end_s: float
    startup_reference_s: float
    policy: OscillatorAnalysisPolicy
    supply_range_tolerance_v: float = 0.0
    phase_nodes: tuple[str, ...] = ()
    feedback_node: str | None = None
    bias_conditions: Mapping[str, float] = field(default_factory=dict)
    transient_step_s: float | None = None
    transient_max_step_s: float | None = None
    fixture_sha256: str | None = None
    fixture_provenance: Mapping[str, Any] = field(default_factory=dict)
    measurement_window_mode: str = "fixed_v1"
    differential_pairs: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in ("lc_differential", "lc_multi_output", "lc_single_ended", "ring"):
            raise NotImplementedError(f"oscillator measurement mode not implemented: {self.mode}")
        if self.measurement_window_mode not in ("fixed_v1", "adaptive_v2"):
            raise ValueError("unrecognized oscillator measurement window mode")
        if self.measurement_window_mode == "adaptive_v2" and self.mode != "lc_single_ended":
            raise ValueError("adaptive_v2 is limited to lc_single_ended")
        expected_nodes = 4 if self.mode == "lc_multi_output" else (2 if self.mode == "lc_differential" else 1)
        if (not self.circuit_id or len(self.output_nodes) != expected_nodes
                or not all(isinstance(x, str) and x for x in self.output_nodes)
                or len({x.casefold() for x in self.output_nodes}) != expected_nodes):
            raise ValueError(f"{self.mode} requires {expected_nodes} distinct output node(s)")
        if self.mode == "lc_multi_output":
            if (len(self.differential_pairs) != 2
                    or any(not isinstance(pair, (tuple, list)) or len(pair) != 2
                           for pair in self.differential_pairs)
                    or any(not isinstance(node, str) or not node
                           for pair in self.differential_pairs for node in pair)
                    or tuple(node.casefold() for pair in self.differential_pairs for node in pair)
                       != tuple(node.casefold() for node in self.output_nodes)):
                raise ValueError("lc_multi_output requires two ordered, disjoint differential pairs")
        elif self.differential_pairs:
            raise ValueError("differential_pairs is limited to lc_multi_output")
        if (self.mode != "ring" and self.phase_nodes
                or any(not isinstance(x, str) or not x for x in self.phase_nodes)
                or len({x.casefold() for x in (*self.output_nodes, *self.phase_nodes)})
                   != len(self.output_nodes) + len(self.phase_nodes)):
            raise ValueError("invalid optional Ring phase nodes")
        if self.feedback_node is not None and (
            self.mode != "lc_single_ended" or not isinstance(self.feedback_node, str)
            or not self.feedback_node or self.feedback_node.casefold() in
            {node.casefold() for node in self.output_nodes}
        ):
            raise ValueError("invalid optional LC feedback node")
        if not isinstance(self.bias_conditions, Mapping) or any(
            not isinstance(name, str) or not name
            or isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for name, value in self.bias_conditions.items()
        ):
            raise ValueError("invalid configured bias conditions")
        values = (self.vdd_v, self.vss_v, self.steady_start_s,
                  self.expected_end_s, self.startup_reference_s,
                  self.supply_range_tolerance_v)
        if any(not math.isfinite(x) for x in values):
            raise ValueError("oscillator measurement configuration must be finite")
        if not (self.vss_v < self.vdd_v and 0 <= self.startup_reference_s
                <= self.steady_start_s < self.expected_end_s
                and self.supply_range_tolerance_v >= 0):
            raise ValueError("invalid oscillator rails or analysis window")
        for value in (self.transient_step_s, self.transient_max_step_s):
            if value is not None and (not math.isfinite(value) or value <= 0
                                      or value >= self.expected_end_s):
                raise ValueError("invalid oscillator TRAN step")
        if (self.transient_step_s is not None and self.transient_max_step_s is not None
                and self.transient_step_s > self.transient_max_step_s):
            raise ValueError("oscillator TRAN step exceeds maximum step")

    @classmethod
    def from_canary_fixture(
        cls, path: str | Path, *, output_nodes: tuple[str, ...],
        phase_nodes: tuple[str, ...] = (),
        feedback_node: str | None = None,
        bias_conditions: Mapping[str, float] | None = None,
    ) -> OscillatorMeasurementConfig:
        """Load a reviewed diagnostic fixture without embedding its values in Core."""
        fixture_bytes = Path(path).read_bytes()
        fixture = json.loads(fixture_bytes)
        schema = fixture.get("schema")
        if schema not in ("osc0673_bounded_tran_canary_v1", "osc0279_bounded_tran_canary_v1",
                          "osc0296_single_ended_lc_canary_v1", "osc0970_bjt_lc_canary_v1"):
            raise ValueError("unrecognized oscillator canary fixture")
        expected_id = {"osc0673_bounded_tran_canary_v1": "circuit_0673",
                       "osc0279_bounded_tran_canary_v1": "circuit_0279",
                       "osc0296_single_ended_lc_canary_v1": "circuit_0296",
                       "osc0970_bjt_lc_canary_v1": "circuit_0970"}[schema]
        if fixture.get("circuit_id") != expected_id:
            raise ValueError("oscillator fixture schema/circuit mismatch")
        mode = {"osc0279_bounded_tran_canary_v1": "ring",
                "osc0296_single_ended_lc_canary_v1": "lc_single_ended"}.get(schema, "lc_differential")
        thresholds = dict(fixture["diagnostic_thresholds"])
        return cls(
            circuit_id=fixture["circuit_id"], mode=mode,
            output_nodes=output_nodes, vdd_v=float(fixture["vdd_v"]),
            vss_v=float(fixture.get("vss_v", 0.0)),
            steady_start_s=float(fixture["transient"]["analysis_start_s"]),
            expected_end_s=float(fixture["transient"]["end_s"]),
            startup_reference_s=float(fixture.get("supply_ramp_s", 0.0)),
            policy=OscillatorAnalysisPolicy(
                minimum_vpp_v=float(thresholds["minimum_vpp_v"]),
                minimum_cycles=int(thresholds["minimum_cycles"]),
                period_relative_std_max=float(thresholds["period_relative_std_max"]),
                amplitude_relative_std_max=float(thresholds["amplitude_relative_std_max"]),
                last_to_first_amplitude_ratio_min=float(thresholds["last_to_first_amplitude_ratio_min"]),
                rail_near_fraction_of_vdd=float(thresholds["rail_near_fraction_of_vdd"]),
                rail_clamp_min_periods=int(thresholds["rail_clamp_min_periods"]),
                minimum_samples_per_period=int(thresholds["minimum_samples_per_period"]),
            ),
            phase_nodes=phase_nodes,
            feedback_node=feedback_node,
            bias_conditions={} if bias_conditions is None else dict(bias_conditions),
            transient_step_s=float(fixture["transient"]["step_s"]),
            transient_max_step_s=float(fixture["transient"]["max_step_s"]),
            fixture_sha256=hashlib.sha256(fixture_bytes).hexdigest(),
            fixture_provenance=dict(fixture.get("provenance") or {}),
        )


@dataclass(frozen=True)
class OscillatorTransientResult:
    waveforms: Mapping[str, Sequence[float]] | None
    simulation_valid: bool
    attempted_analyses: int | None
    completed_analyses: int | None
    elapsed_seconds: float | None = None
    failure_reason: str | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


class OscillatorBackend(Protocol):
    def run_transient(
        self, params: Mapping[str, float], config: OscillatorMeasurementConfig,
    ) -> OscillatorTransientResult: ...


@dataclass(frozen=True)
class OscillatorEvaluationResult:
    metrics: Mapping[str, float | int | None]
    metric_status: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    parameter_valid: bool | None
    simulation_valid: bool | None
    measurement_valid: bool
    functional_valid: bool
    meets_spec: bool | None
    failure_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _vector(waveforms: Mapping[str, Any], name: str) -> np.ndarray:
    if name not in waveforms:
        raise OscillatorWaveformUnavailable(f"required waveform missing: {name}")
    try:
        vector = np.asarray(waveforms[name], dtype=float)
    except (TypeError, ValueError) as error:
        raise OscillatorMeasurementError(f"invalid waveform: {name}") from error
    if vector.ndim != 1 or vector.size < 3 or not np.isfinite(vector).all():
        raise OscillatorMeasurementError(f"invalid waveform: {name}")
    return vector


def _required_waveforms(waveforms: Mapping[str, Any], config: OscillatorMeasurementConfig):
    if not isinstance(waveforms, Mapping):
        raise OscillatorWaveformUnavailable("required waveforms missing")
    names = ("time_s", *(f"node__{node.casefold()}" for node in config.output_nodes))
    t, a, b = (_vector(waveforms, name) for name in names)
    if len(t) != len(a) or len(t) != len(b) or np.any(np.diff(t) <= 0):
        raise OscillatorMeasurementError("waveform lengths or time ordering invalid")
    if t[0] > config.steady_start_s or t[-1] < config.expected_end_s * (1 - 1e-3):
        raise OscillatorWaveformUnavailable("transient does not cover analysis window")
    return t, a, b


def _ring_required_waveforms(waveforms: Mapping[str, Any], config: OscillatorMeasurementConfig):
    if not isinstance(waveforms, Mapping):
        raise OscillatorWaveformUnavailable("required waveforms missing")
    t = _vector(waveforms, "time_s")
    y = _vector(waveforms, f"node__{config.output_nodes[0].casefold()}")
    if len(t) != len(y) or np.any(np.diff(t) <= 0):
        raise OscillatorMeasurementError("waveform lengths or time ordering invalid")
    if t[0] > config.steady_start_s or t[-1] < config.expected_end_s * (1 - 1e-3):
        raise OscillatorWaveformUnavailable("transient does not cover analysis window")
    return t, y


def _edge_times(t: np.ndarray, y: np.ndarray, level: float, *, rising: bool) -> np.ndarray:
    indices = np.flatnonzero(
        ((y[:-1] < level) & (y[1:] >= level)) if rising
        else ((y[:-1] > level) & (y[1:] <= level))
    )
    return t[indices] + (level - y[indices]) * (t[indices + 1] - t[indices]) / (
        y[indices + 1] - y[indices]
    )


def _ring_edge_diagnostics(
    t: np.ndarray, y: np.ndarray, level: float,
) -> tuple[dict[str, float | int | None], dict[str, Any]]:
    rise = _edge_times(t, y, level, rising=True)
    fall = _edge_times(t, y, level, rising=False)
    rising_periods, falling_periods = np.diff(rise), np.diff(fall)
    rising_frequency = 1 / float(np.mean(rising_periods)) if len(rising_periods) else None
    falling_frequency = 1 / float(np.mean(falling_periods)) if len(falling_periods) else None
    # Each complete same-polarity interval contributes one period estimate.
    # The common frequency is the inverse mean of *all* rising/falling periods.
    all_periods = np.r_[rising_periods, falling_periods]
    common_frequency = 1 / float(np.mean(all_periods)) if len(all_periods) else None
    high_fractions = []
    for lo, hi in zip(rise[:-1], rise[1:]):
        falling_inside = fall[(fall > lo) & (fall < hi)]
        if len(falling_inside) == 1:
            high_fractions.append((falling_inside[0] - lo) / (hi - lo))
    edge_diff = (abs(rising_frequency - falling_frequency) / common_frequency
                 if rising_frequency is not None and falling_frequency is not None else None)
    return {"oscillation_frequency_hz": common_frequency,
            "duty_cycle": float(np.mean(high_fractions)) if high_fractions else None}, {
        "rising_edge_frequency_hz": rising_frequency,
        "falling_edge_frequency_hz": falling_frequency,
        "edge_frequency_relative_difference": edge_diff,
        "rising_period_relative_std": (float(np.std(rising_periods) / np.mean(rising_periods))
                                        if len(rising_periods) else None),
        "falling_period_relative_std": (float(np.std(falling_periods) / np.mean(falling_periods))
                                         if len(falling_periods) else None),
        "rising_edge_count": int(len(rise)), "falling_edge_count": int(len(fall)),
        "adaptive_edge_threshold_v": level,
        "frequency_combination_rule": "inverse mean of all complete rising and falling same-polarity periods",
    }


def _ring_phase_diagnostics(
    waveforms: Mapping[str, Any], config: OscillatorMeasurementConfig,
    time_s: np.ndarray, primary: np.ndarray,
) -> dict[str, Any]:
    if not config.phase_nodes:
        return {"phase_diagnostics_status": "not_configured", "stage_propagation": {}}
    nodes = (config.output_nodes[0], *config.phase_nodes)
    traces = {nodes[0]: primary}
    for node in config.phase_nodes:
        key = f"node__{node.casefold()}"
        if key not in waveforms:
            return {"phase_diagnostics_status": f"optional_waveform_missing:{node}",
                    "stage_propagation": {}}
        vector = _vector(waveforms, key)
        if len(vector) != len(time_s):
            raise OscillatorMeasurementError(f"optional waveform length invalid: {node}")
        traces[node] = vector
    mask = (time_s >= config.steady_start_s) & (time_s <= config.expected_end_s)
    t = time_s[mask]
    levels = {node: float((np.percentile(trace[mask], 5) + np.percentile(trace[mask], 95)) / 2)
              for node, trace in traces.items()}
    primary_rise = _edge_times(t, traces[nodes[0]][mask], levels[nodes[0]], rising=True)
    if len(primary_rise) < 2:
        return {"phase_diagnostics_status": "insufficient_primary_edges", "stage_propagation": {}}
    period = float(np.mean(np.diff(primary_rise)))
    stages = {}
    for upstream, downstream in zip(nodes, (*nodes[1:], nodes[0])):
        up = _edge_times(t, traces[upstream][mask], levels[upstream], rising=True)
        opposite = _edge_times(t, traces[downstream][mask], levels[downstream], rising=False)
        same_polarity = _edge_times(t, traces[downstream][mask], levels[downstream], rising=True)
        delays = []
        spacings = []
        for edge in up:
            following = opposite[(opposite > edge) & (opposite < edge + period / 2)]
            if len(following):
                delays.append(float((following[0] - edge) / period))
            next_rise = same_polarity[(same_polarity > edge) & (same_polarity < edge + period)]
            if len(next_rise):
                spacings.append(float((next_rise[0] - edge) / period))
        mean_delay = float(np.mean(delays)) if delays else None
        stages[f"{upstream}_to_{downstream}"] = {
            "opposite_transition_count": len(delays),
            "stage_delay_fraction_of_period": mean_delay,
            "inverting_transition_delay_deg": 360 * mean_delay if mean_delay is not None else None,
            "delay_relative_std": (float(np.std(delays) / mean_delay)
                                   if mean_delay is not None and mean_delay > 0 else None),
            "same_polarity_phase_spacing_deg": (360 * float(np.mean(spacings)) if spacings else None),
            "same_polarity_spacing_relative_std": (
                float(np.std(spacings) / np.mean(spacings)) if spacings and np.mean(spacings) > 0 else None
            ),
        }
    return {"phase_diagnostics_status": "measured",
            "transition_order": list(nodes) + [nodes[0]],
            "stage_propagation": stages}


def _lc_feedback_diagnostics(
    waveforms: Mapping[str, Any], config: OscillatorMeasurementConfig,
    time_s: np.ndarray, primary: np.ndarray, frequency_hz: float | None,
) -> dict[str, Any]:
    """Optional observation only; never changes Common Core validity."""
    result: dict[str, Any] = {
        "feedback_node": config.feedback_node,
        "feedback_node_vpp": None,
        "feedback_output_phase_difference_deg": None,
        "feedback_diagnostics_status": "not_configured",
    }
    if config.feedback_node is None:
        return result
    key = f"node__{config.feedback_node.casefold()}"
    if key not in waveforms:
        result["feedback_diagnostics_status"] = "optional_waveform_missing"
        return result
    try:
        feedback = _vector(waveforms, key)
        if len(feedback) != len(time_s):
            raise OscillatorMeasurementError(f"optional waveform length invalid: {key}")
    except OscillatorMeasurementError as error:
        result["feedback_diagnostics_status"] = f"optional_waveform_invalid:{error}"
        return result
    mask = (time_s >= config.steady_start_s) & (time_s <= config.expected_end_s)
    t, output, fb = time_s[mask], primary[mask], feedback[mask]
    result["feedback_node_vpp"] = float(np.ptp(fb))
    result["feedback_diagnostics_status"] = "measured"
    if frequency_hz is not None:
        omega = 2 * math.pi * frequency_hz
        basis = np.column_stack((np.sin(omega * t), np.cos(omega * t), np.ones(len(t))))
        output_fit, fb_fit = (np.linalg.lstsq(basis, v, rcond=None)[0] for v in (output, fb))
        if min(np.hypot(*output_fit[:2]), np.hypot(*fb_fit[:2])) > np.finfo(float).eps:
            difference = math.degrees(
                math.atan2(output_fit[1], output_fit[0])
                - math.atan2(fb_fit[1], fb_fit[0])
            )
            result["feedback_output_phase_difference_deg"] = float((difference + 180) % 360 - 180)
    return result


def _cycles(t: np.ndarray, y: np.ndarray, center: float):
    centered = y - center
    indices = np.flatnonzero((centered[:-1] <= 0) & (centered[1:] > 0))
    crossing = t[indices] - centered[indices] * (t[indices + 1] - t[indices]) / (
        centered[indices + 1] - centered[indices]
    )
    periods = np.diff(crossing)
    amplitudes = np.array([
        np.ptp(y[(t >= lo) & (t < hi)])
        if np.count_nonzero((t >= lo) & (t < hi)) >= 3 else math.nan
        for lo, hi in zip(crossing[:-1], crossing[1:])
    ])
    good = np.isfinite(amplitudes) & (periods > 0)
    return crossing[:-1][good], periods[good], amplitudes[good]


def _maximum_dwell(t: np.ndarray, near: np.ndarray) -> float:
    edges = np.diff(np.r_[False, near, False].astype(int))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1) - 1
    return float(max((t[stop] - t[start] for start, stop in zip(starts, stops)), default=0))


def _analyze_scalar_waveform(
    time_s: np.ndarray, signal_v: np.ndarray, config: OscillatorMeasurementConfig,
    *, rail_traces: Mapping[str, np.ndarray], center_override: float | None = None,
) -> tuple[dict[str, float | int | None], dict[str, Any], bool, bool, tuple[str, ...]]:
    """Extract common metrics without referring to oscillator node names."""
    policy = config.policy
    tail = (time_s >= config.steady_start_s) & (time_s <= config.expected_end_s)
    t, y = time_s[tail], signal_v[tail]
    if len(t) < 3:
        raise OscillatorMeasurementError("steady analysis window has too few samples")
    center = float(np.mean(y)) if center_override is None else center_override
    starts, periods, amplitudes = _cycles(t, y, center)
    count = len(periods)
    peak_to_peak = float(np.ptp(y))
    period = float(np.mean(periods)) if count else None
    period_cv = float(np.std(periods) / period) if period is not None else None
    mean_amplitude = float(np.mean(amplitudes)) if count else None
    amplitude_cv = float(np.std(amplitudes) / mean_amplitude) if mean_amplitude and mean_amplitude > 0 else None
    third = max(1, count // 3)
    amplitude_ratio = (float(np.mean(amplitudes[-third:]) / np.mean(amplitudes[:third]))
                       if count and np.mean(amplitudes[:third]) > 0 else None)
    samples_per_period = period / float(np.max(np.diff(t))) if period is not None else None
    width = policy.rail_near_fraction_of_vdd * (config.vdd_v - config.vss_v)
    rail_dwell = {
        name: _maximum_dwell(t, (np.abs(trace[tail] - config.vss_v) < width)
                              | (np.abs(trace[tail] - config.vdd_v) < width))
        for name, trace in rail_traces.items()
    }
    rail_clamped = bool(period is not None and any(
        dwell > policy.rail_clamp_min_periods * period for dwell in rail_dwell.values()
    ))
    # With no crossing, classify a static output at a rail without inventing a period.
    if period is None:
        rail_clamped = any(dwell >= t[-1] - t[0] for dwell in rail_dwell.values())
    measurement_valid = bool(
        count >= policy.minimum_cycles and peak_to_peak >= policy.minimum_vpp_v
        and samples_per_period is not None
        and samples_per_period >= policy.minimum_samples_per_period
    )
    sustained = bool(
        measurement_valid and not rail_clamped
        and period_cv is not None and period_cv <= policy.period_relative_std_max
        and amplitude_cv is not None and amplitude_cv <= policy.amplitude_relative_std_max
        and amplitude_ratio is not None
        and amplitude_ratio >= policy.last_to_first_amplitude_ratio_min
    )
    if sustained:
        classification = "sustained oscillation"
    elif rail_clamped:
        classification = "rail-clamped"
    elif peak_to_peak < policy.minimum_vpp_v:
        classification = "static/DC"
    elif count >= 3 and amplitude_ratio is not None and amplitude_ratio < policy.last_to_first_amplitude_ratio_min:
        classification = "decaying ringing"
    elif count < policy.minimum_cycles:
        classification = "insufficient cycles"
    else:
        classification = "numerically unresolved"
    startup_time = None
    if sustained:
        all_starts, all_periods, all_amplitudes = _cycles(time_s, signal_v, center)
        stable = ((all_starts >= config.startup_reference_s)
                  & (np.abs(all_periods / period - 1) <= policy.period_relative_std_max)
                  & (np.abs(all_amplitudes / mean_amplitude - 1) <= policy.amplitude_relative_std_max))
        bad = np.flatnonzero(~stable)
        index = int(bad[-1] + 1) if bad.size else 0
        if len(all_starts) - index >= policy.minimum_cycles:
            startup_time = float(all_starts[index])
    metrics: dict[str, float | int | None] = {
        "oscillation_frequency_hz": 1.0 / period if measurement_valid and period is not None else None,
        "output_vpp": peak_to_peak,
        "period_relative_std": period_cv,
        "amplitude_relative_std": amplitude_cv,
        "startup_time_s": startup_time,
        "valid_cycle_count": int(count if peak_to_peak >= policy.minimum_vpp_v else 0),
        "frequency_error": None,
    }
    diagnostics = {
        "waveform_class": classification,
        "oscillation_detected": bool(count >= policy.minimum_cycles and peak_to_peak >= policy.minimum_vpp_v),
        "sustained_oscillation": sustained,
        "rail_clamped": rail_clamped,
        "rail_dwell_s": rail_dwell,
        "waveform_min_v": float(np.min(y)), "waveform_max_v": float(np.max(y)),
        "analysis_window_s": [float(t[0]), float(t[-1])],
        "steady_start_s": config.steady_start_s,
        "startup_reference_s": config.startup_reference_s,
        "last_to_first_cycle_amplitude_ratio": amplitude_ratio,
        "samples_per_period_minimum": samples_per_period,
        "threshold_status": "diagnostic_only_not_production",
        "fft_peak_hz": None,
        "fft_crossing_relative_difference": None,
    }
    if measurement_valid and period is not None:
        uniform = np.linspace(t[0], t[-1], len(t))
        signal = np.interp(uniform, t, y)
        spectrum = np.abs(np.fft.rfft((signal - np.mean(signal)) * np.hanning(len(signal))))
        frequencies = np.fft.rfftfreq(len(signal), uniform[1] - uniform[0])
        fft_peak = float(frequencies[1 + np.argmax(spectrum[1:])])
        diagnostics["fft_peak_hz"] = fft_peak
        diagnostics["fft_crossing_relative_difference"] = abs(fft_peak - 1 / period) * period
    reasons = () if sustained else (classification,)
    return metrics, diagnostics, measurement_valid, sustained, reasons


def _select_adaptive_lc_suffix(
    time_s: np.ndarray, signal_v: np.ndarray, config: OscillatorMeasurementConfig,
    rail_traces: Mapping[str, np.ndarray],
) -> tuple[OscillatorMeasurementConfig | None, tuple | None, str, int]:
    """Find the earliest credible suffix from cycle boundaries, without a target.

    The final quarter establishes only the crossing level. Every candidate ends
    at the same frozen TRAN endpoint; no simulation or waveform extension occurs.
    """
    mask = (time_s >= config.steady_start_s) & (time_s <= config.expected_end_s)
    t, y = time_s[mask], signal_v[mask]
    if len(t) < 3:
        return None, None, "INSUFFICIENT_STABLE_CYCLES", 0
    final_quarter = t >= t[0] + 0.75 * (t[-1] - t[0])
    crossing_level = float(np.mean(y[final_quarter]))
    starts, periods, amplitudes = _cycles(t, y, crossing_level)
    minimum = max(config.policy.minimum_cycles, _ADAPTIVE_MIN_STABLE_CYCLES)
    if len(periods) < minimum:
        return None, None, "INSUFFICIENT_STABLE_CYCLES", len(periods)
    boundaries = [config.steady_start_s, *(float(start) for start in starts[1:])]
    for start in boundaries:
        suffix = starts >= start
        selected_periods, selected_amplitudes = periods[suffix], amplitudes[suffix]
        if len(selected_periods) < minimum:
            break
        period = float(np.mean(selected_periods))
        amplitude = float(np.mean(selected_amplitudes))
        if period <= 0 or amplitude <= 0:
            continue
        # At least 20 complete periods also supplies the minimum duration.
        if (float(np.std(selected_periods) / period) > _ADAPTIVE_PERIOD_RELATIVE_STD_MAX
                or float(np.std(selected_amplitudes) / amplitude)
                   > _ADAPTIVE_AMPLITUDE_RELATIVE_STD_MAX):
            continue
        candidate = replace(config, steady_start_s=start)
        result = _analyze_scalar_waveform(
            time_s, signal_v, candidate, rail_traces=rail_traces,
        )
        metrics, _, measured, sustained, _ = result
        if (measured and sustained
                and metrics["valid_cycle_count"] >= minimum
                and metrics["period_relative_std"] is not None
                and metrics["period_relative_std"] <= _ADAPTIVE_PERIOD_RELATIVE_STD_MAX
                and metrics["amplitude_relative_std"] is not None
                and metrics["amplitude_relative_std"] <= _ADAPTIVE_AMPLITUDE_RELATIVE_STD_MAX):
            reason = "FIXED_WINDOW_STABLE" if start == config.steady_start_s else "LATE_STABLE_SUFFIX"
            return candidate, result, reason, int(metrics["valid_cycle_count"])
    return None, None, "NO_STABLE_SUFFIX", len(periods)


def measure_oscillator_waveforms(
    waveforms: Mapping[str, Any], config: OscillatorMeasurementConfig,
    *, frequency_target_hz: float | None = None,
) -> OscillatorEvaluationResult:
    """Measure supplied samples without asserting their physical provenance."""
    if frequency_target_hz is not None and (
        isinstance(frequency_target_hz, bool)
        or not isinstance(frequency_target_hz, (int, float))
        or not math.isfinite(frequency_target_hz) or frequency_target_hz <= 0
    ):
        raise ValueError("frequency_target_hz must be finite and positive")
    if config.mode == "lc_multi_output":
        from ActiveLearning.InitializeD0.evaluator.oscillator_multi_output import measure_multi_output
        return measure_multi_output(waveforms, config, frequency_target_hz=frequency_target_hz)
    if config.mode == "ring":
        time_s, first = _ring_required_waveforms(waveforms, config)
        second = None
        signal = first
        tail = (time_s >= config.steady_start_s) & (time_s <= config.expected_end_s)
        low, high = np.percentile(signal[tail], [5, 95])
        center_override = float((low + high) / 2)
        rail_traces = {config.output_nodes[0]: first}
    elif config.mode == "lc_single_ended":
        time_s, first = _ring_required_waveforms(waveforms, config)
        second = None
        signal = first
        center_override = None  # Preserve the LC Common Core mean-level crossing rule.
        rail_traces = {config.output_nodes[0]: first}
    else:
        time_s, first, second = _required_waveforms(waveforms, config)
        signal = first - second
        center_override = None
        rail_traces = {config.output_nodes[0]: first, config.output_nodes[1]: second}
    effective_config = config
    if config.measurement_window_mode == "adaptive_v2":
        effective_config, selected, selection_reason, stable_count = _select_adaptive_lc_suffix(
            time_s, signal, config, rail_traces,
        )
        if selected is None:
            metrics, diagnostics, _, _, _ = _analyze_scalar_waveform(
                time_s, signal, config, rail_traces=rail_traces,
            )
            metrics["oscillation_frequency_hz"] = None
            metrics["frequency_error"] = None
            measured, sustained, reasons = False, False, (selection_reason,)
            effective_config = config
        else:
            metrics, diagnostics, measured, sustained, reasons = selected
        diagnostics.update({
            "measurement_window_mode": "adaptive_v2",
            "measurement_window_start_s": float(effective_config.steady_start_s),
            "measurement_window_end_s": float(config.expected_end_s),
            "stable_cycle_count": stable_count if selected is not None else 0,
            "window_selection_reason": selection_reason,
            "adaptive_window_used": bool(
                selected is not None and effective_config.steady_start_s > config.steady_start_s
            ),
            "window_selection_thresholds": {
                "minimum_stable_cycles": max(config.policy.minimum_cycles, _ADAPTIVE_MIN_STABLE_CYCLES),
                "period_relative_std_max": _ADAPTIVE_PERIOD_RELATIVE_STD_MAX,
                "amplitude_relative_std_max": _ADAPTIVE_AMPLITUDE_RELATIVE_STD_MAX,
                "minimum_suffix_duration": "20 complete rising-to-rising cycles",
            },
        })
    else:
        metrics, diagnostics, measured, sustained, reasons = _analyze_scalar_waveform(
            time_s, signal, config,
            rail_traces=rail_traces, center_override=center_override,
        )
    mask = (time_s >= effective_config.steady_start_s) & (time_s <= config.expected_end_s)
    if config.mode == "lc_single_ended":
        node_min, node_max = float(np.min(first[mask])), float(np.max(first[mask]))
        diagnostics.update({
            "measurement_mode": config.mode, "primary_signal": config.output_nodes[0],
            "output_node_min_v": node_min, "output_node_max_v": node_max,
            "supply_range_violation": bool(
                node_min < config.vss_v - config.supply_range_tolerance_v
                or node_max > config.vdd_v + config.supply_range_tolerance_v
            ),
            "supply_range_v": [config.vss_v, config.vdd_v],
            "relative_std_unit": "dimensionless_ratio",
            "configured_bias_conditions": dict(config.bias_conditions),
        })
        diagnostics.update(_lc_feedback_diagnostics(
            waveforms, effective_config, time_s, first, metrics["oscillation_frequency_hz"]
        ))
        if frequency_target_hz is not None and metrics["oscillation_frequency_hz"] is not None:
            metrics["frequency_error"] = abs(
                float(metrics["oscillation_frequency_hz"]) - frequency_target_hz
            ) / abs(frequency_target_hz)
        return OscillatorEvaluationResult(
            metrics=metrics,
            metric_status={name: ("measured" if value is not None else "not_evaluated")
                           for name, value in metrics.items()},
            diagnostics=diagnostics, parameter_valid=None, simulation_valid=None,
            measurement_valid=measured, functional_valid=sustained,
            meets_spec=None, failure_reasons=reasons,
        )
    if config.mode == "ring":
        edge_metrics, edge_diagnostics = _ring_edge_diagnostics(
            time_s[mask], first[mask], center_override,
        )
        # A frequency is a measured common metric only when the Common Core
        # established enough complete cycles and sufficient time resolution.
        metrics["oscillation_frequency_hz"] = (
            edge_metrics["oscillation_frequency_hz"] if measured else None
        )
        metrics["duty_cycle"] = edge_metrics["duty_cycle"] if measured else None
        node_min, node_max = float(np.min(first[mask])), float(np.max(first[mask]))
        diagnostics.update(edge_diagnostics)
        diagnostics.update({
            "measurement_mode": "ring", "primary_signal": config.output_nodes[0],
            "output_node_min_v": node_min, "output_node_max_v": node_max,
            "supply_range_violation": bool(
                node_min < config.vss_v - config.supply_range_tolerance_v
                or node_max > config.vdd_v + config.supply_range_tolerance_v
            ),
            "supply_range_v": [config.vss_v, config.vdd_v],
            "duty_cycle_definition": "mean rising-to-next-falling time / rising-to-next-rising period",
            "relative_std_unit": "dimensionless_ratio",
        })
        # Optional phase-node quality does not participate in functional validity.
        try:
            diagnostics.update(_ring_phase_diagnostics(waveforms, config, time_s, first))
        except OscillatorMeasurementError as error:
            diagnostics.update({"phase_diagnostics_status": f"optional_waveform_invalid:{error}",
                                "stage_propagation": {}})
        if frequency_target_hz is not None and metrics["oscillation_frequency_hz"] is not None:
            metrics["frequency_error"] = abs(
                float(metrics["oscillation_frequency_hz"]) - frequency_target_hz
            ) / abs(frequency_target_hz)
        return OscillatorEvaluationResult(
            metrics=metrics,
            metric_status={name: ("measured" if value is not None else "not_evaluated")
                           for name, value in metrics.items()},
            diagnostics=diagnostics, parameter_valid=None, simulation_valid=None,
            measurement_valid=measured, functional_valid=sustained,
            meets_spec=None, failure_reasons=reasons,
        )
    a, b, t = first[mask], second[mask], time_s[mask]
    node_min = float(min(np.min(a), np.min(b)))
    node_max = float(max(np.max(a), np.max(b)))
    diagnostics.update({
        "measurement_mode": config.mode,
        "primary_signal": f"{config.output_nodes[0]} - {config.output_nodes[1]}",
        "output_node_min_v": node_min, "output_node_max_v": node_max,
        "supply_range_violation": bool(
            node_min < config.vss_v - config.supply_range_tolerance_v
            or node_max > config.vdd_v + config.supply_range_tolerance_v
        ),
        "supply_range_v": [config.vss_v, config.vdd_v],
        "output_common_mode_v": float(np.mean((a + b) / 2)),
        "phase_difference_deg": None, "amplitude_balance": None,
    })
    if measured and metrics["oscillation_frequency_hz"] is not None:
        omega = 2 * math.pi * float(metrics["oscillation_frequency_hz"])
        basis = np.column_stack((np.sin(omega * t), np.cos(omega * t), np.ones(len(t))))
        fit_a, fit_b = (np.linalg.lstsq(basis, v, rcond=None)[0] for v in (a, b))
        amp_a, amp_b = (float(np.hypot(*fit[:2])) for fit in (fit_a, fit_b))
        if max(amp_a, amp_b) > np.finfo(float).eps:
            diagnostics["phase_difference_deg"] = float(
                (math.degrees(math.atan2(fit_a[1], fit_a[0])
                              - math.atan2(fit_b[1], fit_b[0])) + 180) % 360 - 180
            )
            diagnostics["amplitude_balance"] = min(amp_a, amp_b) / max(amp_a, amp_b)
    if frequency_target_hz is not None and metrics["oscillation_frequency_hz"] is not None:
        metrics["frequency_error"] = abs(
            float(metrics["oscillation_frequency_hz"]) - frequency_target_hz
        ) / abs(frequency_target_hz)
    return OscillatorEvaluationResult(
        metrics=metrics,
        metric_status={name: ("measured" if value is not None else "not_evaluated")
                       for name, value in metrics.items()},
        diagnostics=diagnostics,
        parameter_valid=None,  # Archived waveform alone cannot validate a candidate.
        simulation_valid=None,  # The caller must attest that a TRAN completed.
        measurement_valid=measured,
        functional_valid=sustained, meets_spec=None, failure_reasons=reasons,
    )


class OscillatorEvaluator:
    """Validate a candidate, request one backend TRAN, then classify its waveform."""

    def __init__(
        self, config: OscillatorMeasurementConfig, backend: OscillatorBackend,
        *, parameter_template: Mapping[str, Any],
        frequency_target_hz: float | None = None,
    ) -> None:
        if not isinstance(parameter_template, Mapping):
            raise TypeError("a parameter_template is required for candidate evaluation")
        if frequency_target_hz is not None and (
            isinstance(frequency_target_hz, bool)
            or not isinstance(frequency_target_hz, (int, float))
            or not math.isfinite(frequency_target_hz) or frequency_target_hz <= 0
        ):
            raise ValueError("frequency_target_hz must be finite and positive")
        self.config = config
        self.backend = backend
        self.parameter_template = parameter_template
        self.frequency_target_hz = frequency_target_hz

    def evaluate(
        self, params: Mapping[str, float], *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> OscillatorEvaluationResult:
        started = perf_counter()
        diagnostics: dict[str, Any] = {
            "measurement_mode": self.config.mode,
            "backend_calls": 0, "native_simulator_attempts": 0,
            "native_simulator_returns": 0, "total_spice_runtime_seconds": None,
        }
        if target_specs is not None and not isinstance(target_specs, Mapping):
            raise TypeError("target_specs must be a mapping or None")
        metric_names = RING_METRIC_NAMES if self.config.mode == "ring" else METRIC_NAMES
        if target_specs and not set(target_specs).issubset(metric_names):
            raise ValueError("unrecognized oscillator target metric")
        if target_specs and "frequency_error" in target_specs and self.frequency_target_hz is None:
            raise ValueError("frequency_error target requires frequency_target_hz")

        def finish(reason: str, *, parameter_valid: bool = True,
                   simulation_valid: bool = False) -> OscillatorEvaluationResult:
            diagnostics["evaluation_wall_time_seconds"] = perf_counter() - started
            return OscillatorEvaluationResult(
                metrics={name: None for name in metric_names},
                metric_status={name: "not_evaluated" for name in metric_names},
                diagnostics=diagnostics, parameter_valid=parameter_valid,
                simulation_valid=simulation_valid, measurement_valid=False,
                functional_valid=False, meets_spec=False if target_specs else None,
                failure_reasons=(reason,),
            )

        if not isinstance(params, Mapping):
            return finish("parameter_invalid:not_a_mapping", parameter_valid=False)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               for value in params.values()):
            return finish("parameter_invalid:non_numeric_value", parameter_valid=False)
        validation = validate_parameters(params, self.parameter_template)
        if not validation["parameter_valid"]:
            diagnostics["parameter_violations"] = list(validation["violations"])
            return finish("parameter_invalid", parameter_valid=False)
        diagnostics["backend_calls"] = 1
        try:
            transient = self.backend.run_transient(params, self.config)
        except Exception as error:
            diagnostics["native_simulator_attempts"] = None
            diagnostics["native_simulator_returns"] = None
            return finish(f"simulation_unknown:{type(error).__name__}:{error}")
        if not isinstance(transient, OscillatorTransientResult):
            diagnostics["native_simulator_attempts"] = None
            diagnostics["native_simulator_returns"] = None
            return finish("simulation_unknown:invalid_backend_result")
        attempts, returns = transient.attempted_analyses, transient.completed_analyses
        if (type(transient.simulation_valid) is not bool
                or type(attempts) is not int or attempts not in (0, 1)
                or (returns is None and (attempts != 1 or transient.simulation_valid))
                or (returns is not None and (type(returns) is not int or not 0 <= returns <= attempts))
                or (transient.simulation_valid and (attempts, returns) != (1, 1))
                or (transient.elapsed_seconds is not None and (
                    isinstance(transient.elapsed_seconds, bool)
                    or not isinstance(transient.elapsed_seconds, (int, float))
                    or not math.isfinite(transient.elapsed_seconds)
                    or transient.elapsed_seconds < 0
                ))):
            diagnostics["native_simulator_attempts"] = None
            diagnostics["native_simulator_returns"] = None
            return finish("simulation_unknown:invalid_attempt_accounting")
        diagnostics.update({
            "native_simulator_attempts": attempts,
            "native_simulator_returns": returns,
            "total_spice_runtime_seconds": transient.elapsed_seconds,
            "backend_diagnostics": dict(transient.diagnostics),
        })
        if not transient.simulation_valid:
            return finish(f"simulation_invalid:{transient.failure_reason or 'backend_failure'}")
        if transient.waveforms is None:
            return finish("measurement_invalid:waveforms_unavailable", simulation_valid=True)
        try:
            measured = measure_oscillator_waveforms(
                transient.waveforms, self.config,
                frequency_target_hz=self.frequency_target_hz,
            )
        except OscillatorWaveformUnavailable as error:
            # The backend attested a completed TRAN. Missing returned traces or
            # an incomplete requested window are measurement/data failures,
            # not evidence that the physical transient itself failed.
            return finish(f"measurement_invalid:{error}", simulation_valid=True)
        except OscillatorMeasurementError as error:
            return finish(f"measurement_invalid:{error}", simulation_valid=True)
        metrics = dict(measured.metrics)
        diagnostics.update(measured.diagnostics)
        diagnostics["evaluation_wall_time_seconds"] = perf_counter() - started
        meets = None if not target_specs else (
            check_meets_spec(metrics, target_specs)["meets_spec"]
            if measured.functional_valid else False
        )
        return OscillatorEvaluationResult(
            metrics=metrics, metric_status=measured.metric_status,
            diagnostics=diagnostics, parameter_valid=True, simulation_valid=True,
            measurement_valid=measured.measurement_valid,
            functional_valid=measured.functional_valid, meets_spec=meets,
            failure_reasons=measured.failure_reasons,
        )


__all__ = [
    "METRIC_NAMES", "OscillatorAnalysisPolicy", "OscillatorBackend",
    "OscillatorEvaluationResult", "OscillatorEvaluator",
    "OscillatorMeasurementConfig", "OscillatorMeasurementError",
    "OscillatorTransientResult", "OscillatorWaveformUnavailable",
    "measure_oscillator_waveforms",
]
