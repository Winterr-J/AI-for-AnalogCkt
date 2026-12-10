"""Simulator-independent, two-transient SC amplifier measurement core.

The backend owns physical execution and its attempt ledger.  This module never
starts SPICE and does not turn an archived diagnostic into production approval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters


METRIC_NAMES = ("sampled_gain_signed", "gain_error", "output_headroom_v")
_REQUIRED_WAVEFORMS = ("time_s", "vin1", "vin2", "vout1", "vout2", "vclk1", "vclk2")


class SCAmplifierMeasurementError(ValueError):
    """A required waveform or sampling event cannot support measurement."""


@dataclass(frozen=True)
class SCAmplifierMeasurementConfig:
    circuit_id: str
    clock_period_s: float
    cycle_zero_s: float
    sample_offset_s: float
    aperture_start_s: float
    aperture_end_s: float
    measurement_cycles: tuple[int, ...]
    baseline_vin1_v: float
    baseline_vin2_v: float
    perturbed_vin1_v: float
    perturbed_vin2_v: float
    vdd_v: float
    vss_v: float
    clock_high_v: float
    clock_low_v: float
    phase_tolerance_v: float
    input_tolerance_v: float
    rail_tolerance_v: float
    maximum_waveform_gap_s: float
    numerical_response_floor_v: float
    maximum_relative_cycle_dispersion: float

    @classmethod
    def from_json(cls, path: str | Path) -> SCAmplifierMeasurementConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["measurement_cycles"] = tuple(payload["measurement_cycles"])
        return cls(**payload)

    def __post_init__(self) -> None:
        numbers = [
            self.clock_period_s, self.cycle_zero_s, self.sample_offset_s,
            self.aperture_start_s, self.aperture_end_s, self.baseline_vin1_v,
            self.baseline_vin2_v, self.perturbed_vin1_v, self.perturbed_vin2_v,
            self.vdd_v, self.vss_v, self.clock_high_v, self.clock_low_v,
            self.phase_tolerance_v, self.input_tolerance_v, self.rail_tolerance_v,
            self.maximum_waveform_gap_s, self.numerical_response_floor_v,
            self.maximum_relative_cycle_dispersion,
        ]
        if any(not math.isfinite(float(value)) for value in numbers):
            raise ValueError("measurement configuration must be finite")
        if not self.circuit_id or not self.measurement_cycles or any(
            type(cycle) is not int or cycle < 0 for cycle in self.measurement_cycles
        ) or tuple(sorted(set(self.measurement_cycles))) != self.measurement_cycles:
            raise ValueError("measurement cycles must be nonempty, unique, ordered integers")
        if not (self.clock_period_s > 0
                and 0 <= self.aperture_start_s < self.sample_offset_s
                < self.aperture_end_s < self.clock_period_s
                and self.vss_v < self.vdd_v
                and self.clock_low_v < self.clock_high_v
                and self.maximum_waveform_gap_s > 0
                and abs(self.delta_vin_diff_v) > 0
                and self.phase_tolerance_v >= 0
                and self.input_tolerance_v >= 0
                and self.rail_tolerance_v >= 0
                and self.numerical_response_floor_v >= 0
                and self.maximum_relative_cycle_dispersion >= 0):
            raise ValueError("invalid SC amplifier measurement intervals or tolerances")

    @property
    def delta_vin_diff_v(self) -> float:
        return ((self.perturbed_vin1_v - self.perturbed_vin2_v)
                - (self.baseline_vin1_v - self.baseline_vin2_v))

    def case(self, case_id: str) -> SCAmplifierStimulusCase:
        if case_id == "baseline":
            return SCAmplifierStimulusCase(case_id, self.baseline_vin1_v, self.baseline_vin2_v)
        if case_id == "perturbed":
            return SCAmplifierStimulusCase(case_id, self.perturbed_vin1_v, self.perturbed_vin2_v)
        raise ValueError(f"unknown transient case: {case_id}")


@dataclass(frozen=True)
class SCAmplifierStimulusCase:
    case_id: str
    vin1_v: float
    vin2_v: float


@dataclass(frozen=True)
class SCAmplifierTransientResult:
    waveforms: Mapping[str, Sequence[float]] | None
    simulation_valid: bool
    attempted_analyses: int | None
    completed_analyses: int | None
    elapsed_seconds: float | None = None
    failure_reason: str | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


class SCAmplifierBackend(Protocol):
    """One call is one independent TRAN; no implicit retries or A-to-B state reuse."""

    def run_case(
        self, params: Mapping[str, float], config: SCAmplifierMeasurementConfig,
        case: SCAmplifierStimulusCase,
    ) -> SCAmplifierTransientResult: ...


@dataclass(frozen=True)
class SCAmplifierEvaluationResult:
    metrics: Mapping[str, float | None]
    metric_status: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    parameter_valid: bool
    simulation_valid: bool
    measurement_valid: bool
    functional_valid: bool
    meets_spec: bool | None = None
    failure_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _waveforms(raw: Mapping[str, Sequence[float]]) -> dict[str, np.ndarray]:
    if not isinstance(raw, Mapping):
        raise SCAmplifierMeasurementError("required waveforms missing")
    wave = {}
    for name in _REQUIRED_WAVEFORMS:
        if name not in raw:
            raise SCAmplifierMeasurementError(f"missing waveform: {name}")
        try:
            vector = np.asarray(raw[name], dtype=float).reshape(-1)
        except (TypeError, ValueError) as error:
            raise SCAmplifierMeasurementError(f"invalid waveform: {name}") from error
        if vector.size < 3 or not np.all(np.isfinite(vector)):
            raise SCAmplifierMeasurementError(f"invalid waveform: {name}")
        wave[name] = vector
    n = wave["time_s"].size
    if any(vector.size != n for vector in wave.values()) or np.any(np.diff(wave["time_s"]) <= 0):
        raise SCAmplifierMeasurementError("waveform lengths or time ordering invalid")
    return wave


def _sample(wave: Mapping[str, np.ndarray], name: str, times: np.ndarray,
            maximum_gap_s: float) -> np.ndarray:
    time = wave["time_s"]
    if times[0] < time[0] or times[-1] > time[-1]:
        raise SCAmplifierMeasurementError("sampling event outside waveform")
    right = np.searchsorted(time, times, side="left")
    left = np.maximum(right - 1, 0)
    right = np.minimum(right, time.size - 1)
    gaps = time[right] - time[left]
    if np.any(gaps > maximum_gap_s):
        raise SCAmplifierMeasurementError("sampling event lacks waveform resolution")
    return np.interp(times, time, wave[name])


def measure_waveform_cases(
    baseline: Mapping[str, Sequence[float]],
    perturbed: Mapping[str, Sequence[float]],
    config: SCAmplifierMeasurementConfig,
    *,
    gain_target: float | None = None,
) -> SCAmplifierEvaluationResult:
    """Measure A/B archived or synthetic waveforms without calling a simulator."""
    if gain_target is not None:
        if (isinstance(gain_target, bool) or not isinstance(gain_target, (int, float))
                or not math.isfinite(gain_target) or gain_target == 0):
            raise ValueError("gain_target must be finite and nonzero")
        gain_target = float(gain_target)
    a, b = _waveforms(baseline), _waveforms(perturbed)
    cycles = np.asarray(config.measurement_cycles)
    origin = config.cycle_zero_s + cycles * config.clock_period_s
    sample_times = origin + config.sample_offset_s
    aperture_grid = origin[None, :] + np.linspace(
        config.aperture_start_s, config.aperture_end_s, 5,
    )[:, None]
    aperture_times = aperture_grid.reshape(-1)
    evidence: dict[str, Any] = {}
    for case, wave in ((config.case("baseline"), a), (config.case("perturbed"), b)):
        max_clock_error = 0.0
        for times in (sample_times, aperture_times):
            clock1 = _sample(wave, "vclk1", times, config.maximum_waveform_gap_s)
            clock2 = _sample(wave, "vclk2", times, config.maximum_waveform_gap_s)
            max_clock_error = max(
                max_clock_error,
                float(np.max(np.abs(clock1 - config.clock_high_v))),
                float(np.max(np.abs(clock2 - config.clock_low_v))),
            )
            if (np.any(np.abs(clock1 - config.clock_high_v) > config.phase_tolerance_v)
                    or np.any(np.abs(clock2 - config.clock_low_v) > config.phase_tolerance_v)):
                raise SCAmplifierMeasurementError(f"{case.case_id} sampling event is not phi1")
        max_input_error = 0.0
        for name, expected in (("vin1", case.vin1_v), ("vin2", case.vin2_v)):
            measured = _sample(wave, name, sample_times, config.maximum_waveform_gap_s)
            max_input_error = max(max_input_error, float(np.max(np.abs(measured - expected))))
            if np.any(np.abs(measured - expected) > config.input_tolerance_v):
                raise SCAmplifierMeasurementError(f"{case.case_id} input stimulus mismatch: {name}")
        evidence[case.case_id] = {
            name: _sample(wave, name, sample_times, config.maximum_waveform_gap_s)
            for name in ("vout1", "vout2")
        }
        aperture_diff = (
            _sample(wave, "vout1", aperture_times, config.maximum_waveform_gap_s)
            - _sample(wave, "vout2", aperture_times, config.maximum_waveform_gap_s)
        ).reshape(5, -1)
        evidence[case.case_id]["aperture_diff_variation_v"] = np.ptp(aperture_diff, axis=0)
        evidence[case.case_id]["max_clock_error_v"] = max_clock_error
        evidence[case.case_id]["max_input_error_v"] = max_input_error

    a_diff = evidence["baseline"]["vout1"] - evidence["baseline"]["vout2"]
    b_diff = evidence["perturbed"]["vout1"] - evidence["perturbed"]["vout2"]
    response = b_diff - a_diff
    gain = response / config.delta_vin_diff_v
    gain_median = float(np.median(gain))
    outputs = np.concatenate([
        evidence[case][name]
        for case in ("baseline", "perturbed") for name in ("vout1", "vout2")
    ])
    headroom = float(min(np.min(outputs - config.vss_v), np.min(config.vdd_v - outputs)))
    noise_reference = max(
        config.numerical_response_floor_v,
        float(np.max(evidence["baseline"]["aperture_diff_variation_v"])),
        float(np.max(np.abs(a_diff - np.median(a_diff)))),
    )
    detectable = abs(float(np.median(response))) > noise_reference
    dispersion = float(np.max(np.abs(response - np.median(response))))
    repeatable = dispersion <= (
        config.maximum_relative_cycle_dispersion * abs(float(np.median(response)))
        + config.numerical_response_floor_v
    )
    rail_valid = bool(
        np.min(outputs) >= config.vss_v - config.rail_tolerance_v
        and np.max(outputs) <= config.vdd_v + config.rail_tolerance_v
    )
    reasons = tuple(
        name for name, valid in (
            ("response_indistinguishable_from_measurement_variation", detectable),
            ("cycle_response_not_repeatable", repeatable),
            ("output_beyond_supply_rails", rail_valid),
        ) if not valid
    )
    metrics = {
        "sampled_gain_signed": gain_median,
        "gain_error": (None if gain_target is None else
                       abs(gain_median - gain_target) / abs(gain_target)),
        "output_headroom_v": headroom,
    }
    diagnostics = {
        "measurement_cycles": list(config.measurement_cycles),
        "sample_times_s": sample_times.tolist(), "phase": "phi1",
        "sampling_alignment": {
            case: {
                "max_clock_error_v": evidence[case]["max_clock_error_v"],
                "max_input_error_v": evidence[case]["max_input_error_v"],
            }
            for case in ("baseline", "perturbed")
        },
        "delta_vin_diff_v": config.delta_vin_diff_v,
        "gain_mean": float(np.mean(gain)), "gain_median": gain_median,
        "gain_min": float(np.min(gain)), "gain_max": float(np.max(gain)),
        "gain_std_pop": float(np.std(gain)),
        "gain_cycle_values": gain.tolist(),
        "response_median_v": float(np.median(response)),
        "response_noise_reference_v": noise_reference,
        "response_max_cycle_deviation_v": dispersion,
        "output_common_mode_v": {
            case: ((evidence[case]["vout1"] + evidence[case]["vout2"]) / 2).tolist()
            for case in ("baseline", "perturbed")
        },
        "aperture_diff_five_point_variation_v": {
            case: evidence[case]["aperture_diff_variation_v"].tolist()
            for case in ("baseline", "perturbed")
        },
        "functional_checks": {
            "response_detectable": detectable, "cycle_repeatable": repeatable,
            "outputs_within_rails": rail_valid,
        },
    }
    return SCAmplifierEvaluationResult(
        metrics=metrics,
        metric_status={name: ("not_evaluated" if value is None else "measured")
                       for name, value in metrics.items()},
        diagnostics=diagnostics,
        parameter_valid=True, simulation_valid=True, measurement_valid=True,
        functional_valid=not reasons, failure_reasons=reasons,
    )


class SCAmplifierEvaluatorV1:
    """Use an injected single-TRAN backend; no production backend is installed."""

    def __init__(
        self, config: SCAmplifierMeasurementConfig, backend: SCAmplifierBackend,
        *, gain_target: float | None = None,
        parameter_template: Mapping[str, Any],
    ) -> None:
        if gain_target is not None:
            if (isinstance(gain_target, bool) or not isinstance(gain_target, (int, float))
                    or not math.isfinite(gain_target) or gain_target == 0):
                raise ValueError("gain_target must be finite and nonzero")
            gain_target = float(gain_target)
        self.config = config
        self.backend = backend
        self.gain_target = gain_target
        if not isinstance(parameter_template, Mapping):
            raise TypeError("a reviewed parameter_template is required")
        self.parameter_template = parameter_template

    def evaluate(self, params: Mapping[str, float]) -> SCAmplifierEvaluationResult:
        started = perf_counter()
        diagnostics: dict[str, Any] = {
            "backend_calls": 0, "native_simulator_attempts": 0,
            "native_simulator_returns": 0, "backend_cases": {},
            "parameter_bounds_checked": True,
        }

        def record_runtime() -> None:
            diagnostics["evaluation_wall_time_seconds"] = perf_counter() - started
            cases = list(diagnostics["backend_cases"].values())
            native = [case.get("native_elapsed_seconds") for case in cases]
            diagnostics["total_spice_runtime_seconds"] = (
                sum(native) if native and all(
                    isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) and value >= 0 for value in native
                ) else None
            )

        def finish(reason: str, *, parameter_valid: bool = True,
                   simulation_valid: bool = False) -> SCAmplifierEvaluationResult:
            record_runtime()
            return SCAmplifierEvaluationResult(
                metrics={name: None for name in METRIC_NAMES},
                metric_status={name: "not_evaluated" for name in METRIC_NAMES},
                diagnostics=diagnostics, parameter_valid=parameter_valid,
                simulation_valid=simulation_valid, measurement_valid=False,
                functional_valid=False, failure_reasons=(reason,),
            )

        if not isinstance(params, Mapping) or not params or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) for value in params.values()
        ):
            return finish("parameter_invalid:non_finite_or_missing", parameter_valid=False)
        validation = validate_parameters(params, self.parameter_template)
        if not validation["parameter_valid"]:
            return finish("parameter_invalid:" + "; ".join(validation["violations"]),
                          parameter_valid=False)

        results = []
        for case_id in ("baseline", "perturbed"):
            case = self.config.case(case_id)
            diagnostics["backend_calls"] += 1
            case_started = perf_counter()
            try:
                result = self.backend.run_case(params, self.config, case)
            except Exception as error:
                # The backend may have started a native call before raising.
                diagnostics["native_simulator_attempts"] = None
                diagnostics["native_simulator_returns"] = None
                diagnostics["backend_cases"][case_id] = {
                    "elapsed_seconds": perf_counter() - case_started,
                    "physical_attempt_count_known": False,
                }
                return finish(f"simulation_unknown:{case_id}:{type(error).__name__}:{error}")
            if not isinstance(result, SCAmplifierTransientResult):
                diagnostics["native_simulator_attempts"] = None
                diagnostics["native_simulator_returns"] = None
                return finish(f"simulation_unknown:{case_id}:invalid_backend_result")
            attempts, returns = result.attempted_analyses, result.completed_analyses
            if (type(attempts) is not int or attempts not in (0, 1)
                    or (returns is None and (attempts != 1 or result.simulation_valid))
                    or (returns is not None and (type(returns) is not int
                                                 or not 0 <= returns <= attempts))
                    or (result.simulation_valid and (attempts, returns) != (1, 1))
                    or (result.elapsed_seconds is not None and (
                        isinstance(result.elapsed_seconds, bool)
                        or not isinstance(result.elapsed_seconds, (int, float))
                        or not math.isfinite(result.elapsed_seconds)
                        or result.elapsed_seconds < 0
                    ))):
                diagnostics["native_simulator_attempts"] = None
                diagnostics["native_simulator_returns"] = None
                return finish(f"simulation_unknown:{case_id}:invalid_attempt_accounting")
            diagnostics["native_simulator_attempts"] += attempts
            if returns is None:
                diagnostics["native_simulator_returns"] = None
            elif diagnostics["native_simulator_returns"] is not None:
                diagnostics["native_simulator_returns"] += returns
            diagnostics["backend_cases"][case_id] = {
                **dict(result.diagnostics or {}),
                "attempted_analyses": attempts,
                "completed_analyses": returns,
                "elapsed_seconds": result.elapsed_seconds,
            }
            if not result.simulation_valid or result.waveforms is None:
                return finish(f"simulation_invalid:{case_id}:{result.failure_reason or 'backend_failure'}")
            try:
                _waveforms(result.waveforms)
            except SCAmplifierMeasurementError as error:
                return finish(f"measurement_invalid:{case_id}:{error}", simulation_valid=True)
            results.append(result)

        try:
            measured = measure_waveform_cases(
                results[0].waveforms, results[1].waveforms, self.config,
                gain_target=self.gain_target,
            )
        except SCAmplifierMeasurementError as error:
            return finish(f"measurement_invalid:{error}", simulation_valid=True)
        diagnostics.update(measured.diagnostics)
        record_runtime()
        return SCAmplifierEvaluationResult(
            metrics=measured.metrics, metric_status=measured.metric_status,
            diagnostics=diagnostics, parameter_valid=True, simulation_valid=True,
            measurement_valid=True, functional_valid=measured.functional_valid,
            failure_reasons=measured.failure_reasons,
        )


__all__ = [
    "METRIC_NAMES", "SCAmplifierBackend", "SCAmplifierEvaluationResult",
    "SCAmplifierEvaluatorV1", "SCAmplifierMeasurementConfig",
    "SCAmplifierMeasurementError", "SCAmplifierStimulusCase",
    "SCAmplifierTransientResult", "measure_waveform_cases",
]
