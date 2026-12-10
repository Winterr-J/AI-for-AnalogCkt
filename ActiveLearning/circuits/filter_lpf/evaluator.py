"""Continuous-time voltage-transfer low-pass evaluation (Filter LPF V1)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np

from ActiveLearning.onboarding.generic_testbench import (
    GenericTestbenchDecorator,
    SourceSpecification,
    probe_node_voltage,
)
from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice


HALF_POWER_DROP_DB = 10.0 * math.log10(2.0)
_METRIC_NAMES = (
    "cutoff_frequency_hz",
    "cutoff_relative_error",
    "passband_gain_db",
    "stopband_attenuation_db",
)


@dataclass(frozen=True)
class FilterLPFMetrics:
    cutoff_frequency_hz: float | None = None
    cutoff_relative_error: float | None = None
    passband_gain_db: float | None = None
    stopband_attenuation_db: float | None = None


@dataclass(frozen=True)
class FilterLPFEvaluationResult:
    metrics: FilterLPFMetrics
    diagnostics: Mapping[str, Any]
    simulation_valid: bool
    measurement_status: str
    functional_checks: Mapping[str, bool | None]
    functional_valid: bool | None
    failure_reasons: tuple[str, ...] = ()
    testbench_metadata: Mapping[str, Any] = field(default_factory=dict)
    traces: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_traces: bool = False) -> dict[str, Any]:
        payload = {
            "metrics": asdict(self.metrics),
            "diagnostics": dict(self.diagnostics),
            "simulation_valid": self.simulation_valid,
            "measurement_status": self.measurement_status,
            "functional_checks": dict(self.functional_checks),
            "functional_valid": self.functional_valid,
            "failure_reasons": list(self.failure_reasons),
            "testbench_metadata": dict(self.testbench_metadata),
        }
        if include_traces:
            payload["traces"] = {
                key: (
                    {"real": np.asarray(value).real.tolist(), "imag": np.asarray(value).imag.tolist()}
                    if np.iscomplexobj(value)
                    else np.asarray(value).tolist()
                )
                for key, value in self.traces.items()
            }
        return payload


def _positive(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite and positive") from error
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _finite_nonnegative(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite and nonnegative") from error
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _voltage(analysis: Any, positive: str, negative: str | None) -> np.ndarray:
    value = np.asarray(probe_node_voltage(analysis, positive), dtype=complex).reshape(-1)
    if negative is not None:
        value -= np.asarray(probe_node_voltage(analysis, negative), dtype=complex).reshape(-1)
    return value


def _interpolate_db(frequency: np.ndarray, magnitude_db: np.ndarray, at_hz: float) -> float:
    """Piecewise-linear dB magnitude in log10 frequency; never nearest-neighbor."""

    return float(np.interp(math.log10(at_hz), np.log10(frequency), magnitude_db))


def _descending_crossing(
    frequency: np.ndarray, magnitude_db: np.ndarray, level_db: float
) -> tuple[float | None, str | None, tuple[float, float] | None]:
    descending = np.flatnonzero(
        (magnitude_db[:-1] >= level_db) & (magnitude_db[1:] < level_db)
    )
    ascending = np.flatnonzero(
        (magnitude_db[:-1] < level_db) & (magnitude_db[1:] >= level_db)
    )
    if not len(descending):
        return None, "no_crossing_within_sweep", None
    if len(descending) != 1 or len(ascending):
        return None, "ambiguous_multiple_crossings", None
    index = int(descending[0])
    low, high = float(frequency[index]), float(frequency[index + 1])
    fraction = float(
        (level_db - magnitude_db[index])
        / (magnitude_db[index + 1] - magnitude_db[index])
    )
    crossing = float(10.0 ** (math.log10(low) + fraction * math.log10(high / low)))
    return crossing, None, (low, high)


class FilterLPFEvaluator:
    """Evaluate one configured LPF transfer using measured complex AC phasors."""

    def __init__(
        self,
        *,
        name: str,
        candidate_builder: Any,
        input_source: str,
        input_positive_node: str,
        output_positive_node: str,
        target_cutoff_frequency_hz: float,
        passband_measure_frequency_hz: float,
        stopband_measure_frequency_hz: float,
        ac_start_frequency_hz: float,
        ac_stop_frequency_hz: float,
        points_per_decade: int = 100,
        input_negative_node: str | None = None,
        output_negative_node: str | None = None,
        input_ac_magnitude_v: float = 1.0,
        input_ac_phase_deg: float = 0.0,
        temperature_c: float = 25.0,
        low_frequency_window_decades: float = 1.0,
        high_frequency_window_decades: float = 0.5,
        passband_flatness_tolerance_db: float = 0.5,
        minimum_high_frequency_attenuation_db: float = 6.0,
        minimum_window_points: int = 5,
        minimum_input_phasor_v: float = 1.0e-12,
    ) -> None:
        self.name = str(name)
        self.candidate_builder = candidate_builder
        self.input_source = str(input_source)
        self.input_positive_node = str(input_positive_node)
        self.input_negative_node = input_negative_node
        self.output_positive_node = str(output_positive_node)
        self.output_negative_node = output_negative_node
        self.target_cutoff_frequency_hz = _positive(target_cutoff_frequency_hz, "target_cutoff_frequency_hz")
        self.passband_measure_frequency_hz = _positive(passband_measure_frequency_hz, "passband_measure_frequency_hz")
        self.stopband_measure_frequency_hz = _positive(stopband_measure_frequency_hz, "stopband_measure_frequency_hz")
        self.ac_start_frequency_hz = _positive(ac_start_frequency_hz, "ac_start_frequency_hz")
        self.ac_stop_frequency_hz = _positive(ac_stop_frequency_hz, "ac_stop_frequency_hz")
        if not (
            self.ac_start_frequency_hz
            <= self.passband_measure_frequency_hz
            < self.stopband_measure_frequency_hz
            <= self.ac_stop_frequency_hz
        ):
            raise ValueError("AC and measurement frequencies must satisfy start <= passband < stopband <= stop")
        if isinstance(points_per_decade, bool) or int(points_per_decade) != points_per_decade or points_per_decade < 2:
            raise ValueError("points_per_decade must be an integer >= 2")
        self.points_per_decade = int(points_per_decade)
        if isinstance(minimum_window_points, bool) or int(minimum_window_points) != minimum_window_points or minimum_window_points < 2:
            raise ValueError("minimum_window_points must be an integer >= 2")
        self.minimum_window_points = int(minimum_window_points)
        self.input_ac_magnitude_v = _positive(input_ac_magnitude_v, "input_ac_magnitude_v")
        self.input_ac_phase_deg = float(input_ac_phase_deg)
        if not math.isfinite(self.input_ac_phase_deg):
            raise ValueError("input_ac_phase_deg must be finite")
        self.temperature_c = float(temperature_c)
        if not math.isfinite(self.temperature_c):
            raise ValueError("temperature_c must be finite")
        self.low_frequency_window_decades = _positive(low_frequency_window_decades, "low_frequency_window_decades")
        self.high_frequency_window_decades = _positive(high_frequency_window_decades, "high_frequency_window_decades")
        self.passband_flatness_tolerance_db = _finite_nonnegative(passband_flatness_tolerance_db, "passband_flatness_tolerance_db")
        self.minimum_high_frequency_attenuation_db = _positive(minimum_high_frequency_attenuation_db, "minimum_high_frequency_attenuation_db")
        self.minimum_input_phasor_v = _positive(minimum_input_phasor_v, "minimum_input_phasor_v")
        if not all((self.input_source, self.input_positive_node, self.output_positive_node)):
            raise ValueError("input source and input/output positive nodes are required")

    def _failure(self, reason: str, *, diagnostics: Mapping[str, Any] | None = None) -> FilterLPFEvaluationResult:
        return FilterLPFEvaluationResult(
            metrics=FilterLPFMetrics(), diagnostics=dict(diagnostics or {}),
            simulation_valid=False, measurement_status="unavailable",
            functional_checks={
                "low_frequency_passband": None,
                "high_frequency_attenuation": None,
                "valid_cutoff_crossing": None,
            },
            functional_valid=None, failure_reasons=(reason,),
        )

    def measure_response(
        self, frequency_hz: Any, input_phasor_v: Any, output_phasor_v: Any
    ) -> FilterLPFEvaluationResult:
        """Pure measurement path; also enables deterministic synthetic tests."""

        diagnostics: dict[str, Any] = {}
        try:
            frequency = np.asarray(frequency_hz, dtype=float)
            vin = np.asarray(input_phasor_v, dtype=complex)
            vout = np.asarray(output_phasor_v, dtype=complex)
        except (TypeError, ValueError):
            return self._failure("invalid_frequency_response")
        if frequency.ndim != 1 or vin.shape != frequency.shape or vout.shape != frequency.shape or frequency.size < 2:
            return self._failure("incomplete_frequency_response")
        if (
            not np.all(np.isfinite(frequency)) or np.any(frequency <= 0.0)
            or np.any(np.diff(frequency) <= 0.0)
            or not np.all(np.isfinite(vin)) or not np.all(np.isfinite(vout))
        ):
            return self._failure("invalid_frequency_response")
        if not (
            math.isclose(float(frequency[0]), self.ac_start_frequency_hz, rel_tol=1.0e-5)
            and math.isclose(float(frequency[-1]), self.ac_stop_frequency_hz, rel_tol=1.0e-5)
        ):
            return self._failure("incomplete_frequency_response")
        expected_points = int(round(
            self.points_per_decade * math.log10(
                self.ac_stop_frequency_hz / self.ac_start_frequency_hz
            )
        )) + 1
        if frequency.size < max(2, expected_points - 1):
            return self._failure("incomplete_frequency_response")
        if np.any(np.abs(vin) < self.minimum_input_phasor_v):
            return self._failure("near_zero_input_phasor")
        transfer = vout / vin
        if not np.all(np.isfinite(transfer)) or np.any(np.abs(transfer) <= 0.0):
            return self._failure("invalid_frequency_response")
        magnitude_db = 20.0 * np.log10(np.abs(transfer))
        phase_deg = np.rad2deg(np.unwrap(np.angle(transfer)))

        low_mask = frequency <= self.ac_start_frequency_hz * 10.0 ** self.low_frequency_window_decades * (1.0 + 1e-10)
        high_mask = frequency >= self.ac_stop_frequency_hz / 10.0 ** self.high_frequency_window_decades * (1.0 - 1e-10)
        low = magnitude_db[low_mask]
        high = magnitude_db[high_mask]
        low_coverage = bool(
            low.size >= self.minimum_window_points
            and frequency[low_mask][-1] / frequency[0] >= 10.0 ** (0.9 * self.low_frequency_window_decades)
        )
        high_coverage = bool(high.size >= self.minimum_window_points)
        checks: dict[str, bool | None] = {
            "low_frequency_passband": None,
            "high_frequency_attenuation": None,
            "valid_cutoff_crossing": None,
        }
        reasons: list[str] = []
        reference_db: float | None = None
        if not low_coverage:
            reasons.append("insufficient_low_frequency_coverage")
        else:
            flatness = float(np.ptp(low))
            diagnostics["passband_flatness_db"] = flatness
            if flatness <= self.passband_flatness_tolerance_db:
                checks["low_frequency_passband"] = True
                reference_db = float(np.median(low))
            else:
                # A descending first decade may already be the LPF roll-off.
                # Without an earlier plateau it cannot establish the passband
                # reference, but it is not evidence of non-LPF behavior.
                steps = np.diff(low)
                descending = (
                    float(low[0] - low[-1]) > self.passband_flatness_tolerance_db
                    and np.count_nonzero(steps <= 0.0) >= 0.8 * steps.size
                )
                if descending:
                    reasons.append("insufficient_low_frequency_coverage")
                else:
                    checks["low_frequency_passband"] = False
                    reasons.append("no_valid_passband_reference")
        diagnostics["passband_reference_db"] = reference_db
        if reference_db is not None:
            if not high_coverage:
                reasons.append("insufficient_high_frequency_coverage")
            else:
                attenuation = reference_db - float(np.median(high))
                diagnostics["high_frequency_attenuation_db"] = attenuation
                if attenuation >= self.minimum_high_frequency_attenuation_db:
                    checks["high_frequency_attenuation"] = True
                elif attenuation < -self.passband_flatness_tolerance_db:
                    checks["high_frequency_attenuation"] = False
                    reasons.append("high_frequency_gain_rises")
                else:
                    reasons.append("insufficient_high_frequency_attenuation_within_sweep")
        cutoff: float | None = None
        if reference_db is not None:
            cutoff, crossing_reason, bracket = _descending_crossing(
                frequency, magnitude_db, reference_db - HALF_POWER_DROP_DB
            )
            diagnostics["cutoff_bracket_hz"] = bracket
            if crossing_reason is None:
                checks["valid_cutoff_crossing"] = True
            else:
                checks["valid_cutoff_crossing"] = (
                    False if crossing_reason == "ambiguous_multiple_crossings" else None
                )
                reasons.append(crossing_reason)
        pass_gain = _interpolate_db(frequency, magnitude_db, self.passband_measure_frequency_hz)
        stop_gain = _interpolate_db(frequency, magnitude_db, self.stopband_measure_frequency_hz)
        metrics = FilterLPFMetrics(
            cutoff_frequency_hz=cutoff,
            cutoff_relative_error=(
                abs(cutoff - self.target_cutoff_frequency_hz) / self.target_cutoff_frequency_hz
                if cutoff is not None else None
            ),
            passband_gain_db=pass_gain,
            stopband_attenuation_db=pass_gain - stop_gain,
        )
        functional_valid: bool | None = (
            True if all(value is True for value in checks.values()) else
            False if any(value is False for value in checks.values()) else None
        )
        diagnostics.update({
            "cutoff_definition_db_below_reference": HALF_POWER_DROP_DB,
            "passband_measure_frequency_hz": self.passband_measure_frequency_hz,
            "stopband_measure_frequency_hz": self.stopband_measure_frequency_hz,
            "phase_at_first_sample_deg": float(phase_deg[0]),
            "phase_at_last_sample_deg": float(phase_deg[-1]),
        })
        return FilterLPFEvaluationResult(
            metrics=metrics, diagnostics=diagnostics, simulation_valid=True,
            measurement_status="valid" if functional_valid is True else "measurement_available",
            functional_checks=checks, functional_valid=functional_valid,
            failure_reasons=tuple(reasons),
            traces={
                "frequency_hz": frequency,
                "input_phasor_v": vin,
                "output_phasor_v": vout,
                "transfer": transfer,
                "magnitude_db": magnitude_db,
                "phase_deg": phase_deg,
            },
        )

    def evaluate(self, params: Mapping[str, float]) -> FilterLPFEvaluationResult:
        try:
            configure_ngspice()
            circuit = self.candidate_builder.build_circuit(params)
            decorator = GenericTestbenchDecorator(circuit, mode="filter_lpf_ac")
            source_names = [
                str(name) for name in circuit.element_names
                if str(name)[:1].casefold() in {"v", "i"}
            ]
            if self.input_source not in source_names:
                return self._failure("missing_input_source")
            decorator.apply_source_overrides({
                name: SourceSpecification(
                    ac_magnitude=(self.input_ac_magnitude_v if name == self.input_source else 0.0),
                    ac_phase_deg=(self.input_ac_phase_deg if name == self.input_source else 0.0),
                )
                for name in source_names
            })
            analysis = circuit.simulator(
                temperature=self.temperature_c, nominal_temperature=self.temperature_c
            ).ac(
                start_frequency=self.ac_start_frequency_hz,
                stop_frequency=self.ac_stop_frequency_hz,
                number_of_points=self.points_per_decade,
                variation="dec",
            )
        except Exception as error:
            return self._failure("ac_simulation_failed", diagnostics={"error": f"{type(error).__name__}: {error}"})
        try:
            vin = _voltage(analysis, self.input_positive_node, self.input_negative_node)
        except KeyError:
            return self._failure("missing_input_node")
        try:
            vout = _voltage(analysis, self.output_positive_node, self.output_negative_node)
        except KeyError:
            return self._failure("missing_output_node")
        result = self.measure_response(np.asarray(analysis.frequency, dtype=float), vin, vout)
        return FilterLPFEvaluationResult(
            metrics=result.metrics,
            diagnostics=result.diagnostics,
            simulation_valid=result.simulation_valid,
            measurement_status=result.measurement_status,
            functional_checks=result.functional_checks,
            functional_valid=result.functional_valid,
            failure_reasons=result.failure_reasons,
            testbench_metadata={
                **decorator.metadata.to_dict(),
                "input_source": self.input_source,
                "input_positive_node": self.input_positive_node,
                "input_negative_node": self.input_negative_node,
                "output_positive_node": self.output_positive_node,
                "output_negative_node": self.output_negative_node,
                "target_cutoff_frequency_hz": self.target_cutoff_frequency_hz,
                "ac_start_frequency_hz": self.ac_start_frequency_hz,
                "ac_stop_frequency_hz": self.ac_stop_frequency_hz,
                "points_per_decade": self.points_per_decade,
            },
            traces=result.traces,
        )


__all__ = [
    "FilterLPFEvaluationResult", "FilterLPFEvaluator", "FilterLPFMetrics",
    "HALF_POWER_DROP_DB",
]
