"""0970-only fixed-window interpretation; leaves the frozen shared core intact."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Mapping

from ActiveLearning.InitializeD0.evaluator.oscillator_evaluator import (
    OscillatorEvaluator, OscillatorMeasurementConfig, OscillatorEvaluationResult,
    measure_oscillator_waveforms,
)


@dataclass(frozen=True)
class Oscillator0970FixedV2Config(OscillatorMeasurementConfig):
    """Strict V2 identity with every underlying V1 measurement check retained."""

    def __post_init__(self) -> None:
        if (self.circuit_id != "circuit_0970" or self.mode != "lc_differential"
                or self.measurement_window_mode != "fixed_v2"
                or self.steady_start_s != 2e-7 or self.expected_end_s != 1e-6
                or self.policy.minimum_cycles != 20):
            raise ValueError("fixed_v2 requires the reviewed 0970 differential 0.2–1.0 us window")
        # Validate all inherited fixture, node and numeric contracts using the
        # frozen core class, whose V1/0296 source hash must not change.
        data = {item.name: getattr(self, item.name) for item in fields(OscillatorMeasurementConfig)}
        data["measurement_window_mode"] = "fixed_v1"
        OscillatorMeasurementConfig(**data)
        from .oscillator import load_oscillator_measurement

        reviewed = load_oscillator_measurement("circuit_0970")
        for item in fields(OscillatorMeasurementConfig):
            if item.name not in {"steady_start_s", "measurement_window_mode"} and (
                getattr(self, item.name) != getattr(reviewed, item.name)
            ):
                raise ValueError(f"0970 fixed_v2 changed reviewed fixture field: {item.name}")


def bind_fixed_v2_config(original: OscillatorMeasurementConfig) -> Oscillator0970FixedV2Config:
    if (type(original) is not OscillatorMeasurementConfig
            or original.circuit_id != "circuit_0970"
            or original.mode != "lc_differential"
            or original.measurement_window_mode != "fixed_v1"
            or original.steady_start_s != 5e-7 or original.expected_end_s != 1e-6):
        raise ValueError("fixed_v2 requires the unmodified 0970 V1 fixture")
    data = {item.name: getattr(original, item.name) for item in fields(OscillatorMeasurementConfig)}
    data.update(measurement_window_mode="fixed_v2", steady_start_s=2e-7)
    return Oscillator0970FixedV2Config(**data)


def _annotate(diagnostics: Mapping[str, Any], config: Oscillator0970FixedV2Config) -> dict:
    return {**diagnostics,
            "measurement_window_mode": "fixed_v2",
            "measurement_window_start_s": config.steady_start_s,
            "measurement_window_end_s": config.expected_end_s,
            "adaptive_window_used": False,
            "window_selection_reason": "FIXED_WINDOW_V2"}


def measure_fixed_v2_waveforms(
    waveforms: Mapping[str, Any], config: Oscillator0970FixedV2Config,
    *, frequency_target_hz: float | None = None,
) -> OscillatorEvaluationResult:
    if not isinstance(config, Oscillator0970FixedV2Config):
        raise TypeError("0970 fixed_v2 measurement requires its reviewed config")
    result = measure_oscillator_waveforms(
        waveforms, config, frequency_target_hz=frequency_target_hz)
    return replace(result, diagnostics=_annotate(result.diagnostics, config))


class Oscillator0970FixedV2Evaluator(OscillatorEvaluator):
    """Use the unchanged native backend/core and persist V2 policy identity."""

    def __init__(self, config: Oscillator0970FixedV2Config, *args: Any, **kwargs: Any) -> None:
        if not isinstance(config, Oscillator0970FixedV2Config):
            raise TypeError("0970 fixed_v2 evaluator requires its reviewed config")
        super().__init__(config, *args, **kwargs)

    def evaluate(self, params: Mapping[str, float], *,
                 target_specs: Mapping[str, Any] | None = None) -> OscillatorEvaluationResult:
        result = super().evaluate(params, target_specs=target_specs)
        return replace(result, diagnostics=_annotate(result.diagnostics, self.config))
