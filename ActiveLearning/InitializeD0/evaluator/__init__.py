"""SPICE evaluators used by Active Learning D0 initialization."""

from .current_mirror_evaluator import evaluate_current_mirror

__all__ = [
    "MixerEvaluator",
    "LDOEvaluator", "LDOEvaluationResult", "LDOMeasurementPlan", "LDOPorts",
    "FilterLPFEvaluationResult", "FilterLPFEvaluator", "FilterLPFMetrics",
    "ComparatorEvaluationResult",
    "ComparatorEvaluator",
    "ComparatorMetrics",
    "OpAmpEvaluationResult",
    "OpAmpEvaluator",
    "OpAmpMetrics",
    "OscillatorAnalysisPolicy",
    "OscillatorEvaluationResult",
    "OscillatorEvaluator",
    "OscillatorMeasurementConfig",
    "OscillatorTransientResult",
    "measure_oscillator_waveforms",
    "SCIntegratorEvaluationResult",
    "SCIntegratorEvaluatorV1",
    "SCIntegratorFixture",
    "TemperatureSweepConfig",
    "VoltageReferenceEvaluationResult",
    "VoltageReferenceEvaluator",
    "VoltageReferenceMeasurementConfig",
    "VoltageReferenceMetrics",
    "VoltageReferencePerformanceSpec",
    "calculate_voltage_reference_metrics",
    "evaluate_current_mirror",
    "evaluate_opamp_mode2",
]


def __getattr__(name):
    """Load OpAmp evaluator symbols lazily to avoid onboarding import cycles."""

    if name == "MixerEvaluator":
        from .mixer_evaluator import MixerEvaluator

        return MixerEvaluator
    if name in {"LDOEvaluator", "LDOEvaluationResult", "LDOMeasurementPlan", "LDOPorts"}:
        from . import ldo_evaluator

        return getattr(ldo_evaluator, name)
    if name in {
        "ComparatorEvaluationResult",
        "ComparatorEvaluator",
        "ComparatorMetrics",
    }:
        from . import comparator_evaluator

        return getattr(comparator_evaluator, name)
    if name in {
        "OpAmpEvaluationResult",
        "OpAmpEvaluator",
        "OpAmpMetrics",
        "evaluate_opamp_mode2",
    }:
        from . import opamp_evaluator

        return getattr(opamp_evaluator, name)
    if name in {
        "OscillatorAnalysisPolicy", "OscillatorEvaluationResult",
        "OscillatorEvaluator", "OscillatorMeasurementConfig",
        "OscillatorTransientResult", "measure_oscillator_waveforms",
    }:
        from . import oscillator_evaluator

        return getattr(oscillator_evaluator, name)
    if name in {
        "SCIntegratorEvaluationResult",
        "SCIntegratorEvaluatorV1",
        "SCIntegratorFixture",
    }:
        from . import sc_integrator_evaluator

        return getattr(sc_integrator_evaluator, name)
    if name in {"FilterLPFEvaluationResult", "FilterLPFEvaluator", "FilterLPFMetrics"}:
        from . import filter_lpf_evaluator

        return getattr(filter_lpf_evaluator, name)
    if name in {
        "TemperatureSweepConfig",
        "VoltageReferenceEvaluationResult",
        "VoltageReferenceEvaluator",
        "VoltageReferenceMeasurementConfig",
        "VoltageReferenceMetrics",
        "VoltageReferencePerformanceSpec",
        "calculate_voltage_reference_metrics",
    }:
        from . import voltage_reference_evaluator

        return getattr(voltage_reference_evaluator, name)
    raise AttributeError(name)
