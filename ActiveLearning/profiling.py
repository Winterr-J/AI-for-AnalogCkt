"""Real-SPICE parameter-space profiling for benchmark target construction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.stats import qmc, spearmanr

from ActiveLearning.InitializeD0.evaluator import evaluate_current_mirror
from ActiveLearning.InitializeD0.validation import (
    check_current_mirror_functionality,
    validate_parameters,
)
from ActiveLearning.onboarding import build_active_learning_circuit_config


_ROOT = Path(__file__).resolve().parent
_REPOSITORY_ROOT = _ROOT.parent
_DEFAULT_OUTPUT_ROOT = _ROOT / "results" / "profiling"
_PERCENTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
_TARGET_LEVELS = {
    "easy": {
        "minimum": 0.15,
        "maximum": 0.25,
        "center": 0.20,
        "minimum_resistance_quantile": 0.40,
    },
    "medium": {
        "minimum": 0.05,
        "maximum": 0.10,
        "center": 0.075,
        "minimum_resistance_quantile": 0.50,
    },
    "hard": {
        "minimum": 0.01,
        "maximum": 0.03,
        "center": 0.02,
        "minimum_resistance_quantile": 0.60,
    },
}

_OPAMP_METRICS = (
    "low_frequency_open_loop_gain_db",
    "unity_gain_frequency_hz",
    "phase_margin_deg",
)
_SC_INTEGRATOR_METRICS = (
    "integration_step_error_v",
    "accumulation_error_v",
    "zero_input_drift_v_per_cycle",
    "step_consistency_v",
    "virtual_ground_error_v",
)
_OPAMP_FAILURE_TAXONOMY = (
    "parameter_invalid",
    "native_op_failed",
    "gross_rail_violation",
    "input_polarity_unresolved",
    "unsupported_measurement_mode",
    "feedback_decoration_failed",
    "feedback_testbench_invalid",
    "decorated_op_failed",
    "dc_preservation_invalid",
    "ac_simulation_failed",
    "return_ratio_invalid",
    "low_frequency_gain_unavailable",
    "no_valid_unity_crossing",
    "phase_margin_unavailable",
    "simulation_exception",
)


@dataclass(frozen=True)
class ProfilingHandler:
    """Circuit-specific profiling behavior behind the shared sampler/artifacts."""

    circuit_type: str
    metric_names: tuple[str, ...]
    schema_version: str


_PROFILING_HANDLERS = {
    "CurrentMirror": ProfilingHandler(
        circuit_type="CurrentMirror",
        metric_names=("current_error", "output_resistance"),
        schema_version="spice_profiling_v1",
    ),
    "OpAmp": ProfilingHandler(
        circuit_type="OpAmp",
        metric_names=_OPAMP_METRICS,
        schema_version="opamp_spice_profiling_v1",
    ),
    "VoltageReference": ProfilingHandler(
        circuit_type="VoltageReference",
        metric_names=("reference_voltage_v", "reference_voltage_peak_to_peak_v", "temperature_coefficient_ppm_per_c"),
        schema_version="voltage_reference_profiling_v1",
    ),
    "LDO": ProfilingHandler(
        circuit_type="LDO",
        metric_names=(),  # Resolved from the experiment's selected scalar metrics.
        schema_version="ldo_selected_metric_profiling_v1",
    ),
    "SCIntegrator": ProfilingHandler(
        circuit_type="SCIntegrator",
        metric_names=_SC_INTEGRATOR_METRICS,
        schema_version="sc_integrator_profiling_v1",
    ),
    "SCAmplifier": ProfilingHandler(
        circuit_type="SCAmplifier",
        metric_names=("sampled_gain_signed", "gain_error", "output_headroom_v"),
        schema_version="sc_amplifier_profiling_pilot_v1",
    ),
}


def resolve_profiling_handler(circuit_type: str) -> ProfilingHandler:
    """Resolve the registered profiling contract for one runtime circuit type."""

    try:
        return _PROFILING_HANDLERS[str(circuit_type)]
    except KeyError as error:
        raise ValueError(f"Unsupported profiling circuit type: {circuit_type}") from error


def registered_profiling_circuit_types() -> tuple[str, ...]:
    return tuple(_PROFILING_HANDLERS)


def _parameter_space(runtime: Any) -> list[dict[str, Any]]:
    """Return ordered AutoConfig parameter metadata used by the profiler."""

    space = []
    for parameter in runtime.runtime_parameters:
        lower = float(parameter.lower)
        upper = float(parameter.upper)
        if parameter.variable_type != "continuous":
            raise NotImplementedError(
                f"Profiling supports continuous variables only: {parameter.name}"
            )
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError(f"{parameter.name}: invalid profiling bounds")
        space.append(
            {
                "name": parameter.name,
                "nominal": float(parameter.nominal),
                "lower": lower,
                "upper": upper,
                "scale": parameter.scale,
                "transform": parameter.transform,
                "fixed_sign": parameter.fixed_sign,
                "unit": parameter.unit,
            }
        )
    if not space:
        raise ValueError("AutoConfig parameter space is empty")
    return space


def _unit_to_physical(value: float, parameter: Mapping[str, Any]) -> float:
    lower = float(parameter["lower"])
    upper = float(parameter["upper"])
    transform = str(parameter.get("transform") or "").casefold()
    scale = str(parameter.get("scale") or "linear").casefold()
    fixed_sign = str(parameter.get("fixed_sign") or "").casefold()

    if transform == "log_magnitude" or scale in {"log-magnitude", "log_magnitude"}:
        if not (upper < 0.0 or lower > 0.0):
            raise ValueError(
                f"{parameter['name']}: log-magnitude range must not cross zero"
            )
        magnitude_lower = min(abs(lower), abs(upper))
        magnitude_upper = max(abs(lower), abs(upper))
        if magnitude_lower <= 0.0:
            raise ValueError(f"{parameter['name']}: log-magnitude requires nonzero bounds")
        magnitude = math.exp(
            math.log(magnitude_lower)
            + float(value) * (math.log(magnitude_upper) - math.log(magnitude_lower))
        )
        negative = fixed_sign == "negative" or upper < 0.0
        physical = -magnitude if negative else magnitude
    elif scale == "log":
        if lower <= 0.0:
            raise ValueError(f"{parameter['name']}: log scale requires positive bounds")
        physical = math.exp(
            math.log(lower) + float(value) * (math.log(upper) - math.log(lower))
        )
    elif scale in {"linear", "none", ""}:
        physical = lower + float(value) * (upper - lower)
    else:
        raise NotImplementedError(
            f"{parameter['name']}: unsupported profiling scale {parameter['scale']!r}"
        )
    return float(min(upper, max(lower, physical)))


def generate_parameter_samples(
    runtime: Any,
    *,
    samples: int,
    sampler: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate deterministic physical samples from AutoConfig metadata."""

    if samples < 1:
        raise ValueError("samples must be at least 1")
    space = _parameter_space(runtime)
    dimension = len(space)
    sampler_name = sampler.casefold()
    if sampler_name == "sobol":
        engine = qmc.Sobol(d=dimension, scramble=True, seed=int(seed))
        power = int(math.ceil(math.log2(samples)))
        normalized_matrix = engine.random_base2(power)[:samples]
    elif sampler_name == "random":
        normalized_matrix = np.random.default_rng(seed).random((samples, dimension))
    else:
        raise ValueError("sampler must be 'sobol' or 'random'")

    result = []
    for index, vector in enumerate(normalized_matrix):
        normalized = {
            parameter["name"]: float(value)
            for parameter, value in zip(space, vector)
        }
        params = {
            parameter["name"]: _unit_to_physical(value, parameter)
            for parameter, value in zip(space, vector)
        }
        result.append(
            {
                "sample_id": f"profile_{index:04d}",
                "params": params,
                "normalized_params": normalized,
            }
        )
    return result


def _functional_config(adapter: Any) -> dict[str, Any]:
    nominal = float(adapter.vout_nominal)
    return {
        "compliance_vout_start": max(0.05, nominal - 1.0),
        "compliance_vout_stop": nominal + 1.0,
        "compliance_points": 11,
        "reference_scales": (0.8, 1.0, 1.2),
    }


def _evaluate_point(
    sample: Mapping[str, Any],
    runtime: Any,
    evaluator: Callable[..., tuple[float | None, float | None, bool]],
    functional_validator: Callable[..., Mapping[str, Any]],
    functional_config: Mapping[str, Any],
) -> dict[str, Any]:
    params = dict(sample["params"])
    record = {
        "sample_id": str(sample["sample_id"]),
        "params": params,
        "normalized_params": dict(sample.get("normalized_params") or {}),
        "parameter_valid": False,
        "simulation_valid": False,
        "functional_valid": None,
        "functional_failure_reasons": [],
        "current_error": None,
        "output_resistance": None,
        "compliance_relative_variation": None,
        "tracking_max_error": None,
        "compliance_quality_smoke_passed": None,
        "tracking_quality_smoke_passed": None,
        "compliance_output_branch_alive": None,
        "reference_responsive": None,
        "failure_reason": None,
    }
    validation = validate_parameters(params, runtime.param_template)
    record["parameter_valid"] = bool(validation["parameter_valid"])
    if not record["parameter_valid"]:
        record["failure_reason"] = "; ".join(validation["violations"])
        return record

    current_error, output_resistance, simulation_valid = evaluator(
        params,
        adapter=runtime.adapter,
    )
    record["simulation_valid"] = bool(simulation_valid)
    if not simulation_valid:
        record["failure_reason"] = "CurrentMirror evaluator returned simulation_valid=False"
        return record

    record["current_error"] = float(current_error)
    record["output_resistance"] = float(output_resistance)
    functional = functional_validator(
        params,
        adapter=runtime.adapter,
        **dict(functional_config),
    )
    record["functional_valid"] = bool(functional["functional_feasible"])
    record["functional_failure_reasons"] = list(
        functional.get("failure_reasons") or []
    )
    record["compliance_relative_variation"] = functional["compliance"][
        "relative_variation"
    ]
    record["tracking_max_error"] = functional["reference_tracking"][
        "max_tracking_error"
    ]
    record["compliance_quality_smoke_passed"] = functional["compliance"].get(
        "quality_smoke_passed",
        functional["compliance"].get("passed"),
    )
    record["tracking_quality_smoke_passed"] = functional[
        "reference_tracking"
    ].get(
        "quality_smoke_passed",
        functional["reference_tracking"].get("passed"),
    )
    record["compliance_output_branch_alive"] = functional["compliance"].get(
        "output_branch_alive"
    )
    record["reference_responsive"] = functional["reference_tracking"].get(
        "responsive"
    )
    return record


def _record_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return asdict(value)
    return {}


def _invoke_opamp_evaluator(evaluator: Any, params: Mapping[str, float]) -> Any:
    method = getattr(evaluator, "evaluate", None)
    return method(params) if callable(method) else evaluator(params)


def _invoke_opamp_validator(
    validator: Any,
    params: Mapping[str, float],
    evaluation: Any,
) -> Mapping[str, Any]:
    method = getattr(validator, "validate", None)
    if callable(method):
        return method(params, evaluation, target_specs=None)
    return validator(params, evaluation, target_specs=None)


def _empty_opamp_record(sample: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": str(sample["sample_id"]),
        "params": dict(sample["params"]),
        "normalized_params": dict(sample.get("normalized_params") or {}),
        "parameter_valid": False,
        "simulation_valid": False,
        "functional_valid": False,
        "functional_status": "invalid",
        "low_frequency_open_loop_gain_db": None,
        "unity_gain_frequency_hz": None,
        "phase_margin_deg": None,
        "failure_reasons": [],
        "native_op_valid": False,
        "operating_region_valid": False,
        "feedback_testbench_valid": False,
        "decorated_op_valid": False,
        "dc_preservation_valid": False,
        "ac_simulation_valid": False,
        "polarity_status": "unavailable",
        "return_ratio_valid": False,
        "low_frequency_gain_available": False,
        "unity_crossing_available": False,
        "phase_margin_available": False,
        "unity_crossing_count": 0,
        "output_voltage": None,
        "rail_margin_low": None,
        "rail_margin_high": None,
        "feedback_dc_offset_v": None,
        "max_dc_voltage_difference": None,
        "low_frequency_plateau_spread_db": None,
        "measurement_status": "unavailable",
        "evaluation_wall_time_seconds": 0.0,
    }


def _evaluate_opamp_point(
    sample: Mapping[str, Any],
    runtime: Any,
    evaluator: Any,
    functional_validator: Any,
) -> dict[str, Any]:
    """Evaluate one OpAmp point once, then classify the existing result."""

    record = _empty_opamp_record(sample)
    params = record["params"]
    parameter_result = validate_parameters(params, runtime.param_template)
    record["parameter_valid"] = bool(parameter_result["parameter_valid"])
    if not record["parameter_valid"]:
        record["failure_reasons"] = ["parameter_invalid"]
        record["failure_reason"] = "; ".join(parameter_result["violations"])
        return record

    started = perf_counter()
    try:
        evaluation = _invoke_opamp_evaluator(evaluator, params)
        validation = dict(
            _invoke_opamp_validator(
                functional_validator,
                params,
                evaluation,
            )
        )
    except Exception as error:  # keep a long profile alive on one unexpected point
        record["evaluation_wall_time_seconds"] = perf_counter() - started
        record["failure_reasons"] = ["simulation_exception"]
        record["failure_reason"] = f"{type(error).__name__}: {error}"
        return record
    record["evaluation_wall_time_seconds"] = perf_counter() - started

    evaluation_payload = _record_mapping(evaluation)
    validation_status = _record_mapping(validation.get("status"))
    metrics = _record_mapping(validation.get("metrics"))
    diagnostics = _record_mapping(validation.get("diagnostics"))
    functional_checks = _record_mapping(validation.get("functional_checks"))
    record["parameter_valid"] = bool(validation_status.get("parameter_valid", True))
    record["simulation_valid"] = bool(
        validation_status.get(
            "simulation_valid", evaluation_payload.get("simulation_valid", False)
        )
    )
    functional_status = str(validation_status.get("functional_status", "not_evaluable"))
    if functional_status not in {"valid", "invalid", "not_evaluable"}:
        functional_status = "not_evaluable"
    record["functional_status"] = functional_status
    record["functional_valid"] = bool(
        validation_status.get("functional_valid", functional_status == "valid")
    )
    for metric_name in _OPAMP_METRICS:
        value = metrics.get(metric_name)
        record[metric_name] = (
            float(value)
            if isinstance(value, (int, float, np.number))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            else None
        )
    record["failure_reasons"] = [
        str(reason) for reason in validation.get("failure_reasons") or []
    ]
    record["failure_reason"] = (
        None if not record["failure_reasons"] else "; ".join(record["failure_reasons"])
    )
    record["measurement_status"] = str(
        diagnostics.get(
            "evaluator_measurement_status",
            evaluation_payload.get("measurement_status", "unavailable"),
        )
    )
    for name in (
        "native_op_valid",
        "decorated_op_valid",
        "dc_preservation_valid",
        "ac_simulation_valid",
        "return_ratio_valid",
    ):
        record[name] = bool(diagnostics.get(name, False))
    for name in (
        "operating_region_valid",
        "feedback_testbench_valid",
        "low_frequency_gain_available",
        "unity_crossing_available",
        "phase_margin_available",
    ):
        record[name] = bool(functional_checks.get(name, False))
    for name in (
        "output_voltage",
        "rail_margin_low",
        "rail_margin_high",
        "feedback_dc_offset_v",
        "max_dc_voltage_difference",
    ):
        value = diagnostics.get(name)
        record[name] = (
            float(value)
            if isinstance(value, (int, float, np.number))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            else None
        )
    record["polarity_status"] = str(diagnostics.get("polarity_status", "unavailable"))
    crossing_count = diagnostics.get("unity_crossing_count", 0)
    record["unity_crossing_count"] = (
        int(crossing_count)
        if isinstance(crossing_count, (int, np.integer))
        and not isinstance(crossing_count, bool)
        else 0
    )
    plateau = diagnostics.get("low_frequency_plateau_spread_db")
    record["low_frequency_plateau_spread_db"] = (
        float(plateau)
        if isinstance(plateau, (int, float, np.number))
        and not isinstance(plateau, bool)
        and math.isfinite(float(plateau))
        else None
    )
    return record


def _evaluate_sc_integrator_point(
    sample: Mapping[str, Any],
    runtime: Any,
    evaluator: Any,
    functional_validator: Any,
) -> dict[str, Any]:
    """Evaluate one profiling point through the shared structured V1 core."""

    params = dict(sample["params"])
    valid = validate_parameters(params, runtime.param_template)
    record = {
        "sample_id": str(sample["sample_id"]),
        "params": params,
        "normalized_params": dict(sample.get("normalized_params") or {}),
        "metrics": {name: None for name in _SC_INTEGRATOR_METRICS},
        "metric_status": {name: "not_evaluated" for name in _SC_INTEGRATOR_METRICS},
        "status": {
            "parameter_valid": bool(valid["parameter_valid"]),
            "simulation_valid": False,
            "measurement_valid": False,
            "functional_valid": False,
            "functional_status": "invalid",
            "meets_spec": None,
            "spec_evaluated": False,
        },
        "failure_reasons": list(valid["violations"]),
        "diagnostics": {},
        "native_simulator_attempts": 0,
        "native_simulator_returns": 0,
        "evaluation_wall_time_seconds": 0.0,
    }
    if not valid["parameter_valid"]:
        return record
    started = perf_counter()
    try:
        evaluation = _invoke_opamp_evaluator(evaluator, params)
        validation = dict(
            _invoke_opamp_validator(functional_validator, params, evaluation)
        )
    except Exception as error:
        record["evaluation_wall_time_seconds"] = perf_counter() - started
        record["failure_reasons"] = [f"{type(error).__name__}: {error}"]
        return record
    record["evaluation_wall_time_seconds"] = perf_counter() - started
    evaluation_payload = _record_mapping(evaluation)
    diagnostics = _record_mapping(validation.get("diagnostics"))
    record["metrics"] = dict(validation.get("metrics") or {})
    record["metric_status"] = dict(
        evaluation_payload.get("metric_status")
        or {name: "not_evaluated" for name in _SC_INTEGRATOR_METRICS}
    )
    record["status"] = dict(validation.get("status") or {})
    record["failure_reasons"] = list(validation.get("failure_reasons") or [])
    record["diagnostics"] = diagnostics
    record["native_simulator_attempts"] = int(
        diagnostics.get("native_simulator_attempts") or 0
    )
    record["native_simulator_returns"] = int(
        diagnostics.get("native_simulator_returns") or 0
    )
    return record


def run_spice_profile(
    runtime: Any,
    sampled_points: Sequence[Mapping[str, Any]],
    *,
    evaluator: Any | None = None,
    functional_validator: Any | None = None,
    target_specs: Mapping[str, Any] | None = None,
    progress: Callable[[int, int], None] | None = None,
    sc_integrator_nominal_reference: Mapping[str, Any] | None = None,
    sc_integrator_record_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate sampled points and a separate nominal reference point."""

    handler = resolve_profiling_handler(runtime.circuit_type)
    if handler.circuit_type == "SCAmplifier":
        raise ValueError("SCAmplifier Profiling requires the frozen circuit_0269 pilot runner")
    if handler.circuit_type == "VoltageReference":
        raise ValueError("VoltageReference requires configuration-aware run_voltage_reference_profile")
    if handler.circuit_type == "LDO":
        from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_runtime_ldo_selection

        selection = compile_runtime_ldo_selection(runtime)
        specs = selection.target_specs if target_specs is None else dict(target_specs)
        if specs != selection.target_specs:
            raise ValueError("LDO profiling targets differ from selected metrics")
        ldo_evaluator = evaluator or runtime.create_evaluator()
        ldo_validator = functional_validator or runtime.create_functional_validator()

        def measure(sample):
            params = dict(sample["params"])
            valid = validate_parameters(params, runtime.param_template)
            record = {
                "sample_id": str(sample["sample_id"]), "params": params,
                "normalized_params": dict(sample.get("normalized_params") or {}),
                "candidate_index": sample.get("candidate_index"),
                "sampling_seed": sample.get("sampling_seed"),
                "reference_kind": sample.get("reference_kind", "sampled_candidate"),
                "metrics": {name: None for name in selection.plan.selected_metrics},
                "metric_status": {name: "NOT_EVALUATED" for name in selection.plan.selected_metrics},
                "status": {"parameter_valid": bool(valid["parameter_valid"]),
                           "simulation_valid": None, "functional_valid": False,
                           "measurement_valid": False,
                           "meets_spec": None if not specs else False},
                "failure_reasons": [], "diagnostics": {},
                "analysis_count": {"op": None, "ac": None},
                "completed_backend_calls": {"op": None, "ac": None},
                "native_run_attempts": None,
                "native_run_returns": None,
                "evaluation_wall_time_seconds": None,
            }
            if sample.get("sampling_group") is not None:
                record.update({key: sample.get(key) for key in (
                    "sampling_group", "perturbation_description",
                    "nominal_reference_source", "physical_params",
                )})
            if not valid["parameter_valid"]:
                record["failure_reasons"] = list(valid["violations"])
                return record
            if (record.get("physical_params") is None
                    and runtime.testbench_config.get("profiling_sampling")
                    and getattr(runtime, "candidate_builder", None) is not None):
                record["physical_params"] = runtime.candidate_builder.expand_candidate(params)
            started = perf_counter()
            try:
                evaluation = ldo_evaluator.evaluate(params)
                validation = ldo_validator.validate(
                    params, evaluation, target_specs=specs if specs else None,
                )
            except Exception as error:
                record["evaluation_wall_time_seconds"] = perf_counter() - started
                record["status"]["simulation_valid"] = False
                record["failure_reasons"] = [f"{type(error).__name__}: {error}"]
                return record
            record["evaluation_wall_time_seconds"] = perf_counter() - started
            record["metrics"] = dict(validation["metrics"])
            record["status"] = dict(validation["status"])
            record["analysis_count"] = dict(evaluation.diagnostics.get("analysis_count") or {})
            record["completed_backend_calls"] = dict(evaluation.diagnostics.get("completed_backend_calls") or {})
            record["native_run_attempts"] = evaluation.diagnostics.get("native_run_attempts")
            record["native_run_returns"] = evaluation.diagnostics.get("native_run_returns")
            record["metric_status"] = {
                name: evaluation.metric_status[name] for name in selection.plan.selected_metrics
            }
            record["failure_reasons"] = list(validation.get("failure_reasons") or [])
            record["diagnostics"] = dict(validation.get("diagnostics") or {})
            return record

        records = []
        total = len(sampled_points)
        for index, sample in enumerate(sampled_points, start=1):
            records.append(measure(sample))
            if progress is not None:
                progress(index, total)
        nominal = measure({
            "sample_id": "nominal_reference", "normalized_params": {},
            "reference_kind": "nominal_reference",
            "sampling_group": "nominal_reference" if runtime.testbench_config.get("profiling_sampling") else None,
            "perturbation_description": "unchanged approved nominal" if runtime.testbench_config.get("profiling_sampling") else None,
            "nominal_reference_source": runtime.testbench_config.get("profiling_sampling", {}).get("nominal_reference_source"),
            "sampling_seed": sampled_points[0].get("sampling_seed") if sampled_points else None,
            "params": {item.name: float(item.nominal) for item in runtime.runtime_parameters},
        })
        return records, nominal
    if handler.circuit_type == "OpAmp":
        opamp_evaluator = evaluator or runtime.create_evaluator()
        opamp_validator = functional_validator or runtime.create_functional_validator()
        records = []
        total = len(sampled_points)
        for index, sample in enumerate(sampled_points, start=1):
            records.append(
                _evaluate_opamp_point(
                    sample,
                    runtime,
                    opamp_evaluator,
                    opamp_validator,
                )
            )
            if progress is not None:
                progress(index, total)
        nominal_params = {
            parameter.name: float(parameter.nominal)
            for parameter in runtime.runtime_parameters
        }
        nominal = _evaluate_opamp_point(
            {
                "sample_id": "nominal_reference",
                "params": nominal_params,
                "normalized_params": {},
            },
            runtime,
            opamp_evaluator,
            opamp_validator,
        )
        return records, nominal

    if handler.circuit_type == "SCIntegrator":
        if target_specs:
            raise ValueError(
                "SCIntegrator profiling is target-free; K_target and S0 belong to D0/AL"
            )
        sc_evaluator = evaluator or runtime.create_evaluator()
        sc_validator = functional_validator or runtime.create_functional_validator()
        records = []
        total = len(sampled_points)
        for index, sample in enumerate(sampled_points, start=1):
            record = _evaluate_sc_integrator_point(
                sample, runtime, sc_evaluator, sc_validator,
            )
            records.append(record)
            if sc_integrator_record_callback is not None:
                sc_integrator_record_callback(record)
            if progress is not None:
                progress(index, total)
        nominal = (dict(sc_integrator_nominal_reference)
                   if sc_integrator_nominal_reference is not None else
                   _evaluate_sc_integrator_point(
                       {
                           "sample_id": "nominal_reference",
                           "params": {
                               parameter.name: float(parameter.nominal)
                               for parameter in runtime.runtime_parameters
                           },
                           "normalized_params": {},
                       },
                       runtime,
                       sc_evaluator,
                       sc_validator,
                   ))
        return records, nominal

    current_mirror_evaluator = evaluator or evaluate_current_mirror
    current_mirror_validator = functional_validator or check_current_mirror_functionality
    config = _functional_config(runtime.adapter)
    records = []
    total = len(sampled_points)
    for index, sample in enumerate(sampled_points, start=1):
        records.append(
            _evaluate_point(
                sample,
                runtime,
                current_mirror_evaluator,
                current_mirror_validator,
                config,
            )
        )
        if progress is not None:
            progress(index, total)

    nominal_params = {
        parameter.name: float(parameter.nominal)
        for parameter in runtime.runtime_parameters
    }
    nominal = _evaluate_point(
        {
            "sample_id": "nominal_reference",
            "params": nominal_params,
            "normalized_params": {},
        },
        runtime,
        current_mirror_evaluator,
        current_mirror_validator,
        config,
    )
    return records, nominal


def _distribution(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    result = {"min": float(np.min(array))}
    for quantile in _PERCENTILES:
        result[f"p{int(quantile * 100):02d}"] = float(np.quantile(array, quantile))
    result["max"] = float(np.max(array))
    return result


def _pareto_records(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    result = []
    for index, candidate in enumerate(records):
        error = float(candidate["current_error"])
        resistance = float(candidate["output_resistance"])
        dominated = any(
            other_index != index
            and float(other["current_error"]) <= error
            and float(other["output_resistance"]) >= resistance
            and (
                float(other["current_error"]) < error
                or float(other["output_resistance"]) > resistance
            )
            for other_index, other in enumerate(records)
        )
        if not dominated:
            result.append(candidate)
    return sorted(result, key=lambda item: float(item["current_error"]))


def _joint_target_grid(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    errors = np.asarray([record["current_error"] for record in records], dtype=float)
    resistances = np.asarray(
        [record["output_resistance"] for record in records], dtype=float
    )
    quantiles = np.arange(0.01, 1.0, 0.01)
    error_thresholds = np.quantile(errors, quantiles)
    resistance_thresholds = np.quantile(resistances, quantiles)
    candidates: dict[tuple[float, float], dict[str, Any]] = {}
    for error_quantile, error_target in zip(quantiles, error_thresholds):
        for resistance_quantile, resistance_target in zip(
            quantiles, resistance_thresholds
        ):
            mask = (errors <= error_target) & (resistances >= resistance_target)
            count = int(np.count_nonzero(mask))
            if count == 0:
                continue
            key = (float(error_target), float(resistance_target))
            candidate = {
                "current_error_max": key[0],
                "output_resistance_min": key[1],
                "joint_feasible_count": count,
                "joint_feasible_rate": float(count / len(records)),
                "current_error_quantile": float(error_quantile),
                "output_resistance_quantile": float(resistance_quantile),
                "support_sample_ids": [
                    records[index]["sample_id"]
                    for index in np.flatnonzero(mask)[:10]
                ],
            }
            previous = candidates.get(key)
            if previous is None or abs(
                error_quantile - (1.0 - resistance_quantile)
            ) < abs(
                previous["current_error_quantile"]
                - (1.0 - previous["output_resistance_quantile"])
            ):
                candidates[key] = candidate
    return list(candidates.values())


def _select_target_levels(
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any] | None]:
    selected = {}
    previous: Mapping[str, Any] | None = None
    for level, limits in _TARGET_LEVELS.items():
        eligible = [
            candidate
            for candidate in candidates
            if limits["minimum"]
            <= float(candidate["joint_feasible_rate"])
            <= limits["maximum"]
            and float(candidate["output_resistance_quantile"])
            >= limits["minimum_resistance_quantile"]
            and (
                previous is None
                or (
                    float(candidate["current_error_max"])
                    <= float(previous["current_error_max"])
                    and float(candidate["output_resistance_min"])
                    >= float(previous["output_resistance_min"])
                )
            )
        ]
        if not eligible:
            selected[level] = None
            continue
        # Within the requested empirical-rate band, prefer the strictest
        # current-accuracy threshold while keeping Rout progressively above a
        # nontrivial distribution quantile.  This prevents a high-Rout target
        # from making current_error effectively unconstrained.
        selected[level] = dict(
            min(
                eligible,
                key=lambda candidate: (
                    float(candidate["current_error_max"]),
                    abs(float(candidate["joint_feasible_rate"]) - limits["center"]),
                    -float(candidate["output_resistance_min"]),
                ),
            )
        )
        previous = selected[level]
    return selected


def _analyze_current_mirror_profile(
    records: Sequence[Mapping[str, Any]],
    nominal_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute valid-only distributions, Pareto points, and joint targets."""

    simulation_valid = [record for record in records if record["simulation_valid"]]
    valid = [
        record
        for record in simulation_valid
        if record["functional_valid"] is True
    ]
    if not valid:
        return {
            "analysis_status": "no_functional_valid_samples",
            "total_samples": len(records),
            "simulation_valid_samples": len(simulation_valid),
            "simulation_invalid_samples": len(records) - len(simulation_valid),
            "simulation_valid_rate": float(len(simulation_valid) / len(records)),
            "functional_valid_samples": 0,
            "functional_invalid_samples": len(simulation_valid),
            "functional_valid_rate": 0.0,
            "functional_valid_rate_given_simulation_valid": 0.0,
            "valid_samples": 0,
            "invalid_samples": len(records),
            "valid_rate": 0.0,
            "current_error": None,
            "output_resistance": None,
            "joint_tradeoff": {
                "spearman_correlation": None,
                "p_value": None,
                "interpretation": "unavailable_without_functional_valid_samples",
            },
            "pareto_point_count": 0,
            "representative_pareto_points": [],
            "target_candidates": {"easy": None, "medium": None, "hard": None},
            "target_pool_filter": (
                "simulation_valid == True AND functional_valid == True"
            ),
            "functional_failure_reason_counts": {
                reason: sum(
                    reason in record.get("functional_failure_reasons", [])
                    for record in simulation_valid
                )
                for reason in sorted(
                    {
                        reason
                        for record in simulation_valid
                        for reason in record.get("functional_failure_reasons", [])
                    }
                )
            },
            "target_selection_policy": {
                "primary": "empirical joint feasible-rate bands",
                "difficulty_is_nested": True,
                "minimum_output_resistance_quantiles": {
                    level: limits["minimum_resistance_quantile"]
                    for level, limits in _TARGET_LEVELS.items()
                },
                "tie_break": "strictest current_error threshold",
            },
            "recommended_level": None,
            "nominal_reference": dict(nominal_record),
        }
    errors = [float(record["current_error"]) for record in valid]
    resistances = [float(record["output_resistance"]) for record in valid]
    pareto = _pareto_records(valid)
    candidates = _joint_target_grid(valid)
    targets = _select_target_levels(candidates)
    if np.ptp(errors) == 0.0 or np.ptp(resistances) == 0.0:
        rho, p_value = math.nan, math.nan
    else:
        rho, p_value = spearmanr(errors, resistances)
    correlation = None if not math.isfinite(float(rho)) else float(rho)
    if correlation is None:
        interpretation = "undefined"
    elif correlation >= 0.25:
        interpretation = "tradeoff"
    elif correlation <= -0.25:
        interpretation = "objectives_aligned"
    else:
        interpretation = "weak_or_no_monotonic_relationship"

    representative_pareto = pareto
    if len(pareto) > 10:
        indices = np.linspace(0, len(pareto) - 1, 10, dtype=int)
        representative_pareto = [pareto[index] for index in indices]
    return {
        "total_samples": len(records),
        "simulation_valid_samples": len(simulation_valid),
        "simulation_invalid_samples": len(records) - len(simulation_valid),
        "simulation_valid_rate": float(len(simulation_valid) / len(records)),
        "functional_valid_samples": len(valid),
        "functional_invalid_samples": len(simulation_valid) - len(valid),
        "functional_valid_rate": float(len(valid) / len(records)),
        "functional_valid_rate_given_simulation_valid": float(
            len(valid) / len(simulation_valid)
        ),
        # Compatibility aliases now describe the target-construction pool.
        "valid_samples": len(valid),
        "invalid_samples": len(records) - len(valid),
        "valid_rate": float(len(valid) / len(records)),
        "current_error": _distribution(errors),
        "output_resistance": _distribution(resistances),
        "joint_tradeoff": {
            "spearman_correlation": correlation,
            "p_value": (
                None if not math.isfinite(float(p_value)) else float(p_value)
            ),
            "interpretation": interpretation,
        },
        "pareto_point_count": len(pareto),
        "representative_pareto_points": [
            {
                "sample_id": record["sample_id"],
                "current_error": record["current_error"],
                "output_resistance": record["output_resistance"],
            }
            for record in representative_pareto
        ],
        "target_candidates": targets,
        "target_pool_filter": "simulation_valid == True AND functional_valid == True",
        "functional_failure_reason_counts": {
            reason: sum(
                reason in record.get("functional_failure_reasons", [])
                for record in simulation_valid
            )
            for reason in sorted(
                {
                    reason
                    for record in simulation_valid
                    for reason in record.get("functional_failure_reasons", [])
                }
            )
        },
        "target_selection_policy": {
            "primary": "empirical joint feasible-rate bands",
            "difficulty_is_nested": True,
            "minimum_output_resistance_quantiles": {
                level: limits["minimum_resistance_quantile"]
                for level, limits in _TARGET_LEVELS.items()
            },
            "tie_break": "strictest current_error threshold",
        },
        "recommended_level": "medium" if targets["medium"] is not None else None,
        "nominal_reference": dict(nominal_record),
    }


def _canonical_opamp_reason(reason: str) -> str:
    aliases = {
        "output_outside_supply_rails": "gross_rail_violation",
        "polarity_unresolved": "input_polarity_unresolved",
    }
    return aliases.get(str(reason), str(reason))


def _opamp_failure_counts(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    discovered = {
        _canonical_opamp_reason(reason)
        for record in records
        for reason in record.get("failure_reasons") or []
    }
    keys = sorted(set(_OPAMP_FAILURE_TAXONOMY) | discovered)
    counts = {name: 0 for name in keys}
    for record in records:
        per_record = {
            _canonical_opamp_reason(reason)
            for reason in record.get("failure_reasons") or []
        }
        for reason in per_record:
            counts[reason] += 1
    return counts


def _maximize_pareto_records(
    records: Sequence[Mapping[str, Any]],
    metric_names: Sequence[str],
) -> list[Mapping[str, Any]]:
    values = np.asarray(
        [[float(record[name]) for name in metric_names] for record in records],
        dtype=float,
    )
    result = []
    for index, candidate in enumerate(values):
        dominated = np.any(
            np.all(values >= candidate, axis=1)
            & np.any(values > candidate, axis=1)
        )
        if not dominated:
            result.append(records[index])
    return result


def _compact_opamp_point(
    record: Mapping[str, Any] | None,
    *,
    include_params: bool = False,
) -> dict[str, Any] | None:
    if record is None:
        return None
    result = {"sample_id": record["sample_id"]}
    result.update({name: record.get(name) for name in _OPAMP_METRICS})
    if include_params:
        result["params"] = dict(record.get("params") or {})
    return result


def _metric_matrix(records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    matrix = np.asarray(
        [[float(record[name]) for name in _OPAMP_METRICS] for record in records],
        dtype=float,
    )
    matrix[:, 1] = np.log10(matrix[:, 1])
    return matrix


def _normalize_columns(matrix: np.ndarray) -> np.ndarray:
    lower = np.min(matrix, axis=0)
    spread = np.ptp(matrix, axis=0)
    return np.divide(
        matrix - lower,
        spread,
        out=np.full_like(matrix, 0.5),
        where=spread > 0.0,
    )


def _correlation_result(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    if len(x) < 2 or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        pearson = None
        spearman = None
        p_value = None
    else:
        pearson_value = float(np.corrcoef(x, y)[0, 1])
        spearman_value, p_value_raw = spearmanr(x, y)
        pearson = pearson_value if math.isfinite(pearson_value) else None
        spearman = (
            float(spearman_value) if math.isfinite(float(spearman_value)) else None
        )
        p_value = float(p_value_raw) if math.isfinite(float(p_value_raw)) else None
    if spearman is None:
        interpretation = "insufficient_or_constant_data"
    elif spearman <= -0.70:
        interpretation = "strong_tradeoff"
    elif spearman <= -0.40:
        interpretation = "moderate_tradeoff"
    elif spearman >= 0.70:
        interpretation = "strong_positive_association"
    elif spearman >= 0.40:
        interpretation = "moderate_positive_association"
    else:
        interpretation = "weak_or_no_clear_tradeoff"
    return {
        "pearson_correlation": pearson,
        "spearman_correlation": spearman,
        "spearman_p_value": p_value,
        "interpretation": interpretation,
        "interpretation_rule": (
            "Spearman rho: <=-0.70 strong tradeoff; <=-0.40 moderate tradeoff; "
            "abs(rho)<0.40 weak/no clear tradeoff; positive thresholds denote "
            "association, not causation"
        ),
    }


def _opamp_correlations(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            name: _correlation_result(np.asarray([]), np.asarray([]))
            for name in ("aol_vs_ugf", "aol_vs_pm", "ugf_vs_pm")
        }
    matrix = _metric_matrix(records)
    pairs = {
        "aol_vs_ugf": (matrix[:, 0], matrix[:, 1], "log10_hz"),
        "aol_vs_pm": (matrix[:, 0], matrix[:, 2], "identity"),
        "ugf_vs_pm": (matrix[:, 1], matrix[:, 2], "log10_hz"),
    }
    result = {}
    for name, (first, second, ugf_transform) in pairs.items():
        result[name] = {
            **_correlation_result(first, second),
            "ugf_transform": ugf_transform,
            "population": "functional_valid",
        }
    return result


def _candidate_threshold_support(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not records:
        return []
    arrays = {
        name: np.asarray([float(record[name]) for record in records], dtype=float)
        for name in _OPAMP_METRICS
    }
    quantiles = {
        "low_frequency_open_loop_gain_db": (0.50, 0.75, 0.90),
        "unity_gain_frequency_hz": (0.50, 0.75, 0.90),
        "phase_margin_deg": (0.25, 0.50, 0.75),
    }
    thresholds = {
        name: {quantile: float(np.quantile(arrays[name], quantile)) for quantile in levels}
        for name, levels in quantiles.items()
    }
    result = []
    for aol_quantile in quantiles[_OPAMP_METRICS[0]]:
        for ugf_quantile in quantiles[_OPAMP_METRICS[1]]:
            for pm_quantile in quantiles[_OPAMP_METRICS[2]]:
                aol = thresholds[_OPAMP_METRICS[0]][aol_quantile]
                ugf = thresholds[_OPAMP_METRICS[1]][ugf_quantile]
                pm = thresholds[_OPAMP_METRICS[2]][pm_quantile]
                mask = (
                    (arrays[_OPAMP_METRICS[0]] >= aol)
                    & (arrays[_OPAMP_METRICS[1]] >= ugf)
                    & (arrays[_OPAMP_METRICS[2]] >= pm)
                )
                support_indices = np.flatnonzero(mask)
                result.append(
                    {
                        "aol_quantile": f"p{int(aol_quantile * 100)}",
                        "aol_threshold_db": aol,
                        "ugf_quantile": f"p{int(ugf_quantile * 100)}",
                        "ugf_threshold_hz": ugf,
                        "pm_quantile": f"p{int(pm_quantile * 100)}",
                        "pm_threshold_deg": pm,
                        "joint_support_count": int(len(support_indices)),
                        "joint_support_rate": float(len(support_indices) / len(records)),
                        "support_sample_ids": [
                            records[index]["sample_id"] for index in support_indices[:10]
                        ],
                    }
                )
    return result


def _crossing_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {"exactly_one": 0, "multiple": 0, "none": 0}
    for record in records:
        value = int(record.get("unity_crossing_count") or 0)
        if value == 1:
            counts["exactly_one"] += 1
        elif value > 1:
            counts["multiple"] += 1
        else:
            counts["none"] += 1
    return counts


def _plateau_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [
        float(record["low_frequency_plateau_spread_db"])
        for record in records
        if record.get("low_frequency_plateau_spread_db") is not None
    ]
    return {
        "plateau_valid_count": len(values),
        "plateau_unavailable_count": len(records) - len(values),
        "spread_db": _distribution(values) if values else None,
    }


def _opamp_representatives(
    records: Sequence[Mapping[str, Any]],
    nominal_record: Mapping[str, Any],
    pareto: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not records:
        return {
            "highest_aol": None,
            "highest_ugf": None,
            "highest_pm": None,
            "balanced_pareto": None,
            "closest_to_nominal": None,
            "balanced_rule": "unavailable_without_functional_valid_samples",
            "distance_rule": "unavailable_without_functional_valid_samples",
        }
    highest = {
        "highest_aol": max(records, key=lambda item: float(item[_OPAMP_METRICS[0]])),
        "highest_ugf": max(records, key=lambda item: float(item[_OPAMP_METRICS[1]])),
        "highest_pm": max(records, key=lambda item: float(item[_OPAMP_METRICS[2]])),
    }
    pareto_matrix = _normalize_columns(_metric_matrix(pareto))
    balance_scores = np.min(pareto_matrix, axis=1)
    balanced = pareto[int(np.argmax(balance_scores))]

    nominal_metrics_available = all(
        isinstance(nominal_record.get(name), (int, float, np.number))
        and not isinstance(nominal_record.get(name), bool)
        and math.isfinite(float(nominal_record[name]))
        for name in _OPAMP_METRICS
    )
    closest = None
    if nominal_metrics_available:
        sample_matrix = _metric_matrix(records)
        combined = np.vstack(
            [
                sample_matrix,
                np.asarray(
                    [[float(nominal_record[name]) for name in _OPAMP_METRICS]],
                    dtype=float,
                ),
            ]
        )
        combined[-1, 1] = math.log10(combined[-1, 1])
        normalized = _normalize_columns(combined)
        distances = np.linalg.norm(normalized[:-1] - normalized[-1], axis=1)
        closest = records[int(np.argmin(distances))]
    return {
        **{name: _compact_opamp_point(record, include_params=True) for name, record in highest.items()},
        "balanced_pareto": _compact_opamp_point(balanced, include_params=True),
        "closest_to_nominal": _compact_opamp_point(closest, include_params=True),
        "balanced_rule": (
            "maximize the minimum min-max-normalized objective over the Pareto set; "
            "UGF is transformed with log10 before normalization"
        ),
        "distance_rule": (
            "minimum Euclidean distance to nominal in dataset min-max-normalized "
            "[Aol_dB, log10(UGF_Hz), PM_deg] space; unavailable if nominal metrics are missing"
        ),
    }


def _focused_profiling_decision(
    total: int,
    functional_count: int,
    pareto_count: int,
    high_quantile_support: int,
) -> tuple[str, list[str]]:
    reasons = []
    if functional_count < max(50, math.ceil(0.20 * total)):
        reasons.append("functional-valid coverage is below 50 points or 20%")
    if pareto_count < 4:
        reasons.append("the three-objective Pareto set has fewer than 4 points")
    if high_quantile_support <= 2:
        reasons.append("joint P75/P75/P75 support has at most 2 points")
    if reasons:
        return "needed", reasons

    uncertain = []
    if functional_count < max(120, math.ceil(0.40 * total)):
        uncertain.append("functional-valid coverage is below 120 points or 40%")
    if pareto_count < 8:
        uncertain.append("the three-objective Pareto set has fewer than 8 points")
    if high_quantile_support < 8:
        uncertain.append("joint P75/P75/P75 support has fewer than 8 points")
    if uncertain:
        return "uncertain", uncertain
    return "not_needed", [
        "functional-valid, Pareto, and joint P75/P75/P75 coverage meet the declared global-profile sufficiency rule"
    ]


def _analyze_opamp_profile(
    records: Sequence[Mapping[str, Any]],
    nominal_record: Mapping[str, Any],
    *,
    total_wall_time_seconds: float | None = None,
) -> dict[str, Any]:
    total = len(records)
    parameter_valid = [record for record in records if record.get("parameter_valid")]
    simulation_valid = [record for record in records if record.get("simulation_valid")]
    functional_valid = [
        record
        for record in records
        if record.get("functional_valid") is True
        and all(record.get(name) is not None for name in _OPAMP_METRICS)
    ]
    invalid = [record for record in records if record.get("functional_status") == "invalid"]
    not_evaluable = [
        record for record in records if record.get("functional_status") == "not_evaluable"
    ]
    wall_time = (
        float(total_wall_time_seconds)
        if total_wall_time_seconds is not None
        else float(sum(float(record.get("evaluation_wall_time_seconds") or 0.0) for record in records))
    )
    distributions = {
        name: (
            _distribution([float(record[name]) for record in functional_valid])
            if functional_valid
            else None
        )
        for name in _OPAMP_METRICS
    }
    nominal_percentiles = {}
    for name in _OPAMP_METRICS:
        nominal_value = nominal_record.get(name)
        if functional_valid and nominal_value is not None:
            values = np.asarray([float(record[name]) for record in functional_valid])
            nominal_percentiles[name] = float(
                100.0 * np.count_nonzero(values <= float(nominal_value)) / len(values)
            )
        else:
            nominal_percentiles[name] = None

    pareto = _maximize_pareto_records(functional_valid, _OPAMP_METRICS) if functional_valid else []
    representatives = _opamp_representatives(functional_valid, nominal_record, pareto)
    support = _candidate_threshold_support(functional_valid)
    high_support = next(
        (
            int(item["joint_support_count"])
            for item in support
            if item["aol_quantile"] == "p75"
            and item["ugf_quantile"] == "p75"
            and item["pm_quantile"] == "p75"
        ),
        0,
    )
    focused, focused_reasons = _focused_profiling_decision(
        total, len(functional_valid), len(pareto), high_support
    )
    anchors = []
    if focused != "not_needed":
        candidates = [
            ("nominal", nominal_record),
            ("highest_aol_pareto", max(pareto, key=lambda item: float(item[_OPAMP_METRICS[0]])) if pareto else None),
            ("highest_ugf_pareto", max(pareto, key=lambda item: float(item[_OPAMP_METRICS[1]])) if pareto else None),
            ("balanced_pareto", next((item for item in pareto if representatives["balanced_pareto"] and item["sample_id"] == representatives["balanced_pareto"]["sample_id"]), None)),
        ]
        seen = set()
        for role, record in candidates:
            if record is None or record["sample_id"] in seen:
                continue
            seen.add(record["sample_id"])
            anchors.append({"role": role, **(_compact_opamp_point(record, include_params=True) or {})})

    pm_values = np.asarray(
        [float(record["phase_margin_deg"]) for record in functional_valid], dtype=float
    )
    pm_bins = {
        "less_than_0_deg": int(np.count_nonzero(pm_values < 0.0)),
        "0_to_less_than_30_deg": int(np.count_nonzero((pm_values >= 0.0) & (pm_values < 30.0))),
        "30_to_less_than_60_deg": int(np.count_nonzero((pm_values >= 30.0) & (pm_values < 60.0))),
        "60_to_90_deg_inclusive": int(np.count_nonzero((pm_values >= 60.0) & (pm_values <= 90.0))),
        "greater_than_90_deg": int(np.count_nonzero(pm_values > 90.0)),
    }
    return {
        "analysis_status": "complete" if functional_valid else "no_functional_valid_samples",
        "total_samples": total,
        "parameter_valid_count": len(parameter_valid),
        "parameter_valid_rate": float(len(parameter_valid) / total) if total else 0.0,
        "simulation_valid_count": len(simulation_valid),
        "simulation_valid_samples": len(simulation_valid),
        "simulation_invalid_samples": total - len(simulation_valid),
        "simulation_valid_rate": float(len(simulation_valid) / total) if total else 0.0,
        "functional_valid_count": len(functional_valid),
        "functional_valid_samples": len(functional_valid),
        "functional_valid_rate": float(len(functional_valid) / total) if total else 0.0,
        "invalid_count": len(invalid),
        "not_evaluable_count": len(not_evaluable),
        "functional_status_counts": {
            "valid": len(functional_valid),
            "invalid": len(invalid),
            "not_evaluable": len(not_evaluable),
        },
        "failure_reason_counts": _opamp_failure_counts(records),
        "metric_distributions": distributions,
        **distributions,
        "nominal_reference": dict(nominal_record),
        "nominal_empirical_percentile": nominal_percentiles,
        "nominal_percentile_definition": (
            "100 * count(functional-valid sampled metric <= nominal metric) / functional-valid count"
        ),
        "correlations": _opamp_correlations(functional_valid),
        "correlation_note": "Descriptive association only; no causal interpretation.",
        "pareto_objectives": [f"maximize {name}" for name in _OPAMP_METRICS],
        "pareto_point_count": len(pareto),
        "pareto_points": [
            _compact_opamp_point(record, include_params=True) for record in pareto
        ],
        "representative_points": representatives,
        "phase_margin_bins": pm_bins,
        "unity_crossing_diagnostics": {
            "functional_valid": _crossing_counts(functional_valid),
            "parameter_valid": _crossing_counts(parameter_valid),
        },
        "low_frequency_plateau_diagnostics": {
            "functional_valid": _plateau_counts(functional_valid),
            "parameter_valid": _plateau_counts(parameter_valid),
        },
        "candidate_threshold_support": support,
        "candidate_threshold_note": (
            "All thresholds are empirical profiling quantiles; no engineering target is selected."
        ),
        "focused_profiling_needed": focused,
        "focused_profiling_decision_reasons": focused_reasons,
        "focused_profiling_decision_rule": {
            "needed": "functional-valid < max(50,20%), Pareto <4, or joint P75/P75/P75 <=2",
            "uncertain": "functional-valid < max(120,40%), Pareto <8, or joint P75/P75/P75 <8",
            "not_needed": "none of the needed/uncertain conditions apply",
        },
        "focused_anchor_candidates": anchors,
        "total_profiling_wall_time_seconds": wall_time,
        "average_seconds_per_requested_sample": (wall_time / total if total else None),
        "performance_target_selected": False,
    }


def analyze_profile(
    records: Sequence[Mapping[str, Any]],
    nominal_record: Mapping[str, Any],
    *,
    circuit_type: str = "CurrentMirror",
    total_wall_time_seconds: float | None = None,
) -> dict[str, Any]:
    """Dispatch shared profiling records to circuit-specific summary logic."""

    handler = resolve_profiling_handler(circuit_type)
    if handler.circuit_type == "SCAmplifier":
        raise ValueError("SCAmplifier summary requires the frozen circuit_0269 pilot runner")
    if handler.circuit_type == "VoltageReference":
        raise ValueError("VoltageReference requires configuration-aware analyze_records")
    if handler.circuit_type == "LDO":
        names = list((records[0] if records else nominal_record)["metrics"])
        valid = [row for row in records if row["status"].get("functional_valid") is True]
        distributions = {}
        for name in names:
            values = [float(row["metrics"][name]) for row in valid
                      if row["metrics"].get(name) is not None
                      and math.isfinite(float(row["metrics"][name]))]
            distributions[name] = _distribution(values) if values else None
        all_rows = [*records, nominal_record]
        return {
            "analysis_status": "selected_metric_profile_only",
            "circuit_type": "LDO", "selected_metrics": names,
            "total_samples": len(records), "functional_valid_samples": len(valid),
            "simulation_valid_samples": sum(row["status"].get("simulation_valid") is True for row in records),
            "measurement_valid_samples": sum(row["status"].get("measurement_valid") is True for row in records),
            "meets_spec_samples": (
                None if all(row["status"].get("meets_spec") is None for row in records)
                else sum(row["status"].get("meets_spec") is True for row in records)
            ),
            "analysis_count": {
                kind: sum(int(row.get("analysis_count", {}).get(kind) or 0) for row in all_rows)
                for kind in ("op", "ac")
            },
            "analysis_count_semantics": "attempted_backend_calls_not_completed_solver_analyses",
            "completed_backend_calls": {
                kind: sum(int((row.get("completed_backend_calls") or {}).get(kind) or 0) for row in all_rows)
                for kind in ("op", "ac")
            },
            "native_run_attempts": (
                {kind: sum(int(row["native_run_attempts"][kind]) for row in all_rows
                           if row.get("native_run_attempts") is not None)
                 for kind in ("op", "ac")}
                if all(row.get("native_run_attempts") is not None
                       for row in all_rows if row["status"].get("parameter_valid") is True)
                else None
            ),
            "native_run_returns": (
                {kind: sum(int(row["native_run_returns"][kind]) for row in all_rows
                           if row.get("native_run_returns") is not None)
                 for kind in ("op", "ac")}
                if all(row.get("native_run_returns") is not None
                       for row in all_rows if row["status"].get("parameter_valid") is True)
                else None
            ),
            "unknown_analysis_count_records": sum(
                any(row.get("analysis_count", {}).get(kind) is None for kind in ("op", "ac"))
                for row in all_rows if row["status"].get("parameter_valid") is True
            ),
            "metric_distributions": distributions,
            "nominal_reference": dict(nominal_record),
            "total_profiling_wall_time_seconds": total_wall_time_seconds,
            "performance_target_selected": False,
        }
    if handler.circuit_type == "OpAmp":
        return _analyze_opamp_profile(
            records,
            nominal_record,
            total_wall_time_seconds=total_wall_time_seconds,
        )
    if handler.circuit_type == "SCIntegrator":
        valid = [
            row for row in records
            if row["status"].get("functional_valid") is True
        ]
        distributions = {}
        for name in handler.metric_names:
            values = [
                float(row["metrics"][name])
                for row in valid
                if row["metrics"].get(name) is not None
                and math.isfinite(float(row["metrics"][name]))
            ]
            distributions[name] = _distribution(values) if values else None
        return {
            "analysis_status": (
                "target_free_profile_complete"
                if valid else "no_functional_valid_samples"
            ),
            "circuit_type": "SCIntegrator",
            "selected_metrics": list(handler.metric_names),
            "total_samples": len(records),
            "parameter_valid_samples": sum(
                row["status"].get("parameter_valid") is True for row in records
            ),
            "simulation_valid_samples": sum(
                row["status"].get("simulation_valid") is True for row in records
            ),
            "measurement_valid_samples": sum(
                row["status"].get("measurement_valid") is True for row in records
            ),
            "functional_valid_samples": len(valid),
            "metric_distributions": distributions,
            "nominal_reference": dict(nominal_record),
            "total_profiling_wall_time_seconds": total_wall_time_seconds,
            "native_simulator_attempts": sum(
                int(row.get("native_simulator_attempts") or 0)
                for row in (*records, nominal_record)
            ),
            "native_simulator_returns": sum(
                int(row.get("native_simulator_returns") or 0)
                for row in (*records, nominal_record)
            ),
            "performance_target_selected": False,
            "target_dependent_metrics_evaluated": False,
        }
    return _analyze_current_mirror_profile(records, nominal_record)


def _write_current_mirror_csv(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    parameter_names: Sequence[str],
) -> None:
    fieldnames = [
        "sample_id",
        "parameter_valid",
        "simulation_valid",
        "functional_valid",
        "functional_failure_reasons",
        "current_error",
        "output_resistance",
        "compliance_relative_variation",
        "tracking_max_error",
        "compliance_quality_smoke_passed",
        "tracking_quality_smoke_passed",
        "compliance_output_branch_alive",
        "reference_responsive",
        "failure_reason",
        *(f"param_{name}" for name in parameter_names),
        *(f"normalized_{name}" for name in parameter_names),
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {name: record.get(name) for name in fieldnames}
            row["functional_failure_reasons"] = ";".join(
                record.get("functional_failure_reasons") or []
            )
            for name in parameter_names:
                row[f"param_{name}"] = record["params"].get(name)
                row[f"normalized_{name}"] = record["normalized_params"].get(name)
            writer.writerow(row)


def _write_opamp_csv(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    parameter_names: Sequence[str],
) -> None:
    fields = [
        "sample_id",
        "parameter_valid",
        "simulation_valid",
        "functional_valid",
        "functional_status",
        *_OPAMP_METRICS,
        "failure_reasons",
        "native_op_valid",
        "decorated_op_valid",
        "dc_preservation_valid",
        "ac_simulation_valid",
        "polarity_status",
        "return_ratio_valid",
        "unity_crossing_count",
        "low_frequency_plateau_spread_db",
        "measurement_status",
        "evaluation_wall_time_seconds",
        "failure_reason",
        *(f"param_{name}" for name in parameter_names),
        *(f"normalized_{name}" for name in parameter_names),
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {name: record.get(name) for name in fields}
            row["failure_reasons"] = ";".join(record.get("failure_reasons") or [])
            for name in parameter_names:
                row[f"param_{name}"] = record["params"].get(name)
                row[f"normalized_{name}"] = record["normalized_params"].get(name)
            writer.writerow(row)


def _write_ldo_csv(path, records, parameter_names, metric_names):
    local = any(record.get("sampling_group") for record in records)
    physical_names = list((records[0].get("physical_params") or {})) if records and local else []
    fields = ["sample_id", "candidate_index", "sampling_seed", "reference_kind",
              *(["sampling_group", "perturbation_description", "nominal_reference_source"] if local else []),
              "parameter_valid", "simulation_valid", "measurement_valid", "functional_valid",
              "meets_spec", "op_analyses", "ac_analyses", "evaluation_wall_time_seconds", *metric_names,
              *(["completed_op_calls", "completed_ac_calls", "native_op_attempts", "native_op_returns",
                 "native_ac_attempts", "native_ac_returns"] if local else []),
              *(f"metric_status_{name}" for name in metric_names),
              "failure_reasons", *(f"param_{name}" for name in parameter_names),
              *(f"physical_{name}" for name in physical_names),
              *(f"normalized_{name}" for name in parameter_names)]
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {"sample_id": record["sample_id"],
                   "candidate_index": record.get("candidate_index"),
                   "sampling_seed": record.get("sampling_seed"),
                   "reference_kind": record.get("reference_kind"),
                   **({"sampling_group": record.get("sampling_group"),
                       "perturbation_description": record.get("perturbation_description"),
                       "nominal_reference_source": record.get("nominal_reference_source"),
                       "completed_op_calls": (record.get("completed_backend_calls") or {}).get("op"),
                       "completed_ac_calls": (record.get("completed_backend_calls") or {}).get("ac"),
                       "native_op_attempts": (record.get("native_run_attempts") or {}).get("op"),
                       "native_op_returns": (record.get("native_run_returns") or {}).get("op"),
                       "native_ac_attempts": (record.get("native_run_attempts") or {}).get("ac"),
                       "native_ac_returns": (record.get("native_run_returns") or {}).get("ac")}
                      if local else {}),
                   **{name: record["status"].get(name) for name in fields if name in record["status"]},
                   "op_analyses": (record.get("analysis_count") or {}).get("op"),
                   "ac_analyses": (record.get("analysis_count") or {}).get("ac"),
                   "evaluation_wall_time_seconds": record.get("evaluation_wall_time_seconds"),
                   **record["metrics"],
                   **{f"metric_status_{name}": record["metric_status"].get(name)
                      for name in metric_names},
                   "failure_reasons": ";".join(record["failure_reasons"]),
                   **{f"param_{name}": record["params"].get(name) for name in parameter_names},
                   **{f"physical_{name}": (record.get("physical_params") or {}).get(name)
                      for name in physical_names},
                   **{f"normalized_{name}": record["normalized_params"].get(name)
                      for name in parameter_names}}
            writer.writerow(row)


def _write_sc_integrator_csv(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    parameter_names: Sequence[str],
) -> None:
    fields = [
        "sample_id", "parameter_valid", "simulation_valid", "measurement_valid",
        "functional_valid", "functional_status", "meets_spec", "spec_evaluated",
        *_SC_INTEGRATOR_METRICS,
        *(f"metric_status_{name}" for name in _SC_INTEGRATOR_METRICS),
        "native_simulator_attempts", "native_simulator_returns",
        "evaluation_wall_time_seconds", "failure_reasons",
        *(f"param_{name}" for name in parameter_names),
        *(f"normalized_{name}" for name in parameter_names),
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {
                "sample_id": record["sample_id"],
                **{
                    name: record["status"].get(name)
                    for name in (
                        "parameter_valid", "simulation_valid", "measurement_valid",
                        "functional_valid", "functional_status", "meets_spec",
                        "spec_evaluated",
                    )
                },
                **record["metrics"],
                **{
                    f"metric_status_{name}": record["metric_status"].get(name)
                    for name in _SC_INTEGRATOR_METRICS
                },
                "native_simulator_attempts": record.get("native_simulator_attempts"),
                "native_simulator_returns": record.get("native_simulator_returns"),
                "evaluation_wall_time_seconds": record.get("evaluation_wall_time_seconds"),
                "failure_reasons": ";".join(record.get("failure_reasons") or []),
                **{
                    f"param_{name}": record["params"].get(name)
                    for name in parameter_names
                },
                **{
                    f"normalized_{name}": record["normalized_params"].get(name)
                    for name in parameter_names
                },
            }
            writer.writerow(row)


def save_profile_artifacts(
    runtime: Any,
    records: Sequence[Mapping[str, Any]],
    analysis: Mapping[str, Any],
    *,
    sampler: str,
    seed: int,
    functional_validator_note: str | None = None,
    output_root: str | Path = _DEFAULT_OUTPUT_ROOT,
) -> tuple[Path, Path]:
    handler = resolve_profiling_handler(runtime.circuit_type)
    if handler.circuit_type == "SCAmplifier":
        raise ValueError("SCAmplifier artifacts require the frozen circuit_0269 pilot runner")
    if handler.circuit_type == "VoltageReference":
        raise ValueError("VoltageReference requires configuration-aware artifacts")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    stem = f"{runtime.circuit_id}_profiling_{run_id}"
    csv_path = root / f"{stem}.csv"
    jsonl_path = root / f"{stem}.jsonl"
    summary_path = root / f"{stem}_summary.json"
    local_ldo = handler.circuit_type == "LDO" and bool(
        runtime.testbench_config.get("profiling_sampling"))
    manifest_path = root / f"{stem}_candidates.json"
    if handler.circuit_type == "LDO" and any(
        path.exists() for path in (csv_path, jsonl_path, summary_path)
        + ((manifest_path,) if local_ldo else ())):
        raise FileExistsError("LDO profiling output already exists")
    space = _parameter_space(runtime)
    parameter_names = [parameter["name"] for parameter in space]
    if handler.circuit_type == "LDO":
        _write_ldo_csv(csv_path, records, parameter_names, analysis["selected_metrics"])
        with jsonl_path.open("x", encoding="utf-8") as stream:
            for record in (*records, analysis["nominal_reference"]):
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    elif handler.circuit_type == "OpAmp":
        _write_opamp_csv(csv_path, records, parameter_names)
    elif handler.circuit_type == "SCIntegrator":
        _write_sc_integrator_csv(csv_path, records, parameter_names)
    else:
        _write_current_mirror_csv(csv_path, records, parameter_names)
    payload = {
        "schema_version": handler.schema_version,
        "run_id": run_id,
        "circuit_id": runtime.circuit_id,
        "circuit_type": runtime.circuit_type,
        "parameter_dimension": len(space),
        "sampler": sampler,
        "seed": int(seed),
        "requested_samples": len(records),
        "sample_generation": {
            "source": "Stage A/B AutoConfig runtime_parameters",
            "requested_samples_preserved": True,
            "sobol_policy": (
                "generate the smallest power-of-two Sobol block covering the request, then retain the first requested samples"
                if str(sampler).casefold() == "sobol"
                else ("six one-factor local +/-5% points plus six seeded scrambled Sobol Stage B points"
                      if handler.circuit_type == "SCIntegrator" and sampler == "local_5pct_and_sobol"
                      else ("approved nominal-centered 8+8+8 LDO local design"
                            if local_ldo else "seeded NumPy random sampling"))
            ),
        },
        "parameter_space": space,
        "testbench_contract": dict(runtime.testbench_config),
        "included_in_d0": False,
        "included_in_dt": False,
        "included_in_retrieval": False,
        "included_in_llm_context": False,
        **dict(analysis),
        "artifacts": {"csv": str(csv_path.resolve())},
    }
    if handler.circuit_type == "LDO":
        from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_runtime_ldo_selection

        selection = compile_runtime_ldo_selection(runtime)
        definitions = selection.performance_template["performance_template"]["metrics"]
        provenance = runtime.param_template.get("provenance") or {}
        payload["parameter_space_identity"] = {
            key: provenance.get(key)
            for key in ("stage_ab_proposal_sha256", "stage_ab_approval_sha256", "candidate_expansion_schema")
        }
        payload["parameter_order"] = parameter_names
        payload["selected_metric_definitions"] = {
            name: {"unit": definitions[name]["unit"], "direction": definitions[name]["direction"]}
            for name in analysis["selected_metrics"]
        }
        payload["artifacts"]["jsonl"] = str(jsonl_path.resolve())
        if local_ldo:
            candidate_manifest = {
                "schema_version": "ldo_l5b3_candidates_v1",
                "config_sha256": runtime.testbench_config["profiling_config_sha256"],
                "sampling": runtime.testbench_config["profiling_sampling"],
                "candidates": [
                    {key: record.get(key) for key in (
                        "sample_id", "sampling_group", "perturbation_description",
                        "nominal_reference_source", "params", "physical_params", "normalized_params")}
                    for record in records
                ],
            }
            with manifest_path.open("x", encoding="utf-8") as stream:
                json.dump(candidate_manifest, stream, indent=2, ensure_ascii=False)
            payload["artifacts"]["candidate_manifest"] = str(manifest_path.resolve())
    if functional_validator_note:
        payload["functional_validator_note"] = str(functional_validator_note)
    if handler.circuit_type == "LDO":
        with summary_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        summary_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return csv_path.resolve(), summary_path.resolve()


def _print_current_mirror_summary(
    summary: Mapping[str, Any], csv_path: Path, json_path: Path
) -> None:
    print("SPICE Profiling")
    print(f"circuit_id: {summary['circuit_id']}")
    print(f"parameters: {len(summary['parameter_space'])}")
    print(f"sampler: {summary['sampler']}")
    print(f"requested_samples: {summary['requested_samples']}")
    print(f"simulation_valid: {summary['simulation_valid_samples']}")
    print(f"simulation_invalid: {summary['simulation_invalid_samples']}")
    print(f"simulation_valid_rate: {summary['simulation_valid_rate']:.2%}")
    print(f"functional_valid: {summary['functional_valid_samples']}")
    print(f"functional_invalid: {summary['functional_invalid_samples']}")
    print(f"functional_valid_rate: {summary['functional_valid_rate']:.2%}")
    print(f"target_pool: {summary['valid_samples']}")
    for metric in ("current_error", "output_resistance"):
        distribution = summary[metric]
        if distribution is None:
            print(f"{metric}: unavailable (no functional-valid samples)")
            continue
        print(f"{metric}:")
        print(f"  best: {distribution['min'] if metric == 'current_error' else distribution['max']:.12g}")
        print(f"  p10: {distribution['p10']:.12g}")
        print(f"  median: {distribution['p50']:.12g}")
        print(f"  p90: {distribution['p90']:.12g}")
    print(f"Pareto points: {summary['pareto_point_count']}")
    print("Candidate targets:")
    for level in ("easy", "medium", "hard"):
        target = summary["target_candidates"][level]
        print(f"  {level.title()}:")
        if target is None:
            print("    unavailable from empirical samples")
            continue
        print(f"    current_error <= {target['current_error_max']:.12g}")
        print(f"    output_resistance >= {target['output_resistance_min']:.12g}")
        print(
            "    joint feasible: "
            f"{target['joint_feasible_count']} / {summary['valid_samples']} "
            f"({target['joint_feasible_rate']:.2%})"
        )
    recommended = summary["target_candidates"].get("medium")
    print("Recommended benchmark:")
    if recommended is None:
        print("  no empirically supported Medium target")
    else:
        print(f"  current_error <= {recommended['current_error_max']:.12g}")
        print(f"  output_resistance >= {recommended['output_resistance_min']:.12g}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


def _print_opamp_summary(
    summary: Mapping[str, Any], csv_path: Path, json_path: Path
) -> None:
    print("SPICE Profiling")
    print(f"circuit_id: {summary['circuit_id']}")
    print(f"parameters: {summary['parameter_dimension']}")
    print(f"sampler: {summary['sampler']}")
    print(f"requested_samples: {summary['requested_samples']}")
    print(f"parameter_valid: {summary['parameter_valid_count']}")
    print(f"simulation_valid: {summary['simulation_valid_count']}")
    print(f"functional_valid: {summary['functional_valid_count']}")
    print(f"invalid: {summary['invalid_count']}")
    print(f"not_evaluable: {summary['not_evaluable_count']}")
    for metric in _OPAMP_METRICS:
        distribution = summary["metric_distributions"][metric]
        print(f"{metric}:")
        if distribution is None:
            print("  unavailable (no functional-valid samples)")
            continue
        print(
            "  "
            + ", ".join(
                f"{name}={distribution[name]:.12g}"
                for name in ("min", "p10", "p25", "p50", "p75", "p90", "p95", "max")
            )
        )
    print(f"Pareto points: {summary['pareto_point_count']}")
    print(f"focused_profiling_needed: {summary['focused_profiling_needed']}")
    print(f"wall_time_seconds: {summary['total_profiling_wall_time_seconds']:.6f}")
    average = summary.get("average_seconds_per_requested_sample")
    if average is not None:
        print(f"average_seconds_per_sample: {average:.6f}")
    print("No final performance target was selected.")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


def _print_summary(summary: Mapping[str, Any], csv_path: Path, json_path: Path) -> None:
    handler = resolve_profiling_handler(str(summary["circuit_type"]))
    if handler.circuit_type == "LDO":
        print(f"LDO selected-metric profiling: {summary['total_samples']} samples")
        print(f"CSV: {csv_path}")
        print(f"JSON: {json_path}")
    elif handler.circuit_type == "OpAmp":
        _print_opamp_summary(summary, csv_path, json_path)
    elif handler.circuit_type == "SCIntegrator":
        print(f"SCIntegrator target-free profiling: {summary['total_samples']} samples")
        print(f"functional_valid: {summary['functional_valid_samples']}")
        print("No K_target or performance target was selected.")
        print(f"CSV: {csv_path}")
        print(f"JSON: {json_path}")
    else:
        _print_current_mirror_summary(summary, csv_path, json_path)


def _configure_ldo_measurement_only_profile(
    config: Mapping[str, Any], runtime: Any, config_path: Path,
    *, sampler: str, seed: int, samples: int, output_dir: str | Path,
) -> Any:
    """Bind a proposed LDO measurement plan without creating S0 constraints."""
    from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_runtime_ldo_selection

    if not isinstance(config, Mapping) or config.get("schema_version") != "ldo_measurement_only_profiling_v1":
        raise ValueError("unsupported LDO measurement-only profiling config")
    if config.get("status") != "SUPERVISED_LOCAL_ONLY":
        raise ValueError("LDO profiling supervised-local status changed")
    approved_config_path = (
        _REPOSITORY_ROOT / "ActiveLearning/experiments/LDO/circuit_0512/l5b1_profiling_pilot.yaml"
    )
    local_config_path = (
        _REPOSITORY_ROOT / "ActiveLearning/experiments/LDO/circuit_0512/l5b3_local_profiling.yaml"
    )
    is_local = config_path.resolve() == local_config_path.resolve()
    if (runtime.circuit_id != "circuit_0512" or config_path.resolve() not in
            {approved_config_path.resolve(), local_config_path.resolve()}):
        raise ValueError("LDO supervised-local Profiling is limited to the reviewed circuit/configuration")
    if is_local and hashlib.sha256(config_path.read_bytes()).hexdigest() != (
        "98efd1fee8b75abc198664ae9f1d3101aaaa3923ba5cf5f2ada52bf7cb07a7b0"
    ):
        raise ValueError("L5-B3 local Profiling configuration differs from the reviewed version")
    if any(key in config for key in ("performance_requirements", "target_specs", "s0_targets")):
        raise ValueError("measurement-only LDO Profiling cannot contain S0 targets")
    if config.get("circuit_info") != {
        "circuit_type": "LDO", "circuit_id": runtime.circuit_id, "technology": "ideal",
    }:
        raise ValueError("LDO profiling circuit identity mismatch")
    if config.get("profiling_measurements") != [
        "output_voltage_error", "line_regulation_v_per_v",
        "load_regulation_ohm", "iq_main_no_load_a",
    ]:
        raise ValueError("LDO pilot measurement selection changed")
    identity = config.get("parameter_space_identity") or {}
    provenance = runtime.param_template["provenance"]
    if (
        identity.get("approval_path") != "ActiveLearning/circuit_types/LDO/circuit_0512_stage_ab_approval.yaml"
        or identity.get("proposal_path") != "dataset/circuit_0512/parameters/stage_ab_ideal_proposal.yaml"
        or identity.get("approval_sha256") != "2f0d5571f509ee708bbc7487e7c2279b3f0b56afd36e92e89199ed34bcffc1b9"
        or identity.get("proposal_sha256") != "b35ffc9cfaf43d1fcef28db265005dc8025eb2c53cef436ec19447d936ec3c9b"
        or identity.get("approval_sha256") != provenance.get("stage_ab_approval_sha256")
        or identity.get("proposal_sha256") != provenance.get("stage_ab_proposal_sha256")
        or identity.get("candidate_expansion_schema") != provenance.get("candidate_expansion_schema")
        or identity.get("independent_variable_count") != len(runtime.runtime_parameters)
        or identity.get("physical_parameter_count") != len(runtime.param_template["stage_b_admissible_ranges"]) - 1
    ):
        raise ValueError("LDO profiling parameter-space identity mismatch")
    sampling = config.get("sampling") or {}
    expected_sampling = {"sampler": sampler, "seed": seed, "samples": samples}
    if is_local:
        from ActiveLearning.ldo_0512_l5b3_local import NOMINAL_SOURCE

        expected_sampling.update({
            "groups": {"feedback": 8, "mos": 8, "mixed": 8},
            "nominal_reference_source": NOMINAL_SOURCE,
            "mixed_rule": ("numpy.default_rng(42); independent U[-0.04,0.04] log factors for "
                           "W_M2,K_W_M4_M5,W_M6,W_M0,L_M4,L_M5; R0/R1 log-common "
                           "U[-0.02,0.02] plus/minus log-differential U[-0.005,0.005]"),
        })
    if sampling != expected_sampling or (is_local and (sampler, seed, samples) != ("ldo-local-v1", 42, 24)):
        raise ValueError("LDO Profiling CLI sampling differs from proposed config")
    results = config.get("results") or {}
    expected_dir = _REPOSITORY_ROOT / str(results.get("output_dir", ""))
    approved_output_root = _REPOSITORY_ROOT / "ActiveLearning/results/profiling/LDO/circuit_0512"
    # Keep the reviewed experiment file unchanged while retaining its failed
    # campaign and allowing one explicitly scoped post-fix destination.
    repeatability_rerun_dir = approved_output_root / "l5b2f_supervised_rerun"
    requested_dir = Path(output_dir).resolve()
    if is_local and (results.get("output_dir") != (
        "ActiveLearning/results/profiling/LDO/circuit_0512/l5b3_local_pilot"
    ) or requested_dir != expected_dir.resolve() or requested_dir.exists()):
        raise ValueError("L5-B3 requires its new, exclusive reviewed output directory")
    if (
        not str(results.get("output_dir", "")).startswith("ActiveLearning/results/profiling/LDO/circuit_0512/")
        or not expected_dir.resolve().is_relative_to(approved_output_root.resolve())
        or requested_dir not in ({expected_dir.resolve()} if is_local else
                                 {expected_dir.resolve(), repeatability_rerun_dir.resolve()})
        or results.get("record_partial_metrics") is not True
        or results.get("preserve_failed_candidates") is not True
    ):
        raise ValueError("LDO profiling result destination or recording policy mismatch")
    execution = config.get("execution") or {}
    if execution != {
        "hard_timeout_required": True,
        "process_isolated_timeout_available": False,
        "supervised_local_allowed": True,
    }:
        raise ValueError("LDO profiling execution-safety status changed")
    measurement = config.get("measurement") or {}
    if (
        measurement.get("target_output_voltage_v") != 2.4
        or measurement.get("nominal_vin_v") != 3.3
        or measurement.get("nominal_load_a") != 1e-4
        or measurement.get("line_vin_range_v") != [3.2, 3.4]
        or measurement.get("load_range_a") != [8e-5, 1.2e-4]
        or measurement.get("temperature_c") != 25.0
        or measurement.get("max_op_analyses") != 6
        or measurement.get("max_ac_analyses") != 1
        or measurement.get("max_elapsed_seconds") != 180
    ):
        raise ValueError("LDO profiling measurement fixture differs from reviewed protocol")
    runtime.testbench_config.update({
        "profiling_measurements": list(config["profiling_measurements"]),
        "measurement": dict(measurement),
        "profiling_config_path": str(config_path.resolve()),
        "profiling_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    })
    if is_local:
        runtime.testbench_config["profiling_sampling"] = dict(sampling)
    selection = compile_runtime_ldo_selection(runtime)
    if selection.target_specs:
        raise ValueError("measurement-only LDO Profiling cannot have S0 constraints")
    return selection


def _verify_ldo_supervised_runtime() -> dict[str, str]:
    """Match the genuine PySpice/ngspice binaries used by L4-B2 acceptance."""
    import PySpice

    package = _REPOSITORY_ROOT / "_codex_test_deps/PySpice/__init__.py"
    library = _REPOSITORY_ROOT.parent / "Batch_simulation/vendor/Spice64_dll/dll-vs/ngspice.dll"
    dependency = library.parent / "libomp140.x86_64.dll"
    if (
        Path(PySpice.__file__).resolve() != package.resolve()
        or importlib.metadata.version("PySpice") != "1.5"
    ):
        raise RuntimeError("PySpice import differs from the real L4-B2 acceptance environment")
    expected_hashes = {
        library: "e5ef5b70cfd08a63cdfdb40fa2b610735921f624c53848363f33b20d05169576",
        dependency: "644c49149f8a5d9275a83e9331a0adbd14620f930190e985d30b842107123597",
    }
    for path, expected in expected_hashes.items():
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"L4-B2 accepted runtime binary differs: {path}")
    override = os.environ.get("NGSPICE_LIBRARY_PATH")
    if override and Path(override).resolve() != library.resolve():
        raise RuntimeError("NGSPICE_LIBRARY_PATH differs from the accepted L4-B2 DLL")
    return {
        "pyspice_package": str(package.resolve()),
        "pyspice_version": "1.5",
        "ngspice_library": str(library.resolve()),
        "ngspice_library_sha256": expected_hashes[library],
    }


def _reserve_ldo_local_output(runtime: Any, samples: Sequence[Mapping[str, Any]], output_dir: str | Path) -> None:
    """Atomically claim only the reviewed local output and persist the candidate plan."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema_version": "ldo_l5b3_candidate_plan_v1",
        "status": "planned_not_measured",
        "config_sha256": runtime.testbench_config["profiling_config_sha256"],
        "sampling": runtime.testbench_config["profiling_sampling"],
        "nominal_reference_separate": True,
        "expected_op_analyses": 150,
        "expected_ac_analyses": 0,
        "candidates": [
            {key: sample[key] for key in (
                "sample_id", "sampling_group", "perturbation_description",
                "nominal_reference_source", "params", "physical_params", "normalized_params")}
            for sample in samples
        ],
    }
    with (root / "candidate_plan.json").open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Profile an AutoConfig parameter space with real SPICE"
    )
    parser.add_argument("--circuit-type", required=True)
    parser.add_argument("--circuit-id", required=True)
    parser.add_argument("--config", help="LDO selected-metric experiment configuration")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--sampler", choices=("sobol", "random", "hybrid-log", "ldo-local-v1"), default="sobol")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--configuration-id")
    parser.add_argument("--local-samples", type=int)
    parser.add_argument("--global-samples", type=int)
    parser.add_argument("--local-radius", type=float)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--supervised-local", action="store_true",
        help="explicit Windows-only manual supervision for the reviewed LDO pilot; no hard timeout",
    )
    parser.add_argument("--functional-validator-note")
    parser.add_argument("--output-dir", default=str(_DEFAULT_OUTPUT_ROOT))
    args = parser.parse_args(argv)
    if args.circuit_type == "SCAmplifier":
        parser.error("SCAmplifier uses ActiveLearning.sc_amplifier_profiling_pilot")
    if args.supervised_local and args.circuit_type != "LDO":
        parser.error("--supervised-local is only supported for the reviewed LDO pilot")
    if args.sampler == "ldo-local-v1" and args.circuit_type != "LDO":
        parser.error("ldo-local-v1 is only supported for the reviewed LDO circuit")

    if args.circuit_type == "VoltageReference":
        if not args.configuration_id:
            parser.error("VoltageReference profiling requires --configuration-id")
        if args.sampler != "hybrid-log":
            parser.error("VoltageReference profiling requires --sampler hybrid-log")
        if (args.samples, args.local_samples, args.global_samples, args.local_radius) != (24, 12, 11, 0.05):
            parser.error("Book625 M2A requires --samples 24 --local-samples 12 --global-samples 11 --local-radius 0.05")
        from ActiveLearning.voltage_reference_profile import run_voltage_reference_profile

        runtime = build_active_learning_circuit_config(
            args.circuit_type, args.circuit_id,
            repository_root=_REPOSITORY_ROOT,
            configuration_id=args.configuration_id,
        )
        return run_voltage_reference_profile(
            runtime, seed=args.seed, local_samples=args.local_samples,
            global_samples=args.global_samples, local_radius=args.local_radius,
            output_root=Path(args.output_dir), dry_run=args.dry_run,
            run_id=args.run_id, resume=args.resume,
        )
    if (args.configuration_id is not None or args.sampler == "hybrid-log" or args.dry_run
            or args.resume or args.local_samples is not None or args.global_samples is not None
            or args.local_radius is not None or args.run_id is not None):
        parser.error("configuration-aware hybrid profiling options are only supported for VoltageReference")
    if args.circuit_type == "LDO":
        if not args.config or args.samples is None or args.samples < 1:
            parser.error("LDO profiling requires --config and positive --samples")
    elif args.config is not None:
        parser.error("--config is only supported for LDO profiling")
    runtime = build_active_learning_circuit_config(
        args.circuit_type,
        args.circuit_id,
        repository_root=_REPOSITORY_ROOT,
    )
    ldo_selection = None
    if runtime.circuit_type == "LDO":
        import yaml
        from ActiveLearning.main import _configure_ldo_selection, _resolve_paths

        config_path = Path(args.config)
        with config_path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        paths = _resolve_paths(args.circuit_type, args.circuit_id, config_path)
        if isinstance(config, Mapping) and config.get("schema_version") == "ldo_measurement_only_profiling_v1":
            ldo_selection = _configure_ldo_measurement_only_profile(
                config, runtime, config_path, sampler=args.sampler, seed=args.seed,
                samples=args.samples, output_dir=args.output_dir,
            )
            if not args.supervised_local:
                raise RuntimeError(
                    "LDO measurement-only pilot requires process-isolated hard timeout "
                    "unless --supervised-local is explicitly selected"
                )
            if platform.system() != "Windows":
                raise RuntimeError("--supervised-local is limited to the reviewed local Windows pilot")
            runtime_identity = _verify_ldo_supervised_runtime()
            runtime.testbench_config["profiling_execution"] = {
                "mode": "supervised_local",
                "hard_timeout_enforced": False,
                "cooperative_timeout_seconds": config["measurement"]["max_elapsed_seconds"],
                "runtime_identity": runtime_identity,
            }
        else:
            if args.supervised_local:
                parser.error("--supervised-local requires the reviewed measurement-only LDO pilot")
            ldo_selection = _configure_ldo_selection(config, paths, runtime, args.circuit_id)
    sample_count = args.samples if args.samples is not None else (64 if runtime.circuit_type == "Filter" else 300)
    if runtime.circuit_type == "Filter":
        from ActiveLearning.filter_lpf_profile import (
            analyze_filter_lpf_profile,
            build_filter_lpf_samples,
            evaluate_filter_lpf_samples,
            save_filter_lpf_artifacts,
        )

        samples = build_filter_lpf_samples(runtime, sobol_samples=sample_count, seed=args.seed)
        started = perf_counter()
        records = evaluate_filter_lpf_samples(runtime, samples, progress=lambda n, total: (
            print(f"profiling progress: {n}/{total}", flush=True)
            if n == total or n % max(1, total // 10) == 0 else None
        ))
        wall_seconds = perf_counter() - started
        analysis = analyze_filter_lpf_profile(runtime, records, sobol_samples=sample_count,
                                              seed=args.seed, wall_seconds=wall_seconds)
        output_dir = Path(args.output_dir)
        if output_dir == _DEFAULT_OUTPUT_ROOT:
            output_dir = output_dir / "Filter" / args.circuit_id
        paths = save_filter_lpf_artifacts(runtime, records, analysis, output_dir=output_dir)
        print(f"Filter LPF profiling: {len(records)} points, {wall_seconds:.3f} s")
        print(f"simulation_valid: {analysis['simulation_valid_count']}/{len(records)}")
        print(f"functional_valid: {analysis['functional_valid_count']}/{len(records)}")
        for name, path in paths.items():
            print(f"{name}: {path}")
        return analysis
    if runtime.circuit_type == "LDO" and args.sampler == "ldo-local-v1":
        from ActiveLearning.ldo_0512_l5b3_local import generate_l5b3_local_samples

        samples = generate_l5b3_local_samples(runtime, seed=args.seed)
    else:
        samples = generate_parameter_samples(
            runtime,
            samples=sample_count,
            sampler=args.sampler,
            seed=args.seed,
        )
    if runtime.circuit_type == "LDO":
        samples = [
            {**sample, "candidate_index": index, "sampling_seed": args.seed}
            for index, sample in enumerate(samples)
        ]
        if args.sampler == "ldo-local-v1":
            _reserve_ldo_local_output(runtime, samples, args.output_dir)
    report_every = max(1, sample_count // 10)

    def progress(completed: int, total: int) -> None:
        if completed == total or completed % report_every == 0:
            print(f"profiling progress: {completed}/{total}", flush=True)

    if args.supervised_local:
        print(
            f"SUPERVISED LOCAL PROFILING: PID={os.getpid()}, "
            "no process-enforced hard timeout; keep this console under direct observation",
            flush=True,
        )
    if runtime.circuit_type == "SCIntegrator":
        native_run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        native_output = (
            Path(args.output_dir)
            / "SCIntegrator"
            / args.circuit_id
            / "native_runs"
            / f"{native_run_id}_{os.getpid()}"
        )
        runtime.testbench_config["_sc_integrator_output_directory"] = str(native_output)
    profiling_started = perf_counter()
    records, nominal = run_spice_profile(
        runtime, samples, progress=progress,
        target_specs=ldo_selection.target_specs if ldo_selection is not None else None,
    )
    profiling_wall_time = perf_counter() - profiling_started
    analysis = analyze_profile(
        records,
        nominal,
        circuit_type=runtime.circuit_type,
        total_wall_time_seconds=profiling_wall_time,
    )
    csv_path, json_path = save_profile_artifacts(
        runtime,
        records,
        analysis,
        sampler=args.sampler,
        seed=args.seed,
        functional_validator_note=args.functional_validator_note,
        output_root=args.output_dir,
    )
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    _print_summary(summary, csv_path, json_path)
    return summary


if __name__ == "__main__":
    main()
