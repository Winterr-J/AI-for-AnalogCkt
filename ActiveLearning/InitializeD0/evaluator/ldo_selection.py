"""Normalize one LDO experiment's requested scalar constraints and test plan."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from ActiveLearning.InitializeD0.validation.spec_validator import SUPPORTED_OPERATORS

from .ldo_evaluator import (
    DEFAULT_PSRR_FREQUENCIES_HZ,
    LDOMeasurementPlan,
    _BASE_METRICS,
    _finite,
    psrr_metric_key,
)


@dataclass(frozen=True)
class LDOSelection:
    plan: LDOMeasurementPlan
    target_specs: dict[str, dict[str, float | str]]
    performance_template: dict[str, Any]


def compile_ldo_selection(
    requirements: Mapping[str, Any],
    testbench: Mapping[str, Any],
    performance_template: Mapping[str, Any],
) -> LDOSelection:
    """Compile user requirements without modifying the shared LDO template.

    ``threshold`` is the user-facing spelling; existing AL code receives
    ``target_specs[scalar] = {operator, value}``.
    """
    if not isinstance(requirements, Mapping) or not requirements:
        raise ValueError("LDO performance_requirements must be a nonempty mapping")
    if not isinstance(testbench, Mapping):
        raise TypeError("LDO testbench must be a mapping")
    projected = deepcopy(dict(performance_template))
    body = projected["performance_template"]
    if str(body.get("circuit_type", "")).casefold() != "ldo":
        raise ValueError("LDO selection requires an LDO performance template")
    definitions = body["metrics"]
    selected: list[str] = []
    frequencies: list[float] = []
    specs: dict[str, dict[str, float | str]] = {}

    def add(key: str, raw: Mapping[str, Any]) -> None:
        if key in specs:
            raise ValueError(f"duplicate LDO metric {key}")
        if not isinstance(raw, Mapping):
            raise TypeError(f"{key} requirement must be a mapping")
        operator = raw.get("operator")
        definition = definitions["psrr_db"] if key.startswith("psrr_db_at_") else definitions.get(key)
        if definition is None:
            raise ValueError(f"template is missing metric {key}")
        allowed = {"<", "<="} if definition["direction"] == "minimize" else {">", ">="}
        if operator not in SUPPORTED_OPERATORS or operator not in allowed:
            raise ValueError(f"unsupported operator for {key}")
        if "unit" in raw and raw["unit"] != definition["unit"]:
            raise ValueError(f"incorrect unit for {key}: expected {definition['unit']}")
        if "threshold" in raw and "value" in raw:
            raise ValueError(f"{key} cannot contain both threshold and value")
        value = raw.get("threshold", raw.get("value"))
        if value is None or isinstance(value, bool):
            raise ValueError(f"{key} requires a threshold")
        specs[key] = {"operator": operator, "value": _finite(value, f"{key} threshold")}
        selected.append(key)

    for name, raw in requirements.items():
        if name in _BASE_METRICS:
            add(name, raw)
        elif name == "psrr":
            entries = raw if isinstance(raw, list) else [raw]
            if not entries:
                raise ValueError("PSRR requirement list cannot be empty")
            for entry in entries:
                if not isinstance(entry, Mapping):
                    raise TypeError("PSRR requirement must be a mapping")
                requested = entry.get("frequency_hz")
                requested = DEFAULT_PSRR_FREQUENCIES_HZ if requested is None else (requested,)
                for frequency in requested:
                    key = psrr_metric_key(frequency)
                    try:
                        converted = float(frequency)
                    except (TypeError, ValueError, OverflowError) as error:
                        raise ValueError("PSRR frequency is not representable as a positive float") from error
                    if not math.isfinite(converted) or converted <= 0:
                        raise ValueError("PSRR frequency is not representable as a positive float")
                    if converted in frequencies:
                        raise ValueError("distinct PSRR requests collapse to one simulation frequency")
                    add(key, entry)
                    frequencies.append(converted)
        else:
            raise ValueError(f"unsupported LDO metric category {name}")

    measurements = compile_ldo_measurements(selected, testbench, performance_template)
    return LDOSelection(measurements.plan, specs, measurements.performance_template)


def compile_ldo_measurements(
    selected_metrics: Sequence[str],
    testbench: Mapping[str, Any],
    performance_template: Mapping[str, Any],
) -> LDOSelection:
    """Select LDO measurements for target-free Profiling, without S0 thresholds."""
    if isinstance(selected_metrics, (str, bytes)) or not isinstance(selected_metrics, Sequence) or not selected_metrics:
        raise ValueError("profiling_measurements must be a nonempty sequence")
    if not isinstance(testbench, Mapping):
        raise TypeError("LDO testbench must be a mapping")
    projected = deepcopy(dict(performance_template))
    body = projected["performance_template"]
    if str(body.get("circuit_type", "")).casefold() != "ldo":
        raise ValueError("LDO selection requires an LDO performance template")
    definitions = body["metrics"]
    selected = tuple(selected_metrics)
    if any(not isinstance(name, str) for name in selected) or len(set(selected)) != len(selected):
        raise ValueError("profiling_measurements must contain unique metric names")
    frequencies = []
    for name in selected:
        if name in _BASE_METRICS:
            if name not in definitions:
                raise ValueError(f"template is missing metric {name}")
        elif name.startswith("psrr_db_at_") and name.endswith("_hz"):
            token = name[len("psrr_db_at_"):-len("_hz")].replace("p", ".")
            try:
                frequency = float(token)
                if psrr_metric_key(frequency) != name or frequency in frequencies:
                    raise ValueError("noncanonical or duplicate PSRR metric")
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"invalid PSRR profiling metric {name}") from error
            frequencies.append(frequency)
            definition = deepcopy(definitions["psrr_db"])
            definition["name"] = name
            definition["frequency_hz"] = frequency
            definitions[name] = definition
        else:
            raise ValueError(f"unsupported LDO metric category {name}")

    def pair(name: str):
        value = testbench.get(name)
        return None if value is None else tuple(value)

    plan = LDOMeasurementPlan(
        selected_metrics=selected, psrr_frequencies_hz=tuple(frequencies),
        target_output_voltage_v=testbench.get("target_output_voltage_v"),
        nominal_vin_v=testbench.get("nominal_vin_v"),
        nominal_load_a=testbench.get("nominal_load_a"),
        line_vin_range_v=pair("line_vin_range_v"),
        load_range_a=pair("load_range_a"),
        dropout_min_vin_v=testbench.get("dropout_min_vin_v"),
        dropout_baseline_check_delta_v=testbench.get("dropout_baseline_check_delta_v", 0.05),
        dropout_baseline_max_slope_v_per_v=testbench.get("dropout_baseline_max_slope_v_per_v", 0.01),
        dropout_min_baseline_vout_v=testbench.get("dropout_min_baseline_vout_v", 1e-6),
        dropout_monotonic_tolerance_v=testbench.get("dropout_monotonic_tolerance_v", 1e-6),
        dropout_relative_tolerance=testbench.get("dropout_relative_tolerance", 0.05),
        dropout_coarse_steps=testbench.get("dropout_coarse_steps", 12),
        dropout_resolution_v=testbench.get("dropout_resolution_v", 0.001),
        max_op_analyses=testbench.get("max_op_analyses", 40),
        max_ac_analyses=testbench.get("max_ac_analyses", 8),
        max_elapsed_seconds=testbench.get("max_elapsed_seconds", 180),
        minimum_ac_input_v=testbench.get("minimum_ac_input_v", 1e-12),
        minimum_ac_output_v=testbench.get("minimum_ac_output_v", 1e-15),
    )
    body["active_metrics"] = list(selected)
    return LDOSelection(plan, {}, projected)


def compile_runtime_ldo_selection(runtime: Any) -> LDOSelection:
    """Use the one runtime-bound contract for evaluator, D0, Profiling and AL."""
    config = runtime.testbench_config
    with Path(runtime.performance_template_path).open(encoding="utf-8") as stream:
        template = yaml.safe_load(stream)
    if "profiling_measurements" in config:
        if "performance_requirements" in config or "target_specs" in config:
            raise ValueError("target-free LDO Profiling cannot contain S0 constraints")
        return compile_ldo_measurements(
            config["profiling_measurements"], config["measurement"], template,
        )
    return compile_ldo_selection(config["performance_requirements"], config["measurement"], template)
