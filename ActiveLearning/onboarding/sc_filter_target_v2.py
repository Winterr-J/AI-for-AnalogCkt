"""Explicit SCFilter two-point target overlay and read-only D0 relabeling."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from ActiveLearning.InitializeD0.evaluator.sc_filter_two_point import (
    METRICS, SCHEMA_VERSION, two_point_metrics, validate_two_point_config,
)
from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec


def configure_two_point_runtime(runtime: Any, config: Mapping[str, Any],
                                target_specs: Mapping[str, Any]) -> None:
    if config.get("target_schema_version") != SCHEMA_VERSION:
        raise ValueError("SCFilter V2 requires explicit target_schema_version")
    points = config.get("sc_filter_two_point")
    if not isinstance(points, Mapping) or set(points) != {
            "reference_frequency_hz", "comparison_frequency_hz", "target_status"}:
        raise ValueError("SCFilter V2 frequency/status config invalid")
    if points["target_status"] not in ("experimental", "provisional"):
        raise ValueError("SCFilter V2 target status must remain experimental/provisional")
    declared_filter = (config.get("filter") or {}).get("type")
    runtime_filter = runtime.testbench_config["sc_filter_measurement_config"]["filter_type"]
    if declared_filter is not None and declared_filter != runtime_filter:
        raise ValueError("SCFilter V2 filter type conflicts with source-locked runtime")
    allowed_metrics = {"passband_gain_db", "cutoff_frequency_hz", "cutoff_frequency_error",
                       "stopband_attenuation_db", "average_power_w", *METRICS}
    if set(target_specs).difference(allowed_metrics):
        raise ValueError("SCFilter V2 unsupported target metric")
    if not set(target_specs).intersection(("reference_gain_db", "gain_separation_db")):
        raise ValueError("SCFilter V2 requires an active two-point metric")
    measurement = deepcopy(runtime.testbench_config["sc_filter_measurement_config"])
    measurement["target_schema_version"] = SCHEMA_VERSION
    measurement["target_status"] = points["target_status"]
    measurement["measurement"].update({
        "reference_frequency_hz": points["reference_frequency_hz"],
        "comparison_frequency_hz": points["comparison_frequency_hz"],
    })
    # The generic target engine is authoritative for all comparison operators.
    measurement["targets"] = {}
    validate_two_point_config(measurement)
    runtime.testbench_config["sc_filter_measurement_config"] = measurement


def relabel_saved_d0(records: list[Mapping[str, Any]], measurement: Mapping[str, Any],
                     target_specs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return independent V2 labels; never mutate source records or raw measurements."""
    frequency = measurement["measurement"]
    output = []
    for source in records:
        record = deepcopy(source)
        diagnostics = record.setdefault("diagnostics", {})
        points = diagnostics.get("frequency_response") or []
        metrics, validity = two_point_metrics(
            points, frequency["reference_frequency_hz"], frequency["comparison_frequency_hz"])
        status = record["status"]
        valid = all(status.get(name) is True for name in (
            "parameter_valid", "simulation_valid", "functional_valid"))
        if not valid:
            metrics = {name: None for name in METRICS}
            validity = {name: False for name in validity}
        record["metrics"].update(metrics)
        diagnostics.update(validity)
        diagnostics.update({"target_schema_version": SCHEMA_VERSION,
                            "target_status": measurement["target_status"],
                            "reference_frequency_hz": frequency["reference_frequency_hz"],
                            "comparison_frequency_hz": frequency["comparison_frequency_hz"]})
        status.update(validity)
        status["spec_evaluated"] = True
        status["meets_spec"] = bool(valid and check_meets_spec(record["metrics"], target_specs)["meets_spec"])
        record["failure_reasons"] = list(record.get("failure_reasons") or [])
        for name in target_specs:
            if name in METRICS and record["metrics"].get(name) is None:
                reason = f"required_target_metric_unavailable:{name}"
                if reason not in record["failure_reasons"]:
                    record["failure_reasons"].append(reason)
        output.append(record)
    return output
