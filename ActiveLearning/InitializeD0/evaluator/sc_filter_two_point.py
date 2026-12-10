"""Opt-in SCFilter two-frequency target measurements (no simulation side effects)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "scfilter_two_point_v2"
METRICS = ("reference_gain_db", "comparison_gain_db", "gain_separation_db")
VALIDITY = ("reference_gain_valid", "comparison_gain_valid", "gain_separation_valid")


def same_frequency(left: float, right: float) -> bool:
    """Match representation noise only, never a nearby physical test frequency."""
    return math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-6)


def matching_point(points: Sequence[Mapping[str, Any]], frequency: float) -> Mapping[str, Any] | None:
    matches = [point for point in points if same_frequency(point["frequency_hz"], frequency)]
    if len(matches) > 1:
        raise ValueError("ambiguous_two_point_frequency_match")
    return matches[0] if matches else None


def two_point_metrics(points: Sequence[Mapping[str, Any]], reference_hz: float,
                      comparison_hz: float) -> tuple[dict[str, float | None], dict[str, bool]]:
    values: dict[str, float | None] = {}
    flags: dict[str, bool] = {}
    for prefix, frequency in (("reference", reference_hz), ("comparison", comparison_hz)):
        point = matching_point(points, frequency)
        gain = point.get("gain_db") if point and point.get("measurement_valid") is True else None
        valid = (isinstance(gain, (int, float)) and not isinstance(gain, bool)
                 and math.isfinite(gain))
        values[f"{prefix}_gain_db"] = float(gain) if valid else None
        flags[f"{prefix}_gain_valid"] = bool(valid)
    flags["gain_separation_valid"] = flags["reference_gain_valid"] and flags["comparison_gain_valid"]
    values["gain_separation_db"] = (values["reference_gain_db"] - values["comparison_gain_db"]
                                    if flags["gain_separation_valid"] else None)
    return values, flags


def validate_two_point_config(config: Mapping[str, Any]) -> None:
    measurement = config["measurement"]
    safe = float(measurement["alias_safe_max_frequency_hz"])
    frequencies = [measurement.get("reference_frequency_hz"), measurement.get("comparison_frequency_hz")]
    if any(not isinstance(f, (int, float)) or isinstance(f, bool) or not math.isfinite(f)
           or not 0 < f < safe for f in frequencies) or same_frequency(*frequencies):
        raise ValueError("two_point_frequency_invalid")
    if config.get("filter_type") == "lowpass" and not frequencies[0] < frequencies[1]:
        raise ValueError("two_point_lowpass_order_invalid")
    if config.get("filter_type") == "highpass" and not frequencies[0] > frequencies[1]:
        raise ValueError("two_point_highpass_order_invalid")
    targets = config.get("targets") or {}
    if targets and not set(targets).intersection(METRICS):
        raise ValueError("two_point_schema_without_two_point_target")
