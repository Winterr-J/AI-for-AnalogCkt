"""LNA Evaluator V1: one measurement core, tuned/broadband metric adapters.

Working conditions and targets are independent.  No analysis starts when a
required condition is absent, and no performance threshold defines function.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ActiveLearning.InitializeD0.evaluator.lna_measurement_core import broadband_metrics, tuned_metrics


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and positive")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite and positive") from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def validate_lna_config(config: Mapping[str, Any]) -> list[str]:
    """Return explicit configuration defects; never infer frequency/source/load."""
    errors: list[str] = []
    cid = config.get("circuit_id")
    mode = config.get("mode")
    if cid not in {"circuit_0330", "circuit_0333", "circuit_0343"}:
        errors.append("unsupported circuit_id")
    if cid == "circuit_0343" or config.get("production_enabled") is not True:
        errors.append("production blocked or not explicitly enabled")
    if (cid, mode) not in {("circuit_0330", "tuned"), ("circuit_0333", "broadband"),
                           ("circuit_0343", "tuned")}:
        errors.append("circuit_id/mode mismatch")
    for field in ("input_port", "output_port", "source_condition_provenance",
                  "load_condition_provenance", "temperature_provenance",
                  "frequency_condition_provenance"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            errors.append(f"{field} is required")
    if cid in {"circuit_0330", "circuit_0333"} and (
            str(config.get("input_port") or "").casefold() != "vin1" or
            str(config.get("output_port") or "").casefold() != "vout1"):
        errors.append("configured input/output ports do not match verified topology")
    try:
        temperature = float(config["temperature_c"])
        if not math.isfinite(temperature) or temperature <= -273.15:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        errors.append("temperature_c must exceed absolute zero")
    source = config.get("source_condition")
    if not isinstance(source, Mapping):
        errors.append("source_condition is required")
    else:
        if source.get("kind") not in {"external_series_resistor", "native_resistor"}:
            errors.append("source_condition.kind is unsupported")
        if not str(source.get("input_source", "")).strip():
            errors.append("source_condition.input_source is required")
        try:
            _positive(source.get("resistance_ohm"), "source_condition.resistance_ohm")
        except ValueError as error:
            errors.append(str(error))
        if source.get("kind") == "native_resistor" and not str(source.get("resistor", "")).strip():
            errors.append("source_condition.resistor is required")
        if cid == "circuit_0330" and source.get("kind") != "external_series_resistor":
            errors.append("0330 has no native input resistor; explicit external source condition required")
        if cid == "circuit_0333" and (source.get("kind") != "native_resistor" or
                                       source.get("resistor") != "R0"):
            errors.append("0333 original input source resistance is native R0")
    load = config.get("load_condition")
    if not isinstance(load, Mapping) or load.get("external_load") != "none":
        errors.append("V1 requires explicit external_load=none; native output network is retained")
    frequency = config.get("frequency_condition")
    if not isinstance(frequency, Mapping):
        errors.append("frequency_condition is required")
        frequency = {}
    fields = ("target_frequency_hz", "sweep_start_hz", "sweep_stop_hz") if mode == "tuned" else (
        "band_low_hz", "band_high_hz")
    checked: dict[str, float] = {}
    for field in fields:
        try:
            checked[field] = _positive(frequency.get(field), field)
        except ValueError as error:
            errors.append(str(error))
    if mode == "tuned":
        if all(key in checked for key in fields) and not (
                checked["sweep_start_hz"] < checked["target_frequency_hz"] < checked["sweep_stop_hz"]):
            errors.append("target frequency must lie inside AC sweep")
        limit = frequency.get("absolute_frequency_limit")
        if not isinstance(limit, Mapping):
            errors.append("absolute_frequency_limit is required")
        else:
            try:
                lo = _positive(limit.get("min_hz"), "absolute_frequency_limit.min_hz")
                hi = _positive(limit.get("max_hz"), "absolute_frequency_limit.max_hz")
                if lo >= hi or ("sweep_start_hz" in checked and lo > checked["sweep_start_hz"]) or (
                        "sweep_stop_hz" in checked and hi < checked["sweep_stop_hz"]):
                    errors.append("absolute_frequency_limit does not enclose sweep")
            except ValueError as error:
                errors.append(str(error))
        count = frequency.get("max_sweep_expansions")
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 20:
            errors.append("max_sweep_expansions must be an integer from 0 to 20")
    elif mode == "broadband" and all(key in checked for key in fields):
        if checked["band_low_hz"] >= checked["band_high_hz"]:
            errors.append("broadband band must have positive width")
    count = frequency.get("points_per_decade" if mode == "tuned" else "points")
    if isinstance(count, bool) or not isinstance(count, int) or count < 3:
        errors.append("frequency sampling count must be an integer >= 3")
    targets = config.get("targets")
    expected = ("min_voltage_gain_at_target_db", "min_usable_bandwidth_hz",
                "max_noise_figure_at_target_db", "max_dc_supply_power_w") if mode == "tuned" else (
                "min_in_band_voltage_gain_db", "max_in_band_noise_figure_db",
                "max_dc_supply_power_w")
    if targets is not None:
        if not isinstance(targets, Mapping) or set(targets) != set(expected):
            errors.append(f"targets require exactly {', '.join(expected)}")
        else:
            for key, value in targets.items():
                try:
                    number = float(value)
                    if isinstance(value, bool) or not math.isfinite(number) or (
                            key.startswith("min_usable") or key.startswith("max_dc")) and number < 0:
                        raise ValueError
                except (TypeError, ValueError):
                    errors.append(f"target {key} must be finite (and nonnegative for BW/Pdc)")
    return errors


def _constraints(mode: str, metrics: Mapping[str, Any], targets: Mapping[str, Any] | None) -> dict[str, str]:
    if targets is None:
        return {}
    metric_names = {
        "min_voltage_gain_at_target_db": "voltage_gain_at_target_db",
        "min_usable_bandwidth_hz": "usable_bandwidth_hz",
        "max_noise_figure_at_target_db": "noise_figure_at_target_db",
        "min_in_band_voltage_gain_db": "min_in_band_voltage_gain_db",
        "max_in_band_noise_figure_db": "max_in_band_noise_figure_db",
        "max_dc_supply_power_w": "dc_supply_power_w",
    }
    result: dict[str, str] = {}
    for target, threshold in targets.items():
        if target == "min_usable_bandwidth_hz":
            status = metrics["bandwidth_status"]
            width = metrics["usable_bandwidth_lower_bound_hz"]
            result[target] = "PASS" if width >= threshold else (
                "UNRESOLVED" if status == "lower_bound" else "FAIL")
        else:
            value = metrics[metric_names[target]]
            result[target] = "PASS" if (value >= threshold if target.startswith("min_") else
                                        value <= threshold) else "FAIL"
    return result


class LNAEvaluator:
    """Unified evaluation record; inject a fake backend for offline unit tests."""

    def __init__(self, config: Mapping[str, Any], *, backend: Callable[..., Mapping[str, Any]] | None = None,
                 output_root: str | Path | None = None):
        self.config = dict(config)
        self.output_root = Path(output_root) if output_root is not None else None
        self.backend = backend

    def evaluate(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        config = self.config
        mode = config.get("mode")
        metrics = dict.fromkeys(("voltage_gain_at_target_db", "usable_bandwidth_hz",
                                 "usable_bandwidth_lower_bound_hz", "noise_figure_at_target_db",
                                 "min_in_band_voltage_gain_db", "max_in_band_noise_figure_db",
                                 "dc_supply_power_w"))
        result: dict[str, Any] = {
            "configuration_valid": False, "parameter_valid": False, "simulation_valid": False,
            "measurement_valid": False, "functional_valid": False, "meets_spec": None,
            "metrics": metrics, "constraints": {}, "failure_reasons": [], "diagnostics": {},
            "analysis_count": {"op": 0, "ac": 0, "noise": 0}, "analysis_timings_s": {},
            "simulation_cost": {"physical_analysis_count": 0, "monetary_cost": None},
        }
        errors = validate_lna_config(config)
        if errors:
            result["failure_reasons"] = errors
            return result
        result["configuration_valid"] = True
        params = dict(params or {})
        if not all(isinstance(key, str) and key.strip() for key in params):
            result["failure_reasons"] = ["parameter names must be nonempty strings"]
            return result
        try:
            for name, value in params.items():
                if isinstance(value, bool) or not math.isfinite(float(value)):
                    raise ValueError(f"{name} must be finite")
                if name.startswith(("W_", "L_", "C", "R", "L")) and float(value) <= 0:
                    raise ValueError(f"{name} must be positive")
        except (TypeError, ValueError) as error:
            result["failure_reasons"] = [str(error)]
            return result
        result["parameter_valid"] = True
        if self.backend is None:
            from ActiveLearning.InitializeD0.evaluator.lna_physical_backend import run_lna_physical
            backend = run_lna_physical
        else:
            backend = self.backend
        try:
            physical = backend(config, params, output_root=self.output_root)
        except ValueError as error:
            result["parameter_valid"] = False
            result["failure_reasons"] = [f"parameter_or_topology_invalid: {error}"]
            return result
        except (OSError, RuntimeError, ImportError) as error:
            result["failure_reasons"] = [f"physical_backend_unavailable: {type(error).__name__}: {error}"]
            return result
        for name in ("analysis_count", "analysis_timings_s"):
            result[name] = dict(physical.get(name) or result[name])
        result["simulation_cost"] = {"physical_analysis_count": sum(result["analysis_count"].values()),
                                     "monetary_cost": None}
        result["diagnostics"] = dict(physical.get("diagnostics") or {})
        result["simulation_valid"] = bool(physical.get("simulation_valid"))
        if not result["simulation_valid"]:
            result["failure_reasons"] = list(physical.get("failure_reasons") or ["SPICE execution failed"])
            return result
        try:
            source = config["source_condition"]
            f = config["frequency_condition"]
            common = dict(source_ohm=float(source["resistance_ohm"]),
                          temperature_c=float(config["temperature_c"]), pdc_w=float(physical["pdc_w"]))
            if mode == "tuned":
                measured = tuned_metrics(physical["ac_frequency_hz"], physical["ac_vin_v"],
                    physical["ac_vout_v"], physical["noise_frequency_hz"],
                    physical["input_noise_density_v_per_sqrt_hz"],
                    target_hz=float(f["target_frequency_hz"]),
                    min_gain_db=None if config.get("targets") is None else
                        float(config["targets"]["min_voltage_gain_at_target_db"]), **common)
            else:
                measured = broadband_metrics(physical["ac_frequency_hz"], physical["ac_vin_v"],
                    physical["ac_vout_v"], physical["noise_frequency_hz"],
                    physical["input_noise_density_v_per_sqrt_hz"],
                    band_low_hz=float(f["band_low_hz"]), band_high_hz=float(f["band_high_hz"]),
                    **common)
            if not math.isfinite(common["pdc_w"]):
                raise ValueError("DC supply power is nonfinite")
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            result["failure_reasons"] = [f"measurement_incomplete: {error}"]
            return result
        result["metrics"].update(measured)
        result["measurement_valid"] = True
        result["functional_valid"] = True
        result["constraints"] = _constraints(mode, measured, config.get("targets"))
        statuses = set(result["constraints"].values())
        if config.get("targets") is None:
            result["meets_spec"] = None
        elif "FAIL" in statuses:
            result["meets_spec"] = False
        elif "UNRESOLVED" in statuses:
            result["meets_spec"] = None
        else:
            result["meets_spec"] = True
        return result
