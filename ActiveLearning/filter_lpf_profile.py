"""Filter LPF adapter for the shared real-SPICE profiling sampler and CLI.

Only circuit_0511's reviewed ideal RC topology has an analytical oracle here.
No target is selected or written into an Active Learning experiment config.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters
from ActiveLearning.focused_profiling import _physical_to_unit
from ActiveLearning.profiling import _distribution, _parameter_space, generate_parameter_samples


METRICS = (
    "cutoff_frequency_hz",
    "cutoff_relative_error",
    "passband_gain_db",
    "stopband_attenuation_db",
)
CHECKS = (
    "low_frequency_passband", "high_frequency_attenuation", "valid_cutoff_crossing",
)


def _vector_key(params: Mapping[str, float], names: Sequence[str]) -> tuple[str, ...]:
    return tuple(float(params[name]).hex() for name in names)


def build_filter_lpf_samples(runtime: Any, *, sobol_samples: int = 64, seed: int = 42) -> list[dict[str, Any]]:
    """Reuse Stage B log-aware Sobol samples; append nominal and four corners."""

    if sobol_samples < 1:
        raise ValueError("sobol_samples must be positive")
    space = _parameter_space(runtime)
    if len(space) != 2:
        raise ValueError("Reviewed LPF corner study requires exactly two parameters")
    names = [item["name"] for item in space]
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()

    def append(sample: dict[str, Any]) -> None:
        key = _vector_key(sample["params"], names)
        if key not in seen:
            seen.add(key)
            result.append(sample)

    for sample in generate_parameter_samples(runtime, samples=sobol_samples, sampler="sobol", seed=seed):
        append({**sample, "sampling_source": "sobol", "seed": seed})
    nominal = {item["name"]: float(item["nominal"]) for item in space}
    append({
        "sample_id": "nominal_reference", "sampling_source": "nominal", "seed": seed,
        "params": nominal,
        "normalized_params": {
            item["name"]: _physical_to_unit(nominal[item["name"]], item)
            for item in space
        },
    })
    for first in (0, 1):
        for second in (0, 1):
            bits = (first, second)
            params = {
                item["name"]: float(item["upper"] if bit else item["lower"])
                for item, bit in zip(space, bits)
            }
            append({
                "sample_id": f"corner_{first}{second}",
                "sampling_source": "corner", "seed": seed,
                "params": params,
                "normalized_params": {name: float(bit) for name, bit in zip(names, bits)},
            })
    return result


def _analytical_metrics(params: Mapping[str, float], config: Mapping[str, Any]) -> dict[str, float]:
    resistance = float(params["R0"])
    capacitance = float(params["C0"])
    tau = resistance * capacitance
    cutoff = 1.0 / (2.0 * math.pi * tau)
    target = float(config["performance"]["target_cutoff_frequency_hz"])
    pass_hz = float(config["measurement"]["passband_measure_frequency_hz"])
    stop_hz = float(config["measurement"]["stopband_measure_frequency_hz"])

    def gain_db(frequency: float) -> float:
        return -10.0 * math.log10(1.0 + (2.0 * math.pi * frequency * tau) ** 2)

    pass_gain = gain_db(pass_hz)
    return {
        "tau_seconds": tau,
        "cutoff_frequency_hz": cutoff,
        "cutoff_relative_error": abs(cutoff - target) / target,
        "passband_gain_db": pass_gain,
        "stopband_attenuation_db": pass_gain - gain_db(stop_hz),
    }


def evaluate_filter_lpf_samples(
    runtime: Any,
    samples: Sequence[Mapping[str, Any]],
    *,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """One AC evaluation per unique point, zero retries, retaining failures."""

    evaluator = runtime.create_evaluator()
    validator = runtime.create_functional_validator()
    records: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, 1):
        params = dict(sample["params"])
        record: dict[str, Any] = {
            "sample_id": str(sample["sample_id"]),
            "sampling_source": str(sample["sampling_source"]),
            "seed": int(sample["seed"]),
            "params": params,
            "normalized_params": dict(sample["normalized_params"]),
            "parameter_valid": False,
            "simulation_valid": False,
            "functional_valid": None,
            "functional_status": "not_evaluable",
            "functional_checks": {name: None for name in CHECKS},
            "meets_spec": None,
            "measurement_status": "unavailable",
            "failure_reasons": [],
            "failure_reason": None,
            "ac_runtime_seconds": 0.0,
            **{name: None for name in METRICS},
        }
        parameter_check = validate_parameters(params, runtime.param_template)
        record["parameter_valid"] = bool(parameter_check["parameter_valid"])
        if not record["parameter_valid"]:
            record["functional_status"] = "invalid"
            record["functional_valid"] = False
            record["failure_reasons"] = ["parameter_invalid"]
            record["failure_reason"] = "; ".join(parameter_check["violations"])
        else:
            started = perf_counter()
            try:
                evaluation = evaluator.evaluate(params)
                record["ac_runtime_seconds"] = perf_counter() - started
                validation = validator.validate(params, evaluation, target_specs=None)
                status = validation["status"]
                record["simulation_valid"] = status["simulation_valid"]
                record["functional_valid"] = status["functional_valid"]
                record["functional_status"] = status["functional_status"]
                record["functional_checks"] = dict(validation["functional_checks"])
                record["meets_spec"] = status["meets_spec"]
                record["measurement_status"] = evaluation.measurement_status
                record["failure_reasons"] = list(validation["failure_reasons"])
                record["failure_reason"] = "; ".join(record["failure_reasons"]) or None
                record["diagnostics"] = dict(validation["diagnostics"])
                for name in METRICS:
                    record[name] = validation["metrics"].get(name)
            except Exception as error:
                record["ac_runtime_seconds"] = perf_counter() - started
                record["failure_reasons"] = ["simulation_exception"]
                record["failure_reason"] = f"{type(error).__name__}: {error}"
        # The analytical oracle is diagnostic only; it never fills an unavailable
        # SPICE metric or changes any of the three validity layers.
        record["analytical"] = _analytical_metrics(params, runtime.testbench_config)
        records.append(record)
        if progress is not None:
            progress(index, len(samples))
    return records


def _error_distribution(records: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    errors = [
        abs(float(item[name]) - float(item["analytical"][name]))
        for item in records if item.get(name) is not None
    ]
    return {
        "compared_count": len(errors),
        "median_absolute_error": float(np.median(errors)) if errors else None,
        "max_absolute_error": max(errors) if errors else None,
    }


def _correlation(records: Sequence[Mapping[str, Any]], left: str, right: str) -> float | None:
    pairs = [(float(item[left]), float(item[right])) for item in records
             if item.get(left) is not None and item.get(right) is not None]
    if len(pairs) < 2:
        return None
    matrix = np.asarray(pairs)
    if np.ptp(matrix[:, 0]) == 0 or np.ptp(matrix[:, 1]) == 0:
        return None
    return float(np.corrcoef(matrix[:, 0], matrix[:, 1])[0, 1])


def analyze_filter_lpf_profile(
    runtime: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    sobol_samples: int,
    seed: int,
    wall_seconds: float,
) -> dict[str, Any]:
    space = _parameter_space(runtime)
    ac = runtime.testbench_config["ac"]
    reasons = Counter(reason for item in records for reason in set(item["failure_reasons"]))
    valid = [item for item in records if item["functional_valid"] is True]
    analytical_cutoffs = [item["analytical"]["cutoff_frequency_hz"] for item in records]
    start, stop = float(ac["start_hz"]), float(ac["stop_hz"])
    false_negatives = []
    for item in records:
        if item["parameter_valid"] and item["simulation_valid"] and item["functional_valid"] is not True:
            cutoff = item["analytical"]["cutoff_frequency_hz"]
            if cutoff > stop:
                coverage = "cutoff_above_sweep"
            elif cutoff < start:
                coverage = "cutoff_below_sweep"
            elif "no_valid_passband_reference" in item["failure_reasons"]:
                coverage = "low_frequency_passband_coverage_or_flatness"
            elif any(reason in item["failure_reasons"] for reason in (
                "no_crossing_within_sweep", "insufficient_high_frequency_attenuation_within_sweep"
            )):
                coverage = "high_frequency_cutoff_or_trend_coverage"
            else:
                coverage = "other_requires_investigation"
            false_negatives.append({
                "sample_id": item["sample_id"],
                "analytical_cutoff_frequency_hz": cutoff,
                "coverage_class": coverage,
                "failure_reasons": item["failure_reasons"],
            })
    distributions = {
        name: (_distribution([float(item[name]) for item in valid if item[name] is not None])
               if any(item[name] is not None for item in valid) else None)
        for name in METRICS
    }
    return {
        "schema_version": "filter_lpf_spice_profiling_v1",
        "circuit_type": runtime.circuit_type,
        "circuit_id": runtime.circuit_id,
        "sampler": "scrambled_sobol_log_stage_b",
        "seed": seed,
        "requested_sobol_samples": sobol_samples,
        "total_samples": len(records),
        "source_counts": dict(Counter(item["sampling_source"] for item in records)),
        "unique_parameter_vectors": len({_vector_key(item["params"], [p["name"] for p in space]) for item in records}),
        "parameter_space": space,
        "testbench_contract": runtime.testbench_config,
        "parameter_valid_count": sum(item["parameter_valid"] is True for item in records),
        "simulation_valid_count": sum(item["simulation_valid"] is True for item in records),
        "functional_valid_count": len(valid),
        "functional_false_count": sum(item["functional_valid"] is False for item in records),
        "functional_unavailable_count": sum(item["functional_valid"] is None for item in records),
        "functional_check_counts": {
            name: {state: sum(item["functional_checks"].get(name) is value for item in records)
                   for state, value in (("true", True), ("false", False), ("unavailable", None))}
            for name in CHECKS
        },
        "failure_reason_counts": dict(sorted(reasons.items())),
        "analytical_cutoff_envelope_hz": {
            "minimum": 1 / (2 * math.pi * float(space[0]["upper"]) * float(space[1]["upper"])),
            "maximum": 1 / (2 * math.pi * float(space[0]["lower"]) * float(space[1]["lower"])),
        },
        "sampled_analytical_cutoff_distribution_hz": _distribution(analytical_cutoffs),
        "sampled_cutoff_above_sweep_count": sum(value > stop for value in analytical_cutoffs),
        "sampled_cutoff_below_sweep_count": sum(value < start for value in analytical_cutoffs),
        "functional_false_negatives_against_ideal_rc": false_negatives,
        "metric_distributions_functional_valid": distributions,
        "analytical_vs_spice_absolute_error": {
            name: _error_distribution(records, name) for name in METRICS
        },
        "correlations_functional_valid_pearson": {
            "cutoff_vs_passband_gain": _correlation(valid, "cutoff_frequency_hz", "passband_gain_db"),
            "cutoff_vs_stopband_attenuation": _correlation(valid, "cutoff_frequency_hz", "stopband_attenuation_db"),
            "passband_gain_vs_stopband_attenuation": _correlation(valid, "passband_gain_db", "stopband_attenuation_db"),
        },
        "nominal_record": next((item for item in records if item["sampling_source"] == "nominal"), None),
        "total_profiling_wall_time_seconds": wall_seconds,
        "diagnostic_retries": 0,
        "meets_spec_policy": "None: no constraints configured",
        "included_in_d0": False,
        "included_in_dt": False,
        "performance_target_selected": False,
    }


def save_filter_lpf_artifacts(
    runtime: Any,
    records: Sequence[Mapping[str, Any]],
    analysis: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    stem = f"{runtime.circuit_id}_profiling_{run_id}"
    paths = {
        "csv": output_dir / f"{stem}.csv",
        "jsonl": output_dir / f"{stem}.jsonl",
        "manifest": output_dir / f"{stem}_manifest.json",
        "summary": output_dir / f"{stem}_summary.json",
    }
    names = [item["name"] for item in _parameter_space(runtime)]
    fields = [
        "sample_id", "sampling_source", "seed", "parameter_valid",
        "simulation_valid", "functional_valid", "functional_status",
        "measurement_status", "meets_spec", "ac_runtime_seconds",
        *METRICS, *CHECKS, "failure_reasons", "failure_reason",
        *(f"param_{name}" for name in names),
        *(f"normalized_{name}" for name in names),
    ]
    with paths["csv"].open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in records:
            row = {name: item.get(name) for name in fields}
            row.update({name: item["functional_checks"].get(name) for name in CHECKS})
            row["failure_reasons"] = ";".join(item["failure_reasons"])
            row.update({f"param_{name}": item["params"].get(name) for name in names})
            row.update({f"normalized_{name}": item["normalized_params"].get(name) for name in names})
            writer.writerow(row)
    with paths["jsonl"].open("x", encoding="utf-8") as stream:
        for item in records:
            stream.write(json.dumps(item, allow_nan=False, ensure_ascii=False) + "\n")
    manifest = {
        "run_id": run_id,
        "circuit_type": runtime.circuit_type,
        "circuit_id": runtime.circuit_id,
        "parameter_space": analysis["parameter_space"],
        "sampling": {
            "method": analysis["sampler"], "seed": analysis["seed"],
            "sobol_samples": analysis["requested_sobol_samples"],
            "source_counts": analysis["source_counts"],
            "duplicate_policy": "omit exact duplicate physical vectors",
        },
        "testbench_contract": runtime.testbench_config,
        "counts": {
            "total": len(records),
            "parameter_valid": analysis["parameter_valid_count"],
            "simulation_valid": analysis["simulation_valid_count"],
            "functional_valid": analysis["functional_valid_count"],
        },
        "artifacts": {name: str(path.resolve()) for name, path in paths.items()},
        "d0_or_al_executed": False,
        "llm_calls": 0,
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    paths["summary"].write_text(json.dumps(dict(analysis), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {name: path.resolve() for name, path in paths.items()}
