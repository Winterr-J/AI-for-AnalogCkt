"""Runtime-driven D0 orchestration with the legacy CurrentMirror API preserved."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import yaml

from .evaluator import evaluate_current_mirror
from .sampling import (
    generate_v1_global_samples,
    generate_v2_local_global_samples,
    generate_v3_physical_local_global_samples,
    generate_v4_norm_bounded_local_global_samples,
)
from .validation import (
    check_current_mirror_functionality,
    check_meets_spec,
    validate_parameters,
)


def _empty_record(sample: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": sample["sample_id"],
        "sampling_source": sample["sampling_source"],
        "params": dict(sample["params"]),
        "normalized_params": dict(sample["normalized_params"]),
        "metrics": {
            "current_error": None,
            "output_resistance": None,
        },
        "functional_metrics": {
            "compliance_relative_variation": None,
            "tracking_max_error": None,
        },
        "status": {
            "parameter_valid": None,
            "simulation_valid": None,
            "functional_feasible": None,
            "meets_spec": None,
        },
    }


def _generate_samples(
    parameter_template: Mapping[str, Any],
    *,
    sampling_mode: str,
    seed: int,
    n_samples: int,
    n_local: int,
    n_global: int,
    local_radius: float | None,
    local_factor: float,
    center_params: Mapping[str, Any] | None = None,
    global_scale: str = "linear",
) -> list[dict[str, Any]]:
    center_kwargs = {} if center_params is None else {"center_params": center_params}
    if sampling_mode == "v1":
        return generate_v1_global_samples(
            parameter_template,
            n_samples=n_samples,
            seed=seed,
            **center_kwargs,
        )
    if sampling_mode == "v2":
        return generate_v2_local_global_samples(
            parameter_template,
            n_local=n_local,
            n_global=n_global,
            local_radius=0.05 if local_radius is None else local_radius,
            seed=seed,
            **center_kwargs,
        )
    if sampling_mode == "v3":
        return generate_v3_physical_local_global_samples(
            parameter_template,
            n_local=n_local,
            n_global=n_global,
            local_factor=local_factor,
            seed=seed,
            global_scale=global_scale,
            **center_kwargs,
        )
    if sampling_mode == "v4":
        if local_radius is None:
            raise ValueError("v4 requires an explicit local_radius")
        return generate_v4_norm_bounded_local_global_samples(
            parameter_template,
            local_radius=local_radius,
            n_local=n_local,
            n_global=n_global,
            seed=seed,
            **center_kwargs,
        )
    raise ValueError("sampling_mode must be 'v1', 'v2', 'v3', or 'v4'")


def build_current_mirror_d0(
    parameter_template: Mapping[str, Any],
    adapter: Any,
    functional_config: Mapping[str, Any],
    target_specs: Mapping[str, Any] | None = None,
    sampling_mode: str = "v1",
    seed: int = 42,
    n_samples: int = 20,
    n_local: int = 10,
    n_global: int = 9,
    local_radius: float = 0.05,
    local_factor: float = 1.25,
) -> list[dict[str, Any]]:
    """Build one Current Mirror D0 population using the selected sampler."""

    samples = _generate_samples(
        parameter_template,
        sampling_mode=sampling_mode,
        seed=seed,
        n_samples=n_samples,
        n_local=n_local,
        n_global=n_global,
        local_radius=local_radius,
        local_factor=local_factor,
    )

    records = []
    for sample in samples:
        record = _empty_record(sample)
        params = record["params"]

        parameter_result = validate_parameters(params, parameter_template)
        parameter_valid = parameter_result["parameter_valid"]
        record["status"]["parameter_valid"] = parameter_valid
        if not parameter_valid:
            records.append(record)
            continue

        current_error, output_resistance, simulation_valid = evaluate_current_mirror(
            params,
            adapter=adapter,
        )
        record["status"]["simulation_valid"] = simulation_valid
        if not simulation_valid:
            records.append(record)
            continue

        metrics = {
            "current_error": current_error,
            "output_resistance": output_resistance,
        }
        record["metrics"] = metrics

        functional_result = check_current_mirror_functionality(
            params,
            adapter=adapter,
            **functional_config,
        )
        record["status"]["functional_feasible"] = functional_result[
            "functional_feasible"
        ]
        record["functional_metrics"] = {
            "compliance_relative_variation": functional_result["compliance"][
                "relative_variation"
            ],
            "tracking_max_error": functional_result["reference_tracking"][
                "max_tracking_error"
            ],
        }

        record["status"]["meets_spec"] = check_meets_spec(
            metrics,
            target_specs,
        )["meets_spec"]
        records.append(record)

    return records


def _runtime_metric_names(runtime: Any) -> list[str]:
    if getattr(runtime, "circuit_type", None) == "Oscillator":
        from .evaluator.oscillator_evaluator import METRIC_NAMES, RING_METRIC_NAMES

        return list(RING_METRIC_NAMES if runtime.candidate_builder.measurement.mode == "ring"
                    else METRIC_NAMES)
    if getattr(runtime, "circuit_type", None) == "SCFilter":
        from .evaluator.sc_filter_evaluator import configured_metric_names

        return list(configured_metric_names(runtime.testbench_config.get("sc_filter_measurement_config", {})))
    if getattr(runtime, "circuit_type", None) == "SCAmplifier":
        from .evaluator.sc_amplifier_evaluator import METRIC_NAMES

        return list(METRIC_NAMES)
    if getattr(runtime, "circuit_type", None) in {"SampleHold", "PA"}:
        with Path(runtime.performance_template_path).open(encoding="utf-8") as stream:
            template = yaml.safe_load(stream)
        return list(template["performance_template"]["metrics"])
    if getattr(runtime, "circuit_type", None) == "LDO":
        from .evaluator.ldo_selection import compile_runtime_ldo_selection

        return list(compile_runtime_ldo_selection(runtime).plan.selected_metrics)
    with Path(runtime.performance_template_path).open(encoding="utf-8") as stream:
        template = yaml.safe_load(stream)
    if (getattr(runtime, "circuit_type", None), getattr(runtime, "configuration_id", None)) == (
            "VoltageReference", "book625_ideal_current_core_fixed150u_v1"):
        # Diagnostics must be present as null even for an invalid D0 point.
        return list(template["performance_template"]["metrics"])
    return list(template["performance_template"]["active_metrics"])


def _empty_runtime_record(
    sample: Mapping[str, Any],
    metric_names: Sequence[str],
) -> dict[str, Any]:
    record = {
        "sample_id": sample["sample_id"],
        "sampling_source": sample["sampling_source"],
        "params": dict(sample["params"]),
        "normalized_params": dict(sample["normalized_params"]),
        "metrics": {name: None for name in metric_names},
        "functional_metrics": {},
        "functional_checks": {},
        "failure_reasons": [],
        "diagnostics": {},
        "status": {
            "parameter_valid": None,
            "simulation_valid": None,
            "functional_valid": None,
            "functional_status": None,
            # Compatibility alias consumed by existing AL context code.
            "functional_feasible": None,
            "meets_spec": None,
        },
    }
    for key in (
        "requested_radius", "rho", "actual_normalized_l2_distance",
        "boundary_fallback", "anchor_sample_id", "anchor_source",
    ):
        if key in sample:
            record[key] = sample[key]
    return record


def _apply_structured_validation(
    record: dict[str, Any],
    validation: Mapping[str, Any],
) -> None:
    status = dict(validation["status"])
    functional_valid = status.get("functional_valid")
    status["functional_feasible"] = functional_valid
    record["status"].update(status)
    record["metrics"] = dict(validation.get("metrics") or record["metrics"])
    record["functional_checks"] = dict(validation.get("functional_checks") or {})
    record["failure_reasons"] = list(validation.get("failure_reasons") or [])
    record["diagnostics"] = dict(validation.get("diagnostics") or {})
    if "spec_checks" in validation:
        record["spec_checks"] = dict(validation["spec_checks"])
        record["spec_failure_reasons"] = list(validation.get("spec_failure_reasons") or [])


def build_runtime_d0(
    runtime: Any,
    *,
    functional_config: Mapping[str, Any] | None = None,
    target_specs: Mapping[str, Any] | None = None,
    sampling_mode: str = "v1",
    seed: int = 42,
    n_samples: int = 20,
    n_local: int = 10,
    n_global: int = 9,
    local_radius: float | None = None,
    local_factor: float = 1.25,
    global_scale: str = "linear",
    initial_anchor: Mapping[str, Any] | None = None,
    resume_records: Sequence[Mapping[str, Any]] | None = None,
    max_new_records: int | None = None,
    record_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Build D0 through one AutoConfig runtime's evaluator and validator."""

    parameter_template = runtime.param_template
    if global_scale != "linear" and (
        getattr(runtime, "circuit_type", None) not in {"SCAmplifier", "Oscillator"}
        or sampling_mode != "v3" or global_scale != "log"
    ):
        raise ValueError("log-global V3 sampling is restricted to reviewed runtimes")
    center_params = None
    nominal_anchor = False
    if initial_anchor is not None:
        if not isinstance(initial_anchor, Mapping) or not isinstance(
            initial_anchor.get("params"), Mapping
        ) or not initial_anchor.get("sample_id"):
            raise ValueError("initial_anchor requires sample_id and params")
        center_params = dict(initial_anchor["params"])
        anchor_validation = validate_parameters(center_params, parameter_template)
        if not anchor_validation["parameter_valid"]:
            raise ValueError(
                "initial_anchor params are invalid: "
                + "; ".join(anchor_validation["violations"])
            )
        if initial_anchor.get("source") == "nominal":
            variable_names = set(parameter_template["optimization_space"]["variables"])
            nominal = {
                item["name"]: item["nominal_value"]
                for item in parameter_template["parameters"]
                if item["name"] in variable_names
            }
            if center_params != nominal:
                raise ValueError("nominal initial_anchor must match Stage B nominal parameters")
            nominal_anchor = True
    samples = _generate_samples(
        parameter_template,
        sampling_mode=sampling_mode,
        seed=seed,
        n_samples=n_samples,
        n_local=n_local,
        n_global=n_global,
        local_radius=local_radius,
        local_factor=local_factor,
        center_params=center_params,
        global_scale=global_scale,
    )
    if samples:
        samples[0] = {
            **samples[0],
            "sampling_source": (
                "nominal" if nominal_anchor or initial_anchor is None else "anchor"
            ),
            **({
                "anchor_sample_id": str(initial_anchor["sample_id"]),
                "anchor_source": str(initial_anchor.get("source", "profiling")),
            } if initial_anchor is not None else {}),
        }

    existing = [dict(record) for record in (resume_records or ())]
    if len(existing) > len(samples):
        raise ValueError("D0 checkpoint contains more records than the frozen plan")
    for index, (record, sample) in enumerate(zip(existing, samples)):
        identity_fields = ("sample_id", "sampling_source", "params", "normalized_params")
        if any(record.get(field) != sample.get(field) for field in identity_fields):
            raise ValueError(f"D0 checkpoint identity mismatch at record {index}")
        for field in ("anchor_sample_id", "anchor_source"):
            if record.get(field) != sample.get(field):
                raise ValueError(f"D0 checkpoint anchor mismatch at record {index}")
    if max_new_records is not None:
        if type(max_new_records) is not int or max_new_records < 0:
            raise ValueError("max_new_records must be a non-negative integer")
        samples = samples[len(existing):len(existing) + max_new_records]
    else:
        samples = samples[len(existing):]

    metric_names = _runtime_metric_names(runtime)
    if getattr(runtime, "circuit_type", None) == "LDO":
        from .evaluator.ldo_selection import compile_runtime_ldo_selection

        if dict(target_specs or {}) != compile_runtime_ldo_selection(runtime).target_specs:
            raise ValueError("LDO D0 targets differ from the selected measurement contract")
    evaluator = runtime.create_evaluator()
    functional_validator = runtime.create_functional_validator()
    records = existing

    def store(record: dict[str, Any]) -> None:
        if getattr(runtime, "circuit_type", None) == "SCAmplifier":
            record.update({
                "circuit_type": "SCAmplifier", "circuit_id": runtime.circuit_id,
                "configuration_id": runtime.testbench_config["configuration_id"],
                "data_source": "independent_d0_new_evaluation",
            })
        records.append(record)
        if record_callback is not None:
            record_callback(record)

    for sample in samples:
        record = _empty_runtime_record(sample, metric_names)
        params = record["params"]
        parameter_result = validate_parameters(params, parameter_template)
        record["status"]["parameter_valid"] = parameter_result["parameter_valid"]
        if not parameter_result["parameter_valid"]:
            record["status"].update(
                {
                    "functional_valid": False,
                    "functional_status": "invalid",
                    "functional_feasible": False,
                }
            )
            if getattr(runtime, "circuit_type", None) == "SCAmplifier":
                record["status"].update({"simulation_valid": False, "measurement_valid": False,
                                         "meets_spec": False})
            record["failure_reasons"] = ["parameter_invalid"]
            record["diagnostics"] = {
                "parameter_violations": list(parameter_result["violations"]),
                **({"native_simulator_attempts": 0, "native_simulator_returns": 0,
                    "total_spice_runtime_seconds": 0.0}
                   if getattr(runtime, "circuit_type", None) == "SCAmplifier" else {}),
            }
            store(record)
            continue

        if hasattr(evaluator, "evaluate") and hasattr(functional_validator, "validate"):
            evaluation_started = perf_counter()
            evaluation = evaluator.evaluate(params)
            record["evaluation_runtime_seconds"] = perf_counter() - evaluation_started
            validation = functional_validator.validate(
                params,
                evaluation,
                target_specs=target_specs,
            )
            _apply_structured_validation(record, validation)
            store(record)
            continue

        evaluation = evaluator(params)
        if not isinstance(evaluation, tuple) or len(evaluation) != len(metric_names) + 1:
            raise TypeError(
                "legacy runtime evaluator must return one value per active metric "
                "followed by simulation_valid"
            )
        *metric_values, simulation_valid = evaluation
        record["status"]["simulation_valid"] = bool(simulation_valid)
        if not simulation_valid:
            store(record)
            continue

        metrics = dict(zip(metric_names, metric_values))
        record["metrics"] = metrics
        functional_result = functional_validator(
            params,
            **dict(functional_config or {}),
        )
        functional_valid = bool(functional_result["functional_feasible"])
        record["status"].update(
            {
                "functional_valid": functional_valid,
                "functional_status": "valid" if functional_valid else "invalid",
                "functional_feasible": functional_valid,
                "meets_spec": check_meets_spec(metrics, target_specs)["meets_spec"],
            }
        )
        record["functional_metrics"] = {
            "compliance_relative_variation": functional_result["compliance"][
                "relative_variation"
            ],
            "tracking_max_error": functional_result["reference_tracking"][
                "max_tracking_error"
            ],
        }
        store(record)
    return records


def _ordered_keys(records: Sequence[Mapping[str, Any]], field: str) -> list[str]:
    return list(
        dict.fromkeys(
            key
            for record in records
            for key in record[field]
        )
    )


def save_d0_dataset(
    records: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    dataset_name: str,
    *,
    reuse_existing_jsonl: bool = False,
) -> dict[str, Path]:
    """Save canonical JSONL records and a flattened CSV summary."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    jsonl_path = destination / f"{dataset_name}.jsonl"
    csv_path = destination / f"{dataset_name}.csv"
    if csv_path.exists() or (jsonl_path.exists() and not reuse_existing_jsonl):
        raise FileExistsError(f"D0 output already exists: {jsonl_path} or {csv_path}")
    encoded_jsonl = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    if reuse_existing_jsonl:
        if not jsonl_path.is_file() or jsonl_path.read_text(encoding="utf-8") != encoded_jsonl:
            raise ValueError("existing D0 JSONL differs from resumed records")
    else:
        with jsonl_path.open("x", encoding="utf-8") as stream:
            stream.write(encoded_jsonl)

    param_names = _ordered_keys(records, "params")
    normalized_names = _ordered_keys(records, "normalized_params")
    metric_names = _ordered_keys(records, "metrics")
    functional_metric_names = _ordered_keys(records, "functional_metrics")
    status_names = _ordered_keys(records, "status")
    spec_names = list(dict.fromkeys(
        name for record in records for name in record.get("spec_checks", {})
    ))
    metric_status_names = list(dict.fromkeys(
        name for record in records
        for name in record["metrics"]
        if name in (record.get("diagnostics", {}).get("metric_status") or {})
    ))
    fieldnames = [
        "sample_id",
        "sampling_source",
        *(["evaluation_runtime_seconds"] if any(
            "evaluation_runtime_seconds" in record for record in records
        ) else []),
        *(
            key
            for key in (
                "requested_radius", "rho", "actual_normalized_l2_distance",
                "boundary_fallback", "anchor_sample_id", "anchor_source",
            )
            if any(key in record for record in records)
        ),
        *param_names,
        *(f"norm_{name}" for name in normalized_names),
        *metric_names,
        *functional_metric_names,
        *status_names,
        *(f"metric_status_{name}" for name in metric_status_names),
        *(f"spec_{name}" for name in spec_names),
    ]
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {
                "sample_id": record["sample_id"],
                "sampling_source": record["sampling_source"],
                **({"evaluation_runtime_seconds": record["evaluation_runtime_seconds"]}
                   if "evaluation_runtime_seconds" in record else {}),
                **{
                    key: record[key]
                    for key in (
                        "requested_radius", "rho", "actual_normalized_l2_distance",
                        "boundary_fallback", "anchor_sample_id", "anchor_source",
                    )
                    if key in record
                },
                **record["params"],
                **{
                    f"norm_{name}": value
                    for name, value in record["normalized_params"].items()
                },
                **record["metrics"],
                **record["functional_metrics"],
                **record["status"],
                **{
                    f"metric_status_{name}": value
                    for name, value in (record.get("diagnostics", {}).get("metric_status") or {}).items()
                    if name in record["metrics"]
                },
                **{
                    f"spec_{name}": result
                    for name, result in record.get("spec_checks", {}).items()
                },
            }
            writer.writerow(row)

    return {"jsonl": jsonl_path, "csv": csv_path}
