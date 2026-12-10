"""Configuration-scoped VoltageReference profiling; planning is SPICE-free."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.stats import qmc

from ActiveLearning.InitializeD0.validation import validate_parameters
from ActiveLearning.InitializeD0.evaluator.voltage_reference_evaluator import TemperatureSweepConfig
from ActiveLearning.profiling import _parameter_space, _unit_to_physical
from ActiveLearning.profiling_local_sampler import SAMPLER_VERSION, sample_local_norm_bounded

SCHEMA_VERSION = "voltage_reference_profiling_v1"
SAMPLER_VERSION_HYBRID = "hybrid_log_nominal_local_sobol_v1"
METRICS = (
    "reference_voltage_v",
    "reference_voltage_peak_to_peak_v",
    "temperature_coefficient_ppm_per_c",
)
OPTIONAL_METRIC = "reference_voltage_relative_error"
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unit(value: float, entry: Mapping[str, Any]) -> float:
    """Inverse of profiling's positive logarithmic coordinate transform."""
    lower, upper = float(entry["lower"]), float(entry["upper"])
    if not (0 < lower <= value <= upper):
        raise ValueError(f"{entry['name']}: out of positive bounds")
    return (math.log(value) - math.log(lower)) / (math.log(upper) - math.log(lower))


def build_hybrid_plan(
    runtime: Any, *, seed: int, local_samples: int, global_samples: int,
    local_radius: float, max_replacements: int = 256,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Explicit x0, bounded local log-space points, then scrambled Sobol points."""
    space = _parameter_space(runtime)
    names = [item["name"] for item in space]
    if names != ["R0", "R1", "R2"] or any(
        item["scale"] != "log" or float(item["lower"]) <= 0 for item in space
    ):
        raise ValueError("Book625 profiling requires R0/R1/R2 positive log Stage B variables")
    if local_samples < 0 or global_samples < 0 or max_replacements < 0:
        raise ValueError("sample counts and replacement budget must be non-negative")
    if not math.isfinite(local_radius) or not 0 < local_radius <= 1:
        raise ValueError("local radius must be in (0,1]")
    nominal = {item["name"]: float(item["nominal"]) for item in space}
    anchor = np.asarray([_unit(nominal[name], item) for name, item in zip(names, space)])
    local_rng = np.random.default_rng(seed + 1)
    sobol = qmc.Sobol(d=len(space), scramble=True, seed=seed)
    # random_base2 blocks retain the existing generic profiler's non-power-of-two policy.
    sobol_block = sobol.random_base2(int(math.ceil(math.log2(max(1, global_samples + max_replacements)))))
    sobol_cursor = 0
    seen: set[tuple[str, ...]] = set()
    candidates: list[dict[str, Any]] = []
    duplicates = 0
    local_metadata: dict[str, Any] | None = None

    def accept(params: dict[str, float], normalized: dict[str, float], origin: str) -> bool:
        key = tuple(params[name].hex() for name in names)
        if key in seen:
            return False
        check = validate_parameters(params, runtime.param_template)
        if check["parameter_valid"] is not True:
            raise ValueError(f"generated candidate violates Stage B: {check['violations']}")
        seen.add(key)
        candidates.append({
            "sample_id": f"profile_{len(candidates):04d}", "sampling_source": origin,
            "params": params, "normalized_params": normalized,
        })
        return True

    accept(nominal, dict(zip(names, anchor.tolist())), "nominal")
    for _ in range(local_samples):
        for attempt in range(max_replacements + 1):
            points, details = sample_local_norm_bounded(anchor, local_radius, 1, local_rng)
            local_metadata = details
            vector = points[0]
            params = {item["name"]: _unit_to_physical(float(value), item) for item, value in zip(space, vector)}
            normalized = dict(zip(names, map(float, vector)))
            if accept(params, normalized, "local"):
                break
            duplicates += 1
        else:
            raise RuntimeError("local duplicate replacement budget exhausted")
    for _ in range(global_samples):
        for attempt in range(max_replacements + 1):
            if sobol_cursor >= len(sobol_block):
                raise RuntimeError("Sobol replacement block exhausted")
            vector = sobol_block[sobol_cursor]
            sobol_cursor += 1
            params = {item["name"]: _unit_to_physical(float(value), item) for item, value in zip(space, vector)}
            normalized = dict(zip(names, map(float, vector)))
            if accept(params, normalized, "global"):
                break
            duplicates += 1
        else:
            raise RuntimeError("global duplicate replacement budget exhausted")
    metadata = {
        "sampler": "hybrid_log", "sampler_version": SAMPLER_VERSION_HYBRID,
        "local_sampler_version": SAMPLER_VERSION,
        "coordinate_transform": "positive_log_normalized", "local_norm": "l2",
        "seed": int(seed), "local_seed": int(seed + 1),
        "nominal_samples": 1, "local_samples": local_samples, "global_samples": global_samples,
        "requested_samples": 1 + local_samples + global_samples,
        "local_radius": float(local_radius), "max_replacements_per_candidate": max_replacements,
        "duplicate_proposals": duplicates, "global_sobol_draws": sobol_cursor,
        "global_sobol_block_size": len(sobol_block),
        "local_method": (local_metadata or {}).get("boundary_handling", "reject_resample_then_directional_contraction"),
        "uniqueness": "ordered physical float.hex tuple; first proposal wins",
    }
    return candidates, metadata


def build_manifest(runtime: Any, candidates: Sequence[Mapping[str, Any]], sampling: Mapping[str, Any], *, run_id: str, dry_run: bool) -> dict[str, Any]:
    if not runtime.configuration_id:
        raise ValueError("configuration_id is mandatory")
    space = _parameter_space(runtime)
    temperature = TemperatureSweepConfig(**runtime.testbench_config)
    temperature_grid = list(temperature.measurement_grid_c())
    manifest = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "circuit_type": runtime.circuit_type, "circuit_id": runtime.circuit_id,
        "configuration_id": runtime.configuration_id,
        "parameter_names": [item["name"] for item in space], "parameter_space": space,
        "parameter_template_sha256": _hash(runtime.param_template),
        "parameter_config_sha256": _file_hash(Path(runtime.ideal_parameter_path)),
        "builder_sha256": _file_hash(Path(runtime.topology_path)),
        "sampler_implementation_sha256": _file_hash(Path(__file__)),
        "local_sampler_sha256": _file_hash(Path(__file__).parent / "profiling_local_sampler.py"),
        "evaluator_identity": "ActiveLearning.InitializeD0.evaluator.voltage_reference_evaluator.VoltageReferenceEvaluator",
        "evaluator_sha256": _file_hash(Path(__file__).parent / "InitializeD0" / "evaluator" / "voltage_reference_evaluator.py"),
        "validator_sha256": _file_hash(Path(__file__).parent / "InitializeD0" / "validation" / "voltage_reference_validator.py"),
        "temperature_protocol": dict(runtime.testbench_config),
        "temperature_points_c": temperature_grid,
        "reference_measurement": runtime.semantic_mapping.to_dict(),
        "fixed_operating_conditions": dict(runtime.operating_conditions),
        "sampling": dict(sampling), "candidates": list(candidates),
        "execution_status": "dry_run_not_simulated" if dry_run else "planned_for_evaluation",
        "real_spice_evaluations": 0 if dry_run else None,
    }
    manifest["candidate_manifest_sha256"] = _hash({
        "identity": [runtime.circuit_type, runtime.circuit_id, runtime.configuration_id],
        "space": space, "sampling": sampling, "candidates": candidates,
        "template": manifest["parameter_template_sha256"],
        "builder": manifest["builder_sha256"],
        "temperature": manifest["temperature_protocol"],
    })
    return manifest


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _load_resume(path: Path, expected: Mapping[str, Any]) -> list[dict[str, Any]]:
    actual = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if actual != expected or _hash({
        "identity": [actual["circuit_type"], actual["circuit_id"], actual["configuration_id"]],
        "space": actual["parameter_space"], "sampling": actual["sampling"],
        "candidates": actual["candidates"], "template": actual["parameter_template_sha256"],
        "builder": actual["builder_sha256"], "temperature": actual["temperature_protocol"],
    }) != actual["candidate_manifest_sha256"]:
        raise ValueError("resume manifest mismatch or corrupt candidate hash")
    records_path = path / "records.jsonl"
    if not records_path.exists():
        return []
    lines = records_path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    if len(records) > len(expected["candidates"]):
        raise ValueError("resume has too many records")
    for index, (record, candidate) in enumerate(zip(records, expected["candidates"])):
        if any(record.get(key) != expected[key] for key in ("run_id", "circuit_type", "circuit_id", "configuration_id", "candidate_manifest_sha256")):
            raise ValueError(f"resume record {index} has mismatched identity")
        if any(record.get(key) != candidate[key] for key in ("sample_id", "sampling_source", "params", "normalized_params")):
            raise ValueError(f"resume record {index} is not the planned candidate prefix")
        if record.get("evaluation_status") != "completed":
            raise ValueError(f"resume record {index} is incomplete")
        if any(type(record.get(key)) is not bool for key in ("parameter_valid", "simulation_valid", "measurement_valid", "functional_valid")):
            raise ValueError(f"resume record {index} has invalid Boolean status")
        if record.get("meets_spec") is not None or record.get("performance_constraints_met") is not None:
            raise ValueError(f"resume record {index} has unexpected target status")
        if not isinstance(record.get("metrics"), dict) or not isinstance(record.get("failure_reasons"), list):
            raise ValueError(f"resume record {index} lacks result diagnostics")
    return records


def prepare_run(runtime: Any, candidates: Sequence[Mapping[str, Any]], sampling: Mapping[str, Any], *, output_root: Path, dry_run: bool, run_id: str | None = None, resume: bool = False) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    if run_id is None:
        if resume:
            raise ValueError("--resume requires --run-id")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("invalid run ID")
    run_dir = output_root / runtime.circuit_type / runtime.circuit_id / runtime.configuration_id / run_id
    expected = build_manifest(runtime, candidates, sampling, run_id=run_id, dry_run=dry_run)
    if resume:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"resume run does not exist: {run_dir}")
        return run_dir, expected, _load_resume(run_dir, expected)
    run_dir.mkdir(parents=True, exist_ok=False)
    _write_json_exclusive(run_dir / "manifest.json", expected)
    return run_dir, expected, []


def _payload(value: Any) -> dict[str, Any]:
    if hasattr(value, "to_dict"):
        return value.to_dict(include_temperature_results=True)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("evaluation result lacks structured payload")


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (float, int, np.number)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def evaluate_candidate(runtime: Any, candidate: Mapping[str, Any], manifest: Mapping[str, Any], *, evaluator: Any, validator: Any) -> dict[str, Any]:
    """Evaluate once; caller injects mocks for offline contract tests."""
    record = {
        **{key: manifest[key] for key in ("run_id", "circuit_type", "circuit_id", "configuration_id", "candidate_manifest_sha256")},
        **dict(candidate), "evaluation_status": "completed",
        "temperature_protocol": manifest["temperature_protocol"],
        "parameter_valid": False, "simulation_valid": False,
        "measurement_valid": False, "functional_valid": False,
        "performance_constraints_met": None, "meets_spec": None,
        "metrics": {name: None for name in (*METRICS, OPTIONAL_METRIC)},
        "failure_reasons": [], "unavailable_metric_reasons": {},
        "temperature_results": [], "measurement_status": "unavailable",
        "runtime": {}, "evaluation_wall_time_seconds": 0.0,
        "evaluator_invoked": False,
        "evaluator_status": {},
    }
    params = candidate["params"]
    check = validate_parameters(params, runtime.param_template)
    record["parameter_valid"] = check["parameter_valid"] is True
    if not record["parameter_valid"]:
        record["failure_reasons"] = ["parameter_invalid", *map(str, check["violations"])]
        return record
    started = perf_counter()
    try:
        record["evaluator_invoked"] = True
        evaluation = evaluator.evaluate(params)
        result = _payload(evaluation)
        record["temperature_results"] = list(result.get("temperature_results") or [])
        record["measurement_status"] = str(result.get("measurement_status", "unavailable"))
        record["runtime"] = dict(result.get("runtime") or {})
        record["evaluator_status"] = {key: result[key] for key in ("simulation_valid", "measurement_valid", "functional_valid") if key in result}
        validation = validator.validate(params, evaluation, target_specs=None)
        status = dict(validation["status"])
        if any(type(status.get(key)) is not bool for key in ("parameter_valid", "simulation_valid", "measurement_valid", "functional_valid")):
            raise ValueError("validator returned non-Boolean validity")
        if status.get("performance_constraints_met") is not None or status.get("meets_spec") is not None:
            raise ValueError("target-free validator returned performance status")
        if any(type(value) is not bool or value is not status[key] for key, value in record["evaluator_status"].items()):
            raise ValueError("evaluator/validator validity mismatch")
        record.update({key: status[key] for key in ("parameter_valid", "simulation_valid", "measurement_valid", "functional_valid")})
        record["metrics"] = {name: _finite(dict(validation.get("metrics") or result.get("metrics") or {}).get(name)) for name in (*METRICS, OPTIONAL_METRIC)}
        record["failure_reasons"] = list(validation.get("failure_reasons") or result.get("failure_reasons") or [])
        record["unavailable_metric_reasons"] = dict(validation.get("unavailable_metric_reasons") or result.get("unavailable_metric_reasons") or {})
        if record["metrics"][OPTIONAL_METRIC] is not None:
            raise ValueError("relative error present without target")
    except Exception as error:
        record.update(simulation_valid=False, measurement_valid=False, functional_valid=False)
        record["failure_reasons"].append(f"evaluation_exception:{type(error).__name__}")
        record["exception_message"] = str(error)[:240]
    finally:
        record["evaluation_wall_time_seconds"] = perf_counter() - started
    return record


def analyze_records(manifest: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid = [row for row in records if all(row.get(key) is True for key in ("parameter_valid", "simulation_valid", "measurement_valid", "functional_valid"))]
    distributions = {}
    for name in METRICS:
        values = sorted(value for row in valid if (value := _finite((row.get("metrics") or {}).get(name))) is not None)
        distributions[name] = {
            "valid_sample_count": len(values), "min": values[0] if values else None,
            "max": values[-1] if values else None,
            "median": float(np.median(values)) if values else None,
        }
    reasons = Counter(reason for row in records for reason in row.get("failure_reasons") or [])
    return {
        "schema_version": SCHEMA_VERSION,
        **{key: manifest[key] for key in ("run_id", "circuit_type", "circuit_id", "configuration_id", "candidate_manifest_sha256")},
        "planned_candidates": len(manifest["candidates"]), "attempted_evaluations": len(records),
        "completed_evaluations": sum(row.get("evaluation_status") == "completed" for row in records),
        "unexecuted_candidates": len(manifest["candidates"]) - len(records),
        **{f"{key}_count": sum(row.get(key) is True for row in records) for key in ("parameter_valid", "simulation_valid", "measurement_valid", "functional_valid")},
        "failed_evaluations": sum(row.get("functional_valid") is not True for row in records),
        "failure_reason_counts": dict(reasons), "metric_distributions": distributions,
        "performance_target_selected": False,
        "evaluator_invocations": sum(row.get("evaluator_invoked") is True for row in records),
    }


def _write_views(run_dir: Path, manifest: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    names = manifest["parameter_names"]
    fields = ["sample_id", "sampling_source", "circuit_id", "configuration_id", "run_id", "parameter_valid", "simulation_valid", "measurement_valid", "functional_valid", "meets_spec", *METRICS, OPTIONAL_METRIC, "failure_reasons", *(f"param_{name}" for name in names), *(f"normalized_{name}" for name in names)]
    temporary = run_dir / "records.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in fields}
            row.update(record.get("metrics") or {})
            row["failure_reasons"] = ";".join(record.get("failure_reasons") or [])
            row.update({f"param_{name}": record["params"][name] for name in names})
            row.update({f"normalized_{name}": record["normalized_params"][name] for name in names})
            writer.writerow(row)
    os.replace(temporary, run_dir / "records.csv")
    summary = analyze_records(manifest, records)
    temporary = run_dir / "summary.json.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, run_dir / "summary.json")
    return summary


def run_voltage_reference_profile(runtime: Any, *, seed: int, local_samples: int, global_samples: int, local_radius: float, output_root: Path, dry_run: bool, run_id: str | None = None, resume: bool = False, evaluator: Any = None, validator: Any = None) -> dict[str, Any]:
    from ActiveLearning.onboarding.book625 import CONFIGURATION_ID

    if (runtime.circuit_type, runtime.circuit_id, runtime.configuration_id) != ("VoltageReference", "circuit_0489", CONFIGURATION_ID):
        raise ValueError("unsupported VoltageReference profiling configuration")
    candidates, sampling = build_hybrid_plan(runtime, seed=seed, local_samples=local_samples, global_samples=global_samples, local_radius=local_radius)
    run_dir, manifest, previous = prepare_run(runtime, candidates, sampling, output_root=Path(output_root), dry_run=dry_run, run_id=run_id, resume=resume)
    if dry_run:
        print(f"Dry-run only: {len(candidates)} planned candidates; 0 SPICE evaluations")
        print(f"Manifest: {run_dir / 'manifest.json'}")
        return {"manifest_path": str(run_dir / "manifest.json"), "run_dir": str(run_dir), "sampling": sampling, "real_spice_evaluations": 0}
    evaluator = evaluator if evaluator is not None else runtime.create_evaluator()
    validator = validator if validator is not None else runtime.create_functional_validator()
    records = list(previous)
    with (run_dir / "records.jsonl").open("a" if resume else "x", encoding="utf-8") as stream:
        for candidate in candidates[len(records):]:
            record = evaluate_candidate(runtime, candidate, manifest, evaluator=evaluator, validator=validator)
            stream.write(_canonical(record).decode("utf-8") + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            records.append(record)
    summary = _write_views(run_dir, manifest, records)
    print(f"VoltageReference profiling: {len(records)}/{len(candidates)} evaluations")
    print(f"Summary: {run_dir / 'summary.json'}")
    return summary
