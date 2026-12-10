"""Unity-crossing diagnostics for an existing OpAmp global profile.

The source CSV supplies the exact previously sampled parameters and sample IDs.
This module replays those points only because the compact global-profile CSV does
not store AC traces.  Diagnostic artifacts are deliberately separate from the
source profile and from all Active Learning datasets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ActiveLearning.onboarding import build_active_learning_circuit_config


_ROOT = Path(__file__).resolve().parent
_REPOSITORY_ROOT = _ROOT.parent
_DEFAULT_PROFILE_ROOT = _ROOT / "results" / "profiling"
_DEFAULT_OUTPUT_ROOT = _ROOT / "results" / "profiling_diagnostics"
_CLASS_UPSTREAM = "upstream_measurement_failure"
_CLASS_ABOVE_RANGE = "crossing_above_sweep_range"
_CLASS_NEVER_ABOVE = "gain_never_above_unity"
_CLASS_IRREGULAR = "irregular_or_no_descending_crossing"
_CLASS_CROSSING = "valid_descending_crossing"
_GAIN_TOLERANCE_DB = 1.0e-9
_SLOPE_TOLERANCE_DB_PER_DECADE = 1.0e-6
_TERMINAL_FIT_POINTS = 10


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return asdict(value)
    return {}


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.number))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _bool_cell(value: Any) -> bool:
    return str(value).strip().casefold() == "true"


def find_latest_global_profile(
    circuit_id: str,
    *,
    profile_root: str | Path = _DEFAULT_PROFILE_ROOT,
) -> Path:
    matches = sorted(
        Path(profile_root).glob(f"{circuit_id}_profiling_*_summary.json"),
        key=lambda path: path.stat().st_mtime,
    )
    if not matches:
        raise FileNotFoundError(
            f"No global profiling summary found for {circuit_id} in {profile_root}"
        )
    return matches[-1].resolve()


def load_global_profile_samples(
    summary_path: str | Path,
    parameter_names: Sequence[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    """Load exact sample IDs and physical parameters from a prior profile."""

    source_summary_path = Path(summary_path).resolve()
    summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    csv_path = Path(summary["artifacts"]["csv"]).resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Global profile CSV not found: {csv_path}")
    samples = []
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            missing = [name for name in parameter_names if not row.get(f"param_{name}")]
            if missing:
                raise ValueError(
                    f"{row.get('sample_id')}: missing source parameters {missing}"
                )
            samples.append(
                {
                    "sample_id": str(row["sample_id"]),
                    "params": {
                        name: float(row[f"param_{name}"]) for name in parameter_names
                    },
                    "original": dict(row),
                }
            )
    requested = int(summary.get("requested_samples", -1))
    if len(samples) != requested:
        raise ValueError(
            f"Source profile row count mismatch: CSV={len(samples)}, summary={requested}"
        )
    if len({sample["sample_id"] for sample in samples}) != len(samples):
        raise ValueError("Source profile contains duplicate sample IDs")
    return summary, samples, csv_path


def high_frequency_slope_db_per_decade(
    frequency_hz: Sequence[float],
    gain_db: Sequence[float],
    *,
    fit_points: int = _TERMINAL_FIT_POINTS,
) -> float | None:
    """Least-squares fit of gain dB against log10(f) over final valid points."""

    frequency = np.asarray(frequency_hz, dtype=float).reshape(-1)
    gain = np.asarray(gain_db, dtype=float).reshape(-1)
    valid = np.isfinite(frequency) & (frequency > 0.0) & np.isfinite(gain)
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices) < 2:
        return None
    selected = valid_indices[-min(int(fit_points), len(valid_indices)) :]
    x = np.log10(frequency[selected])
    if np.ptp(x) == 0.0:
        return None
    return float(np.polyfit(x, gain[selected], 1)[0])


def _crossing_summary(diagnostics: Mapping[str, Any]) -> dict[str, int]:
    crossings = diagnostics.get("all_unity_crossings") or []
    directions = [
        str(_as_dict(crossing).get("direction", "")).casefold()
        for crossing in crossings
    ]
    return {
        "unity_crossing_count": len(crossings),
        "descending_crossing_count": directions.count("descending"),
        "ascending_crossing_count": directions.count("ascending"),
    }


def extract_trace_diagnostics(
    evaluation: Any,
    *,
    fit_points: int = _TERMINAL_FIT_POINTS,
) -> dict[str, Any]:
    """Extract terminal/min/max evidence without altering evaluator semantics."""

    diagnostics = _as_dict(getattr(evaluation, "diagnostics", {}))
    traces = _as_dict(getattr(evaluation, "traces", {}))
    crossing = _crossing_summary(diagnostics)
    empty = {
        "gain_db_at_first_frequency": None,
        "gain_db_at_last_frequency": None,
        "gain_db_at_1hz": None,
        "gain_db_at_1ghz": None,
        "phase_deg_at_last_frequency": None,
        "high_frequency_gain_slope_db_per_decade": None,
        "minimum_gain_db": None,
        "maximum_gain_db": None,
        "frequency_of_min_gain_hz": None,
        "frequency_of_max_gain_hz": None,
        **crossing,
    }
    if not {"frequency_hz", "gain_db", "phase_deg"}.issubset(traces):
        return empty
    frequency = np.asarray(traces["frequency_hz"], dtype=float).reshape(-1)
    gain = np.asarray(traces["gain_db"], dtype=float).reshape(-1)
    phase = np.asarray(traces["phase_deg"], dtype=float).reshape(-1)
    valid = (
        np.isfinite(frequency)
        & (frequency > 0.0)
        & np.isfinite(gain)
        & np.isfinite(phase)
    )
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return empty
    first = int(indices[0])
    last = int(indices[-1])
    minimum = int(indices[np.argmin(gain[indices])])
    maximum = int(indices[np.argmax(gain[indices])])
    result = {
        "gain_db_at_first_frequency": float(gain[first]),
        "gain_db_at_last_frequency": float(gain[last]),
        "gain_db_at_1hz": (
            float(gain[first]) if math.isclose(float(frequency[first]), 1.0) else None
        ),
        "gain_db_at_1ghz": (
            float(gain[last])
            if math.isclose(float(frequency[last]), 1.0e9, rel_tol=1.0e-9)
            else None
        ),
        "phase_deg_at_last_frequency": float(phase[last]),
        "high_frequency_gain_slope_db_per_decade": high_frequency_slope_db_per_decade(
            frequency, gain, fit_points=fit_points
        ),
        "minimum_gain_db": float(gain[minimum]),
        "maximum_gain_db": float(gain[maximum]),
        "frequency_of_min_gain_hz": float(frequency[minimum]),
        "frequency_of_max_gain_hz": float(frequency[maximum]),
        **crossing,
    }
    return result


def classify_unity_crossing(record: Mapping[str, Any]) -> str:
    prerequisites = (
        "parameter_valid",
        "native_op_valid",
        "decorated_op_valid",
        "dc_preservation_valid",
        "ac_simulation_valid",
        "return_ratio_valid",
        "low_frequency_gain_available",
    )
    if not all(record.get(name) is True for name in prerequisites):
        return _CLASS_UPSTREAM
    if int(record.get("descending_crossing_count") or 0) > 0:
        return _CLASS_CROSSING
    maximum = record.get("maximum_gain_db")
    terminal = record.get("gain_db_at_1ghz")
    slope = record.get("high_frequency_gain_slope_db_per_decade")
    if _finite(maximum) and float(maximum) <= _GAIN_TOLERANCE_DB:
        return _CLASS_NEVER_ABOVE
    if (
        _finite(terminal)
        and float(terminal) > _GAIN_TOLERANCE_DB
        and _finite(slope)
        and float(slope) < -_SLOPE_TOLERANCE_DB_PER_DECADE
    ):
        return _CLASS_ABOVE_RANGE
    return _CLASS_IRREGULAR


def _estimated_terminal_crossing(record: Mapping[str, Any]) -> float | None:
    terminal = record.get("gain_db_at_1ghz")
    slope = record.get("high_frequency_gain_slope_db_per_decade")
    if not (_finite(terminal) and _finite(slope)) or float(slope) >= 0.0:
        return None
    log_frequency = 9.0 - float(terminal) / float(slope)
    if not math.isfinite(log_frequency) or log_frequency > 300.0:
        return None
    return float(10.0**log_frequency)


def evaluate_diagnostic_point(
    sample: Mapping[str, Any],
    evaluator: Any,
) -> dict[str, Any]:
    original = sample["original"]
    evaluation = evaluator.evaluate(sample["params"])
    diagnostics = _as_dict(evaluation.diagnostics)
    metrics = _as_dict(evaluation.metrics)
    trace = extract_trace_diagnostics(evaluation)
    record = {
        "sample_id": sample["sample_id"],
        "parameter_valid": _bool_cell(original.get("parameter_valid")),
        "native_op_valid": bool(diagnostics.get("native_op_valid")),
        "decorated_op_valid": bool(diagnostics.get("decorated_op_valid")),
        "dc_preservation_valid": bool(diagnostics.get("dc_preservation_valid")),
        "ac_simulation_valid": bool(diagnostics.get("ac_simulation_valid")),
        "return_ratio_valid": bool(diagnostics.get("return_ratio_valid")),
        "low_frequency_gain_available": _finite(
            metrics.get("low_frequency_open_loop_gain_db")
        ),
        "original_functional_status": original.get("functional_status"),
        "original_unity_crossing_count": int(
            float(original.get("unity_crossing_count") or 0)
        ),
        "low_frequency_open_loop_gain_db": (
            float(metrics["low_frequency_open_loop_gain_db"])
            if _finite(metrics.get("low_frequency_open_loop_gain_db"))
            else None
        ),
        "measurement_status": str(evaluation.measurement_status),
        "failure_reasons": list(evaluation.failure_reasons),
        **trace,
        "diagnostic_class": None,
        "estimated_ugf_from_terminal_slope_hz": None,
        "extended_probe_run": False,
        "extended_crossing_found": None,
        "extended_ugf_hz": None,
        "extended_pm_deg": None,
    }
    record["diagnostic_class"] = classify_unity_crossing(record)
    if record["diagnostic_class"] == _CLASS_ABOVE_RANGE:
        record["estimated_ugf_from_terminal_slope_hz"] = (
            _estimated_terminal_crossing(record)
        )
    return record


def _funnel(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    stages = (
        ("parameter_valid", "parameter_valid"),
        ("native_op_valid", "native_op_valid"),
        ("decorated_op_valid", "decorated_op_valid"),
        ("dc_preservation_valid", "dc_preservation_valid"),
        ("ac_simulation_valid", "ac_simulation_valid"),
        ("return_ratio_valid", "return_ratio_valid"),
        ("low_frequency_gain_available", "low_frequency_gain_available"),
        ("descending_unity_crossing_available", "descending_crossing_count"),
    )
    surviving = list(records)
    result = []
    total = len(records)
    for label, key in stages:
        if key == "descending_crossing_count":
            surviving = [
                record
                for record in surviving
                if int(record.get(key) or 0) >= 1
            ]
        else:
            surviving = [record for record in surviving if record.get(key) is True]
        result.append(
            {
                "stage": label,
                "count": len(surviving),
                "rate_of_total": float(len(surviving) / total) if total else 0.0,
            }
        )
    return result


def select_extension_candidates(
    records: Sequence[Mapping[str, Any]],
    *,
    maximum: int = 10,
) -> list[Mapping[str, Any]]:
    candidates = [
        record
        for record in records
        if record.get("diagnostic_class") == _CLASS_ABOVE_RANGE
    ]
    candidates.sort(
        key=lambda record: (
            float(record["estimated_ugf_from_terminal_slope_hz"])
            if _finite(record.get("estimated_ugf_from_terminal_slope_hz"))
            else math.inf,
            str(record["sample_id"]),
        )
    )
    if len(candidates) <= maximum:
        return candidates
    indices = np.linspace(0, len(candidates) - 1, maximum, dtype=int)
    return [candidates[int(index)] for index in indices]


def run_extension_probes(
    selected: Sequence[Mapping[str, Any]],
    params_by_sample_id: Mapping[str, Mapping[str, float]],
    evaluator: Any,
) -> list[dict[str, Any]]:
    results = []
    for record in selected:
        sample_id = str(record["sample_id"])
        evaluation = evaluator.evaluate(params_by_sample_id[sample_id])
        diagnostics = _as_dict(evaluation.diagnostics)
        metrics = _as_dict(evaluation.metrics)
        crossing = _crossing_summary(diagnostics)
        found = crossing["descending_crossing_count"] > 0 and _finite(
            metrics.get("unity_gain_frequency_hz")
        )
        results.append(
            {
                "sample_id": sample_id,
                "gain_db_at_1ghz": record.get("gain_db_at_1ghz"),
                "original_crossing_status": record.get("diagnostic_class"),
                "extended_measurement_status": str(evaluation.measurement_status),
                "extended_unity_crossing_count": crossing["unity_crossing_count"],
                "extended_descending_crossing_count": crossing[
                    "descending_crossing_count"
                ],
                "extended_crossing_found": found,
                "extended_ugf_hz": (
                    float(metrics["unity_gain_frequency_hz"])
                    if found
                    else None
                ),
                "extended_pm_deg": (
                    float(metrics["phase_margin_deg"])
                    if found and _finite(metrics.get("phase_margin_deg"))
                    else None
                ),
            }
        )
    return results


def _crossing_aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        "zero_crossing_samples": sum(
            int(record.get("unity_crossing_count") or 0) == 0 for record in records
        ),
        "one_crossing_samples": sum(
            int(record.get("unity_crossing_count") or 0) == 1 for record in records
        ),
        "multiple_crossing_samples": sum(
            int(record.get("unity_crossing_count") or 0) > 1 for record in records
        ),
        "descending_crossing_total": sum(
            int(record.get("descending_crossing_count") or 0) for record in records
        ),
        "ascending_crossing_total": sum(
            int(record.get("ascending_crossing_count") or 0) for record in records
        ),
    }


def analyze_diagnostics(
    records: Sequence[Mapping[str, Any]],
    extension_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    total = len(records)
    classes = Counter(str(record["diagnostic_class"]) for record in records)
    no_crossing = [
        record
        for record in records
        if record["diagnostic_class"]
        in {_CLASS_ABOVE_RANGE, _CLASS_NEVER_ABOVE, _CLASS_IRREGULAR}
    ]
    above_boundary = sum(
        _finite(record.get("gain_db_at_1ghz"))
        and float(record["gain_db_at_1ghz"]) > _GAIN_TOLERANCE_DB
        for record in no_crossing
    )
    below_boundary = sum(
        _finite(record.get("gain_db_at_1ghz"))
        and float(record["gain_db_at_1ghz"]) <= _GAIN_TOLERANCE_DB
        for record in no_crossing
    )
    negative_slope = sum(
        _finite(record.get("high_frequency_gain_slope_db_per_decade"))
        and float(record["high_frequency_gain_slope_db_per_decade"])
        < -_SLOPE_TOLERANCE_DB_PER_DECADE
        for record in no_crossing
    )
    extension_found = sum(
        result.get("extended_crossing_found") is True for result in extension_results
    )
    above_fraction = (
        classes[_CLASS_ABOVE_RANGE] / len(no_crossing) if no_crossing else 0.0
    )
    extension_success_rate = (
        extension_found / len(extension_results) if extension_results else None
    )
    estimated_recoverable_fraction = (
        above_fraction * extension_success_rate
        if extension_success_rate is not None
        else 0.0
    )
    if classes[_CLASS_ABOVE_RANGE] == 0:
        revisit: bool | str = False
    elif extension_success_rate is None:
        revisit = "uncertain"
    elif estimated_recoverable_fraction >= 0.20:
        revisit = True
    elif estimated_recoverable_fraction <= 0.05:
        revisit = False
    else:
        revisit = "uncertain"
    assessment = {
        True: "sweep_range_likely_insufficient",
        False: "sweep_range_adequate",
        "uncertain": "sweep_range_uncertain",
    }[revisit]
    return {
        "total_samples": total,
        "funnel": _funnel(records),
        "upstream_measurement_failure_count": classes[_CLASS_UPSTREAM],
        "valid_descending_crossing_count": classes[_CLASS_CROSSING],
        "diagnosable_no_crossing_count": len(no_crossing),
        "crossing_above_sweep_range_count": classes[_CLASS_ABOVE_RANGE],
        "gain_never_above_unity_count": classes[_CLASS_NEVER_ABOVE],
        "irregular_or_no_descending_crossing_count": classes[_CLASS_IRREGULAR],
        "gain_at_1ghz_above_0db_count": above_boundary,
        "gain_at_1ghz_below_or_equal_0db_count": below_boundary,
        "negative_terminal_slope_count": negative_slope,
        "crossing_diagnostics": _crossing_aggregate(
            [record for record in records if record["diagnostic_class"] != _CLASS_UPSTREAM]
        ),
        "extended_probe_count": len(extension_results),
        "extended_crossing_found_count": extension_found,
        "extension_probe_success_rate": extension_success_rate,
        "above_range_fraction_of_diagnosable_no_crossing": above_fraction,
        "estimated_recoverable_fraction_of_diagnosable_no_crossing": (
            estimated_recoverable_fraction
        ),
        "extension_results": list(extension_results),
        "sweep_range_assessment": assessment,
        "recommend_revisiting_ac_stop_frequency": revisit,
        "classification_policy": {
            "diagnostic_population": (
                "parameter/native/decorated/DC-preservation/AC/return-ratio valid "
                "and low-frequency gain available"
            ),
            "crossing_above_sweep_range": (
                "no descending crossing, gain@1GHz > 0 dB, and final 10-point "
                "least-squares gain-vs-log10(f) slope < 0"
            ),
            "gain_never_above_unity": "maximum valid gain <= 0 dB",
            "irregular": "gain exceeds 0 dB but neither of the preceding rules applies",
            "terminal_slope_fit_points": _TERMINAL_FIT_POINTS,
            "gain_tolerance_db": _GAIN_TOLERANCE_DB,
            "sweep_change_rule": (
                "recommend true when above-range fraction times extension-probe "
                "success rate is >=20%; false when <=5%; otherwise uncertain"
            ),
        },
    }


_CSV_FIELDS = (
    "sample_id",
    "parameter_valid",
    "native_op_valid",
    "decorated_op_valid",
    "dc_preservation_valid",
    "ac_simulation_valid",
    "return_ratio_valid",
    "low_frequency_gain_available",
    "original_functional_status",
    "original_unity_crossing_count",
    "low_frequency_open_loop_gain_db",
    "gain_db_at_first_frequency",
    "gain_db_at_last_frequency",
    "gain_db_at_1hz",
    "gain_db_at_1ghz",
    "phase_deg_at_last_frequency",
    "high_frequency_gain_slope_db_per_decade",
    "unity_crossing_count",
    "descending_crossing_count",
    "ascending_crossing_count",
    "minimum_gain_db",
    "maximum_gain_db",
    "frequency_of_min_gain_hz",
    "frequency_of_max_gain_hz",
    "diagnostic_class",
    "estimated_ugf_from_terminal_slope_hz",
    "measurement_status",
    "failure_reasons",
    "extended_probe_run",
    "extended_crossing_found",
    "extended_ugf_hz",
    "extended_pm_deg",
)


def save_diagnostic_artifacts(
    runtime: Any,
    records: Sequence[Mapping[str, Any]],
    analysis: Mapping[str, Any],
    *,
    source_summary_path: Path,
    source_csv_path: Path,
    source_hashes_before: Mapping[str, str],
    output_root: str | Path = _DEFAULT_OUTPUT_ROOT,
) -> tuple[Path, Path, Path | None]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    stem = f"{runtime.circuit_id}_unity_crossing_diagnostic_{run_id}"
    csv_path = root / f"{stem}.csv"
    json_path = root / f"{stem}_summary.json"
    extension_path = root / f"{stem}_extension_probe.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for record in records:
            row = {name: record.get(name) for name in _CSV_FIELDS}
            row["failure_reasons"] = ";".join(record.get("failure_reasons") or [])
            writer.writerow(row)

    extension_results = list(analysis.get("extension_results") or [])
    written_extension: Path | None = None
    if extension_results:
        with extension_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(extension_results[0].keys())
            )
            writer.writeheader()
            writer.writerows(extension_results)
        written_extension = extension_path.resolve()

    source_hashes_after = {
        "summary_sha256": _file_sha256(source_summary_path),
        "csv_sha256": _file_sha256(source_csv_path),
    }
    payload = {
        "schema_version": "opamp_unity_crossing_diagnostic_v1",
        "run_id": run_id,
        "circuit_type": runtime.circuit_type,
        "circuit_id": runtime.circuit_id,
        "source_profile": {
            "summary": str(source_summary_path),
            "csv": str(source_csv_path),
            "hashes_before": dict(source_hashes_before),
            "hashes_after": source_hashes_after,
            "unchanged": dict(source_hashes_before) == source_hashes_after,
            "sample_ids_preserved": True,
            "sample_parameters_reused": True,
        },
        "production_ac_default_changed": False,
        "focused_profiling_run": False,
        "performance_target_selected": False,
        "included_in_d0": False,
        "included_in_dt": False,
        "included_in_retrieval": False,
        "included_in_llm_context": False,
        **dict(analysis),
        "artifacts": {
            "diagnostic_csv": str(csv_path.resolve()),
            "extension_probe_csv": (
                None if written_extension is None else str(written_extension)
            ),
        },
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return csv_path.resolve(), json_path.resolve(), written_extension


def _apply_extension_results(
    records: Sequence[dict[str, Any]],
    extension_results: Sequence[Mapping[str, Any]],
) -> None:
    by_id = {str(record["sample_id"]): record for record in records}
    for result in extension_results:
        record = by_id[str(result["sample_id"])]
        record["extended_probe_run"] = True
        for name in ("extended_crossing_found", "extended_ugf_hz", "extended_pm_deg"):
            record[name] = result.get(name)


def _print_summary(summary: Mapping[str, Any]) -> None:
    print("OpAmp Unity-Crossing Diagnostic")
    print(f"circuit_id: {summary['circuit_id']}")
    print(f"total_samples: {summary['total_samples']}")
    for stage in summary["funnel"]:
        print(f"{stage['stage']}: {stage['count']} ({stage['rate_of_total']:.2%})")
    for name in (
        "upstream_measurement_failure_count",
        "diagnosable_no_crossing_count",
        "crossing_above_sweep_range_count",
        "gain_never_above_unity_count",
        "irregular_or_no_descending_crossing_count",
        "gain_at_1ghz_above_0db_count",
        "gain_at_1ghz_below_or_equal_0db_count",
        "negative_terminal_slope_count",
        "extended_probe_count",
        "extended_crossing_found_count",
    ):
        print(f"{name}: {summary[name]}")
    print(f"sweep_range_assessment: {summary['sweep_range_assessment']}")
    print(
        "recommend_revisiting_ac_stop_frequency: "
        f"{summary['recommend_revisiting_ac_stop_frequency']}"
    )
    print(f"CSV: {summary['artifacts']['diagnostic_csv']}")
    print(f"JSON: {summary['artifacts']['summary_json']}")
    if summary["artifacts"].get("extension_probe_csv"):
        print(f"Extension CSV: {summary['artifacts']['extension_probe_csv']}")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Diagnose unity-crossing failures from an existing OpAmp profile"
    )
    parser.add_argument("--circuit-type", default="OpAmp")
    parser.add_argument("--circuit-id", required=True)
    parser.add_argument("--source-summary")
    parser.add_argument("--profile-dir", default=str(_DEFAULT_PROFILE_ROOT))
    parser.add_argument("--output-dir", default=str(_DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--max-extension-probes", type=int, default=10)
    args = parser.parse_args(argv)
    if args.circuit_type != "OpAmp":
        raise ValueError("Unity-crossing diagnostics currently require circuit_type=OpAmp")
    if not 0 <= args.max_extension_probes <= 10:
        raise ValueError("max-extension-probes must be between 0 and 10")

    runtime = build_active_learning_circuit_config(
        args.circuit_type,
        args.circuit_id,
        repository_root=_REPOSITORY_ROOT,
    )
    parameter_names = [parameter.name for parameter in runtime.runtime_parameters]
    summary_path = (
        Path(args.source_summary).resolve()
        if args.source_summary
        else find_latest_global_profile(args.circuit_id, profile_root=args.profile_dir)
    )
    source_summary, samples, source_csv_path = load_global_profile_samples(
        summary_path, parameter_names
    )
    if source_summary.get("circuit_type") != "OpAmp" or source_summary.get(
        "circuit_id"
    ) != args.circuit_id:
        raise ValueError("Source profile circuit identity does not match this run")
    source_hashes = {
        "summary_sha256": _file_sha256(summary_path),
        "csv_sha256": _file_sha256(source_csv_path),
    }

    evaluator = runtime.create_evaluator()
    records = []
    report_every = max(1, len(samples) // 10)
    for index, sample in enumerate(samples, start=1):
        records.append(evaluate_diagnostic_point(sample, evaluator))
        if index == len(samples) or index % report_every == 0:
            print(f"diagnostic replay progress: {index}/{len(samples)}", flush=True)

    selected = select_extension_candidates(
        records, maximum=args.max_extension_probes
    )
    extension_results: list[dict[str, Any]] = []
    if selected:
        extended_evaluator = runtime.create_evaluator(
            testbench_overrides={"ac": {"stop_hz": 1.0e10}}
        )
        params_by_id = {
            str(sample["sample_id"]): sample["params"] for sample in samples
        }
        extension_results = run_extension_probes(
            selected, params_by_id, extended_evaluator
        )
        _apply_extension_results(records, extension_results)

    analysis = analyze_diagnostics(records, extension_results)
    csv_path, json_path, extension_path = save_diagnostic_artifacts(
        runtime,
        records,
        analysis,
        source_summary_path=summary_path,
        source_csv_path=source_csv_path,
        source_hashes_before=source_hashes,
        output_root=args.output_dir,
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    payload["artifacts"]["summary_json"] = str(json_path)
    payload["artifacts"]["extension_probe_csv"] = (
        None if extension_path is None else str(extension_path)
    )
    _print_summary(payload)
    return payload


if __name__ == "__main__":
    main()
