"""OpAmp-focused profiling over local AutoConfig neighborhoods."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ActiveLearning.focused_profiling import _normalized_params, _point_key
from ActiveLearning.profiling import (
    _OPAMP_FAILURE_TAXONOMY,
    _OPAMP_METRICS,
    _candidate_threshold_support,
    _compact_opamp_point,
    _distribution,
    _evaluate_opamp_point,
    _maximize_pareto_records,
    _opamp_correlations,
    _opamp_failure_counts,
    _parameter_space,
    _unit_to_physical,
)
from ActiveLearning.profiling_diagnostics import (
    find_latest_global_profile,
    load_global_profile_samples,
)
from ActiveLearning.profiling_local_sampler import (
    SAMPLER_METADATA,
    SAMPLER_VERSION,
    sample_local_norm_bounded,
)


_ROOT = Path(__file__).resolve().parent
_DEFAULT_OUTPUT_ROOT = _ROOT / "results" / "focused_profiling"
_MIN_STATISTICAL_SAMPLES = 3


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float_cell(row: Mapping[str, Any], name: str) -> float | None:
    value = row.get(name)
    if value in (None, ""):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def load_opamp_focused_anchors(
    runtime: Any,
    source_summary: Mapping[str, Any],
    global_samples: Sequence[Mapping[str, Any]],
    *,
    anchor_ids: Sequence[str] | None = None,
    anchor_vectors: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Resolve nominal, saved-sample, or explicit-vector anchors independently of sampling."""

    space = _parameter_space(runtime)
    nominal_params = {
        parameter.name: float(parameter.nominal)
        for parameter in runtime.runtime_parameters
    }
    nominal_record = dict(source_summary.get("nominal_reference") or {})
    by_id = {str(sample["sample_id"]): sample for sample in global_samples}
    if anchor_ids is None and not anchor_vectors:
        eligible = [
            sample for sample in global_samples
            if str(sample.get("original", {}).get("functional_valid", "")).casefold() == "true"
            and all(_float_cell(sample["original"], name) is not None for name in _OPAMP_METRICS)
        ]
        if len(eligible) < 2:
            raise ValueError(
                "Automatic OpAmp focused anchors require two functional, finite-metric "
                "global samples; supply --anchor-ids nominal for a nominal-only run"
            )
        high_aol = min(
            eligible,
            key=lambda item: (-float(item["original"][_OPAMP_METRICS[0]]), str(item["sample_id"])),
        )
        first_z = np.asarray(list(_normalized_params(high_aol["params"], space).values()))
        ugf_candidates = [
            item for item in eligible
            if item["sample_id"] != high_aol["sample_id"]
            and np.linalg.norm(
                np.asarray(list(_normalized_params(item["params"], space).values())) - first_z
            ) > 1e-8
        ]
        if not ugf_candidates:
            raise ValueError("Global profile lacks a distinct second functional anchor")
        high_ugf = min(
            ugf_candidates,
            key=lambda item: (-float(item["original"][_OPAMP_METRICS[1]]), str(item["sample_id"])),
        )
        selected = [
            ("nominal", "nominal_reference"),
            ("high_aol", str(high_aol["sample_id"])),
            ("high_ugf", str(high_ugf["sample_id"])),
        ]
    else:
        selected = [
            ("nominal" if source_id in {"nominal", "nominal_reference"} else f"global_{source_id}",
             "nominal_reference" if source_id in {"nominal", "nominal_reference"} else source_id)
            for source_id in (anchor_ids or ())
        ]

    anchors = []
    for anchor_name, source_id in selected:
        if source_id == "nominal_reference":
            params = nominal_params
            metrics = {name: nominal_record.get(name) for name in _OPAMP_METRICS}
            source = "nominal"
        else:
            if source_id not in by_id:
                raise ValueError(f"Focused anchor missing from supplied global profile: {source_id}")
            sample = by_id[source_id]
            params = dict(sample["params"])
            metrics = {name: _float_cell(sample["original"], name) for name in _OPAMP_METRICS}
            source = "global_profile"
        anchors.append({
            "anchor_name": anchor_name,
            "anchor_id": source_id,
            "anchor_source": source,
            "anchor_source_sample_id": source_id,
            "anchor_parameter_vector": dict(params),
            "anchor_metrics": metrics,
            "params": params,
            "normalized_params": _normalized_params(params, space),
            **metrics,
        })
    for index, entry in enumerate(anchor_vectors):
        anchor_id = str(entry.get("anchor_id") or f"explicit_{index}")
        if "params" in entry:
            params = {name: float(entry["params"][name]) for name in (item["name"] for item in space)}
            computed_normalized = _normalized_params(params, space)
            if "normalized_params" in entry:
                if set(entry["normalized_params"]) != set(computed_normalized):
                    raise ValueError(f"{anchor_id}: normalized anchor parameter names do not match runtime")
                normalized = {
                    name: float(entry["normalized_params"][name])
                    for name in computed_normalized
                }
                if any(
                    not math.isfinite(value) or not 0.0 <= value <= 1.0
                    or not math.isclose(value, computed_normalized[name], rel_tol=0.0, abs_tol=1e-12)
                    for name, value in normalized.items()
                ):
                    raise ValueError(f"{anchor_id}: saved physical and normalized vectors disagree")
            else:
                normalized = computed_normalized
        elif "normalized_params" in entry:
            normalized = {name: float(entry["normalized_params"][name]) for name in (item["name"] for item in space)}
            if any(not 0.0 <= value <= 1.0 for value in normalized.values()):
                raise ValueError(f"{anchor_id}: normalized anchor is outside [0,1]")
            params = {
                parameter["name"]: _unit_to_physical(normalized[parameter["name"]], parameter)
                for parameter in space
            }
        else:
            raise ValueError(f"{anchor_id}: provide params or normalized_params")
        metrics = {name: entry.get("anchor_metrics", {}).get(name) for name in _OPAMP_METRICS}
        anchors.append({
            "anchor_name": anchor_id,
            "anchor_id": anchor_id,
            "anchor_source": "explicit_vector",
            "anchor_source_sample_id": None,
            "anchor_parameter_vector": dict(params),
            "anchor_metrics": metrics,
            "params": params,
            "normalized_params": normalized,
            **metrics,
        })
    if not anchors:
        raise ValueError("At least one focused anchor is required")
    if len({anchor["anchor_name"] for anchor in anchors}) != len(anchors):
        raise ValueError("Focused anchor names must be unique")
    return anchors


def _radius_label(radius: float) -> str:
    return "r" + format(float(radius), ".8g").replace(".", "p")


def _group_seed(base_seed: int, anchor_index: int, radius_index: int, radius_count: int) -> int:
    return int(base_seed) + anchor_index * radius_count + radius_index


def generate_opamp_focused_samples(
    runtime: Any,
    anchors: Sequence[Mapping[str, Any]],
    *,
    radii: Sequence[float],
    samples_per_group: int,
    seed: int = 42,
    existing_global_samples: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample V2 full-vector L2 neighborhoods around any valid OpAmp anchors."""

    if not anchors or not radii or samples_per_group < 1:
        raise ValueError("Anchors, radii, and a positive sample count are required")
    space = _parameter_space(runtime)
    names = [str(parameter["name"]) for parameter in space]
    dimension = len(space)
    seen = {
        _point_key(sample["normalized_params"], names)
        for sample in existing_global_samples
        if sample.get("normalized_params")
    }
    for anchor in anchors:
        seen.add(_point_key(anchor["normalized_params"], names))

    samples = []
    group_metadata = []
    duplicate_count = 0
    boundary_rejections = 0
    directional_contractions = 0
    fallback_reflections = 0
    for anchor_index, anchor in enumerate(anchors):
        center = np.asarray(
            [float(anchor["normalized_params"][name]) for name in names], dtype=float
        )
        for radius_index, radius in enumerate(radii):
            radius_value = float(radius)
            local_seed = _group_seed(seed, anchor_index, radius_index, len(radii))
            rng = np.random.default_rng(local_seed)
            accepted = 0
            considered = 0
            radius_name = _radius_label(radius_value)
            while accepted < samples_per_group:
                considered += 1
                if considered > max(1000, 10 * samples_per_group):
                    raise RuntimeError(
                        f"Unable to generate unique samples for {anchor['anchor_name']} "
                        f"radius={radius_value}"
                    )
                vectors, local_metadata = sample_local_norm_bounded(
                    center, radius_value, 1, rng, include_sample_details=True
                )
                normalized_vector = vectors[0]
                sample_detail = local_metadata["sample_details"][0]
                boundary_rejections += local_metadata["rejected_out_of_bounds"]
                directional_contractions += local_metadata["directional_contractions"]
                fallback_reflections += local_metadata["fallback_reflections"]
                normalized = {
                    name: float(value) for name, value in zip(names, normalized_vector)
                }
                key = _point_key(normalized, names)
                if key in seen:
                    duplicate_count += 1
                    continue
                seen.add(key)
                params = {
                    parameter["name"]: _unit_to_physical(
                        normalized[parameter["name"]], parameter
                    )
                    for parameter in space
                }
                sample_id = f"focused_{anchor['anchor_name']}_{radius_name}_{accepted:03d}"
                samples.append(
                    {
                        "sample_id": sample_id,
                        "anchor_name": str(anchor["anchor_name"]),
                        "anchor_id": str(anchor.get("anchor_id", anchor["anchor_name"])),
                        "anchor_source": str(anchor["anchor_source"]),
                        "anchor_source_sample_id": anchor.get("anchor_source_sample_id"),
                        "radius": radius_value,
                        "local_seed": local_seed,
                        "seed": local_seed,
                        "local_sample_index": accepted,
                        "distance_l2": float(np.linalg.norm(normalized_vector - center)),
                        "rho": float(sample_detail["rho"]),
                        "actual_normalized_l2_distance": float(
                            sample_detail["actual_normalized_l2_distance"]
                        ),
                        "boundary_fallback": bool(sample_detail["boundary_fallback"]),
                        "sampler_version": SAMPLER_VERSION,
                        "params": params,
                        "normalized_params": normalized,
                    }
                )
                accepted += 1
            if accepted != samples_per_group:
                raise RuntimeError(
                    f"Unable to generate {samples_per_group} unique samples for "
                    f"{anchor['anchor_name']} radius={radius_value}"
                )
            group_metadata.append(
                {
                    "anchor_name": anchor["anchor_name"],
                    "anchor_source_sample_id": anchor["anchor_source_sample_id"],
                    "radius": radius_value,
                    "seed": local_seed,
                    "requested": samples_per_group,
                    "candidates_considered": considered,
                    "radius_semantics": SAMPLER_METADATA["radius_semantics"],
                }
            )
    return samples, {
        **SAMPLER_METADATA,
        "sampler": "normalized_gaussian_uniform_radius",
        "base_seed": int(seed),
        "group_seeds": group_metadata,
        "generated_samples": len(samples),
        "duplicates_rejected": duplicate_count,
        "boundary_rejections": boundary_rejections,
        "directional_contractions": directional_contractions,
        "fallback_reflections": fallback_reflections,
        "dimension": dimension,
        "sampling_policy": SAMPLER_METADATA["radius_semantics"],
    }


def run_opamp_focused_profile(
    runtime: Any,
    samples: Sequence[Mapping[str, Any]],
    *,
    progress: Any | None = None,
) -> list[dict[str, Any]]:
    evaluator = runtime.create_evaluator()
    validator = runtime.create_functional_validator()
    records = []
    total = len(samples)
    for index, sample in enumerate(samples, start=1):
        record = _evaluate_opamp_point(sample, runtime, evaluator, validator)
        for name in (
            "anchor_name",
            "anchor_id",
            "anchor_source",
            "anchor_source_sample_id",
            "radius",
            "local_seed",
            "seed",
            "local_sample_index",
            "distance_l2",
            "rho",
            "actual_normalized_l2_distance",
            "boundary_fallback",
            "sampler_version",
        ):
            record[name] = sample[name]
        record["low_frequency_gain_available"] = (
            record.get("low_frequency_open_loop_gain_db") is not None
        )
        record["metrics_evaluable"] = bool(
            record.get("functional_valid") is True
            and all(record.get(name) is not None for name in _OPAMP_METRICS)
        )
        records.append(record)
        if progress is not None:
            progress(index, total)
    return records


def _functional_records(
    records: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    return [
        record
        for record in records
        if record.get("functional_valid") is True
        and all(record.get(name) is not None for name in _OPAMP_METRICS)
    ]


def _population_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    parameter_valid = sum(record.get("parameter_valid") is True for record in records)
    simulation_valid = sum(record.get("simulation_valid") is True for record in records)
    functional_valid = sum(record.get("functional_valid") is True for record in records)
    invalid = sum(record.get("functional_status") == "invalid" for record in records)
    not_evaluable = sum(
        record.get("functional_status") == "not_evaluable" for record in records
    )
    return {
        "requested": total,
        "parameter_valid": parameter_valid,
        "simulation_valid": simulation_valid,
        "functional_valid": functional_valid,
        "invalid": invalid,
        "not_evaluable": not_evaluable,
        "parameter_valid_rate": float(parameter_valid / total) if total else 0.0,
        "simulation_valid_rate": float(simulation_valid / total) if total else 0.0,
        "functional_valid_rate": float(functional_valid / total) if total else 0.0,
    }


def _metric_distributions(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    functional = _functional_records(records)
    if len(functional) < _MIN_STATISTICAL_SAMPLES:
        return {
            "sample_count": len(functional),
            "status": "insufficient_functional_valid_samples",
            **{name: None for name in _OPAMP_METRICS},
        }
    return {
        "sample_count": len(functional),
        "status": "available",
        **{
            name: _distribution([float(record[name]) for record in functional])
            for name in _OPAMP_METRICS
        },
    }


def _correlations(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    functional = _functional_records(records)
    if len(functional) < _MIN_STATISTICAL_SAMPLES:
        return {
            "sample_count": len(functional),
            "status": "insufficient_functional_valid_samples",
            "pairs": None,
        }
    return {
        "sample_count": len(functional),
        "status": "available",
        "pairs": _opamp_correlations(functional),
    }


def _pareto_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    functional = _functional_records(records)
    pareto = (
        _maximize_pareto_records(functional, _OPAMP_METRICS) if functional else []
    )
    return {
        "functional_valid_population": len(functional),
        "pareto_point_count": len(pareto),
        "points": [
            _compact_opamp_point(record, include_params=True) for record in pareto
        ],
        "objectives": [f"maximize {name}" for name in _OPAMP_METRICS],
    }


def _improvements_over_anchor(
    records: Sequence[Mapping[str, Any]],
    anchor: Mapping[str, Any],
) -> dict[str, int] | None:
    if any(anchor.get(name) is None for name in _OPAMP_METRICS):
        return None
    functional = _functional_records(records)
    better = {
        name: [
            float(record[name]) > float(anchor[name]) for record in functional
        ]
        for name in _OPAMP_METRICS
    }
    return {
        "functional_valid_population": len(functional),
        "aol": sum(better[_OPAMP_METRICS[0]]),
        "ugf": sum(better[_OPAMP_METRICS[1]]),
        "pm": sum(better[_OPAMP_METRICS[2]]),
        "aol_and_ugf": sum(
            first and second
            for first, second in zip(
                better[_OPAMP_METRICS[0]], better[_OPAMP_METRICS[1]]
            )
        ),
        "aol_and_pm": sum(
            first and second
            for first, second in zip(
                better[_OPAMP_METRICS[0]], better[_OPAMP_METRICS[2]]
            )
        ),
        "ugf_and_pm": sum(
            first and second
            for first, second in zip(
                better[_OPAMP_METRICS[1]], better[_OPAMP_METRICS[2]]
            )
        ),
        "all_three": sum(
            first and second and third
            for first, second, third in zip(
                better[_OPAMP_METRICS[0]],
                better[_OPAMP_METRICS[1]],
                better[_OPAMP_METRICS[2]],
            )
        ),
    }


def _nominal_comparison(
    records: Sequence[Mapping[str, Any]],
    nominal: Mapping[str, Any],
) -> dict[str, int]:
    functional = _functional_records(records)
    matches = {
        name: [
            float(record[name]) >= float(nominal[name]) for record in functional
        ]
        for name in _OPAMP_METRICS
    }
    return {
        "functional_valid_population": len(functional),
        "aol_ge_nominal": sum(matches[_OPAMP_METRICS[0]]),
        "ugf_ge_nominal": sum(matches[_OPAMP_METRICS[1]]),
        "pm_ge_nominal": sum(matches[_OPAMP_METRICS[2]]),
        "all_three_ge_nominal": sum(
            first and second and third
            for first, second, third in zip(
                matches[_OPAMP_METRICS[0]],
                matches[_OPAMP_METRICS[1]],
                matches[_OPAMP_METRICS[2]],
            )
        ),
    }


def _radius_effect(
    per_group: Sequence[Mapping[str, Any]],
    anchor_name: str,
) -> dict[str, Any]:
    groups = {
        float(item["radius"]): item
        for item in per_group
        if item["anchor_name"] == anchor_name
    }
    return {
        "anchor_name": anchor_name,
        "by_radius": [
            {
                "radius": radius,
                "functional_valid_rate": item["counts"]["functional_valid_rate"],
                "simulation_invalid_count": (
                    item["counts"]["requested"] - item["counts"]["simulation_valid"]
                ),
                "performance_span": {
                    metric: (
                        None if item["metric_distributions"].get(metric) is None
                        else float(item["metric_distributions"][metric]["max"] - item["metric_distributions"][metric]["min"])
                    )
                    for metric in _OPAMP_METRICS
                },
            }
            for radius, item in sorted(groups.items())
        ],
    }


def _region_comparison(
    anchor_name: str,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    counts = _population_counts(records)
    distributions = _metric_distributions(records)
    result = {"anchor_name": anchor_name, **counts}
    for short, metric in zip(("aol", "ugf", "pm"), _OPAMP_METRICS):
        distribution = distributions.get(metric)
        result[f"median_{short}"] = None if distribution is None else distribution["p50"]
        result[f"p75_{short}"] = None if distribution is None else distribution["p75"]
        result[f"p90_{short}"] = None if distribution is None else distribution["p90"]
    return result


def analyze_opamp_focused_profile(
    records: Sequence[Mapping[str, Any]],
    anchors: Sequence[Mapping[str, Any]],
    source_summary: Mapping[str, Any],
    *,
    wall_time_seconds: float,
) -> dict[str, Any]:
    if not records:
        raise ValueError("Focused profile requires at least one record")
    anchor_by_name = {str(anchor["anchor_name"]): anchor for anchor in anchors}
    radii = sorted({float(record["radius"]) for record in records})
    per_group = []
    for anchor_name in anchor_by_name:
        for radius in radii:
            population = [
                record
                for record in records
                if record["anchor_name"] == anchor_name
                and math.isclose(float(record["radius"]), radius)
            ]
            per_group.append(
                {
                    "anchor_name": anchor_name,
                    "anchor_source_sample_id": anchor_by_name[anchor_name][
                        "anchor_source_sample_id"
                    ],
                    "radius": radius,
                    "counts": _population_counts(population),
                    "failure_reason_counts": _opamp_failure_counts(population),
                    "metric_distributions": _metric_distributions(population),
                }
            )

    per_anchor = []
    anchor_populations: dict[str, list[Mapping[str, Any]]] = {}
    for anchor_name in anchor_by_name:
        population = [
            record for record in records if record["anchor_name"] == anchor_name
        ]
        anchor_populations[anchor_name] = population
        per_anchor.append(
            {
                "anchor_name": anchor_name,
                "anchor_source_sample_id": anchor_by_name[anchor_name][
                    "anchor_source_sample_id"
                ],
                "counts": _population_counts(population),
                "failure_reason_counts": _opamp_failure_counts(population),
                "metric_distributions": _metric_distributions(population),
                "correlations": _correlations(population),
                "pareto": _pareto_summary(population),
                "improvements_over_anchor": _improvements_over_anchor(
                    population, anchor_by_name[anchor_name]
                ),
            }
        )

    all_functional = _functional_records(records)
    overall_counts = _population_counts(records)
    overall_correlations = _correlations(records)
    global_rate = float(source_summary["functional_valid_rate"])
    focused_rate = float(overall_counts["functional_valid_rate"])
    regions_with_valid = sum(
        item["counts"]["functional_valid"] > 0 for item in per_anchor
    )
    if focused_rate >= 0.20 and focused_rate >= 3.0 * global_rate:
        density_assessment = "strongly_locally_clustered"
    elif focused_rate >= 2.0 * global_rate:
        density_assessment = "locally_clustered"
    else:
        density_assessment = "not_clearly_locally_clustered"

    pairs = overall_correlations.get("pairs") or {}
    aol_pm = pairs.get("aol_vs_pm") or {}
    rho = aol_pm.get("spearman_correlation")
    if len(all_functional) < 10 or rho is None:
        global_tradeoff_reassessment = "insufficient_focused_data"
    elif float(rho) <= -0.70:
        global_tradeoff_reassessment = "supported_by_focused_evidence"
    elif float(rho) <= -0.40:
        global_tradeoff_reassessment = "partially_supported"
    else:
        global_tradeoff_reassessment = "not_supported"

    support = _candidate_threshold_support(all_functional)
    maximum_support = max(
        (int(item["joint_support_count"]) for item in support), default=0
    )
    aol_pm_tradeoff_present = rho is not None and float(rho) <= -0.40
    if len(all_functional) >= 50 and maximum_support >= 10:
        task_structure = "strongly_supported"
    elif len(all_functional) >= 20 and (
        maximum_support >= 3 or aol_pm_tradeoff_present
    ):
        task_structure = "plausible"
    elif len(all_functional) >= 10:
        task_structure = "uncertain"
    else:
        task_structure = "poorly_supported"
    if focused_rate >= 2.0 * global_rate and regions_with_valid >= 2:
        d0_evidence = "supported"
    elif regions_with_valid >= 1:
        d0_evidence = "partially_supported"
    else:
        d0_evidence = "not_supported"

    return {
        "profiling_mode": "focused",
        "total_requested": len(records),
        "global_reference": {
            "functional_valid_rate": global_rate,
            "functional_valid_count": source_summary["functional_valid_count"],
            "requested_samples": source_summary["requested_samples"],
            "nominal_metrics": {
                name: source_summary["nominal_reference"][name]
                for name in _OPAMP_METRICS
            },
            "distribution_kept_separate": True,
        },
        "overall_counts": overall_counts,
        "per_group_counts": per_group,
        "per_anchor_counts": per_anchor,
        "failure_taxonomy_all_focused": _opamp_failure_counts(records),
        "metric_distributions": {
            "all_focused": _metric_distributions(records),
            "per_anchor": {
                name: _metric_distributions(population)
                for name, population in anchor_populations.items()
            },
        },
        "correlations": {
            "all_focused": overall_correlations,
            "per_anchor": {
                name: _correlations(population)
                for name, population in anchor_populations.items()
            },
        },
        "global_aol_pm_tradeoff_reassessment": global_tradeoff_reassessment,
        "pareto": {
            "all_focused": _pareto_summary(records),
            "per_anchor": {
                name: _pareto_summary(population)
                for name, population in anchor_populations.items()
            },
        },
        "nominal_comparison": (
            _nominal_comparison(records, source_summary["nominal_reference"])
            if all(source_summary["nominal_reference"].get(name) is not None for name in _OPAMP_METRICS)
            else None
        ),
        "improvements_over_anchors": {
            item["anchor_name"]: item["improvements_over_anchor"]
            for item in per_anchor
        },
        "candidate_threshold_support": support,
        "candidate_threshold_note": (
            "Focused empirical quantiles only; no final performance target selected."
        ),
        "region_comparison": [
            _region_comparison(name, population)
            for name, population in anchor_populations.items()
        ],
        "radius_effect": [
            _radius_effect(per_group, anchor_name)
            for anchor_name in anchor_by_name
        ],
        "local_density_assessment": density_assessment,
        "local_density_rule": (
            "strong: focused>=20% and >=3x global; clustered: >=2x global; otherwise not clear"
        ),
        "future_task_structure_evidence": task_structure,
        "future_task_structure_considered": (
            "Aol lower-bound + PM lower-bound + UGF speed objective/target; no numerical thresholds assigned"
        ),
        "d0_strategy_evidence": d0_evidence,
        "d0_strategy_considered": "nominal + local samples + global samples",
        "total_wall_time_seconds": float(wall_time_seconds),
        "average_seconds_per_focused_sample": float(wall_time_seconds / len(records)),
        "performance_target_selected": False,
    }


_CSV_BASE_FIELDS = (
    "sample_id",
    "anchor_name",
    "anchor_id",
    "anchor_source",
    "anchor_source_sample_id",
    "radius",
    "local_seed",
    "seed",
    "local_sample_index",
    "distance_l2",
    "rho",
    "actual_normalized_l2_distance",
    "boundary_fallback",
    "sampler_version",
    "parameter_valid",
    "simulation_valid",
    "functional_valid",
    "functional_status",
    "metrics_evaluable",
    *_OPAMP_METRICS,
    "failure_reasons",
    "native_op_valid",
    "operating_region_valid",
    "polarity_status",
    "feedback_testbench_valid",
    "decorated_op_valid",
    "dc_preservation_valid",
    "ac_simulation_valid",
    "return_ratio_valid",
    "low_frequency_gain_available",
    "unity_crossing_available",
    "phase_margin_available",
    "unity_crossing_count",
    "output_voltage",
    "rail_margin_low",
    "rail_margin_high",
    "feedback_dc_offset_v",
    "max_dc_voltage_difference",
    "low_frequency_plateau_spread_db",
    "measurement_status",
    "evaluation_wall_time_seconds",
)


def save_opamp_focused_artifacts(
    runtime: Any,
    records: Sequence[Mapping[str, Any]],
    analysis: Mapping[str, Any],
    *,
    anchors: Sequence[Mapping[str, Any]],
    radii: Sequence[float],
    samples_per_group: int,
    generation: Mapping[str, Any],
    source_summary: Mapping[str, Any],
    source_summary_path: Path,
    source_csv_path: Path,
    source_hashes_before: Mapping[str, str],
    output_root: str | Path = _DEFAULT_OUTPUT_ROOT,
    diagnostic_only: bool = False,
) -> tuple[Path, Path]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    stem = f"{runtime.circuit_id}_opamp_focused_{run_id}"
    csv_path = root / f"{stem}.csv"
    json_path = root / f"{stem}_summary.json"
    names = [parameter.name for parameter in runtime.runtime_parameters]
    fields = [
        *_CSV_BASE_FIELDS,
        *(f"param_{name}" for name in names),
        *(f"normalized_{name}" for name in names),
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {name: record.get(name) for name in fields}
            row["failure_reasons"] = ";".join(record.get("failure_reasons") or [])
            for name in names:
                row[f"param_{name}"] = record["params"][name]
                row[f"normalized_{name}"] = record["normalized_params"][name]
            writer.writerow(row)

    source_hashes_after = {
        "summary_sha256": _file_sha256(source_summary_path),
        "csv_sha256": _file_sha256(source_csv_path),
    }
    payload = {
        "schema_version": "opamp_focused_profiling_v2",
        "run_id": run_id,
        "circuit_id": runtime.circuit_id,
        "circuit_type": runtime.circuit_type,
        "parameter_dimension": len(runtime.runtime_parameters),
        **SAMPLER_METADATA,
        "dimension": len(runtime.runtime_parameters),
        "seed": int(generation.get("base_seed", 0)),
        "profiling_mode": "focused",
        "anchors": [dict(anchor) for anchor in anchors],
        "radii": [float(radius) for radius in radii],
        "samples_per_group": int(samples_per_group),
        "generation": dict(generation),
        "testbench_contract": dict(runtime.testbench_config),
        "source_global_profile": {
            "run_id": source_summary.get("run_id"),
            "summary": str(source_summary_path),
            "csv": str(source_csv_path),
            "hashes_before": dict(source_hashes_before),
            "hashes_after": source_hashes_after,
            "unchanged": dict(source_hashes_before) == source_hashes_after,
            "distributions_merged": False,
        },
        "included_in_d0": False,
        "included_in_dt": False,
        "included_in_retrieval": False,
        "included_in_llm_context": False,
        "performance_target_selected": False,
        **dict(analysis),
        "diagnostic_only": bool(diagnostic_only),
        "artifacts": {"csv": str(csv_path.resolve())},
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return csv_path.resolve(), json_path.resolve()


def _print_summary(summary: Mapping[str, Any], csv_path: Path, json_path: Path) -> None:
    print("OpAmp Focused Profiling")
    print(f"circuit_id: {summary['circuit_id']}")
    print(f"focused_samples: {summary['total_requested']}")
    print(
        "generation: "
        f"duplicates_rejected={summary['generation']['duplicates_rejected']}, "
        f"boundary_rejections={summary['generation']['boundary_rejections']}, "
        f"directional_contractions={summary['generation']['directional_contractions']}"
    )
    for group in summary["per_group_counts"]:
        counts = group["counts"]
        print(
            f"{group['anchor_name']} r={group['radius']:.4g}: "
            f"simulation={counts['simulation_valid']}/{counts['requested']}, "
            f"functional={counts['functional_valid']}/{counts['requested']} "
            f"({counts['functional_valid_rate']:.2%}), "
            f"invalid={counts['invalid']}, not_evaluable={counts['not_evaluable']}"
        )
    print(
        "all focused functional-valid: "
        f"{summary['overall_counts']['functional_valid']}/"
        f"{summary['overall_counts']['requested']} "
        f"({summary['overall_counts']['functional_valid_rate']:.2%})"
    )
    print(
        "global functional-valid rate: "
        f"{summary['global_reference']['functional_valid_rate']:.2%}"
    )
    print(f"local_density_assessment: {summary['local_density_assessment']}")
    print(
        "global_aol_pm_tradeoff_reassessment: "
        f"{summary['global_aol_pm_tradeoff_reassessment']}"
    )
    print(f"future_task_structure_evidence: {summary['future_task_structure_evidence']}")
    print(f"d0_strategy_evidence: {summary['d0_strategy_evidence']}")
    print(f"wall_time_seconds: {summary['total_wall_time_seconds']:.6f}")
    print("No final performance target was selected.")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


def run_opamp_focused_cli(runtime: Any, args: Any) -> dict[str, Any]:
    if not args.radii or any(not 0.0 < float(radius) <= 1.0 for radius in args.radii):
        raise ValueError("V2 radii must be maximum full-vector L2 distances in (0,1]")
    if int(args.samples_per_region) < 1:
        raise ValueError("samples-per-region must be positive")
    space = _parameter_space(runtime)
    names = [str(parameter["name"]) for parameter in space]
    source_summary_path = (
        Path(args.source_summary).resolve()
        if getattr(args, "source_summary", None)
        else find_latest_global_profile(
            runtime.circuit_id, profile_root=args.global_profile_dir
        )
    )
    source_summary, global_samples, source_csv_path = load_global_profile_samples(
        source_summary_path, names
    )
    if source_summary.get("circuit_type") != "OpAmp" or source_summary.get(
        "circuit_id"
    ) != runtime.circuit_id:
        raise ValueError("Global profile identity does not match OpAmp focused run")
    source_hashes = {
        "summary_sha256": _file_sha256(source_summary_path),
        "csv_sha256": _file_sha256(source_csv_path),
    }
    for sample in global_samples:
        sample["normalized_params"] = _normalized_params(sample["params"], space)
    anchor_vectors = ()
    if getattr(args, "anchor_json", None):
        anchor_payload = json.loads(Path(args.anchor_json).read_text(encoding="utf-8"))
        anchor_vectors = (
            anchor_payload.get("anchors", ())
            if isinstance(anchor_payload, Mapping)
            else anchor_payload
        )
        if not isinstance(anchor_vectors, list):
            raise ValueError("--anchor-json must contain an anchor list")
    anchors = load_opamp_focused_anchors(
        runtime, source_summary, global_samples,
        anchor_ids=getattr(args, "anchor_ids", None),
        anchor_vectors=anchor_vectors,
    )
    samples, generation = generate_opamp_focused_samples(
        runtime,
        anchors,
        radii=args.radii,
        samples_per_group=args.samples_per_region,
        seed=args.seed,
        existing_global_samples=global_samples,
    )
    expected = len(anchors) * len(args.radii) * args.samples_per_region
    if len(samples) != expected:
        raise RuntimeError(f"Expected {expected} new focused samples, got {len(samples)}")
    report_every = max(1, len(samples) // 10)

    def progress(completed: int, total: int) -> None:
        if completed == total or completed % report_every == 0:
            print(f"focused profiling progress: {completed}/{total}", flush=True)

    started = perf_counter()
    records = run_opamp_focused_profile(runtime, samples, progress=progress)
    wall_time = perf_counter() - started
    analysis = analyze_opamp_focused_profile(
        records,
        anchors,
        source_summary,
        wall_time_seconds=wall_time,
    )
    csv_path, json_path = save_opamp_focused_artifacts(
        runtime,
        records,
        analysis,
        anchors=anchors,
        radii=args.radii,
        samples_per_group=args.samples_per_region,
        generation=generation,
        source_summary=source_summary,
        source_summary_path=source_summary_path,
        source_csv_path=source_csv_path,
        source_hashes_before=source_hashes,
        output_root=args.output_dir,
        diagnostic_only=bool(getattr(args, "diagnostic_only", False)),
    )
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    _print_summary(summary, csv_path, json_path)
    return summary


__all__ = [
    "analyze_opamp_focused_profile",
    "generate_opamp_focused_samples",
    "load_opamp_focused_anchors",
    "run_opamp_focused_cli",
    "run_opamp_focused_profile",
    "save_opamp_focused_artifacts",
]
