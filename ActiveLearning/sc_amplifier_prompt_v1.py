"""Compact, target-aware SCAmplifier prompt rendering."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence


VERSION = "sc_amplifier_compact_v1"
_ROOT = Path(__file__).resolve().parent
_TEMPLATES = {
    "inverse_design": _ROOT / "inverse_design/prompts/circuit_types/sc_amplifier_compact_v1.txt",
    "performance_prediction": _ROOT / "performance_prediction/prompts/sc_amplifier_compact_v1.txt",
}


def template_hash(stage: str) -> str:
    return hashlib.sha256(_TEMPLATES[stage].read_bytes()).hexdigest()


def _validate_identity(circuit_info: Mapping[str, Any], stage: str) -> None:
    if (circuit_info.get("circuit_type") != "SCAmplifier"
            or circuit_info.get("circuit_id") != "circuit_0269"
            or circuit_info.get("prompt_version") != VERSION
            or circuit_info.get(f"{stage}_template_sha256") != template_hash(stage)):
        raise ValueError(f"SCAmplifier Compact V1 {stage} identity mismatch")


def _public_info(circuit_info: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(value)
        for key, value in circuit_info.items()
        if key not in {
            "inverse_design_template_sha256",
            "performance_prediction_template_sha256",
        }
    }


def _render(stage: str, sections: Mapping[str, Any],
            circuit_info: Mapping[str, Any]) -> str:
    _validate_identity(circuit_info, stage)
    prompt = _TEMPLATES[stage].read_text(encoding="utf-8")
    for key, value in sections.items():
        token = "{" + key + "}"
        if token not in prompt:
            raise ValueError(f"SCAmplifier prompt template missing {token}")
        prompt = prompt.replace(token, json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ))
    return prompt.rstrip() + "\n"


def _gain_target(circuit_info: Mapping[str, Any]) -> float:
    value = circuit_info.get("gain_target")
    if (not isinstance(value, Real) or isinstance(value, bool)
            or not math.isfinite(float(value)) or float(value) == 0.0):
        raise ValueError("SCAmplifier prompt requires a finite nonzero signed gain_target")
    return float(value)


def records_for_gain_target(records: Sequence[Mapping[str, Any]],
                            circuit_info: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Copy records and recompute target-dependent labels from signed measurements."""
    target = _gain_target(circuit_info)
    prepared = []
    for source in records:
        record = deepcopy(dict(source))
        metrics = record.get("metrics")
        if isinstance(metrics, Mapping):
            metrics = dict(metrics)
            signed = metrics.get("sampled_gain_signed")
            metrics["gain_error"] = (
                abs(float(signed) - target) / abs(target)
                if isinstance(signed, Real) and not isinstance(signed, bool)
                and math.isfinite(float(signed)) else None
            )
            record["metrics"] = metrics
        prepared.append(record)
    return prepared


def relabel_records_for_experiment(
    records: Sequence[Mapping[str, Any]],
    circuit_info: Mapping[str, Any],
    target_specs: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return an experiment-local D0 view with no stale target labels.

    The immutable D0 stores the measured signed gain and headroom.  ``gain_error``
    and ``meets_spec`` are target-dependent labels, so an AL experiment using a
    different signed-gain target must derive both again before initial stopping,
    retrieval, or acquisition sees the records.
    """
    if target_specs != {
        "gain_error": {"operator": "<=", "value": 0.05},
        "output_headroom_v": {"operator": ">=", "value": 0.20},
    }:
        raise ValueError("SCAmplifier relabeling requires the reviewed gain/headroom spec")
    prepared = records_for_gain_target(records, circuit_info)
    for source, record in zip(records, prepared, strict=True):
        metrics = record.get("metrics") or {}
        status = record.get("status")
        if not isinstance(status, dict):
            raise ValueError("SCAmplifier D0 record lacks structured validity status")
        gates = all(status.get(name) is True for name in (
            "parameter_valid", "simulation_valid", "measurement_valid", "functional_valid",
        ))
        gain_error = metrics.get("gain_error")
        headroom = metrics.get("output_headroom_v")
        numerical = (
            isinstance(gain_error, Real) and not isinstance(gain_error, bool)
            and math.isfinite(float(gain_error)) and float(gain_error) <= 0.05
            and isinstance(headroom, Real) and not isinstance(headroom, bool)
            and math.isfinite(float(headroom)) and float(headroom) >= 0.20
        )
        original_status = source.get("status") or {}
        record["target_relabeling"] = {
            "prompt_version": VERSION,
            "signed_gain_target": _gain_target(circuit_info),
            "source_sample_id": source.get("sample_id"),
            "original_gain_error": (source.get("metrics") or {}).get("gain_error"),
            "original_meets_spec": original_status.get("meets_spec"),
        }
        status["meets_spec"] = bool(gates and numerical)
        if "meets_spec" in record:
            record["meets_spec"] = status["meets_spec"]
    return prepared


def parameter_definitions(parameter_template: Mapping[str, Any]) -> dict[str, Any]:
    variables = list(parameter_template["optimization_space"]["variables"])
    definitions = {item["name"]: item for item in parameter_template["parameters"]}
    if len(variables) != 20 or set(variables) != set(definitions):
        raise ValueError("SCAmplifier Compact V1 requires exactly its 20 runtime parameters")
    result = {}
    for name in variables:
        item = definitions[name]
        bounds = item["admissible_range"]
        if bounds.get("scale") != "log":
            raise ValueError("SCAmplifier Compact V1 requires logarithmic parameter domains")
        result[name] = {
            "unit": item.get("unit"),
            "nominal": item["nominal_value"],
            "lower": bounds["lower"],
            "upper": bounds["upper"],
            "scale": "log",
        }
    return result


def build_inverse_prompt(inverse_input: Mapping[str, Any],
                         circuit_info: Mapping[str, Any],
                         parameter_template: Mapping[str, Any]) -> str:
    sections = {
        "circuit_info": _public_info(circuit_info),
        "parameter_definitions": parameter_definitions(parameter_template),
        "target_specs": inverse_input["target_specs"],
        "best_known_anchor": inverse_input["best_known_anchor"],
        "context_samples": inverse_input["context_samples"],
    }
    return _render("inverse_design", sections, circuit_info)


def _ratio_vector(params: Mapping[str, Any], order: Sequence[str],
                  baseline: Mapping[str, float]) -> list[float]:
    values = []
    if set(params) != set(order):
        raise ValueError("SCAmplifier prompt parameter vector is incomplete")
    for name in order:
        value = float(params[name])
        if not math.isfinite(value) or value <= 0 or baseline[name] <= 0:
            raise ValueError("SCAmplifier log-domain prompt parameters must be positive finite")
        values.append(value / baseline[name])
    return values


def build_prediction_prompt(circuit_info: Mapping[str, Any],
                            performance_definitions: Mapping[str, Any],
                            prediction_cases: Sequence[Mapping[str, Any]],
                            retrieval_diagnostics: Mapping[str, Any],
                            records: Sequence[Mapping[str, Any]],
                            parameter_template: Mapping[str, Any]) -> str:
    _validate_identity(circuit_info, "performance_prediction")
    if (list(performance_definitions) != ["gain_error"]
            or performance_definitions["gain_error"].get("direction") != "minimize"):
        raise ValueError("SCAmplifier Compact V1 predicts minimized gain_error only")
    definitions = parameter_definitions(parameter_template)
    order = list(definitions)
    baseline = {name: float(definitions[name]["nominal"]) for name in order}
    indexed = {
        row.get("sample_id", row.get("candidate_id")): row
        for row in records
    }
    historical_pool = []
    pool_ids = {}
    compact_cases = []
    for case in prediction_cases:
        candidate_id = case["candidate_id"]
        candidate_ratios = _ratio_vector(case["params"], order, baseline)
        links = []
        for item in retrieval_diagnostics[candidate_id]:
            sample_id = item["sample_id"]
            if sample_id not in indexed:
                raise ValueError("SCAmplifier prediction neighbor is absent from history")
            record = indexed[sample_id]
            if sample_id not in pool_ids:
                pool_id = f"h{len(historical_pool) + 1:03d}"
                pool_ids[sample_id] = pool_id
                historical_pool.append({
                    "id": pool_id,
                    "sample_id": sample_id,
                    "ratio_to_nominal": _ratio_vector(record["params"], order, baseline),
                    "measured": {
                        key: record["metrics"].get(key)
                        for key in ("sampled_gain_signed", "gain_error", "output_headroom_v")
                    },
                    "functional_valid": (record.get("status") or {}).get("functional_valid"),
                    "failure_reasons": list(record.get("failure_reasons") or []),
                })
            history_ratios = _ratio_vector(record["params"], order, baseline)
            links.append({
                "id": pool_ids[sample_id],
                "distance": item["distance"],
                "log10_candidate_over_neighbor": [
                    math.log10(candidate / history)
                    for candidate, history in zip(candidate_ratios, history_ratios, strict=True)
                ],
            })
        compact_cases.append({
            "candidate_id": candidate_id,
            "ratio_to_nominal": candidate_ratios,
            "neighbors": links,
        })
    sections = {
        "circuit_info": _public_info(circuit_info),
        "parameter_order": order,
        "parameter_baseline": baseline,
        "parameter_definitions": definitions,
        "performance_definitions": performance_definitions,
        "historical_pool": historical_pool,
        "prediction_cases": compact_cases,
    }
    return _render("performance_prediction", sections, circuit_info)
