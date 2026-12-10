"""Orchestrate local-context LLM performance prediction."""

import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np

from ActiveLearning.common import parameter_to_similarity_vector, retrieve_top_k
from ActiveLearning.inverse_design.llm_client import call_inverse_design_llm


__all__ = ["predict_candidate_performance"]

_PROMPT_DIR = Path(__file__).parent / "prompts"
_GENERIC_PROMPT_PATH = _PROMPT_DIR / "generic_performance_prediction_v1.txt"
_COMPACT_OPAMP_PROMPT_PATH = _PROMPT_DIR / "opamp_compact_v2.txt"
_COMPACT_PA_PROMPT_PATH = _PROMPT_DIR / "pa_compact_v2.txt"
_COMPACT_SAMPLE_HOLD_PROMPT_PATH = _PROMPT_DIR / "sample_hold_compact_v1.txt"
_CIRCUIT_TEMPLATE_FILES = {
    "currentmirror": "current_mirror_v1.txt",
    "opamp": "opamp_v1.txt",
    "comparator": "comparator_static_v1.txt",
    "filter": "filter_lpf_v1.txt",
    "scfilter": "sc_filter_two_point_v2.txt",
    "voltagereference": "voltage_reference_v1.txt",
    "ldo": "ldo_v1.txt",
    "samplehold": "sample_hold_v1.txt",
    "pa": "pa_v1.txt",
    "scintegrator": "sc_integrator_v1.txt",
    "oscillator": "oscillator_ring_v1.txt",
}
_MAX_ROUND_ATTEMPTS = 3


class PredictionValidationError(ValueError):
    """Rejected structured Oscillator prediction with a stable category."""

    def __init__(self, category, message):
        super().__init__(message)
        self.category = category


def _extract_performance_definitions(performance_template):
    body = performance_template["performance_template"]
    keys = ("name", "unit", "direction", "frequency_hz", "description", "calculation")
    return {
        name: {
            key: body["metrics"][name].get(key)
            for key in keys
            if body["metrics"][name].get(key) is not None
        }
        for name in body["active_metrics"]
    }


def _filter_usable_records(records, metric_names, *, require_functional_valid=False):
    usable = []
    for record in records:
        status = record["status"]
        metrics = record["metrics"]
        if not (status["parameter_valid"] and status["simulation_valid"]):
            continue
        if require_functional_valid and status.get("functional_valid") is not True:
            continue
        if ("measurement_valid" in status and status["measurement_valid"] is not True):
            continue
        if not all(
            name in metrics
            and isinstance(metrics[name], Real)
            and not isinstance(metrics[name], bool)
            and np.isfinite(metrics[name])
            for name in metric_names
        ):
            continue
        usable.append(record)
    return usable


def _build_neighbor_comparison(candidate_params, historical_params):
    """Describe one historical point relative to the new candidate."""
    comparison = {}
    for name, candidate_value in candidate_params.items():
        historical_value = historical_params[name]
        if (
            isinstance(candidate_value, Real)
            and not isinstance(candidate_value, bool)
            and isinstance(historical_value, Real)
            and not isinstance(historical_value, bool)
        ):
            candidate_numeric = float(candidate_value)
            historical_numeric = float(historical_value)
            values = {
                "candidate_value": candidate_numeric,
                "historical_value": historical_numeric,
                "absolute_delta": candidate_numeric - historical_numeric,
            }
            if (
                candidate_numeric != 0.0
                and historical_numeric != 0.0
                and np.signbit(candidate_numeric) == np.signbit(historical_numeric)
            ):
                if candidate_numeric < 0.0:
                    values["magnitude_ratio"] = (
                        abs(candidate_numeric) / abs(historical_numeric)
                    )
                else:
                    values["relative_ratio"] = (
                        candidate_numeric / historical_numeric
                    )
            comparison[name] = values
        else:
            comparison[name] = {
                "candidate_value": candidate_value,
                "historical_value": historical_value,
                "same": candidate_value == historical_value,
            }
    return comparison


def _build_prediction_cases(
    candidates,
    usable_records,
    metric_names,
    parameter_order,
    retrieval_k,
    *,
    parameter_template=None,
    historical_metric_names=None,
    return_diagnostics=False,
):
    context_metric_names = metric_names if historical_metric_names is None else historical_metric_names
    if parameter_template is None:
        historical_vectors = [
            [record["normalized_params"][name] for name in parameter_order]
            for record in usable_records
        ]
        similarity_space = "linear_normalized"
    else:
        historical_vectors = [
            parameter_to_similarity_vector(
                record["params"],
                parameter_template,
                normalized_params=record.get("normalized_params"),
            )
            for record in usable_records
        ]
        similarity_space = "log_aware"
    cases = []
    diagnostics = {}
    for candidate in candidates:
        if parameter_template is None:
            query = [candidate["normalized_params"][name] for name in parameter_order]
        else:
            query = parameter_to_similarity_vector(
                candidate["params"],
                parameter_template,
                normalized_params=candidate.get("normalized_params"),
            )
        indices = retrieve_top_k(query, historical_vectors, k=retrieval_k)
        comparisons = {
            index: _build_neighbor_comparison(
                candidate["params"],
                usable_records[index]["params"],
            )
            for index in indices
        }
        diagnostics[candidate["candidate_id"]] = [
            {
                "rank": rank,
                "sample_id": usable_records[index].get(
                    "sample_id",
                    usable_records[index].get("candidate_id"),
                ),
                "params": usable_records[index]["params"],
                "metrics": {
                    name: usable_records[index]["metrics"].get(name)
                    for name in context_metric_names
                },
                "comparison_to_candidate": comparisons[index],
                "similarity_space": similarity_space,
                "distance": float(
                    np.linalg.norm(
                        np.asarray(historical_vectors[index], dtype=float)
                        - np.asarray(query, dtype=float)
                    )
                ),
            }
            for rank, index in enumerate(indices, start=1)
        ]
        cases.append(
            {
                "candidate_id": candidate["candidate_id"],
                "params": candidate["params"],
                "historical_context": [
                    {
                        "params": usable_records[index]["params"],
                        "metrics": {
                            name: usable_records[index]["metrics"].get(name)
                            for name in context_metric_names
                        },
                        "comparison_to_candidate": comparisons[index],
                    }
                    for index in indices
                ],
            }
        )
    if return_diagnostics:
        return cases, diagnostics
    return cases


def _compact_oscillator_prediction_payload(prediction_cases):
    """Deduplicate history while retaining the candidate-specific Top-3 links."""
    parameter_order = sorted(prediction_cases[0]["params"]) if prediction_cases else []
    history_ids = {}
    historical_pool = {}
    compact_cases = []
    for case in prediction_cases:
        neighbors = []
        for historical in case["historical_context"]:
            identity = json.dumps(
                {"params": historical["params"], "metrics": historical["metrics"]},
                sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            )
            if identity not in history_ids:
                history_id = f"H{len(history_ids)}"
                history_ids[identity] = history_id
                historical_pool[history_id] = {
                    "parameter_vector": [historical["params"][name] for name in parameter_order],
                    "metrics": historical["metrics"],
                }
            comparison = historical["comparison_to_candidate"]
            neighbors.append({
                "historical_id": history_ids[identity],
                "delta_vector": [comparison[name].get("absolute_delta") for name in parameter_order],
                "ratio_vector": [
                    comparison[name].get("relative_ratio", comparison[name].get("magnitude_ratio"))
                    for name in parameter_order
                ],
            })
        compact_cases.append({
            "candidate_id": case["candidate_id"],
            "parameter_vector": [case["params"][name] for name in parameter_order],
            "neighbors": neighbors,
        })
    return {
        "parameter_order": parameter_order,
        "historical_pool": historical_pool,
        "candidates": compact_cases,
    }


def _build_prompt(circuit_info, performance_definitions, prediction_cases):
    normalized = "".join(
        character for character in str(circuit_info["circuit_type"]).casefold()
        if character.isalnum()
    )
    compact_oscillator = normalized == "oscillator"
    if compact_oscillator:
        target_hz = float(circuit_info["target_frequency_hz"])
        rendered_definitions = {
            name: dict(definition) for name, definition in performance_definitions.items()
        }
        if "frequency_error" in rendered_definitions:
            rendered_definitions["frequency_error"]["description"] = (
                "Absolute relative distance between measured oscillation "
                "frequency and the canonical target frequency."
            )
        rendered_circuit_info = {
            "circuit_type": circuit_info["circuit_type"],
            "circuit_id": circuit_info.get("circuit_id"),
            "oscillator_mode": circuit_info.get("oscillator_mode"),
            "target": {
                "target_frequency": {"value": target_hz / 1.0e6, "unit": "MHz"},
                "objective": {"metric": "frequency_error", "direction": "minimize"},
                "constraints": circuit_info["target_specs"],
            },
        }
        rendered_cases = _compact_oscillator_prediction_payload(prediction_cases)
    else:
        rendered_definitions = performance_definitions
        rendered_circuit_info = circuit_info
        rendered_cases = prediction_cases
    prompt = _GENERIC_PROMPT_PATH.read_text(encoding="utf-8")
    if compact_oscillator:
        marker = "\n==================================================\nOUTPUT FORMAT\n"
        if marker not in prompt:
            raise ValueError("Oscillator output-format section marker is missing")
        prompt = prompt.split(marker, 1)[0]
    sections = {
        "circuit_info": rendered_circuit_info,
        "performance_definitions": rendered_definitions,
        "prediction_cases": rendered_cases,
    }
    for name, value in sections.items():
        prompt = prompt.replace(
            f"{{{name}}}",
            json.dumps(
                value,
                indent=None if compact_oscillator and name == "prediction_cases" else 2,
                separators=(",", ":") if compact_oscillator and name == "prediction_cases" else None,
                ensure_ascii=False, sort_keys=True,
            ),
        )

    circuit_type = circuit_info["circuit_type"]
    filename = _CIRCUIT_TEMPLATE_FILES.get(normalized)
    if normalized == "oscillator" and circuit_info.get("oscillator_mode") == "lc_differential":
        filename = ("oscillator_lc_differential_general_v1.txt"
                    if circuit_info.get("circuit_id") == "circuit_0970"
                    else "oscillator_lc_differential_v1.txt")
    elif normalized == "oscillator" and circuit_info.get("oscillator_mode") == "lc_single_ended":
        filename = "oscillator_lc_single_ended_v1.txt"
    if filename is None:
        raise ValueError(
            f"Unsupported circuit type for performance prediction: {circuit_type!r}"
        )
    if circuit_info.get("configuration_id") == "ag626_camenzind_fig7_20_area50_ideal_core_s0_v1":
        filename = "voltage_reference_ag626_v1.txt"
    circuit_prompt = (_PROMPT_DIR / "circuit_types" / filename).read_text(encoding="utf-8")
    return prompt.rstrip() + "\n\n" + circuit_prompt.strip() + "\n"


def _build_compact_components(prediction_cases, retrieval_diagnostics):
    """Pool repeated measured neighbors without changing any candidate's links."""
    historical_pool = []
    pool_ids = {}
    compact_cases = []
    for case in prediction_cases:
        candidate_id = case["candidate_id"]
        neighbors = []
        diagnostics = retrieval_diagnostics[candidate_id]
        for historical, diagnostic in zip(case["historical_context"], diagnostics, strict=True):
            # The source ID distinguishes separate measured records with equal values.
            identity = json.dumps(
                [diagnostic["sample_id"], historical["params"], historical["metrics"]],
                sort_keys=True,
                ensure_ascii=False,
            )
            if identity not in pool_ids:
                pool_id = f"h{len(historical_pool) + 1:03d}"
                pool_ids[identity] = pool_id
                historical_pool.append({
                    "id": pool_id,
                    "params": historical["params"],
                    "metrics": historical["metrics"],
                })
            # Candidate and pool already carry both values; retain the derived
            # comparison, including the sign-aware ratio, at this specific link.
            comparison = {
                name: {
                    key: value
                    for key, value in values.items()
                    if key not in {"candidate_value", "historical_value"}
                }
                for name, values in historical["comparison_to_candidate"].items()
            }
            neighbors.append({
                "id": pool_ids[identity],
                "comparison_to_candidate": comparison,
            })
        compact_cases.append({
            "candidate_id": candidate_id,
            "params": case["params"],
            "neighbors": neighbors,
        })
    return historical_pool, compact_cases


def _build_compact_prompt(circuit_info, performance_definitions, prediction_cases,
                          retrieval_diagnostics):
    if circuit_info.get("circuit_type") != "OpAmp":
        raise ValueError("Compact Prompt V2 currently supports OpAmp only")
    historical_pool, compact_cases = _build_compact_components(
        prediction_cases, retrieval_diagnostics,
    )
    prompt = _COMPACT_OPAMP_PROMPT_PATH.read_text(encoding="utf-8")
    for name, value in {
        "circuit_info": circuit_info,
        "performance_definitions": performance_definitions,
        "historical_pool": historical_pool,
        "prediction_cases": compact_cases,
    }.items():
        prompt = prompt.replace(
            f"{{{name}}}",
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        )
    return prompt


def _build_pa_compact_payload(prediction_cases, retrieval_diagnostics, usable_records):
    """Reuse the shared pool/link representation and attach measured PA validity."""
    pool, cases = _build_compact_components(prediction_cases, retrieval_diagnostics)
    by_id = {}
    for record in usable_records:
        sample_id = record.get("sample_id", record.get("candidate_id"))
        if not isinstance(sample_id, str) or sample_id in by_id:
            raise ValueError("PA Compact V2 requires unique measured sample IDs")
        by_id[sample_id] = record
    pool_by_id = {entry["id"]: entry for entry in pool}
    for case, compact_case in zip(prediction_cases, cases, strict=True):
        for historical, diagnostic, neighbor in zip(
                case["historical_context"],
                retrieval_diagnostics[case["candidate_id"]],
                compact_case["neighbors"], strict=True):
            sample_id = diagnostic["sample_id"]
            record = by_id.get(sample_id)
            if record is None or record["params"] != historical["params"] or any(
                    record["metrics"].get(name) != value
                    for name, value in historical["metrics"].items()):
                raise ValueError("PA Compact V2 historical identity mismatch")
            entry = pool_by_id[neighbor["id"]]
            if "sample_id" in entry and entry["sample_id"] != diagnostic["sample_id"]:
                raise ValueError("PA Compact V2 pooled sample identity mismatch")
            entry["sample_id"] = sample_id
            entry["validity"] = {
                name: record["status"].get(name)
                for name in ("parameter_valid", "simulation_valid", "measurement_valid",
                             "functional_valid")
            }
    return pool, cases


def _pa_compact_sections(circuit_info, performance_definitions, prediction_cases,
                         retrieval_diagnostics, usable_records, parameter_template):
    if circuit_info.get("circuit_type") != "PA" or set(performance_definitions) != {
            "output_power_w", "dc_supply_power_w"}:
        raise ValueError("PA Compact V2 requires the two active power metrics")
    pool, cases = _build_pa_compact_payload(
        prediction_cases, retrieval_diagnostics, usable_records)
    return {
        "circuit_info": circuit_info,
        "parameter_definitions": _compact_parameter_definitions(parameter_template),
        "performance_definitions": performance_definitions,
        "historical_pool": pool,
        "prediction_cases": cases,
    }


def _build_pa_compact_prompt(circuit_info, performance_definitions, prediction_cases,
                             retrieval_diagnostics, usable_records, parameter_template):
    sections = _pa_compact_sections(
        circuit_info, performance_definitions, prediction_cases,
        retrieval_diagnostics, usable_records, parameter_template)
    prompt = _COMPACT_PA_PROMPT_PATH.read_text(encoding="utf-8")
    for name, value in sections.items():
        prompt = prompt.replace(
            f"{{{name}}}",
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        )
    return prompt


def _compact_parameter_definitions(parameter_template):
    if not isinstance(parameter_template, dict):
        raise ValueError("SampleHold Compact Prompt V1 requires a parameter template")
    variables = parameter_template["optimization_space"]["variables"]
    entries = {item["name"]: item for item in parameter_template["parameters"]}
    if set(entries) != set(variables):
        raise ValueError("SampleHold parameter template and optimization keys differ")
    return {
        name: {
            "unit": entries[name].get("unit"),
            "scale": entries[name]["admissible_range"].get("scale"),
            "lower": entries[name]["admissible_range"]["lower"],
            "upper": entries[name]["admissible_range"]["upper"],
        }
        for name in variables
    }


def _build_sample_hold_compact_prompt(
    circuit_info,
    performance_definitions,
    prediction_cases,
    retrieval_diagnostics,
    parameter_template,
):
    if circuit_info.get("circuit_type") != "SampleHold":
        raise ValueError("Compact Prompt V1 currently supports SampleHold only")
    historical_pool, compact_cases = _build_compact_components(
        prediction_cases, retrieval_diagnostics,
    )
    prompt = _COMPACT_SAMPLE_HOLD_PROMPT_PATH.read_text(encoding="utf-8")
    for name, value in {
        "circuit_info": circuit_info,
        "parameter_definitions": _compact_parameter_definitions(parameter_template),
        "performance_definitions": performance_definitions,
        "historical_pool": historical_pool,
        "prediction_cases": compact_cases,
    }.items():
        prompt = prompt.replace(
            f"{{{name}}}",
            json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")),
        )
    return prompt


def _strip_markdown_fence(raw_response):
    stripped = raw_response.strip()
    lines = stripped.splitlines()
    if (len(lines) >= 3 and lines[0].strip().casefold() in {"```", "```json"}
            and lines[-1].strip() == "```"):
        return "\n".join(lines[1:-1]).strip()
    return stripped


def _parse_oscillator_predictions(raw_response, candidate_ids):
    try:
        payload = json.loads(_strip_markdown_fence(raw_response))
    except json.JSONDecodeError as error:
        raise PredictionValidationError("INVALID_JSON", "response is not valid JSON") from error
    if not isinstance(payload, dict) or set(payload) != {"predictions"}:
        raise PredictionValidationError("SCHEMA_VALIDATION_ERROR", "expected only a predictions object")
    predictions = payload["predictions"]
    if not isinstance(predictions, list):
        raise PredictionValidationError("SCHEMA_VALIDATION_ERROR", "predictions must be an array")
    expected = set(candidate_ids)
    parsed = {}
    for item in predictions:
        if not isinstance(item, dict):
            raise PredictionValidationError("SCHEMA_VALIDATION_ERROR", "prediction item must be an object")
        if "candidate_id" not in item:
            raise PredictionValidationError("MISSING_FIELD", "candidate_id is missing")
        candidate_id = item["candidate_id"]
        if not isinstance(candidate_id, str) or candidate_id not in expected:
            raise PredictionValidationError("UNKNOWN_CANDIDATE", "unknown candidate_id")
        if candidate_id in parsed:
            raise PredictionValidationError("DUPLICATE_CANDIDATE", "duplicate candidate_id")
        if "frequency_error" not in item:
            raise PredictionValidationError("MISSING_FIELD", "frequency_error is missing")
        if set(item) != {"candidate_id", "frequency_error"}:
            raise PredictionValidationError("SCHEMA_VALIDATION_ERROR", "unexpected prediction fields")
        value = item["frequency_error"]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise PredictionValidationError("INVALID_NUMERIC_VALUE", "frequency_error must be finite numeric")
        try:
            numeric = float(value)
        except (OverflowError, ValueError) as error:
            raise PredictionValidationError("INVALID_NUMERIC_VALUE", "frequency_error is out of range") from error
        if not math.isfinite(numeric):
            raise PredictionValidationError("INVALID_NUMERIC_VALUE", "frequency_error must be finite numeric")
        parsed[candidate_id] = {"frequency_error": numeric}
    if set(parsed) != expected or len(predictions) != len(candidate_ids):
        raise PredictionValidationError("MISSING_CANDIDATE", "candidate predictions are incomplete")
    return parsed


def _parse_predictions(raw_response, candidate_ids, metric_names, *, oscillator_minimal=False):
    if oscillator_minimal:
        if list(metric_names) != ["frequency_error"]:
            raise ValueError("Oscillator minimal response requires frequency_error only")
        return _parse_oscillator_predictions(raw_response, candidate_ids)
    try:
        predictions = json.loads(_strip_markdown_fence(raw_response))["predictions"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("invalid LLM prediction response") from error
    if len(predictions) != len(candidate_ids):
        raise ValueError("prediction count mismatch")

    expected = set(candidate_ids)
    parsed = {}
    for item in predictions:
        candidate_id = item["candidate_id"]
        if candidate_id not in expected:
            raise ValueError(f"unknown candidate_id: {candidate_id}")
        if candidate_id in parsed:
            raise ValueError(f"duplicate candidate_id: {candidate_id}")

        metrics = item["predicted_metrics"]
        if set(metrics) != set(metric_names):
            raise ValueError(f"wrong metric keys for {candidate_id}")
        if not all(
            name in metrics
            and isinstance(metrics[name], (int, float))
            and not isinstance(metrics[name], bool)
            and np.isfinite(metrics[name])
            for name in metric_names
        ):
            raise ValueError(f"invalid metrics for {candidate_id}")
        parsed[candidate_id] = {name: float(metrics[name]) for name in metric_names}

    if set(parsed) != expected:
        raise ValueError("missing candidate predictions")
    return parsed


def _aggregate_predictions(
    candidates,
    metric_names,
    rounds,
    retrieval_diagnostics,
    committee_attempt_counts,
):
    results = []
    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        prediction = {}
        for metric_name in metric_names:
            values = [round_[candidate_id][metric_name] for round_ in rounds]
            prediction[metric_name] = {
                "mean": float(np.mean(values)),
                "std": 0.0 if len(values) == 1 else float(np.std(values, ddof=1)),
            }
        raw_predictions = [
            {
                "round": round_index,
                "metrics": dict(round_[candidate_id]),
            }
            for round_index, round_ in enumerate(rounds, start=1)
        ]
        results.append(
            {
                "candidate_id": candidate_id,
                "params": candidate["params"],
                "prediction": prediction,
                "retrieval_context": retrieval_diagnostics[candidate_id],
                "raw_predictions": raw_predictions,
                "committee_attempt_counts": list(committee_attempt_counts),
                "committee_unique_count": {
                    metric_name: len(
                        {round_[candidate_id][metric_name] for round_ in rounds}
                    )
                    for metric_name in metric_names
                },
            }
        )
    return results


def _collect_committee_rounds(
    client,
    prompt,
    candidate_ids,
    metric_names,
    committee_size,
    *,
    reference_voltage_target_v=None,
    oscillator_minimal=False,
    iteration=None,
    usage_log=None,
    retry_diagnostic_sink=None,
):
    rounds = []
    attempt_counts = []
    for round_index in range(1, committee_size + 1):
        last_error = None
        for attempt in range(1, _MAX_ROUND_ATTEMPTS + 1):
            usage_before = len(usage_log) if usage_log is not None else 0
            raw_response = client(prompt)
            try:
                parsed = _parse_predictions(
                    raw_response,
                    candidate_ids,
                    metric_names,
                    oscillator_minimal=oscillator_minimal,
                )
                if reference_voltage_target_v is not None:
                    for metrics in parsed.values():
                        if metrics["temperature_coefficient_ppm_per_c"] < 0:
                            raise ValueError("temperature coefficient cannot be negative")
                        metrics["reference_voltage_relative_error"] = (
                            abs(metrics["reference_voltage_v"] - reference_voltage_target_v)
                            / abs(reference_voltage_target_v)
                        )
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                last_error = error
                if retry_diagnostic_sink is not None:
                    fresh_usage = usage_log[usage_before:] if usage_log is not None else []
                    counts = fresh_usage[-1] if fresh_usage else {}
                    retry_diagnostic_sink({
                        "iteration": iteration,
                        "committee_member": round_index,
                        "round": round_index,
                        "attempt": attempt,
                        "failure_category": getattr(error, "category", "OTHER_PARSE_ERROR"),
                        "exception_type": type(error.__cause__ or error).__name__,
                        "error_message": " ".join(str(error).split())[:200],
                        "response_sha256": hashlib.sha256(
                            str(raw_response).encode("utf-8")
                        ).hexdigest(),
                        "input_tokens": counts.get("input_tokens"),
                        "output_tokens": counts.get("output_tokens"),
                    })
                continue
            rounds.append(parsed)
            attempt_counts.append(attempt)
            break
        else:
            raise ValueError(
                "Performance prediction committee round "
                f"{round_index} failed after {_MAX_ROUND_ATTEMPTS} attempts "
                f"(expected {len(candidate_ids)} predictions); "
                f"last validation error: {type(last_error).__name__}: {last_error}"
            ) from last_error
    return rounds, attempt_counts


def predict_candidate_performance(
    candidates,
    records,
    circuit_info,
    performance_template,
    *,
    parameter_template=None,
    retrieval_k=3,
    committee_size=5,
    prompt_version="v1",
    llm_client=None,
    iteration=None,
    usage_log=None,
    retry_diagnostic_sink=None,
):
    """Predict candidate metrics using retrieved context and an LLM committee."""
    if prompt_version not in {
        "v1", "compact_v1", "compact_v2", "sc_integrator_v2",
        "sc_amplifier_compact_v1", "generic_compact_v1",
    }:
        raise ValueError("Unsupported performance prediction prompt version")
    if prompt_version == "sc_integrator_v2" and (
            circuit_info.get("circuit_type") != "SCIntegrator"
            or circuit_info.get("prompt_version") != "sc_integrator_v2"):
        raise ValueError("SCIntegrator Prompt V2 requires its isolated circuit identity")
    if prompt_version == "compact_v2" and circuit_info.get("circuit_type") not in {"OpAmp", "PA"}:
        raise ValueError("Compact Prompt V2 supports OpAmp and PA only")
    if prompt_version == "compact_v1" and circuit_info.get("circuit_type") != "SampleHold":
        raise ValueError("Compact Prompt V1 currently supports SampleHold only")
    if prompt_version == "sc_amplifier_compact_v1" and (
            circuit_info.get("circuit_type") != "SCAmplifier"
            or circuit_info.get("circuit_id") != "circuit_0269"
            or circuit_info.get("prompt_version") != "sc_amplifier_compact_v1"):
        raise ValueError("SCAmplifier Compact V1 requires its isolated circuit identity")
    if not candidates:
        return []

    parameter_order = sorted(candidates[0]["normalized_params"])
    definitions = _extract_performance_definitions(performance_template)
    metric_names = list(definitions)
    reference_voltage_target_v = None
    if circuit_info.get("circuit_type") == "VoltageReference":
        reference_voltage_target_v = circuit_info.get("reference_voltage_target_v")
        if (not isinstance(reference_voltage_target_v, (int, float))
                or isinstance(reference_voltage_target_v, bool)
                or not np.isfinite(reference_voltage_target_v)
                or reference_voltage_target_v == 0
                or set(metric_names) != {
                    "reference_voltage_relative_error",
                    "temperature_coefficient_ppm_per_c",
                }):
            raise ValueError("VoltageReference prediction requires frozen S0 metrics and Vtarget")
        definitions = {
            "reference_voltage_v": {
                key: performance_template["performance_template"]["metrics"]
                ["reference_voltage_v"].get(key)
                for key in ("name", "unit", "direction", "description", "calculation")
                if performance_template["performance_template"]["metrics"]
                ["reference_voltage_v"].get(key) is not None
            },
            "temperature_coefficient_ppm_per_c": definitions[
                "temperature_coefficient_ppm_per_c"
            ],
        }
    history_metric_names = list(definitions)
    oscillator = circuit_info.get("circuit_type") == "Oscillator"
    prediction_records = (
        [record for record in records if record["status"].get("functional_valid") is True]
        if oscillator and circuit_info.get("oscillator_mode") == "lc_differential"
        else records
    )
    if prompt_version == "sc_amplifier_compact_v1":
        from ActiveLearning.sc_amplifier_prompt_v1 import records_for_gain_target

        prediction_records = records_for_gain_target(records, circuit_info)
    usable_records = _filter_usable_records(
        prediction_records, history_metric_names,
        require_functional_valid=circuit_info.get("circuit_type") in {"SCFilter", "Mixer"},
    )
    if not usable_records:
        raise ValueError("No usable historical samples for performance prediction")

    cases, retrieval_diagnostics = _build_prediction_cases(
        candidates,
        usable_records,
        history_metric_names,
        parameter_order,
        retrieval_k,
        parameter_template=parameter_template,
        historical_metric_names=(list(circuit_info.get("target_specs", {})) if oscillator else None),
        return_diagnostics=True,
    )
    if prompt_version == "v1":
        prompt = _build_prompt(circuit_info, definitions, cases)
    elif prompt_version == "generic_compact_v1":
        from ActiveLearning.compact_prompt_v1 import build_prediction_prompt

        prompt = build_prediction_prompt(
            circuit_info, definitions, cases, retrieval_diagnostics,
            parameter_template,
        )
    elif prompt_version == "sc_integrator_v2":
        from ActiveLearning.sc_integrator_prompt_v2 import build_prediction_prompt

        prompt = build_prediction_prompt(
            circuit_info, definitions, cases, retrieval_diagnostics, records,
        )
    elif prompt_version == "compact_v2":
        if circuit_info["circuit_type"] == "PA":
            prompt = _build_pa_compact_prompt(
                circuit_info, definitions, cases, retrieval_diagnostics,
                usable_records, parameter_template,
            )
        else:
            prompt = _build_compact_prompt(
                circuit_info, definitions, cases, retrieval_diagnostics,
            )
    elif prompt_version == "sc_amplifier_compact_v1":
        from ActiveLearning.sc_amplifier_prompt_v1 import build_prediction_prompt

        prompt = build_prediction_prompt(
            circuit_info, definitions, cases, retrieval_diagnostics,
            prediction_records, parameter_template,
        )
    else:
        prompt = _build_sample_hold_compact_prompt(
            circuit_info, definitions, cases, retrieval_diagnostics,
            parameter_template,
        )
    client = call_inverse_design_llm if llm_client is None else llm_client
    candidate_ids = [candidate["candidate_id"] for candidate in candidates]
    oscillator_minimal = oscillator
    rounds, attempt_counts = _collect_committee_rounds(
        client,
        prompt,
        candidate_ids,
        list(definitions),
        committee_size,
        reference_voltage_target_v=reference_voltage_target_v,
        oscillator_minimal=oscillator_minimal,
        iteration=iteration,
        usage_log=usage_log,
        retry_diagnostic_sink=retry_diagnostic_sink,
    )
    return _aggregate_predictions(
        candidates,
        metric_names,
        rounds,
        retrieval_diagnostics,
        attempt_counts,
    )
