"""Small, circuit-neutral prompt payloads for measured-history AL.

This module only serializes existing evidence. It never calls an LLM or SPICE.
"""

from __future__ import annotations

import json
from collections.abc import Mapping


VERSION = "generic_compact_v1"


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _static(circuit_info: Mapping, target_specs: Mapping, parameter_space: Mapping):
    if circuit_info.get("prompt_version") != VERSION:
        raise ValueError("generic compact prompt version mismatch")
    if circuit_info.get("formal_target_specs") != target_specs:
        raise ValueError("compact prompt target identity mismatch")
    if not isinstance(circuit_info.get("operating_summary"), Mapping):
        raise ValueError("compact prompt requires frozen operating summary")
    return {
        "circuit_type": circuit_info["circuit_type"],
        "circuit_id": circuit_info["circuit_id"],
        "mode": circuit_info.get("mode"),
        "operating": circuit_info["operating_summary"],
        "parameters": parameter_space,
        "targets": target_specs,
        "usable_bw_definition": (
            "width of continuous interval containing f_target with gain_db >= voltage_gain_at_target_db target"
            if "usable_bandwidth_hz" in target_specs else None
        ),
    }


def build_inverse_prompt(inverse_input: Mapping) -> str:
    from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec

    specs = inverse_input["target_specs"]
    static = _static(inverse_input["circuit_info"], specs,
                     inverse_input["parameter_space"])
    pool = []
    by_id = {}

    def add(sample, role):
        sid = sample.get("sample_id")
        if not isinstance(sid, str) or not sid:
            raise ValueError("compact inverse history requires stable sample IDs")
        metrics = {name: sample["metrics"][name] for name in specs}
        functional = sample.get("functional_feasible")
        value = {"id": sid, "params": sample["params"], "metrics": metrics,
                 "functional_valid": functional,
                 "meets_spec": (False if functional is False else
                                check_meets_spec(metrics, specs)["meets_spec"]),
                 "roles": [role]}
        if sid in by_id:
            previous = by_id[sid]
            if (previous["params"], previous["metrics"]) != (value["params"], value["metrics"]):
                raise ValueError("compact inverse history ID has conflicting measurements")
            if role not in previous["roles"]:
                previous["roles"].append(role)
            return
        by_id[sid] = value
        pool.append(value)

    for sample in inverse_input["context_samples"]:
        add(sample, "context")
    anchor = inverse_input.get("best_known_anchor")
    if anchor is not None:
        add({"sample_id": anchor["sample_id"], "params": anchor["params"],
             "metrics": anchor["measured_metrics"]}, "anchor")
    payload = {"task": "Propose one legal parameter seed from measured history; do not simulate or invent measurements.",
               "static": static, "historical_pool": pool,
               "output_contract": "JSON object {x_seed:{parameter_name:numeric_value}}; all and only static.parameters.variables; no explanation."}
    return _json(payload) + "\n"


def build_prediction_prompt(circuit_info: Mapping, definitions: Mapping,
                            prediction_cases, retrieval_diagnostics, parameter_template: Mapping):
    # Reuse the reviewed OpAmp/PA candidate-neighbor pool/link construction.
    from ActiveLearning.performance_prediction.performance_predictor import (
        _build_compact_components, _compact_parameter_definitions,
    )

    targets = circuit_info["formal_target_specs"]
    if set(definitions) != set(targets):
        raise ValueError("compact prediction metrics differ from formal targets")
    if any(definitions[name].get("unit") != targets[name].get("unit") for name in targets):
        raise ValueError("compact prediction metric units differ from formal targets")
    parameter_space = _compact_parameter_definitions(parameter_template)
    static = _static(circuit_info, targets, parameter_space)
    pool, cases = _build_compact_components(prediction_cases, retrieval_diagnostics)
    pool_by_id = {entry["id"]: entry for entry in pool}
    source_by_sample_id = {}
    for case, compact_case in zip(prediction_cases, cases, strict=True):
        for diagnostic, neighbor in zip(
                retrieval_diagnostics[case["candidate_id"]], compact_case["neighbors"], strict=True):
            sample_id = diagnostic["sample_id"]
            entry = pool_by_id[neighbor["id"]]
            if "sample_id" in entry and entry["sample_id"] != sample_id:
                raise ValueError("compact prediction pooled identity mismatch")
            prior = source_by_sample_id.get(sample_id)
            if prior is not None and prior != entry["id"]:
                raise ValueError("compact prediction source ID has conflicting measurements")
            source_by_sample_id[sample_id] = entry["id"]
            entry["sample_id"] = sample_id
    payload = {"task": "Predict measured formal scalar metrics for every candidate using its linked measured neighbors; do not copy a neighbor vector without parameter-based inference.",
               "static": static, "historical_pool": pool, "prediction_cases": cases,
               "output_contract": "JSON object {predictions:[{candidate_id:string,predicted_metrics:{every static.targets key:finite number}}]}; exactly one per candidate, no explanation or uncertainty fields."}
    return _json(payload) + "\n"
