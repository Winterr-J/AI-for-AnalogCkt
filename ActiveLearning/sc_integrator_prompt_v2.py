"""SCIntegrator-only V2 prompt rendering and per-request content fingerprints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


_ROOT = Path(__file__).resolve().parent
_TEMPLATES = {
    "inverse_design": _ROOT / "inverse_design/prompts/circuit_types/sc_integrator_v2.txt",
    "performance_prediction": _ROOT / "performance_prediction/prompts/circuit_types/sc_integrator_v2.txt",
}
_STATUS_KEYS = ("parameter_valid", "simulation_valid", "functional_valid",
                "measurement_valid", "meets_spec")


def template_hash(stage: str) -> str:
    return hashlib.sha256(_TEMPLATES[stage].read_bytes()).hexdigest()


def _role(record: dict) -> str:
    status = record.get("status") or {}
    if status.get("functional_valid") is False:
        return "functional_failure_diagnostic_only"
    if all(status.get(key) is True for key in _STATUS_KEYS[:4]):
        return "valid_performance_evidence"
    return "unverified_not_performance_evidence"


def _public_info(circuit_info: dict) -> dict:
    return {key: value for key, value in circuit_info.items()
            if not key.startswith("_prompt_") and key not in {
                "prompt_target_specs", "inverse_design_template_sha256",
                "performance_prediction_template_sha256",
            }}


def _render(stage: str, sections: dict, circuit_info: dict) -> str:
    if circuit_info.get("circuit_type") != "SCIntegrator" or circuit_info.get("prompt_version") != "sc_integrator_v2":
        raise ValueError("SCIntegrator V2 prompt identity mismatch")
    expected = circuit_info.get(f"{stage}_template_sha256")
    actual = template_hash(stage)
    if expected != actual:
        raise ValueError(f"SCIntegrator V2 {stage} template fingerprint mismatch")
    prompt = _TEMPLATES[stage].read_text(encoding="utf-8")
    for key, value in sections.items():
        token = "{" + key + "}"
        if token not in prompt:
            raise ValueError(f"SCIntegrator V2 template missing {token}")
        prompt = prompt.replace(token, json.dumps(value, ensure_ascii=False,
                                                 sort_keys=True, separators=(",", ":"),
                                                 allow_nan=False))
    audit_path = circuit_info.get("_prompt_audit_path")
    if audit_path is not None:
        path = Path(audit_path)
        event = {
            "stage": stage,
            "prompt_version": "sc_integrator_v2",
            "template_sha256": actual,
            "content_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "content_length": len(prompt),
        }
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
    return prompt


def build_inverse_prompt(inverse_input: dict, selected_context: list,
                         best_known_anchor: dict, records: list, circuit_info: dict) -> str:
    indexed = {row.get("sample_id", row.get("candidate_id")): row for row in records}
    anchor = indexed[best_known_anchor["sample_id"]]
    sections = dict(inverse_input)
    sections["circuit_info"] = _public_info(circuit_info)
    sections["best_known_anchor"] = {
        **best_known_anchor,
        "evidence_role": _role(anchor),
        "status": {key: (anchor.get("status") or {}).get(key) for key in _STATUS_KEYS},
        "failure_reasons": anchor.get("failure_reasons", []),
    }
    sections["context_samples"] = [{
        "sample_id": row.get("sample_id", row.get("candidate_id")),
        "params": row["params"],
        "metrics": {key: row["metrics"][key] for key in inverse_input["target_specs"]},
        "evidence_role": _role(row),
        "status": {key: (row.get("status") or {}).get(key) for key in _STATUS_KEYS},
        "failure_reasons": row.get("failure_reasons", []),
        "functional_checks": row.get("functional_checks", {}),
    } for row in selected_context]
    return _render("inverse_design", sections, circuit_info)


def build_prediction_prompt(circuit_info: dict, definitions: dict,
                            cases: list, retrieval_diagnostics: dict,
                            records: list) -> str:
    indexed = {row.get("sample_id", row.get("candidate_id")): row for row in records}
    neighbor_table = {}
    candidate_cases = []
    for case in cases:
        neighbors = retrieval_diagnostics[case["candidate_id"]]
        candidate_cases.append({
            "candidate_id": case["candidate_id"], "params": case["params"],
            "neighbor_ids": [item["sample_id"] for item in neighbors],
        })
        for item in neighbors:
            row = indexed[item["sample_id"]]
            neighbor_table[item["sample_id"]] = {
                "params": item["params"], "metrics": item["metrics"],
                "evidence_role": _role(row),
                "status": {key: (row.get("status") or {}).get(key) for key in _STATUS_KEYS},
                "failure_reasons": row.get("failure_reasons", []),
                "functional_checks": row.get("functional_checks", {}),
            }
    sections = {
        "circuit_info": _public_info(circuit_info),
        "performance_definitions": definitions,
        "target_specs": circuit_info["prompt_target_specs"],
        "neighbor_table": neighbor_table,
        "candidate_cases": candidate_cases,
    }
    return _render("performance_prediction", sections, circuit_info)
