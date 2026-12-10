"""Book625 S0 contract and read-only profiling/D0 preparation helpers.

Profiling is target evidence, never an initial D0 population.  These helpers
perform no simulation, LLM request, or experiment write.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml

from ActiveLearning.InitializeD0.d0_builder import _generate_samples
from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec
from ActiveLearning.onboarding.book625 import CONFIGURATION_ID


TARGET_PROFILE_ID = "book625_s0_1p25v_err1pct_tc100ppm_v1"
PROFILE_RUN_ID = "20261015T031902_018564Z"
PROFILE_MANIFEST_SHA256 = "7f2e945791b1b524e2c2501cd50f660da93ffbb17bb8b17b9867ed782e023fab"
PROFILE_RECORDS_SHA256 = "dfd7e7fdaac2613e954ed7ae98344a75e85e9c8a88c05eba713e5f64c89e885f"
D0_RECORDS_SHA256 = "1c2d588feca755522f3892de1d186fc196e44320ed5f2483661bff553fe43b05"
TARGET_V = 1.25
S0_SPECS = {
    "reference_voltage_relative_error": {"operator": "<=", "value": 0.01},
    "temperature_coefficient_ppm_per_c": {"operator": "<=", "value": 100.0},
}
ROOT = Path(__file__).resolve().parent
CONFIG_PATH = (ROOT / "experiments" / "VoltageReference"
               / "circuit_0489" / "book625_s0_active_learning_config.yaml")
PROFILE_PATH = (ROOT / "results" / "profiling" / "VoltageReference" / "circuit_0489"
                / CONFIGURATION_ID / PROFILE_RUN_ID)


def _sha(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_s0_config(config: Mapping[str, Any]) -> None:
    if (config.get("configuration_id") != CONFIGURATION_ID
            or config.get("target_profile_id") != TARGET_PROFILE_ID
            or type(config.get("reference_voltage_target_v")) not in (int, float)
            or config["reference_voltage_target_v"] != TARGET_V
            or config.get("target_specs") != S0_SPECS):
        raise ValueError("Book625 S0 identity, voltage, or fixed thresholds mismatch")
    provenance = config.get("target_provenance") or {}
    if (provenance.get("configuration_id") != CONFIGURATION_ID
            or provenance.get("target_profile_id") != TARGET_PROFILE_ID
            or provenance.get("generated_config") != CONFIG_PATH.name
            or provenance.get("profiling_run_id") != PROFILE_RUN_ID
            or provenance.get("profiling_candidate_manifest_sha256") != PROFILE_MANIFEST_SHA256
            or provenance.get("profiling_records_sha256") != PROFILE_RECORDS_SHA256
            or provenance.get("profiling_is_target_evidence_only") is not True):
        raise ValueError("Book625 S0 target provenance mismatch")
    data = config.get("data") or {}
    nominal = {"R0": 25000.0, "R1": 2250.0, "R2": 25000.0}
    anchor = data.get("initial_anchor") or {}
    if (data.get("d0_mode") != "independent" or data.get("sampling_mode") != "v3"
            or data.get("d0_records_sha256") != D0_RECORDS_SHA256
            or data.get("seed") != 1049 or data.get("n_samples") != 20
            or data.get("n_local") != 10 or data.get("n_global") != 9
            or data.get("local_factor") != 1.25
            or anchor.get("source") != "nominal" or anchor.get("params") != nominal
            or not anchor.get("sample_id")):
        raise ValueError("Book625 S0 requires the approved independent nominal D0 plan")


def configure_runtime_target(runtime: Any, config: Mapping[str, Any]) -> None:
    validate_s0_config(config)
    if runtime.configuration_id != CONFIGURATION_ID:
        raise ValueError("Book625 runtime and target configuration mismatch")
    runtime.runtime_provider.configure_target(
        config["reference_voltage_target_v"], config["target_profile_id"])


def read_profile_evidence(profile_dir: str | Path = PROFILE_PATH) -> dict[str, Any]:
    """Verify the frozen target-free pilot and derive S0 status without edits."""
    root = Path(profile_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = ("VoltageReference", "circuit_0489", CONFIGURATION_ID, PROFILE_RUN_ID)
    if tuple(manifest.get(key) for key in (
            "circuit_type", "circuit_id", "configuration_id", "run_id")) != expected:
        raise ValueError("profiling identity mismatch")
    candidate_hash = _sha({
        "identity": list(expected[:3]),
        "space": manifest["parameter_space"], "sampling": manifest["sampling"],
        "candidates": manifest["candidates"],
        "template": manifest["parameter_template_sha256"],
        "builder": manifest["builder_sha256"],
        "temperature": manifest["temperature_protocol"],
    })
    if (candidate_hash != PROFILE_MANIFEST_SHA256
            or manifest.get("candidate_manifest_sha256") != candidate_hash
            or len(manifest["candidates"]) != 24):
        raise ValueError("profiling candidate manifest hash/count mismatch")
    records_bytes = (root / "records.jsonl").read_bytes()
    if hashlib.sha256(records_bytes).hexdigest() != PROFILE_RECORDS_SHA256:
        raise ValueError("profiling measured-record hash mismatch")
    records = [json.loads(line) for line in records_bytes.decode("utf-8").splitlines()
               if line.strip()]
    if len(records) != len(manifest["candidates"]):
        raise ValueError("profiling record count mismatch")
    derived = []
    for record, candidate in zip(records, manifest["candidates"]):
        if (tuple(record.get(key) for key in (
                "circuit_type", "circuit_id", "configuration_id", "run_id")) != expected
                or record.get("candidate_manifest_sha256") != candidate_hash
                or any(record.get(key) != candidate[key] for key in (
                    "sample_id", "sampling_source", "params", "normalized_params"))
                or any(type(record.get(key)) is not bool for key in (
                    "parameter_valid", "simulation_valid", "measurement_valid", "functional_valid"))
                or record.get("meets_spec") is not None):
            raise ValueError("profiling record identity/validity mismatch")
        metrics = record.get("metrics") or {}
        voltage = metrics.get("reference_voltage_v")
        tc = metrics.get("temperature_coefficient_ppm_per_c")
        if (type(voltage) not in (int, float) or not math.isfinite(voltage)
                or type(tc) not in (int, float) or not math.isfinite(tc)):
            raise ValueError("profiling record lacks finite VREF/TC")
        error = abs(voltage - TARGET_V) / TARGET_V
        eligible = all(record[key] is True for key in (
            "parameter_valid", "simulation_valid", "measurement_valid", "functional_valid"))
        derived.append({
            "sample_id": record["sample_id"], "sampling_source": record["sampling_source"],
            "params": dict(record["params"]), "reference_voltage_v": voltage,
            "reference_voltage_relative_error": error,
            "temperature_coefficient_ppm_per_c": tc,
            "s0_feasible": eligible and check_meets_spec({
                "reference_voltage_relative_error": error,
                "temperature_coefficient_ppm_per_c": tc,
            }, S0_SPECS)["meets_spec"] is True,
        })
    return {"configuration_id": CONFIGURATION_ID, "target_profile_id": TARGET_PROFILE_ID,
            "candidate_manifest_sha256": candidate_hash,
            "records_sha256": PROFILE_RECORDS_SHA256, "records_count": len(derived),
            "s0_feasible_profile_ids": [row["sample_id"] for row in derived if row["s0_feasible"]],
            "rows": derived, "data_role": "target_evidence_only_not_d0"}


def prepare_independent_d0(runtime: Any, config: Mapping[str, Any],
                           profile_dir: str | Path = PROFILE_PATH) -> dict[str, Any]:
    """Preview the existing V3 sampler and reject profiling-vector overlap."""
    validate_s0_config(config)
    if runtime.configuration_id != CONFIGURATION_ID:
        raise ValueError("Book625 runtime identity mismatch")
    evidence = read_profile_evidence(profile_dir)
    data = config["data"]
    samples = _generate_samples(
        runtime.param_template, sampling_mode=data["sampling_mode"],
        seed=data["seed"], n_samples=data["n_samples"],
        n_local=data["n_local"], n_global=data["n_global"],
        local_radius=None, local_factor=data["local_factor"],
        center_params=data["initial_anchor"]["params"],
    )
    samples[0] = {**samples[0], "sampling_source": "nominal",
                  "anchor_source": "nominal",
                  "anchor_sample_id": str(data["initial_anchor"]["sample_id"])}
    names = ("R0", "R1", "R2")
    def vector(params: Mapping[str, Any]) -> tuple[str, ...]:
        return tuple(float(params[name]).hex() for name in names)
    profile_vectors = {vector(row["params"]) for row in evidence["rows"]}
    overlap = [row["sample_id"] for row in samples[1:]
               if vector(row["params"]) in profile_vectors]
    if len(samples) != 20 or overlap:
        raise ValueError(f"independent D0 sample count/overlap invalid: {overlap}")
    return {"samples": samples, "profile_evidence": evidence,
            "non_nominal_profile_overlap_ids": overlap,
            "sampling": {key: data[key] for key in (
                "sampling_mode", "seed", "n_samples", "n_local", "n_global", "local_factor")},
            "data_role": "independent_future_d0_plan_not_evaluated"}


def finalize_d0_records(records: list[dict[str, Any]], plan: Mapping[str, Any],
                        runtime: Any, config: Mapping[str, Any]) -> dict[str, Any]:
    """Attach Book625 identity after newly evaluating exactly the previewed plan."""
    planned = plan["samples"]
    if len(records) != len(planned) or any(
        record["sample_id"] != sample["sample_id"]
        or record["params"] != sample["params"]
        for record, sample in zip(records, planned)
    ):
        raise ValueError("Book625 D0 results differ from the reviewed independent plan")
    for record in records:
        record.update({
            "circuit_id": runtime.circuit_id,
            "circuit_type": runtime.circuit_type,
            "configuration_id": runtime.configuration_id,
            "target_profile_id": config["target_profile_id"],
            "reference_voltage_target_v": config["reference_voltage_target_v"],
            "data_source": record.get("data_source", "independent_d0_new_evaluation"),
            "candidate_id": record["sample_id"],
            "sampling_seed": config["data"]["seed"],
            "sampling_mode": config["data"]["sampling_mode"],
            "profiling_candidate_manifest_sha256": plan[
                "profile_evidence"]["candidate_manifest_sha256"],
            "profiling_records_sha256": plan["profile_evidence"]["records_sha256"],
        })
        record["status"].setdefault("measurement_valid", None)
        record["failure_reason"] = (
            record.get("failure_reasons") or [None])[0]
    feasibility = summarize_d0_feasibility(records, config)
    feasible_ids = set(feasibility["s0_feasible_candidate_ids"])
    if any(((record.get("status") or {}).get("meets_spec") is True)
           != (record["sample_id"] in feasible_ids) for record in records):
        raise ValueError("Book625 D0 evaluator and derived S0 feasibility disagree")
    return {
        "configuration_id": runtime.configuration_id,
        "target_profile_id": config["target_profile_id"],
        "reference_voltage_target_v": config["reference_voltage_target_v"],
        "target_specs": dict(config["target_specs"]),
        "profiling_candidate_manifest_sha256": plan[
            "profile_evidence"]["candidate_manifest_sha256"],
        "profiling_records_sha256": plan["profile_evidence"]["records_sha256"],
        "profiling_is_target_evidence_only": True,
        "feasibility": feasibility,
    }


def summarize_d0_feasibility(records: list[Mapping[str, Any]],
                             config: Mapping[str, Any]) -> dict[str, Any]:
    """Derived report only; never modifies the measured D0 rows."""
    validate_s0_config(config)
    rows = []
    for record in records:
        if (record.get("configuration_id") != CONFIGURATION_ID
                or record.get("target_profile_id") != TARGET_PROFILE_ID):
            raise ValueError("D0 record target/configuration identity mismatch")
        status = record.get("status") or {}
        metrics = record.get("metrics") or {}
        voltage = metrics.get("reference_voltage_v")
        tc = metrics.get("temperature_coefficient_ppm_per_c")
        reported_error = metrics.get("reference_voltage_relative_error")
        error = (abs(voltage - TARGET_V) / TARGET_V
                 if type(voltage) in (int, float) and math.isfinite(voltage) else None)
        if (error is not None and reported_error is not None
                and (type(reported_error) not in (int, float)
                     or not math.isfinite(reported_error)
                     or not math.isclose(error, reported_error, rel_tol=1e-10, abs_tol=1e-12))):
            raise ValueError("D0 relative error does not match the fixed S0 voltage")
        gates = all(status.get(key) is True for key in (
            "parameter_valid", "simulation_valid", "measurement_valid", "functional_valid"))
        feasible = (gates and error is not None and reported_error is not None
                    and type(tc) in (int, float) and math.isfinite(tc)
                    and check_meets_spec({
                        "reference_voltage_relative_error": error,
                        "temperature_coefficient_ppm_per_c": tc,
                    }, S0_SPECS)["meets_spec"] is True)
        rows.append({"sample_id": record["sample_id"], "error": error,
                     "tc": tc, "valid": gates, "feasible": feasible})
    valid = [row for row in rows if row["valid"] and row["error"] is not None
             and type(row["tc"]) in (int, float) and math.isfinite(row["tc"])]
    feasible = [row for row in rows if row["feasible"]]
    return {
        "configuration_id": CONFIGURATION_ID, "target_profile_id": TARGET_PROFILE_ID,
        "requested_samples": config["data"]["n_samples"],
        "attempted_samples": len(records),
        "completed_samples": sum((record.get("status") or {}).get("simulation_valid") is True for record in records),
        "parameter_valid_samples": sum((record.get("status") or {}).get("parameter_valid") is True for record in records),
        "simulation_valid_samples": sum((record.get("status") or {}).get("simulation_valid") is True for record in records),
        "measurement_valid_samples": sum((record.get("status") or {}).get("measurement_valid") is True for record in records),
        "functional_valid_samples": sum((record.get("status") or {}).get("functional_valid") is True for record in records),
        "s0_feasible_count": len(feasible),
        "s0_feasible_candidate_ids": [row["sample_id"] for row in feasible],
        "best_voltage_error_candidate_id": min(valid, key=lambda row: row["error"])["sample_id"] if valid else None,
        "best_tc_candidate_id": min(valid, key=lambda row: row["tc"])["sample_id"] if valid else None,
        "best_joint_s0_candidate_id": min(feasible, key=lambda row: (
            row["error"] / 0.01 + row["tc"] / 100.0, row["sample_id"]))["sample_id"] if feasible else None,
        "independent_d0_satisfies_s0": bool(feasible),
        "next_target_decision": "human_review_s1_candidate" if feasible else "human_review_retain_s0",
        "target_frozen_for_al": False,
    }


def load_s0_config() -> dict[str, Any]:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    validate_s0_config(config)
    return config
