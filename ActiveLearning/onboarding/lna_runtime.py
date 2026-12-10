"""Frozen LNA Ideal-stage runtime and fail-closed physical process boundary.

Importing this module, building a runtime, and validating targets are offline.
Only ``LNAProductionEvaluator.evaluate`` launches a physical child.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from typing import Any, Mapping
from uuid import uuid4

import yaml

from ActiveLearning.InitializeD0.validation import validate_parameters

from .errors import AutoConfigError
from .models import ActiveLearningCircuitConfig, RuntimeBinding, RuntimeParameter
from .lna_profiling_v1 import EXPERIMENTS, ROOT, preflight


TARGET_RECEIPT_SHA256 = "19add843b9ca614c69fec72cbadf791cb7a693c433194c50679fa0e66c7b06d9"
V2_TARGET_RECEIPT_SHA256 = "208bdea16052925e1bf8d5579f5fefddec05d4d780a7e47bbaa42fbead06d86e"
TIMEOUT_SECONDS = 120.0
_TARGETS = {
    "circuit_0330": {
        "voltage_gain_at_target_db": (">=", 20.0, "dB"),
        "usable_bandwidth_hz": (">=", 20000000.0, "Hz"),
        "noise_figure_at_target_db": ("<=", 11.0, "dB"),
        "dc_supply_power_w": ("<=", 0.00105, "W"),
    },
    "circuit_0333": {
        "min_in_band_voltage_gain_db": (">=", 20.0, "dB"),
        "max_in_band_noise_figure_db": ("<=", 3.5, "dB"),
        "dc_supply_power_w": ("<=", 0.001, "W"),
    },
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _durable_json(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _event(path: Path, **payload: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **payload},
                                allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_formal_lna(circuit_id: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Check original bytes and all fixed target values before constructing runtime."""
    if circuit_id not in _TARGETS:
        raise AutoConfigError("LNA circuit_0343 is blocked: IB1 source direction is unresolved")
    if _sha(EXPERIMENTS / "formal_targets_v1_receipt.json") != TARGET_RECEIPT_SHA256:
        raise AutoConfigError("LNA formal target receipt hash mismatch")
    receipt = json.loads((EXPERIMENTS / "formal_targets_v1_receipt.json").read_text(encoding="utf-8"))
    entry = receipt["circuits"][circuit_id]
    target_path = (ROOT / entry["target_path"]).resolve()
    if (not target_path.is_relative_to(EXPERIMENTS.resolve())
            or _sha(target_path) != entry["target_sha256"]):
        raise AutoConfigError("LNA formal target file hash/path mismatch")
    target = json.loads(target_path.read_text(encoding="utf-8"))
    condition, binding, _ = preflight(circuit_id)
    if (target.get("schema") != "lna_formal_targets_v1"
            or target.get("experiment_stage") != "ideal"
            or target.get("target_generation_method") != "manually_selected_from_joint_physical_profiling"
            or target.get("circuit_id") != circuit_id or target.get("mode") != condition["mode"]
            or target.get("operating_condition_receipt_sha256") != receipt["formal_operating_conditions_receipt_sha256"]
            or target.get("parameter_binding_receipt_sha256") != receipt["profiling_parameter_binding_receipt_sha256"]
            or target.get("operating_condition_config_sha256") != _sha(EXPERIMENTS / circuit_id / "formal_operating_conditions_v1.yaml")
            or target.get("parameter_binding_config_sha256") != _sha(EXPERIMENTS / circuit_id / "profiling_parameter_binding_v1.yaml")):
        raise AutoConfigError("LNA target and frozen source identity mismatch")
    profiling = EXPERIMENTS / circuit_id / "profiling_v1" / "hash_receipt.json"
    if _sha(profiling) != target["profiling_receipt_sha256"]:
        raise AutoConfigError("LNA target Profiling provenance mismatch")
    if circuit_id == "circuit_0330":
        if (_sha(EXPERIMENTS / circuit_id / "profiling_v1" / "bandwidth_analysis_gain20db_v1.json")
                != target["bandwidth_analysis_sha256"]
                or target["bandwidth_semantics"] != {
                    "implementation": "ActiveLearning.InitializeD0.evaluator.lna_measurement_core.usable_bandwidth",
                    "target_frequency_hz": 158489319.24611065, "gain_threshold_db": 20.0,
                }):
            raise AutoConfigError("LNA tuned bandwidth provenance/semantics mismatch")
    expected = _TARGETS[circuit_id]
    if set(target["targets"]) != set(expected) or any(
            target["targets"][name] != {"operator": op, "value": value, "unit": unit}
            for name, (op, value, unit) in expected.items()):
        raise AutoConfigError("LNA formal metric schema or target changed")
    condition = dict(condition)
    condition["targets"] = {
        "min_" + name if name in {"voltage_gain_at_target_db", "usable_bandwidth_hz", "in_band_voltage_gain_db"}
        else "max_" + name if name in {"noise_figure_at_target_db", "in_band_noise_figure_db"}
        else "max_dc_supply_power_w": value
        for name, (_op, value, _unit) in expected.items()
    }
    # The broadband gain/NF metric names already have a min_/max_ prefix.
    if circuit_id == "circuit_0333":
        condition["targets"] = {
            "min_in_band_voltage_gain_db": 20.0,
            "max_in_band_noise_figure_db": 3.5,
            "max_dc_supply_power_w": 0.001,
        }
    return condition, binding, target


def load_al_target_v2(circuit_id: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify the non-blind V2 target and its unchanged V1 physical/D0 sources."""
    condition, binding, source_target = load_formal_lna(circuit_id)
    receipt_path = EXPERIMENTS / "formal_targets_v2_al_integration_receipt.json"
    if _sha(receipt_path) != V2_TARGET_RECEIPT_SHA256:
        raise AutoConfigError("LNA Target V2 receipt hash mismatch")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("schema") != "LNA_TARGET_V2_AL_INTEGRATION_RECEIPT"
            or receipt.get("target_version") != "LNA_TARGET_V2_AL_INTEGRATION"
            or receipt.get("source_v1_target_receipt_sha256") != TARGET_RECEIPT_SHA256
            or receipt.get("formal_operating_conditions_receipt_sha256")
            != source_target["operating_condition_receipt_sha256"]
            or receipt.get("profiling_parameter_binding_receipt_sha256")
            != source_target["parameter_binding_receipt_sha256"]):
        raise AutoConfigError("LNA Target V2 receipt/source mismatch")
    entry = receipt["circuits"][circuit_id]
    target_path = (ROOT / entry["target_path"]).resolve()
    if (target_path != (EXPERIMENTS / circuit_id / "formal_targets_v2_al_integration.json").resolve()
            or _sha(target_path) != entry["target_sha256"]):
        raise AutoConfigError("LNA Target V2 file identity mismatch")
    target = json.loads(target_path.read_text(encoding="utf-8"))
    expected = {name: dict(spec) for name, spec in source_target["targets"].items()}
    nf_name = ("noise_figure_at_target_db" if circuit_id == "circuit_0330"
               else "max_in_band_noise_figure_db")
    expected[nf_name]["value"] = 10.85 if circuit_id == "circuit_0330" else 0.9
    source_d0 = ROOT / "ActiveLearning/InitializeD0/examples/LNA" / circuit_id / "d0"
    d0_receipt = json.loads((source_d0 / "d0_receipt.json").read_text(encoding="utf-8"))
    for filename in ("lna_ideal_formal_v1_seed42.jsonl", "lna_ideal_formal_v1_seed42.csv",
                     "lna_ideal_formal_v1_seed42_initialization.json"):
        if _sha(source_d0 / filename) != d0_receipt.get("artifacts_sha256", {}).get(filename):
            raise AutoConfigError("LNA Target V2 original D0 artifact hash mismatch")
    if (target.get("schema") != "lna_formal_targets_v2_al_integration"
            or target.get("target_version") != "LNA_TARGET_V2_AL_INTEGRATION"
            or target.get("circuit_id") != circuit_id
            or target.get("mode") != source_target["mode"]
            or target.get("purpose") != "active_learning_runtime_integration_validation"
            or target.get("selection_method") != "post_D0_offline_target_tightening"
            or target.get("benchmark_status") != "non_blind_integration_experiment"
            or target.get("targets") != expected
            or any(target.get(key) != source_target.get(key) for key in (
                "operating_condition_receipt_sha256", "operating_condition_config_sha256",
                "parameter_binding_receipt_sha256", "parameter_binding_config_sha256",
                "profiling_receipt_sha256"))
            or (circuit_id == "circuit_0330" and any(
                target.get(key) != source_target.get(key) for key in (
                    "bandwidth_analysis_sha256", "bandwidth_semantics")))
            or target.get("source_v1_target_receipt_sha256") != TARGET_RECEIPT_SHA256
            or target.get("existing_d0_receipt_sha256") != _sha(source_d0 / "d0_receipt.json")
            or target.get("existing_d0_jsonl_sha256") != _sha(source_d0 / "lna_ideal_formal_v1_seed42.jsonl")
            or d0_receipt.get("formal_target_receipt_sha256") != TARGET_RECEIPT_SHA256
            or entry.get("existing_d0_receipt_sha256") != target["existing_d0_receipt_sha256"]
            or entry.get("existing_d0_jsonl_sha256") != target["existing_d0_jsonl_sha256"]
            or target.get("evidence", {}).get("joint_feasible_profiling_sample_ids")
            != entry.get("joint_profiling_success_sample_ids")
            or target.get("evidence", {}).get("existing_formal_d0_joint_successes") != 0):
        raise AutoConfigError("LNA Target V2 frozen source/threshold mismatch")
    condition = dict(condition)
    condition["targets"] = dict(condition["targets"])
    condition["targets"]["max_" + nf_name if circuit_id == "circuit_0330" else nf_name] = expected[nf_name]["value"]
    return condition, binding, target


@dataclass(frozen=True)
class LNASemanticMapping:
    circuit_id: str
    mode: str

    def to_dict(self) -> dict[str, str]:
        return {"circuit_id": self.circuit_id, "mode": self.mode,
                "input_port": "VIN1", "output_port": "VOUT1"}


class LNACandidateBuilder:
    def __init__(self, template: dict[str, Any]):
        self.template = template

    def expand_candidate(self, params: Mapping[str, Any]) -> dict[str, float]:
        result = validate_parameters(params, self.template)
        if not result["parameter_valid"]:
            raise ValueError("; ".join(result["violations"]))
        return {key: float(value) for key, value in params.items()}


def build_lna_circuit_config(circuit_type: str, circuit_id: str, *,
                             repository_root: str | Path | None = None,
                             runtime_provider: Any) -> ActiveLearningCircuitConfig:
    if circuit_type != "LNA" or (repository_root is not None
                                  and Path(repository_root).resolve() != ROOT.resolve()):
        raise AutoConfigError("LNA requires the reviewed repository and circuit type")
    condition, binding, target = load_formal_lna(circuit_id)
    entries = binding["optimizable_parameters"]
    parameters = []
    runtime_parameters = []
    for item in entries:
        name = item["name"]
        device = name.split("_", 1)[1] if name.startswith(("W_", "L_")) else name
        field = name[0]
        parameters.append({"name": name, "parameter_id": f"{device}.{field}",
                           "device_instance": device, "parameter_kind": field,
                           "nominal_value": item["nominal"], "unit": item["unit"],
                           "variable_type": "continuous", "optimization_eligible": True,
                           "admissible_range": {"lower": item["lower"], "upper": item["upper"],
                                                "scale": item["scale"], "transform": None,
                                                "fixed_sign": None}, "discrete_options": []})
        binding_ref = RuntimeBinding(f"{device}.{field}", device, field, name,
                                     device, "device_instance", True)
        runtime_parameters.append(RuntimeParameter(name, "device_parameter", item["nominal"],
                                                   item["lower"], item["upper"], "continuous",
                                                   item["unit"], item["scale"], None, None,
                                                   (binding_ref,)))
    template = {"schema_version": "parameter_template_v1",
                "circuit": {"circuit_type": "LNA", "circuit_id": circuit_id,
                            "simulation_environment": "ideal"},
                "parameters": parameters,
                "optimization_space": {"variables": [item["name"] for item in entries],
                                       "effective_dimension_after_binding": len(entries)},
                "bindings": [], "constraints": [],
                "provenance": {"formal_target_receipt_sha256": TARGET_RECEIPT_SHA256,
                               "parameter_binding_receipt_sha256": target["parameter_binding_receipt_sha256"]}}
    base = ROOT / "dataset" / circuit_id
    template_path = runtime_provider.performance_template_path(ROOT / "ActiveLearning")
    if not template_path.is_file():
        raise AutoConfigError("LNA performance template missing")
    return ActiveLearningCircuitConfig(
        circuit_id=circuit_id, circuit_type="LNA",
        topology_path=base / "topology" / f"{circuit_id}.py",
        ideal_parameter_path=base / "simulation" / "parameter" / "ideal_param.yaml",
        stage_a_rows=tuple(entries), stage_b_search_space=binding,
        runtime_parameters=tuple(runtime_parameters), param_template=template,
        semantic_mapping=LNASemanticMapping(circuit_id, condition["mode"]), adapter=None,
        candidate_builder=LNACandidateBuilder(template), runtime_provider=runtime_provider,
        operating_conditions=condition, testbench_config={
            "formal_config": condition,
            "formal_target_specs": target["targets"],
            "formal_target_receipt_sha256": TARGET_RECEIPT_SHA256,
            "physical_attempt_timeout_seconds": TIMEOUT_SECONDS,
            "physical_output_root": str(ROOT / "ActiveLearning" / "results" / "lna_production_v1" / circuit_id),
        }, performance_template_path=template_path, auto_bound=len(entries), unresolved=(),
        configuration_id=f"lna_{circuit_id}_ideal_formal_targets_v1",
    )


def validate_lna_experiment(config: Mapping[str, Any], runtime: ActiveLearningCircuitConfig,
                            config_path: Path) -> None:
    """Refuse target drift and accidental D0 regeneration before any physical call."""
    cid = runtime.circuit_id
    condition, binding, target = load_formal_lna(cid)
    config_dir = ROOT / "ActiveLearning" / "InitializeD0" / "examples" / "LNA" / cid
    canonical = config_dir / "active_learning_config.yaml"
    compact = config_dir / "active_learning_compact_v1.yaml"
    v2_path = config_dir / "active_learning_compact_v2_al_integration.yaml"
    pathfix_path = config_dir / "active_learning_compact_v2_pathfix_v1.yaml"
    if config_path.resolve() in {v2_path.resolve(), pathfix_path.resolve()}:
        v2_condition, _v2_binding, v2_target = load_al_target_v2(cid)
        expected = yaml.safe_load(compact.read_text(encoding="utf-8"))
        expected["al_experiment_id"] = "lna_target_v2_al_integration"
        expected["circuit_info"]["formal_target_specs"] = v2_target["targets"]
        expected["target_status"] = "LNA_TARGET_V2_AL_INTEGRATION"
        expected["formal_target_receipt_sha256"] = V2_TARGET_RECEIPT_SHA256
        expected["target_specs"] = v2_target["targets"]
        pathfix = config_path.resolve() == pathfix_path.resolve()
        if pathfix:
            expected["al_experiment_id"] = "lna_target_v2_al_integration_pathfix"
        namespace = ("lna_target_v2_al_integration_pathfix" if pathfix
                     else "lna_target_v2_al_integration")
        expected["output"]["runs_root"] = f"ActiveLearning/runs/{namespace}/{cid}"
        if config != expected:
            raise AutoConfigError("LNA Target V2 config differs from frozen compact V1 algorithm/D0 contract")
        runtime.operating_conditions.update(v2_condition)
        runtime.testbench_config.update({
            "formal_config": v2_condition,
            "formal_target_specs": v2_target["targets"],
            "formal_target_receipt_sha256": V2_TARGET_RECEIPT_SHA256,
        })
        return
    compact_mode = config_path.resolve() == compact.resolve()
    data = config.get("data") or {}
    al = config.get("active_learning") or {}
    physical = config.get("physical_execution") or {}
    nominal = {item["name"]: item["nominal"] for item in binding["optimizable_parameters"]}
    operating_summary = {
        "temperature_c": condition["temperature_c"],
        "external_load": condition["load_condition"]["external_load"],
        "model": condition["model_condition"]["model"],
    }
    if target["mode"] == "tuned":
        operating_summary.update({
            "f_target_hz": condition["frequency_condition"]["target_frequency_hz"],
            "source_ohm": condition["source_condition"]["resistance_ohm"],
        })
    else:
        operating_summary.update({
            "band_hz": [condition["frequency_condition"]["band_low_hz"],
                        condition["frequency_condition"]["band_high_hz"]],
            "R0_fixed_ohm": 10000.0,
        })
    circuit_info = {
        "circuit_type": "LNA", "circuit_id": cid,
        "mode": target["mode"], "experiment_stage": "ideal",
    }
    if compact_mode:
        circuit_info.update({
            "prompt_version": "generic_compact_v1",
            "operating_summary": operating_summary,
            "formal_target_specs": target["targets"],
        })
    if (config_path.resolve() not in {canonical.resolve(), compact.resolve()}
            or config.get("configuration_id") != runtime.configuration_id
            or config.get("target_status") != "frozen_manual_joint_profiling_v1"
            or config.get("performance_target_selected") is not True
            or config.get("formal_target_receipt_sha256") != TARGET_RECEIPT_SHA256
            or config.get("circuit_info") != circuit_info
            or config.get("target_specs") != target["targets"]
            or data.get("d0_mode") != "independent"
            or data.get("d0_path_relative_to") != "config"
            or data.get("d0_path") != "d0/lna_ideal_formal_v1_seed42.jsonl"
            or data.get("initialize_if_missing") is not False
            or (data.get("sampling_mode"), data.get("seed"), data.get("n_samples"),
                data.get("n_local"), data.get("n_global"), data.get("local_factor"))
            != ("v3", 42, 20, 10, 9, 1.25)
            or data.get("initial_anchor") != {"source": "nominal",
                                              "sample_id": f"lna_{cid[-4:]}_binding_nominal_v1",
                                              "params": nominal}
            or al.get("max_iterations") != 5
            or al.get("stop_on_meets_spec") is not True
            or al.get("acquisition_mode") != "conservative_feasibility"
            or al.get("committee_size") != 5
            or al.get("retrieval_k") != 3
            or al.get("prediction_prompt_version") != (
                "generic_compact_v1" if compact_mode else None)
            or physical != {"attempt_timeout_seconds": 120, "automatic_retries": 0}
            or (config.get("output") or {}).get("runs_root")
            != f"ActiveLearning/runs/lna_ideal_v1/{cid}"):
        raise AutoConfigError("LNA production config differs from frozen Ideal-stage contract")


def _failed_evaluation(config: Mapping[str, Any], params: Mapping[str, Any], reason: str,
                       attempt_dir: Path) -> dict[str, Any]:
    from ActiveLearning.InitializeD0.evaluator.lna_evaluator import LNAEvaluator

    # A fake backend avoids another physical call while retaining all V1 fields.
    failed = LNAEvaluator(config, backend=lambda *_args, **_kwargs: {
        "simulation_valid": False, "failure_reasons": [reason]}).evaluate(params)
    failed["meets_spec"] = False
    failed["diagnostics"]["physical_attempt_dir"] = str(attempt_dir)
    return failed


def _native_attempts(attempt_dir: Path) -> dict[str, Any]:
    """Recover pre-call analysis attempts even when the child was killed."""
    counts = {stage: 0 for stage in ("op", "ac", "noise")}
    failures = {stage: 0 for stage in counts}
    for ledger in attempt_dir.glob("evaluation_*/physical_attempts.jsonl"):
        for line in ledger.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            stage = event.get("stage")
            if event.get("event") == "physical_started":
                if stage not in counts:
                    raise AutoConfigError("LNA native ledger contains unknown analysis stage")
                counts[stage] += 1
            elif event.get("event") == "physical_failed":
                if stage not in failures:
                    raise AutoConfigError("LNA native ledger contains unknown failed stage")
                failures[stage] += 1
    return {"attempts": counts, "failures": failures}


class LNAProductionEvaluator:
    """One child per candidate, one persistent pre-launch attempt, zero retries."""

    def __init__(self, runtime: ActiveLearningCircuitConfig, *, supervisor=None):
        self.runtime = runtime
        self.supervisor = supervisor

    def evaluate(self, params: Mapping[str, Any]) -> dict[str, Any]:
        cid = self.runtime.circuit_id
        target_receipt = self.runtime.testbench_config["formal_target_receipt_sha256"]
        if target_receipt == V2_TARGET_RECEIPT_SHA256:
            config, _binding, _target = load_al_target_v2(cid)
        elif target_receipt == TARGET_RECEIPT_SHA256:
            config, _binding, _target = load_formal_lna(cid)
        else:
            raise AutoConfigError("LNA unknown target receipt")
        params = self.runtime.candidate_builder.expand_candidate(params)
        timeout = self.runtime.testbench_config["physical_attempt_timeout_seconds"]
        if timeout != TIMEOUT_SECONDS:
            raise AutoConfigError("LNA physical timeout differs from frozen 120 seconds")
        output_root = Path(self.runtime.testbench_config["physical_output_root"])
        output_root.mkdir(parents=True, exist_ok=True)
        attempt_dir = output_root / ("attempt_" + uuid4().hex)
        attempt_dir.mkdir(exist_ok=False)
        nonce = secrets.token_hex(16)
        param_hash = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        logical_raw = self.runtime.testbench_config.get("physical_logical_run_directory")
        logical = Path(logical_raw) if logical_raw is not None else None
        if logical is not None:
            identity = json.loads((logical / "physical_runtime_identity.json").read_text(encoding="utf-8"))
            if (identity.get("physical_work_root") != str(output_root.resolve())
                    or identity.get("logical_run_directory") != str(logical.resolve())):
                raise AutoConfigError("LNA physical/logical work-root mapping mismatch")
            _event(logical / "physical_attempts_index.jsonl", event="attempt_claimed",
                   physical_attempt_dir=str(attempt_dir), logical_run_directory=str(logical),
                   attempt_id=attempt_dir.name, parameter_sha256=param_hash)
        request = attempt_dir / "request.json"
        _durable_json(request, {"circuit_id": cid, "params": params,
                                "parameter_sha256": param_hash,
                                "target_receipt_sha256": target_receipt,
                                "condition_sha256": _sha(EXPERIMENTS / cid / "formal_operating_conditions_v1.yaml"),
                                "nonce_sha256": hashlib.sha256(nonce.encode()).hexdigest()})
        ledger = attempt_dir / "attempts.jsonl"
        _event(ledger, event="physical_started", circuit_id=cid, parameter_values=params,
               parameter_sha256=param_hash, condition_sha256=_sha(EXPERIMENTS / cid / "formal_operating_conditions_v1.yaml"),
               target_receipt_sha256=target_receipt, attempt=1, timeout_seconds=timeout,
               retries=0, stages=["op", "ac", "noise"])
        command = [str(Path(sys.executable).resolve()), "-m", "ActiveLearning.onboarding.lna_runtime",
                   "--worker", str(request)]
        environment = dict(os.environ)
        environment["LNA_PRODUCTION_WORKER_NONCE"] = nonce
        if self.supervisor is None:
            from ActiveLearning.windows_job_isolation import run_in_job
            supervisor = run_in_job
        else:
            supervisor = self.supervisor
        start = time.monotonic()
        try:
            completed = supervisor(command, cwd=ROOT, timeout=timeout, environment=environment)
            _durable_json(attempt_dir / "worker_process.json", {
                "exit_code": completed.returncode,
                "job_evidence": getattr(completed, "job_evidence", None),
                "stdout": completed.stdout, "stderr": completed.stderr})
            result_path = attempt_dir / "result.json"
            if completed.returncode == 0 and result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                status = "completed" if result.get("simulation_valid") is True else "evaluation_failed"
            else:
                status = "worker_failed"
                result = _failed_evaluation(config, params, "worker_exit_or_missing_result", attempt_dir)
        except subprocess.TimeoutExpired:
            status = "timeout"
            result = _failed_evaluation(config, params, "timeout", attempt_dir)
        except BaseException as error:
            _event(ledger, event="supervision_uncertain", reason=f"{type(error).__name__}: {error}")
            raise  # Child termination or durable evidence may be uncertain: fail closed.
        result["diagnostics"] = {**result.get("diagnostics", {}),
                                 "physical_attempt_dir": str(attempt_dir),
                                 "physical_attempt_status": status,
                                 "physical_attempt_timeout_seconds": timeout}
        native = _native_attempts(attempt_dir)
        result["analysis_count"] = native["attempts"]
        result["simulation_cost"] = {
            "physical_analysis_count": sum(native["attempts"].values()),
            "monetary_cost": None,
        }
        result["diagnostics"]["native_analysis_failures"] = native["failures"]
        if status not in {"completed", "evaluation_failed"}:
            result.update(simulation_valid=False, measurement_valid=False,
                          functional_valid=False, meets_spec=False)
        _durable_json(attempt_dir / "parent_result.json", result)
        if logical is not None:
            results = logical / "physical_results"
            results.mkdir(exist_ok=True)
            _durable_json(results / f"{attempt_dir.name[8:]}.json", result)
            _event(logical / "physical_attempts_index.jsonl", event="attempt_finished",
                   physical_attempt_dir=str(attempt_dir), attempt_id=attempt_dir.name,
                   status=status, parameter_sha256=param_hash)
        _event(ledger, event="physical_finished", status=status,
               elapsed_seconds=time.monotonic() - start,
               failure_reason=(result.get("failure_reasons") or [None])[0],
               op_ac_noise_counts=native["attempts"],
               op_ac_noise_failures=native["failures"])
        return result


class LNAFunctionalValidator:
    def __init__(self, runtime: ActiveLearningCircuitConfig):
        self.runtime = runtime

    def validate(self, params, evaluation, *, target_specs=None):
        del params
        if dict(target_specs or {}) != self.runtime.testbench_config["formal_target_specs"]:
            raise AutoConfigError("LNA D0/AL target specs differ from frozen target contract")
        result = dict(evaluation)
        valid = all(result.get(key) is True for key in
                    ("parameter_valid", "simulation_valid", "measurement_valid", "functional_valid"))
        status = {name: bool(result.get(name)) for name in
                  ("parameter_valid", "simulation_valid", "measurement_valid", "functional_valid")}
        status.update(functional_status="valid" if valid else "invalid",
                      meets_spec=result.get("meets_spec") if valid else False)
        return {"metrics": dict(result.get("metrics") or {}), "status": status,
                "failure_reasons": list(result.get("failure_reasons") or []),
                "diagnostics": dict(result.get("diagnostics") or {}),
                "functional_checks": {"measurement_valid": status["measurement_valid"]},
                "spec_checks": dict(result.get("constraints") or {})}


def _worker(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    nonce = os.environ.get("LNA_PRODUCTION_WORKER_NONCE", "")
    if not nonce or hashlib.sha256(nonce.encode()).hexdigest() != request.get("nonce_sha256"):
        raise AutoConfigError("LNA production worker requires parent handshake")
    cid = request["circuit_id"]
    receipt = request.get("target_receipt_sha256")
    if receipt == V2_TARGET_RECEIPT_SHA256:
        config, binding, _target = load_al_target_v2(cid)
    elif receipt == TARGET_RECEIPT_SHA256:
        config, binding, _target = load_formal_lna(cid)
    else:
        raise AutoConfigError("LNA worker target receipt mismatch")
    if (request["condition_sha256"] != _sha(EXPERIMENTS / cid / "formal_operating_conditions_v1.yaml")
            or set(request["params"]) != {item["name"] for item in binding["optimizable_parameters"]}
            or hashlib.sha256(json.dumps(request["params"], sort_keys=True).encode()).hexdigest()
            != request["parameter_sha256"]):
        raise AutoConfigError("LNA worker request/asset identity mismatch")
    from ActiveLearning.InitializeD0.evaluator.lna_evaluator import LNAEvaluator

    result = LNAEvaluator(config, output_root=request_path.parent).evaluate(request["params"])
    _durable_json(request_path.parent / "result.json", result)
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True, help=argparse.SUPPRESS)
    args = parser.parse_args()
    raise SystemExit(_worker(args.worker))
