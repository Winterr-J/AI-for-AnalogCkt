"""Fail-closed, source-locked physical adapter for reviewed SCFilter AL runs.

The only native simulation implementation is SCFilterNativeTransientBackend.
This adapter handles provenance, one-process-per-frequency isolation and budget.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping
from urllib.parse import urlsplit

import numpy as np

from ActiveLearning.InitializeD0.evaluator.sc_filter_backend import (
    SCFilterNativeTransientBackend, SCFilterPhysicalAttemptLedger, _append_fsynced,
)
from ActiveLearning.InitializeD0.evaluator.sc_filter_factory import SCFilterParameterizedFactory, sha256
from ActiveLearning.onboarding.errors import AutoConfigError

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "ActiveLearning/diagnostics/sc_filter_target_calibration_d0_v1"
LIMITED_D0 = ROOT / "ActiveLearning/diagnostics/sc_filter_limited_d0_canary_v1"
NATIVE = ROOT / "ActiveLearning/diagnostics/sc_filter_native_integration_canary_v1"
V2 = ROOT / "ActiveLearning/diagnostics/sc_filter_v2_runtime_cutoff_readiness_canary_v1"
PREFLIGHT = ROOT / "ActiveLearning/diagnostics/sc_filter_0647_al_runtime_backend_preflight_v1"
AL_ROOT = ROOT / "ActiveLearning/diagnostics/sc_filter_0647_limited_al_canary_v1"
HYBRID_ROOT = ROOT / "ActiveLearning/diagnostics/sc_filter_0647_limited_al_hybrid_v1"
AL_0650_ROOT = ROOT / "ActiveLearning/diagnostics/sc_filter_0650_limited_al_canary_v1"
HYBRID_0650_ROOT = ROOT / "ActiveLearning/diagnostics/sc_filter_0650_limited_al_hybrid_v1"
CLEAN_HYBRID_0650_ROOT = ROOT / "ActiveLearning/diagnostics/sc_filter_0650_limited_al_hybrid_v1_clean_run_001"
CLEAN_HYBRID_0650_ROOT_002 = ROOT / "ActiveLearning/diagnostics/sc_filter_0650_limited_al_hybrid_v1_clean_run_002"
HISTORICAL = (NATIVE, LIMITED_D0, CALIBRATION, V2)
BACKEND_SOURCE = ROOT / "ActiveLearning/InitializeD0/evaluator/sc_filter_backend.py"
EVALUATOR_SOURCE = ROOT / "ActiveLearning/InitializeD0/evaluator/sc_filter_evaluator.py"
FREQUENCIES = (50000.0, 250000.0)
EXPERIMENT_ID = "sc_filter_0647_limited_al_canary_v1"
HYBRID_EXPERIMENT_ID = "sc_filter_0647_limited_al_hybrid_v1"
EXPECTED_D0_SHA256 = "b92ac306cdcc90b385ca0044a18e26dd64b89a126adef2ef3bb43bcc05ed8a55"
EXPERIMENT_0650_ID = "sc_filter_0650_limited_al_canary_v1"
HYBRID_0650_EXPERIMENT_ID = "sc_filter_0650_limited_al_hybrid_v1"
CLEAN_HYBRID_0650_EXPERIMENT_ID = "sc_filter_0650_limited_al_hybrid_v1_clean_run_001"
CLEAN_HYBRID_0650_EXPERIMENT_ID_002 = "sc_filter_0650_limited_al_hybrid_v1_clean_run_002"
EXPECTED_0650_D0_SHA256 = "ed6048687234c8e8b46119c0bf61057287539bd6a9582ef508c3c1e99ca55d62"
EXPECTED_0650_CONFIG_SHA256 = "978437147008645327a15a5714d094df98221405dfb59d078801e9f1d74ce7cd"
FREQUENCIES_0650 = (50000.0, 200000.0)


def _frequencies(circuit_id: str) -> tuple[float, float]:
    if circuit_id == "circuit_0647":
        return FREQUENCIES
    if circuit_id == "circuit_0650":
        return FREQUENCIES_0650
    raise AutoConfigError("SCFilter AL circuit not reviewed")


def _experiment_id(circuit_id: str, directory: Path) -> str:
    if circuit_id == "circuit_0650":
        if directory == CLEAN_HYBRID_0650_ROOT_002.resolve():
            return CLEAN_HYBRID_0650_EXPERIMENT_ID_002
        if directory == CLEAN_HYBRID_0650_ROOT.resolve():
            return CLEAN_HYBRID_0650_EXPERIMENT_ID
        return (HYBRID_0650_EXPERIMENT_ID if directory == HYBRID_0650_ROOT.resolve()
                else EXPERIMENT_0650_ID)
    return HYBRID_EXPERIMENT_ID if directory == HYBRID_ROOT.resolve() else EXPERIMENT_ID


class ProvenanceAbort(BaseException):
    """Escape the evaluator's ordinary physical-failure catcher."""


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_native_failure(detail: Any) -> str:
    text = str(detail or "").casefold()
    if "timestep too small" in text:
        return "timestep_too_small"
    if "converg" in text:
        return "convergence_failure"
    if "ngspicecommanderror" in text or "ngspice" in text:
        return "ngspice_run_failure"
    if "postprocessing_failure" in text:
        return "postprocessing_failure"
    return "physical_transient_failure"


def frozen_measurement(runtime: Any, circuit_id: str = "circuit_0647") -> str:
    """Pin the exact calibration measurement contract, not just equivalent probes."""
    cfg = runtime.testbench_config["sc_filter_measurement_config"]
    cfg["measurement"]["required_probe_frequencies_hz"] = list(_frequencies(circuit_id))
    cfg["measurement"]["max_cutoff_refinement_points"] = 0
    freeze = json.loads((CALIBRATION / "plan_freeze.json").read_text(encoding="utf-8"))
    expected = freeze["circuits"][circuit_id]["measurement_config_sha256"]
    if digest(cfg) != expected:
        raise AutoConfigError("SCFilter calibration measurement identity drift")
    return expected


def verify_historical_manifests() -> None:
    """Do not trust a mutable historical ledger merely because it names a hash."""
    fields = {
        NATIVE: ("diagnostic_artifacts_sha256", "physical_attempts.jsonl"),
        LIMITED_D0: ("output_sha256", "physical_attempts.jsonl"),
        CALIBRATION: ("output_files_sha256", "physical_attempts.jsonl"),
        V2: ("outputs_and_test_sha256",
             "ActiveLearning/diagnostics/sc_filter_v2_runtime_cutoff_readiness_canary_v1/physical_attempts.jsonl"),
    }
    for source, (field, key) in fields.items():
        manifest = json.loads((source / "audit_manifest.json").read_text(encoding="utf-8"))
        expected = manifest[field][key]
        if sha256(source / "physical_attempts.jsonl") != expected:
            raise ProvenanceAbort(f"historical physical ledger hash mismatch: {source.name}")


def llm_preflight(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Read actual environment without exposing a credential or making a request."""
    values = os.environ if env is None else env
    provider = values.get("AL_LLM_PROVIDER", "openai").strip().lower()
    if provider == "openai":
        key, model, endpoint = values.get("OPENAI_API_KEY"), values.get("OPENAI_MODEL"), values.get("OPENAI_BASE_URL")
        protocol = "responses"
    elif provider == "gemini":
        key, model, endpoint = values.get("GEMINI_API_KEY"), values.get("GEMINI_MODEL"), values.get("GEMINI_BASE_URL")
        protocol = "chat_completions"
    else:
        key = model = endpoint = None
        protocol = None
    usable = lambda value: isinstance(value, str) and bool(value.strip()) and not value.startswith("YOUR_")
    try:
        parsed = urlsplit(endpoint) if usable(endpoint) else None
        hostname = parsed.hostname if parsed else None
    except ValueError:
        parsed = None
        hostname = None
    endpoint_safe = bool(parsed and parsed.scheme == "https" and hostname
                         and not parsed.username and not parsed.password
                         and not parsed.query and not parsed.fragment)
    provider_explicit = usable(values.get("AL_LLM_PROVIDER"))
    return {
        "provider": provider, "provider_explicit": provider_explicit,
        "protocol": protocol,
        "model": model if usable(model) else None,
        "endpoint_present": usable(endpoint),
        "endpoint_safe": endpoint_safe,
        "endpoint": endpoint if endpoint_safe else None,
        "credential_available": usable(key),
        "request_timeout_seconds": 30.0,
        "sdk_max_retries": 0,
        "adapter_max_attempts": 3,
        "ready": provider_explicit and provider in {"openai", "gemini"} and usable(key) and usable(model)
                 and endpoint_safe,
    }


def physical_ledger_preflight(directory: Path = AL_ROOT) -> None:
    """Check future AL isolation before the first LLM call; never replay a claim."""
    if (directory / "execution_claim.json").exists() or (directory / "physical_attempts.jsonl").exists():
        raise AutoConfigError("SCFILTER_AL_EXPERIMENT_ALREADY_CONSUMED")
    if (PREFLIGHT / "global_physical.lock").exists() or (directory / "native/physical_attempts.lock").exists():
        raise AutoConfigError("SCFILTER_PHYSICAL_BACKEND_NOT_READY")
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / ".ledger_write_probe"
    owned = False
    try:
        fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        owned = True
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write("preflight\n")
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as error:
        raise AutoConfigError("PHYSICAL_LEDGER_NOT_WRITABLE") from error
    finally:
        if owned:
            probe.unlink(missing_ok=True)


def validate_0650_experiment(config: Mapping[str, Any], runtime: Any, d0_path: Path,
                             records: list[Mapping[str, Any]], *, require_llm: bool) -> dict[str, Any]:
    """Pin baseline or independently reviewed 0650 Hybrid before run creation."""
    import yaml
    from copy import deepcopy

    config_path = ROOT / "ActiveLearning/experiments/SCFilter/circuit_0650/limited_al_canary_v1.yaml"
    expected_d0 = CALIBRATION / "circuit_0650_d0.jsonl"
    if not config_path.is_file() or sha256(config_path) != EXPECTED_0650_CONFIG_SHA256:
        raise AutoConfigError("SCFilter 0650 frozen baseline config changed")
    expected = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    is_clean_002 = config.get("al_experiment_id") == CLEAN_HYBRID_0650_EXPERIMENT_ID_002
    is_clean = config.get("al_experiment_id") in {
        CLEAN_HYBRID_0650_EXPERIMENT_ID, CLEAN_HYBRID_0650_EXPERIMENT_ID_002}
    is_hybrid = config.get("al_experiment_id") in {
        HYBRID_0650_EXPERIMENT_ID, CLEAN_HYBRID_0650_EXPERIMENT_ID,
        CLEAN_HYBRID_0650_EXPERIMENT_ID_002}
    if is_hybrid:
        from ActiveLearning.sc_filter_0650_hybrid_expansion import (
            MODE, VERSION, QUOTAS, generator_sha256, grouping_sha256, _reviewed_groups,
        )
        expected = deepcopy(expected)
        expected["al_experiment_id"] = (
            CLEAN_HYBRID_0650_EXPERIMENT_ID_002 if is_clean_002 else
            CLEAN_HYBRID_0650_EXPERIMENT_ID if is_clean else HYBRID_0650_EXPERIMENT_ID)
        expected["data_expansion"] = {
            "mode": MODE, "strategy_version": VERSION,
            "generator_sha256": generator_sha256(),
            "grouping_sha256": grouping_sha256(), "quotas": QUOTAS,
        }
        expected["output"]["runs_root"] = (
            "ActiveLearning/diagnostics/sc_filter_0650_limited_al_hybrid_v1_clean_run_002/runs"
            if is_clean_002 else
            "ActiveLearning/diagnostics/sc_filter_0650_limited_al_hybrid_v1_clean_run_001/runs"
            if is_clean else
            "ActiveLearning/diagnostics/sc_filter_0650_limited_al_hybrid_v1/runs")
    settings, data, budget = (config.get(name) or {} for name in
                              ("active_learning", "data", "sc_filter_execution"))
    if (runtime.circuit_type != "SCFilter" or runtime.circuit_id != "circuit_0650"
            or config != expected
            or config.get("al_experiment_id") != (
                CLEAN_HYBRID_0650_EXPERIMENT_ID_002 if is_clean_002 else
                CLEAN_HYBRID_0650_EXPERIMENT_ID if is_clean else
                HYBRID_0650_EXPERIMENT_ID if is_hybrid else EXPERIMENT_0650_ID)
            or config.get("target_schema_version") != "scfilter_two_point_v2"
            or config.get("filter") != {"type": "highpass"}
            or config.get("sc_filter_two_point") != {
                "reference_frequency_hz": 200000, "comparison_frequency_hz": 50000,
                "target_status": "experimental"}
            or config.get("target_specs") != {
                "reference_gain_db": {"operator": ">=", "value": -24.0},
                "gain_separation_db": {"operator": ">=", "value": 11.8}}
            or settings != {"max_iterations": 5, "stop_on_meets_spec": True,
                            "acquisition_mode": "conservative_feasibility",
                            "context_k": 5, "retrieval_k": 3, "committee_size": 5,
                            "prediction_prompt_version": "v1", "data_expansion_seed": 42}
            or config.get("data_expansion") != expected["data_expansion"]
            or data != {"d0_mode": "reuse", "d0_path_relative_to": "config",
                        "d0_path": "../../../diagnostics/sc_filter_target_calibration_d0_v1/circuit_0650_d0.jsonl",
                        "expected_d0_sha256": EXPECTED_0650_D0_SHA256,
                        "initialize_if_missing": False}
            or budget != {"maximum_candidate_evaluations": 5,
                          "maximum_new_transient_attempts": 10,
                          "per_transient_timeout_seconds": 300,
                          "automatic_spice_retries": 0, "allow_replay": False}
            or config.get("output") != expected["output"]):
        raise AutoConfigError("SCFilter 0650 limited AL configuration contract mismatch")
    if d0_path.resolve() != expected_d0.resolve() or not d0_path.is_file() or sha256(d0_path) != EXPECTED_0650_D0_SHA256:
        raise AutoConfigError("SCFilter 0650 D0 identity mismatch")
    if (len(records) != 20 or sum(r["status"].get("functional_valid") is True for r in records) != 9
            or any(r["status"].get("meets_spec") is True for r in records)):
        raise AutoConfigError("SCFilter 0650 D0 baseline changed or initial target met")
    from ActiveLearning.inverse_design.context_selector import _parse_targets, _usable_metric_values
    from ActiveLearning.performance_prediction.performance_predictor import _filter_usable_records

    target_names = tuple(config["target_specs"])
    parsed = _parse_targets(config["target_specs"])
    if (sum(_usable_metric_values(r, parsed) is not None for r in records) < settings["context_k"]
            or len(_filter_usable_records(records, target_names, require_functional_valid=True))
            < settings["retrieval_k"]):
        raise AutoConfigError("SCFilter 0650 usable history insufficient")
    from ActiveLearning.sc_filter_frozen_d0_reuse import validate_frozen_calibration_reuse

    reuse_identity = validate_frozen_calibration_reuse(
        "circuit_0650", expected_d0_sha256=EXPECTED_0650_D0_SHA256)
    verify_historical_manifests()
    measurement_hash = frozen_measurement(runtime, "circuit_0650")
    factory = SCFilterParameterizedFactory("circuit_0650")
    variables = runtime.param_template["optimization_space"]["variables"]
    if (len(variables) != 72 or set(variables) != set(factory.nominal_params)
            or "VCONT1" in variables or "VCONT1" in factory.fixture.get("bias_v", {})
            or "VCONT1" in factory.fixture.get("bias_a", {})):
        raise AutoConfigError("SCFilter 0650 Stage B or VCONT1 identity drift")
    if is_hybrid:
        _reviewed_groups(factory, tuple(variables))
    # The source-locked factory checks the generated deck for VVCONT1 too.
    factory(factory.nominal_params, FREQUENCIES_0650[0])
    # A zero-call preflight must inspect freshness without creating or
    # consuming the one-use execution claim. The actual launch claims later.
    selected_clean_root = CLEAN_HYBRID_0650_ROOT_002 if is_clean_002 else CLEAN_HYBRID_0650_ROOT
    if is_clean and selected_clean_root.exists() and any(selected_clean_root.iterdir()):
        raise AutoConfigError("SCFILTER_AL_EXPERIMENT_ALREADY_CONSUMED")
    llm = llm_preflight()
    if require_llm and not llm["ready"]:
        raise AutoConfigError("LLM_RUNTIME_CONFIG_MISSING")
    if require_llm and is_clean and (llm.get("provider"), llm.get("model")) != (
            "openai", "deepseek-v4-pro"):
        # All 30 recorded 0650 Baseline calls used this provider/model pair.
        # A different model would break the requested paired comparison.
        raise AutoConfigError("SCFilter 0650 paired LLM provider/model mismatch")
    if require_llm:
        selected_root = (selected_clean_root if is_clean else
                         HYBRID_0650_ROOT if is_hybrid else AL_0650_ROOT)
        if selected_root.exists() and any(selected_root.iterdir()):
            raise AutoConfigError("SCFILTER_AL_EXPERIMENT_ALREADY_CONSUMED")
        physical_ledger_preflight(selected_root)
    return {"measurement_config_sha256": measurement_hash,
            "d0_sha256": EXPECTED_0650_D0_SHA256, "llm": llm,
            "frozen_d0_reuse": reuse_identity,
            "backend_circuit_id": "circuit_0650", "maximum_new_transient_attempts": 10}


def validate_experiment(config: Mapping[str, Any], runtime: Any, d0_path: Path,
                        records: list[Mapping[str, Any]], *, require_llm: bool) -> dict[str, Any]:
    """Static gate before run directory creation or any LLM request."""
    if (config.get("al_experiment_id") in {EXPERIMENT_0650_ID, HYBRID_0650_EXPERIMENT_ID,
                                            CLEAN_HYBRID_0650_EXPERIMENT_ID,
                                            CLEAN_HYBRID_0650_EXPERIMENT_ID_002}
            or runtime.circuit_id == "circuit_0650"):
        return validate_0650_experiment(config, runtime, d0_path, records,
                                        require_llm=require_llm)
    settings, data, budget = (config.get(name) or {} for name in
                              ("active_learning", "data", "sc_filter_execution"))
    target = config.get("target_specs")
    if (runtime.circuit_type != "SCFilter" or runtime.circuit_id != "circuit_0647"
            or config.get("al_experiment_id") not in {EXPERIMENT_ID, HYBRID_EXPERIMENT_ID}
            or config.get("target_schema_version") != "scfilter_two_point_v2"
            or config.get("filter") != {"type": "lowpass"}
            or config.get("sc_filter_two_point") != {
                "reference_frequency_hz": 50000, "comparison_frequency_hz": 250000,
                "target_status": "experimental"}
            or target != {
                "reference_gain_db": {"operator": ">=", "value": -6.0},
                "gain_separation_db": {"operator": ">=", "value": 1.0}}
            or settings.get("max_iterations") != 5
            or settings.get("stop_on_meets_spec") is not True
            or settings.get("prediction_prompt_version") != "v1"
            or data.get("d0_mode") != "reuse"
            or data.get("initialize_if_missing") is not False
            or data.get("expected_d0_sha256") != EXPECTED_D0_SHA256
            or budget != {"maximum_candidate_evaluations": 5,
                          "maximum_new_transient_attempts": 10,
                          "per_transient_timeout_seconds": 300,
                          "automatic_spice_retries": 0,
                          "allow_replay": False}):
        raise AutoConfigError("SCFilter 0647 limited AL configuration contract mismatch")
    if not d0_path.is_file() or sha256(d0_path) != EXPECTED_D0_SHA256:
        raise AutoConfigError("D0_HASH_MISMATCH")
    if len(records) != 20 or any(r["status"].get("meets_spec") is True for r in records):
        raise AutoConfigError("D0_INITIAL_TARGET_ALREADY_MET_OR_INCOMPLETE")
    if sum(r["status"].get("functional_valid") is True for r in records) != 11:
        raise AutoConfigError("D0 functional baseline changed")
    is_hybrid = config["al_experiment_id"] == HYBRID_EXPERIMENT_ID
    strategy = config.get("data_expansion") or {}
    if is_hybrid:
        from ActiveLearning.sc_filter_hybrid_expansion import MODE, VERSION, QUOTAS, generator_sha256
        from copy import deepcopy
        import yaml

        baseline_path = ROOT / "ActiveLearning/experiments/SCFilter/circuit_0647/limited_al_canary_v1.yaml"
        if sha256(baseline_path) != "d5db2e7aa2f970f3b313c9c936b620c1d5736a135c55f37198017739397dcc75":
            raise AutoConfigError("SCFilter frozen baseline config changed")
        expected = deepcopy(yaml.safe_load(baseline_path.read_text(encoding="utf-8")))
        expected["al_experiment_id"] = HYBRID_EXPERIMENT_ID
        expected["data_expansion"] = {"mode": MODE, "strategy_version": VERSION,
                                      "generator_sha256": generator_sha256(), "quotas": QUOTAS}
        expected["output"]["runs_root"] = (
            "ActiveLearning/diagnostics/sc_filter_0647_limited_al_hybrid_v1/runs")
        if (strategy != {"mode": MODE, "strategy_version": VERSION,
                         "generator_sha256": generator_sha256(), "quotas": QUOTAS}
                or (config.get("output") or {}).get("runs_root") !=
                "ActiveLearning/diagnostics/sc_filter_0647_limited_al_hybrid_v1/runs"
                or config != expected):
            raise AutoConfigError("SCFilter Hybrid strategy/output identity mismatch")
    elif strategy != {"mode": "v1"}:
        raise AutoConfigError("SCFilter baseline expansion contract mismatch")
    from ActiveLearning.sc_filter_frozen_d0_reuse import validate_frozen_calibration_reuse

    reuse_identity = validate_frozen_calibration_reuse(
        "circuit_0647", expected_d0_sha256=EXPECTED_D0_SHA256)
    verify_historical_manifests()
    measurement_hash = frozen_measurement(runtime)
    factory = SCFilterParameterizedFactory("circuit_0647")
    if set(runtime.param_template["optimization_space"]["variables"]) != set(factory.nominal_params):
        raise AutoConfigError("SCFilter Stage B parameter identity drift")
    if not is_hybrid and (config.get("output") or {}).get("runs_root") != (
            "ActiveLearning/diagnostics/sc_filter_0647_limited_al_canary_v1/runs"):
        raise AutoConfigError("SCFilter AL output isolation mismatch")
    llm = llm_preflight()
    if require_llm and not llm["ready"]:
        raise AutoConfigError("LLM_RUNTIME_CONFIG_MISSING")
    if require_llm:
        physical_ledger_preflight(HYBRID_ROOT if is_hybrid else AL_ROOT)
    return {"measurement_config_sha256": measurement_hash,
            "d0_sha256": EXPECTED_D0_SHA256, "llm": llm,
            "frozen_d0_reuse": reuse_identity}


class ALPointBackend:
    """Use existing native worker in a fresh process for each new frequency."""

    def __init__(self, directory: Path, measurement_config: Mapping[str, Any], *,
                 max_new_conditions: int = 10, subprocess_runner=None,
                 circuit_id: str = "circuit_0647"):
        from ActiveLearning.sc_filter_frozen_d0_reuse import validate_frozen_calibration_reuse

        validate_frozen_calibration_reuse(
            circuit_id, expected_d0_sha256=(EXPECTED_0650_D0_SHA256
                                             if circuit_id == "circuit_0650" else EXPECTED_D0_SHA256))
        verify_historical_manifests()
        self.directory = Path(directory).resolve()
        self.circuit_id = circuit_id
        self.frequencies = _frequencies(circuit_id)
        self.native_dir = self.directory / "native"
        self.ledger = self.directory / "physical_attempts.jsonl"
        self.lock = PREFLIGHT / "global_physical.lock"
        self.max_new_conditions = max_new_conditions
        self.subprocess_runner = subprocess_runner or subprocess.run
        self.factory = SCFilterParameterizedFactory(circuit_id)
        self.measurement_config_sha256 = digest(measurement_config)
        freeze = json.loads((CALIBRATION / "plan_freeze.json").read_text(encoding="utf-8"))
        if self.measurement_config_sha256 != freeze["circuits"][circuit_id]["measurement_config_sha256"]:
            raise AutoConfigError("SCFilter backend measurement config mismatch")
        self.topology_sha256 = sha256(self.factory.topology_path)
        self.fixture_sha256 = sha256(self.factory.fixture_path)
        self.backend_sha256 = sha256(BACKEND_SOURCE)
        self.evaluator_sha256 = sha256(EVALUATOR_SOURCE)
        self.iteration = None
        self.candidate_id = None
        self._catalogue_checked = False

    def set_context(self, iteration: int | None, candidate_id: str | None) -> None:
        if iteration is not None and (type(iteration) is not int or not 1 <= iteration <= 5):
            raise ValueError("AL iteration outside frozen cap")
        self.iteration, self.candidate_id = iteration, candidate_id

    def accounting(self) -> dict[str, int]:
        events = rows(self.ledger)
        intents = [e for e in events if e.get("event") == "point_intent"]
        native = rows(self.native_dir / "physical_attempts.jsonl")
        return {"unique_new_conditions": len({e["physical_identity"] for e in intents}),
                "total_new_attempts": sum(e.get("event") == "attempt_started" for e in native),
                "retries": sum(e.get("retry_of") is not None for e in intents),
                "replays": sum(e.get("event") == "point_reused" for e in events)}

    def identity(self, params: Mapping[str, float], frequency_hz: float) -> tuple[str, dict[str, Any]]:
        if float(frequency_hz) not in self.frequencies:
            raise ProvenanceAbort("SCFilter AL requested an unapproved frequency")
        if set(params) != set(self.factory.nominal_params):
            raise ProvenanceAbort("SCFilter AL parameter vector incomplete")
        payload = {"circuit_id": self.circuit_id, "params_sha256": digest(params),
                   "frequency_hz": float(frequency_hz),
                   "topology_sha256": self.topology_sha256,
                   "fixture_sha256": self.fixture_sha256,
                   "measurement_config_sha256": self.measurement_config_sha256,
                   "backend_sha256": self.backend_sha256,
                   "evaluator_sha256": self.evaluator_sha256}
        return digest(payload), payload

    def _record(self, event: str, identity: str, payload: Mapping[str, Any],
                params: Mapping[str, float], **extra: Any) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        _append_fsynced(self.ledger, {"event": event, "at_utc": _utc(),
            "experiment_id": _experiment_id(self.circuit_id, self.directory),
            "al_iteration": self.iteration,
            "candidate_id": self.candidate_id, "role": (
                "reference" if payload["frequency_hz"] == (
                    200000.0 if self.circuit_id == "circuit_0650" else FREQUENCIES[0]) else "comparison"),
            "physical_identity": identity, "parameter_vector": dict(params),
            **payload, **extra})

    def _matching_history(self, params: Mapping[str, float], frequency_hz: float,
                          deck_sha: str, identity: str) -> dict[str, Any] | None:
        """Require full native evidence and a trusted matching measurement contract."""
        from ActiveLearning.diagnostics.sc_filter_target_calibration_d0_v1.run_calibration import attempt_lookup

        param_sha = digest(params)
        # Calibration is the authoritative full-config source; the first three
        # D0 vectors were bridged from Limited D0 by its frozen plan.
        sources = tuple(dict.fromkeys((*HISTORICAL, PREFLIGHT, AL_ROOT, HYBRID_ROOT,
                                       AL_0650_ROOT, HYBRID_0650_ROOT,
                                       CLEAN_HYBRID_0650_ROOT, CLEAN_HYBRID_0650_ROOT_002,
                                       self.directory)))
        if self.directory == CLEAN_HYBRID_0650_ROOT.resolve():
            sources = tuple(source for source in sources if source != HYBRID_0650_ROOT)
        if self.directory == CLEAN_HYBRID_0650_ROOT_002.resolve():
            # This execution may reuse only the frozen D0 calibration evidence
            # and its own physical results, never Baseline/aborted Hybrid AL.
            sources = (*HISTORICAL, CLEAN_HYBRID_0650_ROOT_002)
        for source in sources:
            native_ledger = (source / "native/physical_attempts.jsonl"
                             if source in (PREFLIGHT, AL_ROOT, HYBRID_ROOT, AL_0650_ROOT,
                                           HYBRID_0650_ROOT, CLEAN_HYBRID_0650_ROOT,
                                           CLEAN_HYBRID_0650_ROOT_002,
                                           self.directory)
                             else source / "physical_attempts.jsonl")
            if not native_ledger.is_file():
                continue
            try:
                hit = attempt_lookup(native_ledger, self.circuit_id, param_sha,
                                     frequency_hz, self.fixture_sha256, deck_sha)
            except RuntimeError as error:
                raise ProvenanceAbort("historical physical ledger is incomplete or contradictory") from error
            if hit is None:
                continue
            if source not in (CALIBRATION, PREFLIGHT, AL_ROOT, HYBRID_ROOT,
                              AL_0650_ROOT, HYBRID_0650_ROOT,
                              CLEAN_HYBRID_0650_ROOT, CLEAN_HYBRID_0650_ROOT_002,
                              self.directory):
                # Only Limited-D0 overlap IDs 0..2 have a frozen bridge to the
                # calibration measurement. Native/V2 diagnostics are not cache.
                freeze = json.loads((CALIBRATION / "plan_freeze.json").read_text(encoding="utf-8"))
                overlap = freeze["circuits"][self.circuit_id]["historical_overlap"]
                hashes = freeze["circuits"][self.circuit_id]["params_sha256"]
                trusted = source == LIMITED_D0 and any(hashes[i] == param_sha for i, _ in overlap)
                if not trusted:
                    continue
            elif source in (PREFLIGHT, AL_ROOT, HYBRID_ROOT, AL_0650_ROOT,
                            HYBRID_0650_ROOT, CLEAN_HYBRID_0650_ROOT,
                            CLEAN_HYBRID_0650_ROOT_002, self.directory):
                audit = rows(source / "physical_attempts.jsonl")
                expected_terminal = ("point_completed" if hit["finish"]["event"] == "attempt_completed"
                                     else "point_failed")
                if not any(e.get("event") == expected_terminal and e.get("physical_identity") == identity
                           and e.get("native_attempt_index") == hit["start"]["attempt_index"] for e in audit):
                    raise ProvenanceAbort("current-run native evidence lacks matching identity audit")
            finish = hit["finish"]
            if finish["event"] != "attempt_completed":
                self._record("historical_failed_attempt_exists", identity,
                             self.identity(params, frequency_hz)[1], params,
                             source_ledger=str(native_ledger),
                             source_attempt_index=hit["start"]["attempt_index"],
                             failure_category=finish.get("failure_category"))
                raise RuntimeError("historical_failed_attempt_exists")
            waveform = Path(finish.get("waveform_artifact", ""))
            if (not waveform.is_file() or not waveform.resolve().is_relative_to(source.resolve())
                    or sha256(waveform) != finish.get("waveform_sha256")):
                self._record("provenance_failure", identity,
                             self.identity(params, frequency_hz)[1], params,
                             source_ledger=str(native_ledger),
                             source_attempt_index=hit["start"]["attempt_index"],
                             failure_category="waveform_hash_mismatch")
                raise ProvenanceAbort("WAVEFORM_HASH_MISMATCH")
            return {"source": source, "ledger": native_ledger, "hit": hit,
                    "waveform": waveform}
        return None

    def run_point(self, params: Mapping[str, float], frequency_hz: float) -> dict[str, Any]:
        identity, payload = self.identity(params, frequency_hz)
        deck_sha = hashlib.sha256(str(self.factory(params, frequency_hz)).encode()).hexdigest()
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as error:
            raise ProvenanceAbort("SCFilter physical process lock exists") from error
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(f"pid={os.getpid()}\n")
                stream.flush()
                os.fsync(stream.fileno())
            prior = rows(self.ledger)
            intents = [e for e in prior if e.get("event") == "point_intent"]
            for entry in intents:
                terminals = [e for e in prior if e.get("physical_identity") == entry["physical_identity"]
                             and e.get("event") in {"point_completed", "point_failed"}]
                if len(terminals) != 1:
                    raise ProvenanceAbort("incomplete or contradictory AL physical ledger")
            historical = self._matching_history(params, frequency_hz, deck_sha, identity)
            if historical is not None:
                hit = historical["hit"]
                waveform = historical["waveform"]
                self._record("point_reused", identity, payload, params, reused=True,
                             source_ledger=str(historical["ledger"]),
                             source_attempt_index=hit["start"]["attempt_index"],
                             source_timestamp=hit["finish"]["at_utc"],
                             waveform_sha256=hit["finish"]["waveform_sha256"])
                with np.load(waveform, allow_pickle=False) as archive:
                    waves = {name: archive[name] for name in archive.files}
                return {"waveforms": waves, "physical_attempts": 0, "spice_runtime_s": 0.0,
                        "provenance": {"reused": True, "physical_identity": identity,
                                       "source_ledger": str(historical["ledger"]),
                                       "source_attempt_index": hit["start"]["attempt_index"],
                                       "source_timestamp": hit["finish"]["at_utc"],
                                       "waveform_artifact": str(waveform),
                                       "waveform_sha256": hit["finish"]["waveform_sha256"]}}
            if len(intents) >= self.max_new_conditions:
                self._record("budget_exhausted", identity, payload, params,
                             failure_category="PHYSICAL_BUDGET_EXHAUSTED")
                raise ProvenanceAbort("PHYSICAL_BUDGET_EXHAUSTED")
            self._record("point_intent", identity, payload, params, reused=False,
                         generated_netlist_sha256=deck_sha, retry_of=None)
            request_dir = self.directory / "requests"
            request_dir.mkdir(parents=True, exist_ok=True)
            request = request_dir / f"point_{len(intents)+1:02d}.json"
            with request.open("x", encoding="utf-8") as stream:
                json.dump({"params": dict(params), "frequency_hz": frequency_hz,
                           "physical_identity": identity,
                           "measurement_config_sha256": self.measurement_config_sha256,
                           "generated_netlist_sha256": deck_sha,
                           "native_dir": str(self.native_dir)}, stream, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                completed = self.subprocess_runner(
                    [sys.executable, "-B", "-m", "ActiveLearning.sc_filter_al_backend",
                     "--point-worker", str(request)], cwd=ROOT, capture_output=True,
                    text=True, timeout=300, check=False)
            except (OSError, subprocess.TimeoutExpired) as error:
                category = ("infrastructure_launch_failure" if isinstance(error, OSError)
                            else "infrastructure_timeout")
                self._record("point_failed", identity, payload, params,
                             failure_category=category, failure_detail=type(error).__name__)
                raise ProvenanceAbort(category) from error
            native_events = rows(self.native_dir / "physical_attempts.jsonl")
            starts = [e for e in native_events if e.get("event") == "attempt_started"
                      and e.get("params_sha256") == digest(params)
                      and e.get("frequency_hz") == frequency_hz
                      and e.get("generated_netlist_sha256") == deck_sha]
            if len(starts) != 1:
                self._record("point_failed", identity, payload, params,
                             failure_category="native_ledger_missing_or_ambiguous",
                             worker_returncode=completed.returncode)
                raise ProvenanceAbort("native worker ledger missing or ambiguous")
            index = starts[0]["attempt_index"]
            finishes = [e for e in native_events if e.get("attempt_index") == index
                        and e.get("event") in {"attempt_completed", "attempt_failed"}]
            if len(finishes) != 1:
                self._record("point_failed", identity, payload, params,
                             native_attempt_index=index, failure_category="native_ledger_incomplete")
                raise ProvenanceAbort("native worker ledger incomplete")
            finish = finishes[0]
            if completed.returncode != 0 or finish["event"] != "attempt_completed":
                detail = finish.get("failure_category") or "ngspice_run_failure"
                category = classify_native_failure(detail)
                self._record("point_failed", identity, payload, params,
                             native_attempt_index=index, failure_category=category,
                             failure_detail=str(detail),
                             worker_returncode=completed.returncode)
                raise RuntimeError(f"native physical outcome: {category}")
            waveform = Path(finish["waveform_artifact"])
            if not waveform.is_file() or sha256(waveform) != finish["waveform_sha256"]:
                self._record("point_failed", identity, payload, params,
                             native_attempt_index=index, failure_category="waveform_hash_mismatch")
                raise ProvenanceAbort("WAVEFORM_HASH_MISMATCH")
            self._record("point_completed", identity, payload, params,
                         native_attempt_index=index, reused=False,
                         native_runtime_s=finish["native_runtime_s"],
                         wall_runtime_s=finish["wall_runtime_s"],
                         waveform_sha256=finish["waveform_sha256"],
                         waveform_artifact=str(waveform))
            with np.load(waveform, allow_pickle=False) as archive:
                waves = {name: archive[name] for name in archive.files}
            return {"waveforms": waves, "physical_attempts": 1,
                    "spice_runtime_s": finish["native_runtime_s"],
                    "provenance": {"reused": False, "physical_identity": identity,
                                   "native_attempt_index": index,
                                   "waveform_artifact": str(waveform),
                                   "waveform_sha256": finish["waveform_sha256"]}}
        finally:
            self.lock.unlink(missing_ok=True)


def point_worker(request_path: Path) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    native_dir = Path(request["native_dir"]).resolve()
    if native_dir not in {(PREFLIGHT / "native").resolve(), (AL_ROOT / "native").resolve(),
                          (HYBRID_ROOT / "native").resolve(),
                          (AL_0650_ROOT / "native").resolve(),
                          (HYBRID_0650_ROOT / "native").resolve(),
                          (CLEAN_HYBRID_0650_ROOT / "native").resolve(),
                          (CLEAN_HYBRID_0650_ROOT_002 / "native").resolve()}:
        raise ProvenanceAbort("worker native directory is not an approved 0647 experiment")
    if not request_path.resolve().is_relative_to(native_dir.parent / "requests"):
        raise ProvenanceAbort("point request escaped isolated experiment directory")
    from ActiveLearning.diagnostics.sc_filter_target_calibration_d0_v1.run_calibration import runtime as calibration_runtime

    circuit_id = ("circuit_0650" if native_dir in {
                  (AL_0650_ROOT / "native").resolve(),
                  (HYBRID_0650_ROOT / "native").resolve(),
                  (CLEAN_HYBRID_0650_ROOT / "native").resolve(),
                  (CLEAN_HYBRID_0650_ROOT_002 / "native").resolve()}
                  else "circuit_0647")
    _, factory, cfg = calibration_runtime(circuit_id)
    if digest(cfg) != request["measurement_config_sha256"]:
        raise ProvenanceAbort("worker measurement config drift")
    params, frequency = request["params"], float(request["frequency_hz"])
    if frequency not in _frequencies(circuit_id) or set(params) != set(factory.nominal_params):
        raise ProvenanceAbort("worker point outside reviewed two-frequency contract")
    if hashlib.sha256(str(factory(params, frequency)).encode()).hexdigest() != request["generated_netlist_sha256"]:
        raise ProvenanceAbort("worker netlist identity mismatch")
    expected_identity, _ = ALPointBackend(native_dir.parent, cfg,
                                          circuit_id=circuit_id).identity(params, frequency)
    if expected_identity != request.get("physical_identity"):
        raise ProvenanceAbort("worker physical identity mismatch")
    intent = [e for e in rows(native_dir.parent / "physical_attempts.jsonl")
              if e.get("event") == "point_intent"
              and e.get("physical_identity") == request.get("physical_identity")
              and e.get("params_sha256") == digest(params)
              and e.get("frequency_hz") == frequency
              and e.get("generated_netlist_sha256") == request["generated_netlist_sha256"]]
    if len(intent) != 1:
        raise ProvenanceAbort("worker lacks one durable matching physical intent")
    if native_dir.parent == PREFLIGHT.resolve():
        plan = json.loads((PREFLIGHT / "canary_plan.json").read_text(encoding="utf-8"))
        if (plan.get("parameter_sha256") != digest(params)
                or frequency not in plan.get("frequencies_hz", [])
                or plan.get("measurement_config_sha256") != request["measurement_config_sha256"]):
            raise ProvenanceAbort("worker point outside frozen backend Canary plan")
    else:
        experiment_root = native_dir.parent
        claim = json.loads((experiment_root / "execution_claim.json").read_text(encoding="utf-8"))
        if circuit_id == "circuit_0650":
            is_clean_002 = experiment_root == CLEAN_HYBRID_0650_ROOT_002.resolve()
            is_clean_0650 = experiment_root in {
                CLEAN_HYBRID_0650_ROOT.resolve(), CLEAN_HYBRID_0650_ROOT_002.resolve()}
            is_hybrid_0650 = experiment_root in {
                HYBRID_0650_ROOT.resolve(), CLEAN_HYBRID_0650_ROOT.resolve(),
                CLEAN_HYBRID_0650_ROOT_002.resolve()}
            config_name = ("limited_al_canary_hybrid_v1_clean_run_002.yaml" if is_clean_002
                           else "limited_al_canary_hybrid_v1_clean_run_001.yaml" if is_clean_0650
                           else "limited_al_canary_hybrid_v1.yaml" if is_hybrid_0650
                           else "limited_al_canary_v1.yaml")
            config_path = ROOT / "ActiveLearning/experiments/SCFilter/circuit_0650" / config_name
            d0_path = CALIBRATION / "circuit_0650_d0.jsonl"
            if (not config_path.is_file()
                    or (not is_hybrid_0650 and sha256(config_path) != EXPECTED_0650_CONFIG_SHA256)):
                raise ProvenanceAbort("worker 0650 frozen config changed")
            if is_hybrid_0650:
                import yaml
                from ActiveLearning.sc_filter_0650_hybrid_expansion import (
                    MODE, VERSION, QUOTAS, generator_sha256, grouping_sha256,
                )
                hybrid_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                if (hybrid_config.get("al_experiment_id") != (
                        CLEAN_HYBRID_0650_EXPERIMENT_ID_002 if is_clean_002 else
                        CLEAN_HYBRID_0650_EXPERIMENT_ID if is_clean_0650
                        else HYBRID_0650_EXPERIMENT_ID)
                        or hybrid_config.get("data_expansion") != {
                            "mode": MODE, "strategy_version": VERSION,
                            "generator_sha256": generator_sha256(),
                            "grouping_sha256": grouping_sha256(), "quotas": QUOTAS}):
                    raise ProvenanceAbort("worker 0650 Hybrid source/group identity mismatch")
            selected_clean_root = CLEAN_HYBRID_0650_ROOT_002 if is_clean_002 else CLEAN_HYBRID_0650_ROOT
            if is_clean_0650 and (not isinstance(claim.get("run_directory"), str)
                    or not Path(claim["run_directory"]).resolve().is_relative_to(
                        (selected_clean_root / "runs").resolve())):
                raise ProvenanceAbort("worker clean Hybrid claim/run identity mismatch")
        else:
            config_name = ("limited_al_canary_hybrid_v1.yaml" if experiment_root == HYBRID_ROOT.resolve()
                           else "limited_al_canary_v1.yaml")
            config_path = ROOT / "ActiveLearning/experiments/SCFilter/circuit_0647" / config_name
            d0_path = CALIBRATION / "circuit_0647_d0.jsonl"
        if (claim.get("config_sha256") != sha256(config_path)
                or claim.get("d0_sha256") != sha256(d0_path)):
            raise ProvenanceAbort("worker AL execution claim/source identity mismatch")
    backend = SCFilterNativeTransientBackend(
        factory, cfg["measurement"], step_s=float(factory.fixture["transient"]["step_s"]),
        end_s=float(factory.fixture["transient"]["end_s"]), circuit_id=circuit_id,
        fixture_sha256=sha256(factory.fixture_path),
        ledger=SCFilterPhysicalAttemptLedger(
            native_dir, maximum_attempts=2 if native_dir.parent == PREFLIGHT.resolve() else 10))
    backend.run_point(params, frequency)


class SCFilterExecutionGuard:
    """Bind selected-candidate identity without changing the shared AL loop."""

    def __init__(self, run_directory: Path, backend: ALPointBackend):
        self.run_directory = Path(run_directory)
        self.backend = backend
        self.events = self.run_directory / "sc_filter_execution_events.jsonl"
        self._candidate = None
        self._iteration = None

    def transition(self, iteration: int, event: str) -> None:
        if type(iteration) is not int or not 1 <= iteration <= 5:
            raise ProvenanceAbort("SCFilter AL iteration budget exceeded")
        _append_fsynced(self.events, {"at_utc": _utc(), "iteration": iteration,
                                     "event": event})

    def commit_candidate(self, iteration: int, candidate: dict[str, Any]) -> None:
        if self._iteration is not None and iteration != self._iteration + 1:
            raise ProvenanceAbort("SCFilter AL candidate iteration is not sequential")
        params = candidate.get("params")
        if not isinstance(params, Mapping) or set(params) != set(self.backend.factory.nominal_params):
            raise ProvenanceAbort("SCFilter selected candidate lacks complete Stage B vector")
        # The existing RealEvaluator still decides how to record an invalid
        # candidate; the guard only prevents a native launch for that case.
        self._candidate = dict(candidate)
        self._iteration = iteration
        self.backend.set_context(iteration, candidate.get("candidate_id"))
        folder = self.run_directory / "sc_filter_iterations" / f"iter_{iteration:03d}"
        folder.mkdir(parents=True, exist_ok=False)
        with (folder / "candidate.json").open("x", encoding="utf-8") as stream:
            json.dump(candidate, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        self.transition(iteration, "CANDIDATE_COMMITTED")

    def evaluate_candidate(self, iteration: int, candidate: dict[str, Any],
                           adapter: Any, target_specs: Mapping[str, Any],
                           options: Mapping[str, Any]) -> dict[str, Any]:
        from ActiveLearning.real_evaluation.real_evaluator import evaluate_selected_candidate

        if (iteration != self._iteration or candidate != self._candidate
                or adapter is not None or set(options) != {"runtime", "run_functional"}):
            raise ProvenanceAbort("SCFilter AL candidate changed after durable commit")
        before = sum(e.get("event") == "point_intent" for e in rows(self.backend.ledger))
        record = evaluate_selected_candidate(candidate, adapter, target_specs, **options)
        after = sum(e.get("event") == "point_intent" for e in rows(self.backend.ledger))
        if not 0 <= after - before <= 2:
            raise ProvenanceAbort("SCFilter evaluator exceeded two new frequency conditions")
        record.setdefault("diagnostics", {})["new_physical_conditions"] = after - before
        self.transition(iteration, "EVALUATION_COMPLETED")
        return record

    def commit_record(self, iteration: int, record: dict[str, Any],
                      records: list[dict[str, Any]]) -> None:
        if iteration != self._iteration or record.get("iteration") != iteration:
            raise ProvenanceAbort("SCFilter AL record iteration mismatch")
        folder = self.run_directory / "sc_filter_iterations" / f"iter_{iteration:03d}"
        with (folder / "record.json").open("x", encoding="utf-8") as stream:
            json.dump(record, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        status = record.get("status") or {}
        category = ("parameter_invalid" if status.get("parameter_valid") is not True
                    else "simulation_failure" if status.get("simulation_valid") is not True
                    else "measurement_quality_failure" if status.get("functional_valid") is not True
                    else None)
        _append_fsynced(self.backend.ledger, {"event": "candidate_outcome", "at_utc": _utc(),
            "experiment_id": _experiment_id(self.backend.circuit_id, self.backend.directory),
            "al_iteration": iteration,
            "candidate_id": self._candidate.get("candidate_id"),
            "failure_category": category,
            "failure_reasons": list(record.get("failure_reasons") or []),
            "parameter_valid": status.get("parameter_valid"),
            "simulation_valid": status.get("simulation_valid"),
            "functional_valid": status.get("functional_valid"),
            "meets_spec": status.get("meets_spec")})
        self.transition(iteration, "RECORD_PERSISTED")

    def complete(self, result: Mapping[str, Any]) -> dict[str, Any]:
        counts = self.backend.accounting()
        if (counts["unique_new_conditions"] > 10 or counts["total_new_attempts"] > 10
                or counts["retries"] != 0):
            raise ProvenanceAbort("SCFilter AL physical accounting exceeded frozen zero-retry budget")
        return {**counts, "iterations_completed": result.get("iterations_completed")}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--point-worker", type=Path, required=True)
    args = parser.parse_args(argv)
    point_worker(args.point_worker)


if __name__ == "__main__":
    main()
