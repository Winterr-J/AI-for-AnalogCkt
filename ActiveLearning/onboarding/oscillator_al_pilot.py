"""Narrow, hash-bound execution gates for reviewed Oscillator AL pilots."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from .auto_config import AutoConfigError
from ActiveLearning.InitializeD0.evaluator.oscillator_native_backend import (
    OscillatorNativeTransientBackend,
)


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "ActiveLearning/experiments/Oscillator/circuit_0279/al_pilot_v1.yaml"
APPROVED_CONFIG_SHA256 = "a747cf377c96276b6c9ffdf4d46c4be260b43e87b428b26c945c6a660c937aef"
FORMAL = PILOT.parent / "formal_d0_v1_output"
PILOT_0673 = ROOT / "ActiveLearning/experiments/Oscillator/circuit_0673/al_pilot_v1.yaml"
APPROVED_CONFIG_SHA256_0673 = "952885c648c61ed60024ff5a7dbd56aa425426dbe823b45fb156906d436d3679"
FORMAL_0673 = PILOT_0673.parent / "formal_d0_v1_output"
PILOT_0296_V2 = ROOT / "ActiveLearning/experiments/Oscillator/circuit_0296/al_pilot_v2.yaml"
APPROVED_CONFIG_SHA256_0296_V2 = "296d8f854dd2a7f06e9d9882f4edffae6aa37e50371ce53cba35d7523480fbd8"
FORMAL_0296 = PILOT_0296_V2.parent / "formal_d0_v1_output"
PILOT_0970_V2 = ROOT / "ActiveLearning/experiments/Oscillator/circuit_0970/al_pilot_v2.yaml"
APPROVED_CONFIG_SHA256_0970_V2 = "a2a6df0079b58c4336ce3bbdd00f4e77f4423918daaac5631d1da3092eba032c"
FORMAL_0970 = PILOT_0970_V2.parent / "formal_d0_v1_output"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_0970_v2(runtime: Any, config_path: str | Path) -> dict[str, Any]:
    """Freeze the 2D, post-D0 target without changing any earlier pilot gate."""
    if runtime.circuit_type != "Oscillator" or runtime.circuit_id != "circuit_0970":
        raise AutoConfigError("0970 Fixed-V2 pilot circuit identity mismatch")
    path = Path(config_path).resolve(strict=True)
    if path != PILOT_0970_V2.resolve(strict=True) or _sha(path) != APPROVED_CONFIG_SHA256_0970_V2:
        raise AutoConfigError("unapproved 0970 Fixed-V2 AL config")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    targets = {
        "frequency_error": {"operator": "<=", "value": 0.01},
        "output_vpp": {"operator": ">=", "value": 0.50},
        "period_relative_std": {"operator": "<=", "value": 0.01},
    }
    bounds = {
        "L0_L_h": {"lower": 5e-7, "upper": 2e-6, "scale": "log", "binding": ["L0", "L1"]},
        "C0_C_f": {"lower": 5e-13, "upper": 2e-12, "scale": "log", "binding": ["C0", "C1"]},
    }
    if (config.get("experiment_id") != "osc_0970_fixed_v2_al_pilot_v1"
            or config.get("circuit_info") != {
                "circuit_type": "Oscillator", "circuit_id": "circuit_0970",
                "oscillator_mode": "lc_differential"}
            or config.get("measurement_window_mode") != "fixed_v2"
            or config.get("history_interpretation") != "osc0970_fixed_window_v2_history_v1"
            or config.get("frequency_target_hz") != 60_000_000.0
            or config.get("target_specs") != targets
            or (config.get("target_provenance") or {}).get("source")
               != "POST_D0_CALIBRATED_EXPLORATORY_TARGET"
            or config.get("metric_policy") != {
                "frequency_error": {"optimize": True, "direction": "minimize"},
                "output_vpp": {"optimize": False, "role": "constraint"},
                "period_relative_std": {"optimize": False, "role": "constraint"},
                "amplitude_relative_std": {"optimize": False, "role": "diagnostic"},
                "startup_time_s": {"optimize": False, "role": "diagnostic"},
                "valid_cycle_count": {"optimize": False, "role": "diagnostic"}}
            or config.get("optimization_space") != {
                "dimension": 2, "ordered_variables": ["L0_L_h", "C0_C_f"],
                "approved_bounds": bounds}
            or config.get("performance_template") != "al_pilot_v2_performance_template.yaml"
            or config.get("prompt_identity") != {
                "architecture": "compact_v2",
                "inverse_design": "oscillator_lc_differential_general_v1",
                "performance_prediction": "oscillator_lc_differential_general_v1"}
            or config.get("data") != {
                "d0_mode": "reuse", "d0_path_relative_to": "config",
                "d0_path": "derived_d0_fixed_v2/d0_v3_seed42_fixed_v2.jsonl",
                "initialize_if_missing": False}
            or config.get("active_learning") != {
                "max_iterations": 5, "stop_on_meets_spec": True,
                "acquisition_mode": "conservative_feasibility",
                "context_k": 5, "retrieval_k": 3, "committee_size": 5,
                "data_expansion_seed": 42}
            or config.get("data_expansion") != {"mode": "v1"}
            or config.get("execution") != {
                "max_new_physical_attempts": 5, "physical_attempt_timeout_s": 120,
                "automatic_physical_retries": 0, "allow_replay": False}
            or config.get("output") != {"output_dir": "al_pilot_v2_output"}):
        raise AutoConfigError("0970 Fixed-V2 AL target, history, bounds or safety policy changed")
    root = path.parent
    references = {
        "formal_d0_v1_sha256": FORMAL_0970 / "d0_v3_seed42.jsonl",
        "formal_d0_v1_config_sha256": root / "formal_d0_v1.yaml",
        "formal_d0_v1_candidate_manifest_sha256": root / "formal_d0_v1_candidate_manifest.json",
        "derived_v2_history_sha256": root / config["data"]["d0_path"],
        "derived_v2_manifest_sha256": root / "derived_d0_fixed_v2/manifest.json",
        "candidate_schema_sha256": ROOT / "ActiveLearning/circuit_types/Oscillator/candidate_schema_0970_v1.json",
        "fixed_v2_adapter_sha256": ROOT / "ActiveLearning/onboarding/oscillator_0970_fixed_v2.py",
        "inverse_design_prompt_sha256": ROOT / "ActiveLearning/inverse_design/prompts/circuit_types/oscillator_lc_differential_general_v1.txt",
        "performance_prediction_prompt_sha256": ROOT / "ActiveLearning/performance_prediction/prompts/circuit_types/oscillator_lc_differential_general_v1.txt",
        "performance_template_sha256": root / config["performance_template"],
    }
    if set(config.get("provenance") or {}) != set(references):
        raise AutoConfigError("0970 Fixed-V2 provenance keys changed")
    for key, asset in references.items():
        if not asset.is_file() or _sha(asset) != config["provenance"][key]:
            raise AutoConfigError(f"0970 Fixed-V2 asset mismatch: {key}")
    manifest = json.loads(references["derived_v2_manifest_sha256"].read_text(encoding="utf-8"))
    formal = json.loads(references["formal_d0_v1_candidate_manifest_sha256"].read_text(encoding="utf-8"))
    source = [json.loads(line) for line in references["formal_d0_v1_sha256"].read_text(
        encoding="utf-8").splitlines()]
    rows = [json.loads(line) for line in references["derived_v2_history_sha256"].read_text(
        encoding="utf-8").splitlines()]
    if (manifest.get("source_v1_d0_sha256") != config["provenance"]["formal_d0_v1_sha256"]
            or manifest.get("derived_history_sha256") != config["provenance"]["derived_v2_history_sha256"]
            or manifest.get("fixed_v2_adapter_sha256") != config["provenance"]["fixed_v2_adapter_sha256"]
            or manifest.get("measurement_window_mode") != "fixed_v2"
            or manifest.get("measurement_window_start_s") != 2e-7
            or manifest.get("measurement_window_end_s") != 1e-6
            or manifest.get("minimum_cycles") != 20
            or manifest.get("target_status") != "UNSET"
            or manifest.get("physical_evaluations_added") != 0
            or formal.get("ordered_reduced_variables") != ["L0_L_h", "C0_C_f"]
            or formal.get("native_candidate_schema_sha256") != runtime.candidate_builder.schema_sha256
            or len(source) != 20 or len(rows) != 20
            or len(formal.get("candidates", [])) != 20):
        raise AutoConfigError("0970 Fixed-V2 source/derived identity mismatch")
    # Rebuild in memory from the archived waveforms; no simulator is started.
    from ActiveLearning.diagnostics.osc0970_window_study_v1.build_fixed_v2_history import build

    rebuilt, rebuilt_manifest = build()
    if (rebuilt != references["derived_v2_history_sha256"].read_bytes()
            or rebuilt_manifest != references["derived_v2_manifest_sha256"].read_bytes()):
        raise AutoConfigError("0970 Fixed-V2 derived history is not reproducible")
    ids = set()
    for index, (old, row, candidate) in enumerate(zip(source, rows, formal["candidates"])):
        sample_id = f"d0_v3_{index:03d}"
        ids.add(row.get("sample_id"))
        if (old.get("sample_id") != sample_id or row.get("sample_id") != sample_id
                or candidate.get("sample_id") != sample_id
                or old.get("params") != row.get("params")
                or old.get("params") != candidate.get("reduced_params")
                or set(row.get("params", {})) != {"L0_L_h", "C0_C_f"}
                or row.get("history_interpretation") != "osc0970_fixed_window_v2_history_v1"
                or any(row.get("status", {}).get(key) is not True for key in (
                    "parameter_valid", "simulation_valid", "measurement_valid", "functional_valid"))
                or (row.get("diagnostics") or {}).get("measurement_window_mode") != "fixed_v2"
                or row.get("metrics", {}).get("frequency_error") is not None
                or row.get("status", {}).get("meets_spec") is not None):
            raise AutoConfigError(f"0970 Fixed-V2 canonical row mismatch: {sample_id}")
    if len(ids) != 20:
        raise AutoConfigError("0970 Fixed-V2 duplicate physical observation")
    from ActiveLearning.active_learning import _recompute_initial_meets_spec

    relabeled = deepcopy(rows)
    if _recompute_initial_meets_spec(
            relabeled, targets, frequency_target_hz=60_000_000.0,
            require_full_joint_validity=True) is not None:
        raise AutoConfigError("0970 Fixed-V2 D0 already meets calibrated target")
    if (root / "al_pilot_v2_output").exists():
        raise AutoConfigError("0970 Fixed-V2 AL output has already been claimed")
    return config


def _validate_0296_v2(runtime: Any, config_path: str | Path) -> dict[str, Any]:
    """Bind the single-ended V2 interpretation to the original physical D0."""
    if runtime.circuit_type != "Oscillator" or runtime.circuit_id != "circuit_0296":
        raise AutoConfigError("Oscillator 0296 V2 pilot circuit identity mismatch")
    path = Path(config_path).resolve(strict=True)
    if path != PILOT_0296_V2.resolve(strict=True) or _sha(path) != APPROVED_CONFIG_SHA256_0296_V2:
        raise AutoConfigError("unapproved Oscillator 0296 V2 AL pilot config")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    targets = {
        "frequency_error": {"operator": "<=", "value": 0.01},
        "output_vpp": {"operator": ">=", "value": 0.25},
        "period_relative_std": {"operator": "<=", "value": 0.01},
    }
    if (config.get("experiment_id") != "osc_0296_adaptive_v2_al_pilot_v1"
            or config.get("circuit_info") != {
                "circuit_type": "Oscillator", "circuit_id": "circuit_0296",
                "oscillator_mode": "lc_single_ended",
            }
            or config.get("measurement_window_mode") != "adaptive_v2"
            or config.get("history_interpretation") != "adaptive_v2_replay"
            or config.get("frequency_target_hz") != 232_000_000
            or config.get("target_specs") != targets
            or (config.get("target_provenance") or {}).get("source")
               != "post_adaptive_v2_d0_calibration"
            or config.get("metric_policy") != {
                "frequency_error": {"optimize": True, "direction": "minimize"},
                "output_vpp": {"optimize": False, "role": "constraint"},
                "period_relative_std": {"optimize": False, "role": "constraint"},
                "amplitude_relative_std": {"optimize": False, "role": "diagnostic"},
                "startup_time_s": {"optimize": False, "role": "diagnostic"},
                "valid_cycle_count": {"optimize": False, "role": "diagnostic"},
            }
            or config.get("prompt_identity") != {
                "architecture": "compact_v2",
                "inverse_design": "oscillator_lc_single_ended_v1",
                "performance_prediction": "oscillator_lc_single_ended_v1",
            }
            or config.get("performance_template") != "al_pilot_v2_performance_template.yaml"
            or config.get("active_learning") != {
                "max_iterations": 5, "stop_on_meets_spec": True,
                "acquisition_mode": "conservative_feasibility",
                "context_k": 5, "retrieval_k": 3, "committee_size": 5,
                "data_expansion_seed": 42,
            }
            or config.get("data_expansion") != {"mode": "v1"}
            or config.get("data") != {
                "d0_mode": "reuse", "d0_path_relative_to": "config",
                "d0_path": "adaptive_v2_d0_replay_232mhz.jsonl",
                "initialize_if_missing": False,
            }
            or config.get("execution") != {
                "max_new_physical_attempts": 5,
                "physical_attempt_timeout_s": 120,
                "automatic_physical_retries": 0,
                "allow_replay": False,
            }
            or config.get("output") != {"output_dir": "al_pilot_v2_output"}):
        raise AutoConfigError("Oscillator 0296 V2 AL target, mode or safety policy changed")
    root = PILOT_0296_V2.parent
    references = {
        "source_v1_formal_d0_jsonl_sha256": FORMAL_0296 / "d0_v3_seed42.jsonl",
        "source_v1_formal_d0_initialization_sha256": FORMAL_0296 / "d0_v3_seed42_initialization.json",
        "source_v1_formal_d0_candidate_manifest_sha256": root / "formal_d0_v1_candidate_manifest.json",
        "source_v1_formal_d0_config_sha256": root / "formal_d0_v1.yaml",
        "source_v1_formal_d0_run_metadata_sha256": FORMAL_0296 / "run_metadata.json",
        "adaptive_v2_d0_replay_sha256": root / "adaptive_v2_d0_replay_232mhz.jsonl",
        "adaptive_v2_d0_replay_manifest_sha256": root / "adaptive_v2_d0_replay_232mhz_manifest.json",
        "adaptive_v2_evaluator_source_sha256": ROOT / "ActiveLearning/InitializeD0/evaluator/oscillator_evaluator.py",
        "inverse_design_prompt_sha256": ROOT / "ActiveLearning/inverse_design/prompts/circuit_types/oscillator_lc_single_ended_v1.txt",
        "performance_prediction_prompt_sha256": ROOT / "ActiveLearning/performance_prediction/prompts/circuit_types/oscillator_lc_single_ended_v1.txt",
        "performance_template_sha256": root / "al_pilot_v2_performance_template.yaml",
    }
    provenance = config.get("provenance") or {}
    if set(provenance) != set(references):
        raise AutoConfigError("Oscillator 0296 V2 provenance keys changed")
    for key, asset in references.items():
        if not asset.is_file() or _sha(asset) != provenance[key]:
            raise AutoConfigError(f"Oscillator 0296 V2 asset mismatch: {key}")
    manifest = json.loads(references["source_v1_formal_d0_candidate_manifest_sha256"].read_text(encoding="utf-8"))
    initialization = json.loads(references["source_v1_formal_d0_initialization_sha256"].read_text(encoding="utf-8"))
    replay_manifest = json.loads(references["adaptive_v2_d0_replay_manifest_sha256"].read_text(encoding="utf-8"))
    original = [json.loads(line) for line in references["source_v1_formal_d0_jsonl_sha256"].read_text(
        encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in references["adaptive_v2_d0_replay_sha256"].read_text(
        encoding="utf-8").splitlines() if line.strip()]
    ordered = ["M0_W_um", "M0_L_um", "L0_L_h", "C0_C_f", "C1_C_f"]
    if (len(original) != 20 or len(rows) != 20 or len(manifest.get("candidates", [])) != 20
            or manifest.get("ordered_variables") != ordered
            or manifest.get("candidate_schema_sha256") != runtime.candidate_builder.schema_sha256
            or runtime.candidate_builder.measurement.mode != "lc_single_ended"
            or runtime.candidate_builder.measurement.measurement_window_mode != "fixed_v1"
            or initialization.get("records_sha256") != provenance["source_v1_formal_d0_jsonl_sha256"]
            or initialization.get("config_sha256") != provenance["source_v1_formal_d0_config_sha256"]
            or initialization.get("candidate_manifest_sha256")
               != provenance["source_v1_formal_d0_candidate_manifest_sha256"]
            or replay_manifest.get("source_v1_d0_sha256") != provenance["source_v1_formal_d0_jsonl_sha256"]
            or replay_manifest.get("derived_history_sha256") != provenance["adaptive_v2_d0_replay_sha256"]
            or replay_manifest.get("evaluator_source_sha256") != provenance["adaptive_v2_evaluator_source_sha256"]
            or replay_manifest.get("measurement_window_mode") != "adaptive_v2"
            or replay_manifest.get("target_frequency_hz") != 232_000_000
            or replay_manifest.get("target_specs") != targets
            or replay_manifest.get("physical_evaluations_added") != 0
            or replay_manifest.get("joint_success_count") != 0):
        raise AutoConfigError("Oscillator 0296 V2 D0 provenance or parameter binding inconsistent")
    waveform_hashes = replay_manifest.get("waveform_sha256_by_sample") or {}
    for index, (source, row, candidate) in enumerate(zip(original, rows, manifest["candidates"])):
        sample_id = f"d0_v3_{index:03d}"
        source_provenance = (row.get("diagnostics") or {}).get("adaptive_v2_replay_provenance") or {}
        if (source.get("sample_id") != sample_id or row.get("sample_id") != sample_id
                or candidate.get("sample_id") != sample_id
                or source.get("params") != candidate.get("params")
                or row.get("params") != source.get("params")
                or set(row.get("params", {})) != set(ordered)
                or row.get("history_interpretation") != "adaptive_v2_replay"
                or (row.get("diagnostics") or {}).get("measurement_window_mode") != "adaptive_v2"
                or source_provenance.get("source_sample_id") != sample_id
                or source_provenance.get("source_v1_d0_sha256") != provenance["source_v1_formal_d0_jsonl_sha256"]
                or source_provenance.get("source_waveform_sha256") != waveform_hashes.get(sample_id)
                or source_provenance.get("evaluator_source_sha256") != provenance["adaptive_v2_evaluator_source_sha256"]
                or source_provenance.get("physical_evaluations_added") != 0
                or any(row.get("status", {}).get(field) is not True for field in (
                    "parameter_valid", "simulation_valid", "measurement_valid", "functional_valid"))
                or row.get("status", {}).get("meets_spec") is not False):
            raise AutoConfigError(f"Oscillator 0296 V2 D0 row identity or status mismatch: {sample_id}")
        evaluation_id = source["diagnostics"]["backend_diagnostics"]["evaluation_id"]
        waveform = FORMAL_0296 / "native" / evaluation_id / "waveforms.npz"
        if not waveform.is_file() or _sha(waveform) != waveform_hashes[sample_id]:
            raise AutoConfigError(f"Oscillator 0296 V2 source waveform mismatch: {sample_id}")
    from ActiveLearning.active_learning import _recompute_initial_meets_spec
    if _recompute_initial_meets_spec(
            deepcopy(rows), targets, frequency_target_hz=232_000_000,
            require_full_joint_validity=True) is not None:
        raise AutoConfigError("Oscillator 0296 V2 D0 already meets new specification")
    if (root / "al_pilot_v2_output").exists():
        raise AutoConfigError("Oscillator 0296 V2 output has already been claimed")
    return config


def _validate_0673(runtime: Any, config_path: str | Path) -> dict[str, Any]:
    """Freeze the second pilot without weakening the original 0279 gate."""
    if runtime.circuit_type != "Oscillator" or runtime.circuit_id != "circuit_0673":
        raise AutoConfigError("Oscillator 0673 pilot circuit identity mismatch")
    path = Path(config_path).resolve(strict=True)
    if path != PILOT_0673.resolve(strict=True) or _sha(path) != APPROVED_CONFIG_SHA256_0673:
        raise AutoConfigError("unapproved Oscillator 0673 AL pilot config")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    targets = {
        "frequency_error": {"operator": "<=", "value": 0.01},
        "output_vpp": {"operator": ">=", "value": 0.50},
        "period_relative_std": {"operator": "<=", "value": 0.01},
    }
    if (config.get("experiment_id") != "osc_0673_al_pilot_v1"
            or config.get("circuit_info") != {
                "circuit_type": "Oscillator", "circuit_id": "circuit_0673",
                "oscillator_mode": "lc_differential",
            }
            or config.get("frequency_target_hz") != 137_500_000
            or config.get("target_specs") != targets
            or (config.get("target_provenance") or {}).get("source")
               != "post_formal_d0_v1_calibration"
            or config.get("active_learning") != {
                "max_iterations": 5, "stop_on_meets_spec": True,
                "acquisition_mode": "conservative_feasibility",
                "context_k": 5, "retrieval_k": 3, "committee_size": 5,
                "data_expansion_seed": 42,
            }
            or config.get("data_expansion") != {"mode": "v1"}
            or config.get("data") != {
                "d0_mode": "reuse", "d0_path_relative_to": "config",
                "d0_path": "formal_d0_v1_output/d0_v3_seed42.jsonl",
                "initialize_if_missing": False,
            }
            or config.get("execution") != {
                "max_new_physical_attempts": 5,
                "physical_attempt_timeout_s": 120,
                "automatic_physical_retries": 0,
                "allow_replay": False,
            }
            or config.get("output") != {"output_dir": "al_pilot_v1_output"}
            or config.get("performance_template")
               != "al_pilot_v1_performance_template.yaml"):
        raise AutoConfigError("Oscillator 0673 AL target, mode or safety policy changed")
    references = {
        "formal_d0_jsonl_sha256": FORMAL_0673 / "d0_v3_seed42.jsonl",
        "formal_d0_initialization_sha256": FORMAL_0673 / "d0_v3_seed42_initialization.json",
        "formal_d0_candidate_manifest_sha256": PILOT_0673.parent / "formal_d0_v1_candidate_manifest.json",
        "formal_d0_config_sha256": PILOT_0673.parent / "formal_d0_v1.yaml",
        "formal_d0_run_metadata_sha256": FORMAL_0673 / "run_metadata.json",
        "performance_template_sha256": PILOT_0673.parent / "al_pilot_v1_performance_template.yaml",
    }
    provenance = config.get("provenance") or {}
    for key, asset in references.items():
        if not asset.is_file() or _sha(asset) != provenance.get(key):
            raise AutoConfigError(f"Oscillator 0673 AL asset mismatch: {key}")
    manifest = json.loads(references["formal_d0_candidate_manifest_sha256"].read_text(encoding="utf-8"))
    metadata = json.loads(references["formal_d0_initialization_sha256"].read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in references["formal_d0_jsonl_sha256"].read_text(
        encoding="utf-8").splitlines() if line.strip()]
    ordered = ["M0_W_um", "M0_L_um", "M1_W_um", "M1_L_um",
               "L0_L_h", "L1_L_h", "C0_C_f", "C1_C_f"]
    if (len(rows) != 20 or len(manifest.get("candidates", [])) != 20
            or manifest.get("ordered_variables") != ordered
            or manifest.get("candidate_schema_sha256")
               != runtime.candidate_builder.schema_sha256
            or runtime.candidate_builder.measurement.mode != "lc_differential"
            or metadata.get("circuit_id") != "circuit_0673"
            or metadata.get("records_sha256") != provenance["formal_d0_jsonl_sha256"]
            or metadata.get("config_sha256") != provenance["formal_d0_config_sha256"]
            or metadata.get("candidate_manifest_sha256")
               != provenance["formal_d0_candidate_manifest_sha256"]):
        raise AutoConfigError("Oscillator 0673 AL D0 provenance or 8D binding inconsistent")
    for index, (row, candidate) in enumerate(zip(rows, manifest["candidates"])):
        if (row.get("sample_id") != f"d0_v3_{index:03d}"
                or row.get("sample_id") != candidate.get("sample_id")
                or row.get("sampling_source") != candidate.get("sampling_source")
                or row.get("params") != candidate.get("params")
                or set(row.get("params", {})) != set(ordered)):
            raise AutoConfigError("Oscillator 0673 AL D0 candidate identity mismatch")
    if (sum(row["status"].get("parameter_valid") is True for row in rows) != 20
            or sum(row["status"].get("simulation_valid") is True for row in rows) != 20
            or sum(row["status"].get("measurement_valid") is True for row in rows) != 20
            or sum(row["status"].get("functional_valid") is True for row in rows) != 18
            or {row["sample_id"] for row in rows
                if row["status"].get("functional_valid") is False}
               != {"d0_v3_014", "d0_v3_017"}):
        raise AutoConfigError("Oscillator 0673 AL frozen physical validity changed")
    from ActiveLearning.active_learning import _recompute_initial_meets_spec

    relabeled = deepcopy(rows)
    if _recompute_initial_meets_spec(
            relabeled, targets, frequency_target_hz=137_500_000,
            require_full_joint_validity=True) is not None:
        raise AutoConfigError("Oscillator 0673 AL D0 already meets new specification")
    return config


def validate_pilot(runtime: Any, config_path: str | Path) -> dict[str, Any]:
    """Verify the exact approved plan and frozen, pre-existing D0 bytes."""
    if (runtime.circuit_type == "Oscillator" and runtime.circuit_id == "circuit_0970"
            and Path(config_path).name == "al_pilot_v2.yaml"):
        return _validate_0970_v2(runtime, config_path)
    if (runtime.circuit_type == "Oscillator" and runtime.circuit_id == "circuit_0296"
            and Path(config_path).name == "al_pilot_v2.yaml"):
        return _validate_0296_v2(runtime, config_path)
    if runtime.circuit_type == "Oscillator" and runtime.circuit_id == "circuit_0673":
        return _validate_0673(runtime, config_path)
    if runtime.circuit_type != "Oscillator" or runtime.circuit_id != "circuit_0279":
        raise AutoConfigError("Oscillator AL pilot is limited to circuit_0279")
    path = Path(config_path).resolve(strict=True)
    if path != PILOT.resolve(strict=True) or _sha(path) != APPROVED_CONFIG_SHA256:
        raise AutoConfigError("unapproved Oscillator AL pilot config")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (config.get("experiment_id") != "osc_0279_al_pilot_v1"
            or config.get("frequency_target_hz") != 55_500_000
            or config.get("target_specs") != {
                "frequency_error": {"operator": "<=", "value": 0.01},
                "output_vpp": {"operator": ">=", "value": 0.20},
                "period_relative_std": {"operator": "<=", "value": 0.01},
            }
            or config.get("active_learning", {}).get("max_iterations") != 5
            or config.get("active_learning", {}).get("stop_on_meets_spec") is not True
            or config.get("data", {}).get("d0_mode") != "reuse"
            or config.get("data", {}).get("initialize_if_missing", False) is not False
            or config.get("execution") != {
                "max_new_physical_attempts": 5,
                "physical_attempt_timeout_s": 120,
                "automatic_physical_retries": 0,
                "allow_replay": False,
            }):
        raise AutoConfigError("Oscillator AL pilot target or safety policy changed")
    references = {
        "formal_d0_jsonl_sha256": FORMAL / "d0_v3_seed42.jsonl",
        "formal_d0_initialization_sha256": FORMAL / "d0_v3_seed42_initialization.json",
        "formal_d0_candidate_manifest_sha256": PILOT.parent / "formal_d0_v1_candidate_manifest.json",
        "formal_d0_config_sha256": PILOT.parent / "formal_d0_v1.yaml",
        "formal_d0_run_metadata_sha256": FORMAL / "run_metadata.json",
        "performance_template_sha256": PILOT.parent / "al_pilot_v1_performance_template.yaml",
    }
    provenance = config.get("provenance") or {}
    for key, asset in references.items():
        if not asset.is_file() or _sha(asset) != provenance.get(key):
            raise AutoConfigError(f"Oscillator AL pilot asset mismatch: {key}")
    if config.get("data") != {
        "d0_mode": "reuse", "d0_path_relative_to": "config",
        "d0_path": "formal_d0_v1_output/d0_v3_seed42.jsonl",
        "initialize_if_missing": False,
    }:
        raise AutoConfigError("Oscillator AL pilot must reuse frozen Formal D0")
    if config.get("output") != {"output_dir": "al_pilot_v1_output"}:
        raise AutoConfigError("Oscillator AL output must be separate")
    manifest = json.loads(references["formal_d0_candidate_manifest_sha256"].read_text(encoding="utf-8"))
    metadata = json.loads(references["formal_d0_initialization_sha256"].read_text(encoding="utf-8"))
    rows = [json.loads(s) for s in references["formal_d0_jsonl_sha256"].read_text(
        encoding="utf-8").splitlines() if s.strip()]
    if (len(rows) != 20 or len(manifest.get("candidates", [])) != 20
            or metadata.get("records_sha256") != provenance["formal_d0_jsonl_sha256"]
            or metadata.get("config_sha256") != provenance["formal_d0_config_sha256"]
            or metadata.get("candidate_manifest_sha256")
               != provenance["formal_d0_candidate_manifest_sha256"]
            or metadata.get("circuit_id") != "circuit_0279"
            or manifest.get("candidate_schema_sha256")
               != runtime.candidate_builder.schema_sha256):
        raise AutoConfigError("Oscillator AL pilot D0 provenance is inconsistent")
    for index, (record, candidate) in enumerate(zip(rows, manifest["candidates"])):
        if (record.get("sample_id") != f"d0_v3_{index:03d}"
                or record.get("sample_id") != candidate.get("sample_id")
                or record.get("sampling_source") != candidate.get("sampling_source")
                or record.get("params") != candidate.get("params")):
            raise AutoConfigError("Oscillator AL pilot D0 candidate identity mismatch")
    return config


def bind_pilot_backend(runtime: Any, run_directory: Path, *, allow_real_spice: bool = False):
    """One bounded native backend; no simulator is launched by binding it."""
    if runtime.testbench_config.get("_oscillator_backend") is not None:
        raise AutoConfigError("Oscillator AL backend already bound")
    if runtime.circuit_id == "circuit_0279":
        target_hz = 55_500_000.0
        mode = "ring"
    elif runtime.circuit_id == "circuit_0673":
        target_hz = 137_500_000.0
        mode = "lc_differential"
    elif runtime.circuit_id == "circuit_0296":
        target_hz = 232_000_000.0
        mode = "lc_single_ended"
    elif runtime.circuit_id == "circuit_0970":
        target_hz = 60_000_000.0
        mode = "lc_differential"
        if (runtime.candidate_builder.measurement.measurement_window_mode != "fixed_v2"
                or runtime.testbench_config.get("frequency_target_hz") != target_hz
                or list(runtime.param_template["optimization_space"]["variables"])
                   != ["L0_L_h", "C0_C_f"]):
            raise AutoConfigError("0970 AL requires its 2D Fixed-V2 runtime binding")
    else:
        raise AutoConfigError("Oscillator AL backend circuit is not approved")
    if runtime.candidate_builder.measurement.mode != mode:
        raise AutoConfigError("Oscillator AL backend measurement mode mismatch")
    if runtime.circuit_id == "circuit_0296":
        if runtime.candidate_builder.measurement.measurement_window_mode != "fixed_v1":
            raise AutoConfigError("Oscillator 0296 V2 backend expected the frozen V1 fixture")
        runtime.candidate_builder.measurement = replace(
            runtime.candidate_builder.measurement, measurement_window_mode="adaptive_v2")
        runtime.testbench_config["measurement_window_mode"] = "adaptive_v2"
    backend = OscillatorNativeTransientBackend(
        runtime.candidate_builder, output_directory=run_directory / "native",
        max_physical_attempts=5, timeout_s=120, allow_real_spice=allow_real_spice,
    )
    runtime.testbench_config["_oscillator_backend"] = backend
    runtime.testbench_config["frequency_target_hz"] = target_hz
    return backend
