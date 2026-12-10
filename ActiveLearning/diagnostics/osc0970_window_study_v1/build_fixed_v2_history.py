"""Deterministic, offline-only 0970 Formal D0 Fixed-V2 history derivation."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from ActiveLearning.onboarding.auto_config import build_active_learning_circuit_config
from ActiveLearning.onboarding.oscillator import select_oscillator_measurement_window
from ActiveLearning.onboarding.oscillator_0970_fixed_v2 import measure_fixed_v2_waveforms


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "ActiveLearning/experiments/Oscillator/circuit_0970/formal_d0_v1_output/d0_v3_seed42.jsonl"
DEST = ROOT / "ActiveLearning/experiments/Oscillator/circuit_0970/derived_d0_fixed_v2"
HISTORY = DEST / "d0_v3_seed42_fixed_v2.jsonl"
MANIFEST = DEST / "manifest.json"
SOURCE_SHA256 = "b44f84709fa86c2da8d3be13c5bf33a1455684f0fe19e57191ab338c023f130c"
VERSION = "osc0970_fixed_window_v2_history_v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> tuple[bytes, bytes]:
    if sha(SOURCE) != SOURCE_SHA256:
        raise ValueError("frozen Formal D0 V1 hash mismatch")
    originals = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    if len(originals) != 20:
        raise ValueError("Formal D0 must contain exactly 20 records")
    runtime = build_active_learning_circuit_config("Oscillator", "circuit_0970")
    select_oscillator_measurement_window(runtime, "fixed_v2")
    config = runtime.candidate_builder.measurement
    if config.policy.minimum_cycles != 20 or config.expected_end_s != 1e-6:
        raise ValueError("0970 measurement credibility or physical duration changed")
    evaluator_source = ROOT / "ActiveLearning/InitializeD0/evaluator/oscillator_evaluator.py"
    policy_hash = sha(evaluator_source)
    adapter_hash = sha(ROOT / "ActiveLearning/onboarding/oscillator_0970_fixed_v2.py")
    waveform_hashes = {}
    rows = []
    for index, source in enumerate(originals):
        sample_id = f"d0_v3_{index:03d}"
        if (source.get("sample_id") != sample_id
                or set(source.get("params", {})) != {"L0_L_h", "C0_C_f"}
                or source.get("status", {}).get("parameter_valid") is not True
                or source.get("status", {}).get("simulation_valid") is not True):
            raise ValueError(f"original sample identity or physical validity changed: {sample_id}")
        runtime.candidate_builder.validate(source["params"])
        native = runtime.candidate_builder._native_params(source["params"])
        if (native["L0_L_h"] != native["L1_L_h"]
                or native["C0_C_f"] != native["C1_C_f"]):
            raise ValueError(f"frozen 2D tied parameter identity changed: {sample_id}")
        physical = source["diagnostics"]["backend_diagnostics"]
        evaluation_id = physical["evaluation_id"]
        waveform = SOURCE.parent / "native" / evaluation_id / "waveforms.npz"
        if Path(physical["waveform_artifact"]).resolve() != waveform.resolve() or not waveform.is_file():
            raise ValueError(f"archived waveform identity mismatch: {sample_id}")
        waveform_hash = sha(waveform)
        waveform_hashes[sample_id] = waveform_hash
        with np.load(waveform, allow_pickle=False) as archive:
            waveforms = {name: archive[name] for name in archive.files}
        result = measure_fixed_v2_waveforms(waveforms, config)
        if (not result.measurement_valid or not result.functional_valid
                or result.metrics["frequency_error"] is not None
                or result.diagnostics.get("measurement_window_mode") != "fixed_v2"):
            raise ValueError(f"production Fixed-V2 replay did not recover sample: {sample_id}")
        row = deepcopy(source)
        row["metrics"] = dict(result.metrics)
        row["failure_reasons"] = list(result.failure_reasons)
        row["diagnostics"].update(result.diagnostics)
        row["diagnostics"]["fixed_v2_replay_provenance"] = {
            "source_sample_id": sample_id,
            "source_v1_d0_sha256": SOURCE_SHA256,
            "source_waveform_relative_path": str(waveform.relative_to(ROOT)).replace("\\", "/"),
            "source_waveform_sha256": waveform_hash,
            "source_evaluation_id": evaluation_id,
            "evaluator_source_sha256": policy_hash,
            "fixed_v2_adapter_sha256": adapter_hash,
            "physical_evaluations_added": 0,
        }
        row["status"].update({
            "parameter_valid": True, "simulation_valid": True,
            "measurement_valid": result.measurement_valid,
            "functional_valid": result.functional_valid,
            "functional_status": "valid" if result.functional_valid else "invalid",
            "functional_feasible": result.functional_valid,
            "meets_spec": None, "spec_evaluated": False,
        })
        row["history_interpretation"] = VERSION
        rows.append(row)
    if len({row["sample_id"] for row in rows}) != 20:
        raise ValueError("derived history would duplicate a physical sample")
    history = ("\n".join(json.dumps(row, sort_keys=True, separators=(",", ":"))
                         for row in rows) + "\n").encode("utf-8")
    manifest = {
        "schema": VERSION,
        "circuit_id": "circuit_0970",
        "source_v1_d0_sha256": SOURCE_SHA256,
        "source_v1_d0_relative_path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "derived_history_sha256": hashlib.sha256(history).hexdigest(),
        "evaluator_source_sha256": policy_hash,
        "fixed_v2_adapter_sha256": adapter_hash,
        "generator_source_sha256": sha(Path(__file__)),
        "fixture_sha256": config.fixture_sha256,
        "measurement_window_mode": "fixed_v2",
        "measurement_window_start_s": config.steady_start_s,
        "measurement_window_end_s": config.expected_end_s,
        "minimum_cycles": config.policy.minimum_cycles,
        "sample_count": len(rows),
        "unique_physical_sample_count": len(rows),
        "functional_valid_count": sum(row["status"]["functional_valid"] for row in rows),
        "target_status": "UNSET",
        "physical_evaluations_added": 0,
        "waveform_sha256_by_sample": waveform_hashes,
    }
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if sha(SOURCE) != SOURCE_SHA256:
        raise ValueError("frozen Formal D0 changed during replay")
    return history, manifest_bytes


def main() -> None:
    history, manifest = build()
    verify = sys.argv[1:] == ["--verify"]
    if sys.argv[1:] and not verify:
        raise ValueError("only --verify is supported")
    if not verify:
        DEST.mkdir(parents=True, exist_ok=True)
    for path, content in ((HISTORY, history), (MANIFEST, manifest)):
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"existing derived artifact differs: {path}")
        elif verify:
            raise ValueError(f"derived artifact missing: {path}")
        else:
            path.write_bytes(content)
    print(f"derived_records=20 functional_valid=20 history_sha256={hashlib.sha256(history).hexdigest()}")


if __name__ == "__main__":
    main()
