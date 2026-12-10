"""Bounded SCFilter two-point calibration D0; no targets, AL, or retries.

Each native frequency runs in a fresh process. Prior identical completed
Limited-D0 points are replayed only after source and artifact hash checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ActiveLearning.InitializeD0 import build_runtime_d0, save_d0_dataset
from ActiveLearning.InitializeD0.d0_builder import _generate_samples
from ActiveLearning.InitializeD0.evaluator.sc_filter_backend import (
    SCFilterNativeTransientBackend, SCFilterPhysicalAttemptLedger, _append_fsynced,
)
from ActiveLearning.InitializeD0.evaluator.sc_filter_factory import SCFilterParameterizedFactory, sha256
from ActiveLearning.onboarding.auto_config import build_active_learning_circuit_config
from ActiveLearning.onboarding.sc_filter_target_v2 import configure_two_point_runtime

HERE = Path(__file__).resolve().parent
OLD = ROOT / "ActiveLearning/diagnostics/sc_filter_limited_d0_canary_v1"
IDS = ("circuit_0647", "circuit_0650")
SETTINGS = {
    "circuit_0647": {"reference_hz": 50000, "comparison_hz": 250000,
                     "provisional_gain_min_db": -6.0, "provisional_separation_min_db": 1.0,
                     "filter_type": "lowpass"},
    "circuit_0650": {"reference_hz": 200000, "comparison_hz": 50000,
                     "provisional_gain_min_db": -24.0, "provisional_separation_min_db": 11.8,
                     "filter_type": "highpass"},
}
PROBES = {"circuit_0647": (50000.0, 250000.0),
          "circuit_0650": (50000.0, 200000.0)}
SAMPLING = {"sampling_mode": "v3", "seed": 42, "n_samples": 20,
            "n_local": 10, "n_global": 9, "local_factor": 1.25}
MAX_PHYSICAL_ATTEMPTS = 80
POINT_TIMEOUT_S = 300
RECORD_TIMEOUT_S = 700
APPROVED_DLL = Path(r"D:\analogCkt\Batch_simulation\vendor\Spice64_dll\dll-vs\ngspice.dll")
APPROVED_DLL_SHA256 = "e5ef5b70cfd08a63cdfdb40fa2b610735921f624c53848363f33b20d05169576"
SOURCE_FILES = (
    "ActiveLearning/InitializeD0/d0_builder.py",
    "ActiveLearning/InitializeD0/sampling/initial_sampler.py",
    "ActiveLearning/InitializeD0/evaluator/sc_filter_backend.py",
    "ActiveLearning/InitializeD0/evaluator/sc_filter_evaluator.py",
    "ActiveLearning/InitializeD0/evaluator/sc_filter_factory.py",
    "ActiveLearning/InitializeD0/evaluator/sc_filter_two_point.py",
    "ActiveLearning/InitializeD0/validation/sc_filter_functional_validator.py",
    "ActiveLearning/onboarding/sc_filter_target_v2.py",
    "ActiveLearning/onboarding/auto_config.py",
)


class PhysicalAbort(BaseException):
    """Escape the evaluator's failure catcher on infrastructure/provenance faults."""


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write_once(path: Path, value: Any) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def records_path(circuit_id: str) -> Path:
    return HERE / f"{circuit_id}_d0.jsonl"


def read_records(circuit_id: str) -> list[dict]:
    path = records_path(circuit_id)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line] if path.exists() else []


def old_records(circuit_id: str) -> list[dict]:
    path = OLD / f"canary_{circuit_id}_d0_v3_seed42.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != 5:
        raise RuntimeError("historical Limited D0 is incomplete")
    return rows


def plan(circuit_id: str) -> list[dict]:
    runtime = build_active_learning_circuit_config("SCFilter", circuit_id)
    return _generate_samples(runtime.param_template, **SAMPLING, local_radius=None)


def runtime(circuit_id: str):
    if circuit_id not in IDS:
        raise ValueError("circuit outside calibration plan")
    item = SETTINGS[circuit_id]
    rt = build_active_learning_circuit_config("SCFilter", circuit_id)
    factory = SCFilterParameterizedFactory(circuit_id)
    overlay = {"target_schema_version": "scfilter_two_point_v2",
               "filter": {"type": item["filter_type"]},
               "sc_filter_two_point": {
                   "reference_frequency_hz": item["reference_hz"],
                   "comparison_frequency_hz": item["comparison_hz"],
                   "target_status": "experimental"}}
    # A syntactically valid V2 overlay; no target is passed to D0 or evaluator.
    provisional = {"reference_gain_db": {"operator": ">=", "value": item["provisional_gain_min_db"]},
                   "gain_separation_db": {"operator": ">=", "value": item["provisional_separation_min_db"]}}
    configure_two_point_runtime(rt, overlay, provisional)
    cfg = rt.testbench_config["sc_filter_measurement_config"]
    cfg["targets"] = {}
    cfg["measurement"]["required_probe_frequencies_hz"] = list(PROBES[circuit_id])
    cfg["measurement"]["coarse_frequencies_hz"] = []
    cfg["measurement"]["max_cutoff_refinement_points"] = 0
    if set(rt.param_template["optimization_space"]["variables"]) != set(factory.nominal_params):
        raise RuntimeError("Stage B / source-locked parameter space mismatch")
    if "VCONT1" in factory.nominal_params or "VCONT1" in factory.fixture.get("bias_v", {}):
        raise RuntimeError("forbidden independent VCONT1 binding")
    if circuit_id == "circuit_0650" and any(
            line.split()[0].upper() == "VVCONT1"
            for line in str(factory(factory.nominal_params, PROBES[circuit_id][0])).splitlines()
            if line.strip()):
        raise RuntimeError("forbidden independent VVCONT1 source")
    return rt, factory, cfg


def snapshot() -> dict:
    if not APPROVED_DLL.is_file() or hash_file(APPROVED_DLL) != APPROVED_DLL_SHA256:
        raise RuntimeError("approved ngspice DLL identity mismatch")
    files = [Path(__file__), *(ROOT / name for name in SOURCE_FILES)]
    circuits = {}
    for circuit_id in IDS:
        rt, factory, cfg = runtime(circuit_id)
        samples = plan(circuit_id)
        if len(samples) != 20 or [s["sampling_source"] for s in samples] != [
                "nominal", *(["local"] * 10), *(["global"] * 9)]:
            raise RuntimeError("20-point D0 composition mismatch")
        if len({canonical_hash(s["params"]) for s in samples}) != 20:
            raise RuntimeError("duplicate parameter vector in frozen plan")
        old = old_records(circuit_id)
        overlaps = [[i, j] for i, s in enumerate(samples) for j, row in enumerate(old)
                    if s["params"] == row["params"]]
        for i, _ in overlaps:
            params = samples[i]["params"]
            for frequency in PROBES[circuit_id]:
                deck_hash = hashlib.sha256(str(factory(params, frequency)).encode()).hexdigest()
                hit = attempt_lookup(OLD / "physical_attempts.jsonl", circuit_id,
                                     canonical_hash(params), frequency,
                                     sha256(factory.fixture_path), deck_hash)
                if hit is None or hit["finish"]["event"] != "attempt_completed":
                    raise RuntimeError("overlapping historical physical point is not complete")
                if hash_file(Path(hit["finish"]["waveform_artifact"])) != hit["finish"]["waveform_sha256"]:
                    raise RuntimeError("overlapping historical waveform hash mismatch")
        files.extend((factory.topology_path, factory.fixture_path, factory.ideal_path,
                      factory.space_path, OLD / f"canary_{circuit_id}_d0_v3_seed42.jsonl"))
        circuits[circuit_id] = {
            "dimensions": len(factory.nominal_params), "sample_ids": [s["sample_id"] for s in samples],
            "sample_classes": [s["sampling_source"] for s in samples],
            "params_sha256": [canonical_hash(s["params"]) for s in samples],
            "historical_overlap": overlaps, "fixture_sha256": sha256(factory.fixture_path),
            "required_frequencies_hz": list(PROBES[circuit_id]),
            "measurement_config_sha256": canonical_hash(cfg),
            "targets_during_execution": None, "cutoff_search_points": 0,
        }
    files.append(OLD / "physical_attempts.jsonl")
    return {"schema": "sc_filter_target_calibration_d0_v1", "sampling": SAMPLING,
            "physical_attempt_cap": MAX_PHYSICAL_ATTEMPTS, "automatic_retries": 0,
            "point_timeout_s": POINT_TIMEOUT_S, "record_timeout_s": RECORD_TIMEOUT_S,
            "approved_dll_sha256": APPROVED_DLL_SHA256,
            "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): hash_file(p) for p in files},
            "circuits": circuits}


def require_freeze() -> None:
    path = HERE / "plan_freeze.json"
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != snapshot():
        raise RuntimeError("calibration plan/source freeze missing or changed")


def events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line] if path.exists() else []


def attempt_lookup(path: Path, circuit_id: str, params_hash: str,
                   frequency_hz: float, fixture_hash: str, deck_hash: str) -> dict | None:
    rows = events(path)
    starts = [e for e in rows if e.get("event") == "attempt_started"
              and e.get("circuit_id") == circuit_id and e.get("frequency_hz") == frequency_hz
              and e.get("params_sha256") == params_hash and e.get("fixture_sha256") == fixture_hash]
    if len(starts) > 1:
        raise RuntimeError("duplicate historical physical identity")
    if not starts:
        return None
    start = starts[0]
    if start["generated_netlist_sha256"] != deck_hash or hash_file(Path(start["runtime_netlist"])) != deck_hash:
        raise RuntimeError("historical netlist/source identity mismatch")
    finishes = [e for e in rows if e.get("attempt_index") == start["attempt_index"]
                and e.get("event") in ("attempt_completed", "attempt_failed")]
    if len(finishes) != 1:
        raise RuntimeError("unfinished or contradictory historical physical attempt")
    return {"start": start, "finish": finishes[0]}


class IsolatedBackend:
    def __init__(self, circuit_id: str, sample_index: int, factory: SCFilterParameterizedFactory):
        self.circuit_id = circuit_id
        self.sample_index = sample_index
        self.factory = factory

    def run_point(self, params: dict[str, float], frequency_hz: float) -> dict:
        require_freeze()
        sample = plan(self.circuit_id)[self.sample_index]
        if sample["params"] != params or frequency_hz not in PROBES[self.circuit_id]:
            raise RuntimeError("physical point outside frozen plan")
        params_hash = canonical_hash(params)
        fixture_hash = sha256(self.factory.fixture_path)
        deck_hash = hashlib.sha256(str(self.factory(params, frequency_hz)).encode()).hexdigest()
        current = attempt_lookup(HERE / "physical_attempts.jsonl", self.circuit_id,
                                 params_hash, frequency_hz, fixture_hash, deck_hash)
        historical = attempt_lookup(OLD / "physical_attempts.jsonl", self.circuit_id,
                                    params_hash, frequency_hz, fixture_hash, deck_hash)
        if current and historical:
            raise RuntimeError("same physical condition executed in both ledgers")
        hit = current or historical
        source = "current_calibration" if current else "limited_d0" if historical else None
        if hit is None:
            _append_fsynced(HERE / "sample_intents.jsonl", {
                "circuit_id": self.circuit_id, "sample_index": self.sample_index,
                "sample_id": sample["sample_id"], "sample_class": sample["sampling_source"],
                "params_sha256": params_hash, "frequency_hz": frequency_hz,
                "fixture_sha256": fixture_hash, "measurement_config_sha256":
                    snapshot()["circuits"][self.circuit_id]["measurement_config_sha256"]})
            try:
                completed = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--point-worker",
                     self.circuit_id, str(self.sample_index), str(frequency_hz)],
                    cwd=ROOT, capture_output=True, text=True, timeout=POINT_TIMEOUT_S, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise PhysicalAbort(f"physical worker launch/timeout: {exc}") from exc
            hit = attempt_lookup(HERE / "physical_attempts.jsonl", self.circuit_id,
                                 params_hash, frequency_hz, fixture_hash, deck_hash)
            if hit is None:
                raise PhysicalAbort("native worker returned without physical ledger start: " + completed.stderr[-1500:])
            if completed.returncode != 0 and hit["finish"]["event"] == "attempt_completed":
                raise PhysicalAbort("worker failed after completed physical attempt: " + completed.stderr[-1500:])
            source = "current_calibration"
        finish = hit["finish"]
        if finish["event"] != "attempt_completed":
            raise RuntimeError("ledgered_physical_failure:" + str(finish.get("failure_category")))
        waveform = Path(finish["waveform_artifact"])
        if hash_file(waveform) != finish["waveform_sha256"]:
            raise RuntimeError("physical waveform hash mismatch")
        with np.load(waveform, allow_pickle=False) as archive:
            waves = {name: archive[name] for name in archive.files}
        return {"waveforms": waves, "spice_runtime_s": 0.0 if historical else float(finish["native_runtime_s"]),
                "physical_attempts": 0 if historical else 1,
                "provenance": {"source": source, "source_attempt_index": hit["start"]["attempt_index"],
                               "fixture_sha256": fixture_hash, "generated_netlist_sha256": deck_hash,
                               "waveform_artifact": str(waveform), "waveform_sha256": finish["waveform_sha256"]}}


def point_worker(circuit_id: str, sample_index: int, frequency_hz: float) -> None:
    require_freeze()
    if circuit_id not in IDS or not 0 <= sample_index < 20 or frequency_hz not in PROBES[circuit_id]:
        raise ValueError("point-worker request outside frozen plan")
    rt, factory, cfg = runtime(circuit_id)
    del rt
    sample = plan(circuit_id)[sample_index]
    params = sample["params"]
    if attempt_lookup(HERE / "physical_attempts.jsonl", circuit_id, canonical_hash(params),
                      frequency_hz, sha256(factory.fixture_path),
                      hashlib.sha256(str(factory(params, frequency_hz)).encode()).hexdigest()):
        raise RuntimeError("physical point already attempted; no retry/replay")
    if attempt_lookup(OLD / "physical_attempts.jsonl", circuit_id, canonical_hash(params),
                      frequency_hz, sha256(factory.fixture_path),
                      hashlib.sha256(str(factory(params, frequency_hz)).encode()).hexdigest()):
        raise RuntimeError("historical physical point already attempted; no duplicate")
    backend = SCFilterNativeTransientBackend(
        factory, cfg["measurement"], step_s=float(factory.fixture["transient"]["step_s"]),
        end_s=float(factory.fixture["transient"]["end_s"]), circuit_id=circuit_id,
        fixture_sha256=sha256(factory.fixture_path),
        ledger=SCFilterPhysicalAttemptLedger(HERE, maximum_attempts=MAX_PHYSICAL_ATTEMPTS))
    backend.run_point(params, frequency_hz)


def record_worker(circuit_id: str, sample_index: int) -> None:
    require_freeze()
    if circuit_id not in IDS or not 0 <= sample_index < 20:
        raise ValueError("record-worker request outside frozen plan")
    prior = read_records(circuit_id)
    if len(prior) != sample_index:
        raise RuntimeError("D0 checkpoint count differs from frozen index")
    rt, factory, _ = runtime(circuit_id)
    rt.testbench_config["_sc_filter_backend"] = IsolatedBackend(circuit_id, sample_index, factory)

    def persist(record: dict) -> None:
        if record["status"]["meets_spec"] is not None or record["status"].get("spec_evaluated"):
            raise RuntimeError("calibration D0 unexpectedly evaluated a specification")
        enriched = dict(record)
        enriched["circuit_id"] = circuit_id
        enriched["sample_index"] = sample_index
        with records_path(circuit_id).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(enriched, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    result = build_runtime_d0(rt, target_specs=None, resume_records=prior,
                              max_new_records=1, record_callback=persist, **SAMPLING)
    if len(result) != sample_index + 1:
        raise RuntimeError("record-worker did not persist one D0 sample")


def run() -> None:
    freeze = HERE / "plan_freeze.json"
    if freeze.exists() or any(records_path(c).exists() for c in IDS) or (HERE / "physical_attempts.jsonl").exists():
        raise FileExistsError("calibration output already exists; no automatic replay")
    write_once(freeze, snapshot())
    require_freeze()
    started = perf_counter()
    for circuit_id in IDS:
        for index in range(20):
            child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                    "--record-worker", circuit_id, str(index)],
                                   cwd=ROOT, capture_output=True, text=True,
                                   timeout=RECORD_TIMEOUT_S, check=False)
            if child.returncode != 0 or len(read_records(circuit_id)) != index + 1:
                raise RuntimeError(f"D0 record failed at {circuit_id}/{index}: {child.stderr[-3000:]}")
            print(f"{circuit_id} {index + 1}/20 persisted", flush=True)
    for circuit_id in IDS:
        rows = read_records(circuit_id)
        if len(rows) != 20 or any(r["status"]["meets_spec"] is not None for r in rows):
            raise RuntimeError("D0 completion or no-target invariant failed")
        save_d0_dataset(rows, HERE, f"{circuit_id}_d0", reuse_existing_jsonl=True)
    write_once(HERE / "execution_summary.json", {"controller_wall_s": perf_counter() - started,
                                                  "records": {c: len(read_records(c)) for c in IDS}})


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--record-worker", nargs=2)
    group.add_argument("--point-worker", nargs=3)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(snapshot(), indent=2, sort_keys=True))
    elif args.run:
        run()
    elif args.record_worker:
        record_worker(args.record_worker[0], int(args.record_worker[1]))
    else:
        point_worker(args.point_worker[0], int(args.point_worker[1]), float(args.point_worker[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
