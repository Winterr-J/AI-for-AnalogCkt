"""Isolated LNA Ideal-stage profiling; import and --check never run SPICE."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "ActiveLearning" / "experiments" / "LNA"
FORMAL_RECEIPT = EXPERIMENTS / "formal_operating_conditions_v1_receipt.json"
BINDING_RECEIPT = EXPERIMENTS / "profiling_parameter_binding_v1_receipt.json"
FORMAL_RECEIPT_SHA256 = "5e933803333663b052025cf0198fba41482f83eacd52bf1a1485a517ff882449"
BINDING_RECEIPT_SHA256 = "4ef7142f5fa8fb47fcaff04bda2b7ed886808df91d4d52ddd35a6aa84c75c83a"
ALLOWED = frozenset({"circuit_0330", "circuit_0333"})


class ProfilingBlocked(RuntimeError):
    """A frozen input, binding, or execution safety condition failed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _durable_json(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _event(path: Path, **data: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **data}, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _actual_stage_a_names(payload: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for device, record in payload["device_parameters"].items():
        for field, metadata in record["tunable_parameters"].items():
            if metadata.get("optimizable") is not True:
                continue
            if field.endswith("_model"):
                name = field
            elif metadata.get("parameter_category") == "electrical":
                name = device
            elif field in {"W", "L", "m"}:
                name = f"{field}_{device}"
            else:
                name = device
            if name in names:
                raise ProfilingBlocked(f"duplicate Stage A parameter {name}")
            names.add(name)
    return names


def validate_binding(cid: str, contract: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Prove the experiment projection exhausts Stage A and is Stage B-backed."""
    if cid not in ALLOWED or contract.get("circuit_id") != cid or config.get("circuit_id") != cid:
        raise ProfilingBlocked("unsupported/mismatched LNA circuit")
    if contract.get("schema") != "lna_profiling_parameter_binding_v1" or config.get("targets") is not None:
        raise ProfilingBlocked("binding schema or no-target condition changed")
    if config.get("production_enabled") is not True or contract.get("topology_mode") != config.get("mode"):
        raise ProfilingBlocked("production/mode condition changed")
    base = ROOT / "dataset" / cid
    stage_a = yaml.safe_load((base / "parameters" / "tunable_parameters.yaml").read_text(encoding="utf-8"))
    stage_b = yaml.safe_load((base / "parameters" / "ideal_design_space.yaml").read_text(encoding="utf-8"))
    nominal = yaml.safe_load((base / "simulation" / "parameter" / "ideal_param.yaml").read_text(encoding="utf-8"))
    actual = _actual_stage_a_names(stage_a)
    opt = contract["optimizable_parameters"]
    names = [item["name"] for item in opt]
    excluded = [item["name"] for item in contract["excluded_stage_a_parameters"]]
    if len(set(names + excluded)) != len(names + excluded) or set(names + excluded) != actual:
        raise ProfilingBlocked("Stage A parameter dropped, duplicated, or silently admitted")
    if len(actual) != int(contract["stage_a_candidate_count"]):
        raise ProfilingBlocked("Stage A candidate count changed")
    frozen = {item["name"]: item["value"] for item in contract["frozen_parameters"]}
    if set(names) & set(frozen):
        raise ProfilingBlocked("frozen variable entered optimization domain")
    if cid == "circuit_0333":
        if float(frozen.get("R0", float("nan"))) != 10000.0 or float(config["source_condition"]["resistance_ohm"]) != 10000.0:
            raise ProfilingBlocked("0333 native source R0 not frozen at 10 kohm")
    else:
        if float(frozen.get("source_impedance_ohm", float("nan"))) != 50.0 or float(config["source_condition"]["resistance_ohm"]) != 50.0:
            raise ProfilingBlocked("0330 source fixture changed")
    if float(config["temperature_c"]) != float(frozen["temperature_c"]):
        raise ProfilingBlocked("temperature changed")
    if config["load_condition"]["external_load"] != frozen["external_load"]:
        raise ProfilingBlocked("external load changed")
    if cid == "circuit_0330":
        if float(config["frequency_condition"]["target_frequency_hz"]) != float(frozen["target_frequency_hz"]):
            raise ProfilingBlocked("tuned frequency changed")
    elif (float(config["frequency_condition"]["band_low_hz"]) != float(frozen["band_low_hz"])
          or float(config["frequency_condition"]["band_high_hz"]) != float(frozen["band_high_hz"])):
        raise ProfilingBlocked("broadband band changed")
    for item in opt:
        name = item["name"]
        if name.startswith(("W_", "L_")):
            device, field, conversion = name.split("_", 1)[1], name[0], 1e-6
            nominal_value = float(nominal["device_instances"][device][f"{field}_um"]) * conversion
        else:
            device, field, conversion = name, name[0], 1.0
            nominal_value = float(nominal["device_instances"][device][{"C": "C_f", "R": "R_ohm", "L": "L_h"}[field]])
        definition = stage_b["device_design_space"][device]["parameters"][field]
        lower = float(definition["minimum"]) * conversion
        upper = float(definition["maximum"]) * conversion
        if (definition.get("scale") != item["scale"] or str(definition["unit"]).casefold() != str("um" if conversion != 1.0 else item["unit"]).casefold()
                or not all(math.isfinite(v) for v in (lower, upper, nominal_value))
                or lower <= 0 or lower >= upper or not lower <= nominal_value <= upper
                or not all(math.isclose(float(item[key]), value, rel_tol=1e-12) for key, value in
                           (("lower", lower), ("upper", upper), ("nominal", nominal_value)))
                or not item.get("backend_binding")):
            raise ProfilingBlocked(f"{name}: Stage B/nominal/backend-binding contract mismatch")
    return opt


def preflight(cid: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Read-only byte-hash check, including the older operating-condition receipt."""
    if cid not in ALLOWED:
        raise ProfilingBlocked("only 0330/0333 are enabled; 0343 is blocked")
    if _sha(FORMAL_RECEIPT) != FORMAL_RECEIPT_SHA256 or _sha(BINDING_RECEIPT) != BINDING_RECEIPT_SHA256:
        raise ProfilingBlocked("frozen receipt hash mismatch")
    formal, binding = _load_json(FORMAL_RECEIPT), _load_json(BINDING_RECEIPT)
    if binding["formal_receipt_sha256"] != FORMAL_RECEIPT_SHA256:
        raise ProfilingBlocked("binding/formal receipt mismatch")
    for name, expected in formal["source_evidence_sha256"].items():
        if _sha(ROOT / name) != expected:
            raise ProfilingBlocked(f"formal evidence hash mismatch: {name}")
    for name, expected in binding["input_sha256"].items():
        if _sha(ROOT / name) != expected:
            raise ProfilingBlocked(f"Stage A/B/topology input hash mismatch: {name}")
    for circuit in ALLOWED:
        cfg_path = EXPERIMENTS / circuit / "formal_operating_conditions_v1.yaml"
        bind_path = EXPERIMENTS / circuit / "profiling_parameter_binding_v1.yaml"
        if (_sha(cfg_path) != formal["circuits"][circuit]["config_sha256"]
                or _sha(cfg_path) != binding["frozen_conditions"][circuit]
                or _sha(bind_path) != binding["binding_contracts"][circuit]):
            raise ProfilingBlocked(f"frozen config/binding hash mismatch: {circuit}")
    config = yaml.safe_load((EXPERIMENTS / cid / "formal_operating_conditions_v1.yaml").read_text(encoding="utf-8"))
    contract = yaml.safe_load((EXPERIMENTS / cid / "profiling_parameter_binding_v1.yaml").read_text(encoding="utf-8"))
    from ActiveLearning.InitializeD0.evaluator.lna_evaluator import validate_lna_config
    if validate_lna_config(config):
        raise ProfilingBlocked(f"invalid LNA config: {validate_lna_config(config)}")
    validate_binding(cid, contract, config)
    return config, contract, binding


def generate_samples(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Reuse existing bounded-local geometry and profiling's log-aware transforms."""
    from ActiveLearning.focused_profiling import _physical_to_unit
    from ActiveLearning.profiling import _unit_to_physical
    from ActiveLearning.profiling_local_sampler import sample_local_norm_bounded

    spec = contract["sampling"]
    if (spec["seed"], spec["nominal"], spec["local"], spec["global"], spec["local_radius"]) != (42, 1, 10, 9, 0.05):
        raise ProfilingBlocked("frozen sampling plan changed")
    space = contract["optimizable_parameters"]
    center = np.array([_physical_to_unit(item["nominal"], item) for item in space], dtype=float)
    rng = np.random.default_rng(42)
    local, _metadata = sample_local_norm_bounded(center, 0.05, 10, rng)
    global_points = rng.random((9, len(space)))
    points = [("nominal", center), *[("local", point) for point in local],
              *[("global", point) for point in global_points]]
    samples = []
    for index, (kind, point) in enumerate(points):
        params = {item["name"]: (float(item["nominal"]) if kind == "nominal" else
                                  _unit_to_physical(float(value), item))
                  for item, value in zip(space, point)}
        if set(params) != {item["name"] for item in space}:
            raise ProfilingBlocked("sample does not cover exactly optimization variables")
        samples.append({"sample_id": f"lna_profile_v1_{index:03d}", "sampling_type": kind,
                        "parameter_values": params, "parameter_valid": True,
                        "parameter_invalid_reason": None})
    return samples


def _native_status(sample_dir: Path) -> tuple[dict[str, Any], float]:
    """Unknown if a journal is absent; never treat absent completion as success."""
    counts = {name: {"attempted": 0, "completed": 0, "failed": 0} for name in ("op", "ac", "noise")}
    observed_native_s = 0.0
    for ledger in sample_dir.glob("evaluation_*/physical_attempts.jsonl"):
        for line in ledger.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            stage = event.get("stage")
            if stage not in counts:
                continue
            if event["event"] == "physical_started":
                counts[stage]["attempted"] += 1
            elif event["event"] == "physical_returned":
                counts[stage]["completed"] += 1
                observed_native_s += float(event["elapsed_s"])
            elif event["event"] == "physical_failed":
                counts[stage]["failed"] += 1
                observed_native_s += float(event["elapsed_s"])
    return counts, observed_native_s


def _worker(request_path: Path) -> int:
    request = _load_json(request_path)
    nonce = os.environ.get("LNA_PROFILING_WORKER_NONCE", "")
    if not nonce or hashlib.sha256(nonce.encode()).hexdigest() != request.get("worker_nonce_sha256"):
        raise ProfilingBlocked("internal worker requires parent-runner handshake")
    cid = request["circuit_id"]
    config, contract, _ = preflight(cid)
    expected = {item["name"] for item in contract["optimizable_parameters"]}
    if set(request["parameter_values"]) != expected:
        raise ProfilingBlocked("worker received unsupported or omitted parameter")
    params = request["parameter_values"]
    if hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest() != request.get("parameter_sha256"):
        raise ProfilingBlocked("worker parameter hash mismatch")
    for item in contract["optimizable_parameters"]:
        value = params[item["name"]]
        if (isinstance(value, bool) or not isinstance(value, (float, int))
                or not math.isfinite(value) or not item["lower"] <= value <= item["upper"]):
            raise ProfilingBlocked(f"worker parameter outside Stage B domain: {item['name']}")
    from ActiveLearning.InitializeD0.evaluator.lna_evaluator import LNAEvaluator
    result = LNAEvaluator(config, output_root=request_path.parent).evaluate(params)
    if result["functional_valid"]:
        from ActiveLearning.InitializeD0.evaluator.lna_measurement_core import noise_figure_db, voltage_gain_db
        evidence = Path(result["diagnostics"]["evidence_dir"])
        with np.load(evidence / "measurements.npz") as measurements:
            ac_f, gain = voltage_gain_db(measurements["ac_frequency_hz"], measurements["ac_vin_v"],
                                         measurements["ac_vout_v"])
            nf_f, nf = noise_figure_db(measurements["noise_frequency_hz"],
                                       measurements["input_noise_density_v_per_sqrt_hz"],
                                       source_ohm=float(config["source_condition"]["resistance_ohm"]),
                                       temperature_c=float(config["temperature_c"]))
        curve_path = request_path.parent / "curve.npz"
        with curve_path.open("xb") as stream:
            np.savez_compressed(stream, frequency_hz=ac_f, voltage_gain_db=gain,
                                noise_frequency_hz=nf_f, noise_figure_db=nf)
            stream.flush()
            os.fsync(stream.fileno())
        result["diagnostics"]["curve_file"] = str(curve_path)
        result["diagnostics"]["curve_sha256"] = _sha(curve_path)
    _durable_json(request_path.parent / "result.json", result)
    return 0


def summarize(output_dir: Path) -> dict[str, Any]:
    """Pure offline closure of all fixed samples; no simulator/provider imports."""
    run_config = _load_json(output_dir / "run_config.json")
    samples = json.loads((output_dir / "samples.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (output_dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = [sample["sample_id"] for sample in samples]
    started = [event for event in events if event["event"] == "started"]
    finished = [event for event in events if event["event"] == "finished"]
    if (len(samples) != 20 or len(started) != 20 or len(finished) != 20
            or [event["sample_id"] for event in started] != ids
            or [event["sample_id"] for event in finished] != ids
            or any(event.get("attempt_number") != 1 for event in started)
            or any(event.get("retry") != 0 for event in finished)):
        raise ProfilingBlocked("attempt ledger does not close exactly twenty unretried samples")
    if any(event["event"] == "supervision_uncertain" for event in events):
        raise ProfilingBlocked("uncertain child termination prevents profiling completion")
    cid = run_config["circuit_id"]
    gain_key, nf_key = (("voltage_gain_at_target_db", "noise_figure_at_target_db")
                        if cid == "circuit_0330" else
                        ("min_in_band_voltage_gain_db", "max_in_band_noise_figure_db"))
    rows: list[dict[str, Any]] = []
    totals = {stage: {"attempted": 0, "completed": 0, "failed": 0, "observed_native_seconds": 0.0}
              for stage in ("op", "ac", "noise")}
    for sample, end in zip(samples, finished):
        sample_dir = output_dir / sample["sample_id"]
        result_path = sample_dir / "result.json"
        result = _load_json(result_path) if result_path.is_file() else None
        if result is not None and result.get("meets_spec") is not None:
            raise ProfilingBlocked("target-free Profiling unexpectedly generated meets_spec")
        counts, _observed = _native_status(sample_dir)
        for stage, item in counts.items():
            for key in ("attempted", "completed", "failed"):
                totals[stage][key] += item[key]
        for ledger in sample_dir.glob("evaluation_*/physical_attempts.jsonl"):
            for line in ledger.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                if event.get("stage") in totals and event["event"] in {"physical_returned", "physical_failed"}:
                    totals[event["stage"]]["observed_native_seconds"] += float(event["elapsed_s"])
        metrics = (result or {}).get("metrics") or {}
        diagnostics = (result or {}).get("diagnostics") or {}
        functional = bool((result or {}).get("functional_valid"))
        curve = sample_dir / "curve.npz"
        curve_hash = _sha(curve) if curve.is_file() else None
        if functional and (curve_hash is None or curve_hash != diagnostics.get("curve_sha256")):
            raise ProfilingBlocked(f"valid sample missing/hash-mismatched curve: {sample['sample_id']}")
        if functional:
            with np.load(curve) as payload:
                required = ("frequency_hz", "voltage_gain_db", "noise_frequency_hz", "noise_figure_db")
                if any(key not in payload or not np.isfinite(payload[key]).all() for key in required):
                    raise ProfilingBlocked(f"curve incomplete/nonfinite: {sample['sample_id']}")
        row = {"sample_id": sample["sample_id"], "sampling_type": sample["sampling_type"],
               **sample["parameter_values"], "parameter_valid": bool((result or sample).get("parameter_valid")),
               "simulation_valid": bool((result or {}).get("simulation_valid")),
               "functional_valid": functional, "meets_spec": None,
               gain_key: metrics.get(gain_key), nf_key: metrics.get(nf_key),
               "dc_supply_power_w": metrics.get("dc_supply_power_w"),
               "peak_voltage_gain_db": metrics.get("peak_voltage_gain_db"),
               "peak_frequency_hz": metrics.get("peak_frequency_hz"),
               "curve_artifact": str(curve.relative_to(output_dir)) if curve_hash else None,
               "curve_hash": curve_hash,
               "physical_runtime_seconds_observed": end.get("observed_native_runtime_s"),
               "native_runtime_complete": end.get("native_runtime_complete"),
               "sample_wall_time_s": end.get("sample_wall_time_s"),
               "op_attempted": counts["op"]["attempted"], "ac_attempted": counts["ac"]["attempted"],
               "noise_attempted": counts["noise"]["attempted"],
               "timeout": end["timeout"], "worker_status": end["status"],
               "failure_reason": "; ".join((result or {}).get("failure_reasons") or []) or end.get("failure_reason")}
        rows.append(row)
    valid = [row for row in rows if row["functional_valid"]]
    def descriptive(key: str) -> dict[str, Any]:
        values = [float(row[key]) for row in valid if row[key] is not None]
        nominal = next((row[key] for row in valid if row["sampling_type"] == "nominal"), None)
        return {"nominal": nominal, "min": min(values) if values else None,
                "median": statistics.median(values) if values else None,
                "max": max(values) if values else None}
    pareto = []
    for row in valid:
        vector = (row[gain_key], row[nf_key], row["dc_supply_power_w"])
        if any(value is None for value in vector):
            continue
        dominated = any(other is not row and other[gain_key] is not None
                        and other[nf_key] is not None and other["dc_supply_power_w"] is not None
                        and other[gain_key] >= vector[0] and other[nf_key] <= vector[1]
                        and other["dc_supply_power_w"] <= vector[2]
                        and (other[gain_key] > vector[0] or other[nf_key] < vector[1]
                             or other["dc_supply_power_w"] < vector[2]) for other in valid)
        if not dominated:
            pareto.append(row["sample_id"])
    leaders = {}
    if valid:
        leaders = {"highest_gain": max(valid, key=lambda row: row[gain_key])["sample_id"],
                   "lowest_nf": min(valid, key=lambda row: row[nf_key])["sample_id"],
                   "lowest_pdc": min(valid, key=lambda row: row["dc_supply_power_w"])["sample_id"]}
    summary = {"schema": "lna_ideal_physical_profiling_v1_summary", "circuit_id": cid,
               "requested": 20, "parameter_valid": sum(row["parameter_valid"] for row in rows),
               "simulation_valid": sum(row["simulation_valid"] for row in rows),
               "functional_valid": len(valid), "timeouts": sum(row["timeout"] for row in rows),
               "physical_failures": sum(row["worker_status"] == "failed" for row in rows),
               "metrics": {gain_key: descriptive(gain_key), nf_key: descriptive(nf_key),
                           "dc_supply_power_w": descriptive("dc_supply_power_w")},
               "leaders": leaders, "non_dominated_sample_ids": pareto,
               "native_analyses": totals, "retries": 0, "replacement_samples": 0,
               "targets_generated": False, "llm_calls": 0, "d0_executed": False, "al_executed": False,
               "rows": rows}
    _durable_json(output_dir / "profiling_summary.json", summary)
    with (output_dir / "profiling_summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    receipt_files = [output_dir / name for name in ("run_config.json", "samples.json", "attempts.jsonl",
                      "profiling_summary.json", "profiling_summary.csv")]
    receipt_files += sorted(output_dir.glob("lna_profile_v1_*/*"))
    receipt_files += sorted(output_dir.glob("lna_profile_v1_*/evaluation_*/*"))
    _durable_json(output_dir / "hash_receipt.json", {str(path.relative_to(output_dir)): _sha(path)
                 for path in receipt_files if path.is_file()})
    return summary


def execute(cid: str, output_dir: Path, *, supervisor: Callable[..., Any] | None = None,
            timeout: float = 120.0) -> Path:
    """One circuit, 20 fixed samples, no retry/replacement; hard child timeout."""
    if os.name != "nt" and supervisor is None:
        raise ProfilingBlocked("Windows Job Object supervision is required")
    if not math.isfinite(timeout) or timeout <= 0 or timeout > 120:
        raise ProfilingBlocked("sample timeout must be in (0, 120]")
    config, contract, _ = preflight(cid)
    samples = generate_samples(contract)
    if output_dir.exists():
        raise ProfilingBlocked("profiling output directory already exists")
    output_dir.mkdir(parents=True, exist_ok=False)
    ledger = output_dir / "attempts.jsonl"
    _durable_json(output_dir / "run_config.json", {"circuit_id": cid, "sample_timeout_seconds": timeout,
        "retries": 0, "replacements": 0, "sampling": contract["sampling"],
        "formal_receipt_sha256": FORMAL_RECEIPT_SHA256,
        "binding_receipt_sha256": BINDING_RECEIPT_SHA256,
        "config_sha256": _sha(EXPERIMENTS / cid / "formal_operating_conditions_v1.yaml"),
        "contract_sha256": _sha(EXPERIMENTS / cid / "profiling_parameter_binding_v1.yaml")})
    _durable_json(output_dir / "samples.json", samples)
    if supervisor is None:
        from ActiveLearning.windows_job_isolation import run_in_job
        supervisor = run_in_job
    for sample in samples:
        # Asset drift is batch-fatal: do not launch another child.
        preflight(cid)
        sample_dir = output_dir / sample["sample_id"]
        sample_dir.mkdir(exist_ok=False)
        params = sample["parameter_values"]
        param_sha = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        nonce = secrets.token_hex(16)
        request = sample_dir / "request.json"
        _durable_json(request, {"circuit_id": cid, "sample_id": sample["sample_id"],
                                "sampling_type": sample["sampling_type"], "parameter_values": params,
                                "parameter_sha256": param_sha,
                                "worker_nonce_sha256": hashlib.sha256(nonce.encode()).hexdigest()})
        _event(ledger, event="started", status="started",
               started_at=datetime.now(timezone.utc).isoformat(),
               circuit_id=cid, sample_id=sample["sample_id"],
               sampling_type=sample["sampling_type"], parameter_sha256=param_sha,
               operating_condition_sha256=_sha(EXPERIMENTS / cid / "formal_operating_conditions_v1.yaml"),
               binding_receipt_sha256=BINDING_RECEIPT_SHA256, attempt_number=1,
               timeout_seconds=timeout, retries=0)
        started = time.monotonic()
        command = [str(Path(sys.executable).resolve()), "-m", "ActiveLearning.onboarding.lna_profiling_v1",
                   "--worker", str(request)]
        try:
            environment = dict(os.environ)
            environment["LNA_PROFILING_WORKER_NONCE"] = nonce
            proc = supervisor(command, cwd=ROOT, timeout=timeout, environment=environment)
            status = "completed" if proc.returncode == 0 and (sample_dir / "result.json").is_file() else "failed"
            exit_code = proc.returncode
            failure = None if status == "completed" else "worker nonzero exit or missing result"
            (sample_dir / "worker_stdout.txt").write_text(proc.stdout, encoding="utf-8")
            (sample_dir / "worker_stderr.txt").write_text(proc.stderr, encoding="utf-8")
        except subprocess.TimeoutExpired:
            status, exit_code, failure = "timeout", None, "child Job terminated and reaped after hard timeout"
        except BaseException as error:
            _event(ledger, event="supervision_uncertain", circuit_id=cid,
                   sample_id=sample["sample_id"], failure_reason=f"{type(error).__name__}: {error}")
            raise  # fail closed; process containment/termination may be uncertain
        counts, observed_native_s = _native_status(sample_dir)
        _event(ledger, event="finished", circuit_id=cid, sample_id=sample["sample_id"],
               finished_at=datetime.now(timezone.utc).isoformat(),
               status=status, exit_code=exit_code, timeout=status == "timeout", retry=0,
               sample_wall_time_s=time.monotonic() - started,
               observed_native_runtime_s=observed_native_s,
               native_runtime_complete=status != "timeout" and all(
                   item["attempted"] == item["completed"] + item["failed"] for item in counts.values()),
               op=counts["op"], ac=counts["ac"],
               noise=counts["noise"], failure_reason=failure)
    summary = summarize(output_dir)
    _durable_json(output_dir / "completion.json", {"status": "complete", "requested": 20,
        "attempted": len(samples), "retries": 0, "replacement_samples": 0})
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circuit-id", choices=sorted(ALLOWED))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is not None:
        return _worker(args.worker)
    if args.circuit_id is None or args.check == args.execute:
        parser.error("choose --check or --execute with --circuit-id")
    config, contract, _ = preflight(args.circuit_id)
    samples = generate_samples(contract)
    if args.check:
        print(json.dumps({"status": "READY_FOR_LNA_PHYSICAL_PROFILING", "circuit_id": args.circuit_id,
                          "mode": config["mode"], "optimization_dimension": len(contract["optimizable_parameters"]),
                          "samples": len(samples), "physical_calls": 0}))
        return 0
    if args.output_dir is None:
        parser.error("--execute requires --output-dir")
    execute(args.circuit_id, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
