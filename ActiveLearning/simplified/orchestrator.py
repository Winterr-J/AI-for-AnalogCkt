"""Sequential, round-complete Simplified Ideal-AL. No predictive acquisition."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time

from ActiveLearning.active_learning import (
    _has_required_success_gates, _recompute_initial_meets_spec,
    _make_logged_llm_client, _sum_token_usage, _analysis_totals,
)
from ActiveLearning.experiment_logging import append_jsonl_record, write_config_snapshot, create_run_directory
from ActiveLearning.inverse_design import propose_inverse_design_seed
from ActiveLearning.real_evaluation import evaluate_selected_candidate
from .candidate_bank import generate_candidate_bank, load_candidate_bank, save_candidate_bank, positive_integer
from .candidate_selector import select_candidates
from .geometry import Geometry

DEFAULTS = {"candidate_bank_size": 1_000_000, "retrieval_shortlist_size": 5_000,
            "spice_batch_size": 5, "mmr_lambda": .7, "candidate_bank_seed": 42,
            "max_iterations": 5, "stop_on_meets_spec": True}
SUPPORTED_TYPES = {"CurrentMirror", "OpAmp", "Comparator", "Filter"}
TIMERS = ("candidate_bank_generation_seconds", "candidate_bank_load_seconds",
          "inverse_design_seconds", "candidate_retrieval_seconds", "mmr_selection_seconds",
          "real_spice_seconds", "dataset_update_seconds")


def configured_algorithm(config):
    algorithm = (config.get("active_learning") or {}).get("algorithm", "legacy_v1")
    if algorithm not in {"legacy", "legacy_v1", "simplified_v1"}:
        raise ValueError(f"Unsupported Active Learning algorithm: {algorithm!r}")
    return algorithm


def validate_settings(settings=None):
    options = dict(settings or {})
    if set(options) - set(DEFAULTS):
        raise ValueError(f"Unknown simplified settings: {sorted(set(options)-set(DEFAULTS))}")
    options = {**DEFAULTS, **options}
    for key in ("candidate_bank_size", "retrieval_shortlist_size", "spice_batch_size", "max_iterations"):
        options[key] = positive_integer(options[key], key)
    if not options["candidate_bank_size"] >= options["retrieval_shortlist_size"] >= options["spice_batch_size"]:
        raise ValueError("Simplified requires N >= M >= q >= 1")
    seed = options["candidate_bank_seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("candidate_bank_seed must be a nonnegative integer")
    weight = options["mmr_lambda"]
    if isinstance(weight, bool) or not isinstance(weight, (float, int)) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("mmr_lambda must be finite and in [0,1]")
    if type(options["stop_on_meets_spec"]) is not bool:
        raise ValueError("stop_on_meets_spec must be bool")
    return options


def _json(path, payload):
    """Atomic replacement for our own snapshots/summaries only."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False, default=float)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _history(path, records):
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, default=float) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def run_simplified_active_learning(records, circuit_info, parameter_template, performance_template,
                                   target_specs, adapter, *, output_dir, runtime=None, settings=None,
                                   llm_client=None, run_id=None, context_k=5,
                                   bank_path=None, bank_metadata_path=None, snapshot=None):
    """Evaluate every selected candidate before testing round success.

    Unexpected exceptions are persisted and re-raised. Returned-invalid records
    are retained normally. Counters denote candidate API attempts, not native
    analyses; candidate success means simulation_valid is explicitly True.
    """
    circuit_type = circuit_info.get("circuit_type")
    if circuit_type not in SUPPORTED_TYPES or getattr(runtime, "configuration_id", None):
        raise ValueError(f"simplified_v1 unsupported-guard/runtime: {circuit_type}")
    if runtime is not None and (runtime.circuit_type != circuit_type
                               or runtime.circuit_id != circuit_info.get("circuit_id")):
        raise ValueError("Simplified runtime/circuit identity mismatch")
    options = validate_settings(settings)
    geometry = Geometry(parameter_template)
    records = deepcopy(records)  # target relabeling never modifies caller/archive
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    # No automatic resume/re-execution of an existing identity.
    with (directory / "simplified_execution_claim.json").open("x", encoding="utf-8") as stream:
        json.dump({"algorithm": "simplified_v1", "run_id": run_id}, stream)
    started = time.perf_counter()
    totals = dict.fromkeys(TIMERS, 0.)
    usage, requests, rounds = [], [], []
    initial_count = len(records)
    evaluations = successes = failures = 0
    bank = None
    bank_identity = None
    success_record = None
    stop_reason = "max_iterations"
    pending = None
    bank_path = Path(bank_path) if bank_path is not None else directory / "candidate_bank.npy"
    bank_metadata_path = Path(bank_metadata_path) if bank_metadata_path is not None else directory / "candidate_bank.meta.json"
    effective = {**deepcopy(snapshot or {}), "algorithm": "simplified_v1", "simplified": options,
                 "circuit_info": dict(circuit_info), "run_id": run_id, "target_specs": target_specs,
                 "parameter_template_sha256": geometry.fingerprint, "inverse_context_k": context_k,
                 "candidate_bank": {"array_path": str(bank_path.resolve()),
                                    "metadata_path": str(bank_metadata_path.resolve()), "identity": None},
                 "llm_runtime_identity": {"provider": os.getenv("AL_LLM_PROVIDER", "openai") if llm_client is None else "injected",
                                          "model": (os.getenv("GEMINI_MODEL") if os.getenv("AL_LLM_PROVIDER") == "gemini"
                                                    else os.getenv("OPENAI_MODEL")) if llm_client is None else None}}

    def token_counts(entries, events):
        if any(not event["token_usage_recorded"] for event in events):
            return dict.fromkeys(("input_tokens", "output_tokens", "total_tokens"), None)
        return _sum_token_usage(entries)

    def finish():
        tokens = token_counts(usage, requests)
        summary = {**dict(circuit_info), "algorithm": "simplified_v1", "run_id": run_id,
                   "timestamp": ((snapshot or {}).get("output") or {}).get("timestamp"),
                   **options, "iterations_completed": len(rounds), "stop_reason": stop_reason,
                   "meets_spec": success_record is not None,
                   "success_sample_id": success_record.get("sample_id") if success_record else None,
                   "success_metrics": success_record.get("metrics") if success_record else None,
                   "candidate_bank_identity": bank_identity,
                   "total_new_samples": len(records)-initial_count,
                   "candidate_evaluations": evaluations,
                   "candidate_evaluation_successes": successes, "candidate_evaluation_failures": failures,
                   "functional_valid_samples": sum(r.get("status", {}).get("functional_valid") is True for r in records[initial_count:]),
                   "total_seconds": time.perf_counter()-started, **totals, **tokens,
                   "total_tokens": tokens["total_tokens"], "llm_calls": len(requests),
                   "llm_inference_seconds": sum(e["elapsed_seconds"] for e in requests),
                   "llm_token_usage_complete": all(e["token_usage_recorded"] for e in requests),
                   "target_specs": target_specs,
                   "native_analysis_diagnostics": _analysis_totals(records[initial_count:])}
        _json(directory / "summary.json", summary)
        return {**summary, "records": records, "round_log": rounds, "total_timing": {"total_seconds": summary["total_seconds"], **totals}}

    try:
        initial = _recompute_initial_meets_spec(records, target_specs, circuit_type)
        success_record = initial
        write_config_snapshot(directory, effective)
        _history(directory / "active_learning_records.jsonl", records)
        if options["stop_on_meets_spec"] and initial is not None:
            success_record, stop_reason = initial, "initial_d0_meets_spec"
            return finish()
        tick = time.perf_counter()
        if bank_path.exists() != bank_metadata_path.exists():
            raise ValueError("Incomplete existing candidate-bank artifact pair")
        if bank_path.exists():
            bank = load_candidate_bank(parameter_template, bank_path, bank_metadata_path)
            if (bank.metadata["bank_size"] != options["candidate_bank_size"]
                    or bank.metadata["random_seed"] != options["candidate_bank_seed"]):
                raise ValueError("Existing bank N/seed differs from requested identity")
            totals["candidate_bank_load_seconds"] = time.perf_counter()-tick
        else:
            bank = generate_candidate_bank(parameter_template, bank_size=options["candidate_bank_size"],
                                           random_seed=options["candidate_bank_seed"])
            save_candidate_bank(bank, bank_path, bank_metadata_path)
            totals["candidate_bank_generation_seconds"] = time.perf_counter()-tick
        bank_identity = hashlib.sha256(json.dumps(bank.metadata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        effective["candidate_bank"].update(identity=bank_identity, metadata=bank.metadata)
        write_config_snapshot(directory, effective)
        for iteration in range(1, options["max_iterations"]+1):
            round_started = time.perf_counter()
            timing = {key: 0. for key in TIMERS if not key.startswith("candidate_bank_")}
            pending = {"iteration": iteration, "candidate_bank_identity": bank_identity,
                       "history_size_before_iteration": len(records),
                       "retrieval_shortlist_size": options["retrieval_shortlist_size"],
                       "mmr_selected_count": options["spice_batch_size"], "selected_candidates": [],
                       "evaluated_records": [], "round_meets_spec": False, "round_success_sample_id": None,
                       "timing": timing}
            try:
                client = _make_logged_llm_client(llm_client, usage, iteration, "inverse_design",
                                                request_log=requests, request_path=directory / "llm_requests.jsonl")
                tick = time.perf_counter()
                try:
                    inverse = propose_inverse_design_seed(records, circuit_info, parameter_template,
                                                          target_specs, context_k=context_k, llm_client=client)
                finally:
                    timing["inverse_design_seconds"] = time.perf_counter()-tick
                if inverse["parameter_valid"] is not True:
                    raise ValueError("Inverse-design seed failed parameter validation")
                pending.update(x_seed=inverse["x_seed"], inverse_diagnostics=inverse)
                # Indices are local to a bank. Foreign-bank history is excluded
                # by physical parameters, not by an unrelated numeric index.
                selection_history = [r if r.get("candidate_bank_identity") == bank_identity
                                     else {key: value for key, value in r.items() if key != "bank_index"}
                                     for r in records]
                candidates, selection_timing = select_candidates(
                    bank, inverse["x_seed"], parameter_template,
                    shortlist_size=options["retrieval_shortlist_size"], selected_count=options["spice_batch_size"],
                    mmr_lambda=options["mmr_lambda"], evaluated_records=selection_history, return_diagnostics=True)
                timing.update(selection_timing)
                if len(candidates) != options["spice_batch_size"] or len({c["bank_index"] for c in candidates}) != len(candidates):
                    raise ValueError("Simplified selector did not return exactly q unique bank points")
                for position, candidate in enumerate(candidates, 1):
                    pending["selected_candidates"].append({**candidate, "candidate_position": position,
                                                           "evaluation_index": None, "sample_id": None,
                                                           "status": None, "meets_spec": None})
                _json(directory / "round_in_progress.json", pending)
                completed = []
                for row in pending["selected_candidates"]:
                    evaluations += 1
                    row["evaluation_index"] = evaluations
                    sample_id = f"iter_{iteration:03d}_eval_{evaluations:06d}_{row['candidate_id']}"
                    request = {**row, "candidate_id": sample_id}
                    tick = time.perf_counter()
                    try:
                        record = evaluate_selected_candidate(request, adapter, target_specs,
                                                             runtime=runtime, run_functional=False)
                    except Exception:
                        failures += 1
                        row["status"] = {"evaluation_error": True}
                        raise
                    finally:
                        timing["real_spice_seconds"] += time.perf_counter()-tick
                    if record["status"].get("simulation_valid") is True:
                        successes += 1
                    else:
                        failures += 1
                    tick = time.perf_counter()
                    record.update(iteration=iteration, candidate_position=row["candidate_position"],
                                  evaluation_index=evaluations, bank_index=row["bank_index"],
                                  candidate_id=row["candidate_id"], candidate_bank_identity=bank_identity,
                                  circuit_type=circuit_type, circuit_id=circuit_info.get("circuit_id"))
                    if not record.get("sample_id") or record["sample_id"] in {r.get("sample_id") for r in records}:
                        raise ValueError("Duplicate or missing measured sample identity")
                    records.append(record)
                    completed.append(record)
                    row.update(sample_id=record["sample_id"], status=record["status"],
                               meets_spec=record["status"].get("meets_spec"))
                    pending["evaluated_records"].append(record["sample_id"])
                    _history(directory / "active_learning_records.jsonl", records)
                    append_jsonl_record(directory / "evaluations.jsonl", record)
                    _json(directory / "round_in_progress.json", pending)
                    timing["dataset_update_seconds"] += time.perf_counter()-tick
                round_success = next((r for r in completed if r["status"].get("meets_spec") is True
                                      and _has_required_success_gates(r, circuit_type)), None)
                if round_success is not None:
                    success_record = round_success
                pending.update(round_meets_spec=round_success is not None,
                               round_success_sample_id=round_success["sample_id"] if round_success else None,
                               usage=token_counts([u for u in usage if u["iteration"] == iteration],
                                                  [e for e in requests if e["iteration"] == iteration]))
                timing["iteration_total_seconds"] = time.perf_counter()-round_started
                rounds.append(pending)
                append_jsonl_record(directory / "round_log.jsonl", pending)
                if options["stop_on_meets_spec"] and round_success is not None:
                    stop_reason = "meets_spec"
                    break
            finally:
                for key in totals:
                    if key in timing:
                        totals[key] += timing[key]
        return finish()
    except Exception as error:
        stop_reason = "error"
        _json(directory / "failure.json", {"error_type": type(error).__name__, "message": str(error)})
        if pending is not None:
            _json(directory / "round_in_progress.json", pending)
        finish()
        raise
    finally:
        _history(directory / "llm_usage.jsonl", usage)
        if bank is not None:
            bank.close()


def run_configured_simplified(circuit_type, circuit_id, *, config_path=None, runtime_config=None,
                              llm_client=None, runs_root=None, max_iterations_override=None,
                              require_existing_d0=False, expected_config_sha256=None,
                              expected_d0_sha256=None, run_context_callback=None, **pilot_flags):
    """Reuse main's configuration/D0 resolution; never adapt frozen guards."""
    from ActiveLearning import main as entry
    if circuit_type not in SUPPORTED_TYPES or any(pilot_flags.values()):
        raise ValueError(f"simplified_v1 unsupported-guard/runtime: {circuit_type}")
    runtime = runtime_config or entry._runtime_for_config(circuit_type, circuit_id, config_path)
    if getattr(runtime, "configuration_id", None):
        raise ValueError("simplified_v1 unsupported-guard/configuration")
    paths, config, targets, d0_path = entry._resolve_experiment(circuit_type, circuit_id, config_path, runtime)
    if configured_algorithm(config) != "simplified_v1":
        raise ValueError("Explicit simplified_v1 configuration required")
    if expected_config_sha256 and hashlib.sha256(paths["config"].read_bytes()).hexdigest() != expected_config_sha256:
        raise ValueError("Frozen config fingerprint mismatch")
    settings = dict(config.get("simplified") or {})
    active = config.get("active_learning") or {}
    for key in ("max_iterations", "stop_on_meets_spec"):
        if key in active:
            settings[key] = active[key]
    if max_iterations_override is not None:
        settings["max_iterations"] = max_iterations_override
    settings = validate_settings(settings)
    Geometry(runtime.param_template)
    if not d0_path.is_file():
        data = config.get("data") or {}
        if require_existing_d0 or expected_d0_sha256 or not data.get("initialize_if_missing") or data.get("d0_mode") == "reuse":
            raise ValueError("Simplified requires configured measured D0")
        entry.initialize_configured_d0(runtime, config, targets, d0_path)
    if expected_d0_sha256 and hashlib.sha256(d0_path.read_bytes()).hexdigest() != expected_d0_sha256:
        raise ValueError("Frozen D0 fingerprint mismatch")
    entry._check_independent_d0(config, d0_path)
    records = entry._load_jsonl(d0_path)
    output = config.get("output") or {}
    root = Path(runs_root or output.get("runs_root") or entry._RUNS_ROOT)
    context = create_run_directory(root, circuit_type, circuit_id, "simplified_v1")
    if run_context_callback:
        run_context_callback(context)
    bank_files = config.get("candidate_bank") or {}
    def bank_file(key):
        value = bank_files.get(key)
        return (paths["config"].parent / value).resolve() if value is not None else None
    snapshot = deepcopy(config)
    snapshot["output"] = {**output, "run_id": context["run_id"], "timestamp": context["timestamp"],
                          "run_directory": str(context["run_directory"].resolve())}
    snapshot["data"] = {**config.get("data", {}), "resolved_d0_path": str(d0_path.resolve()),
                        "resolved_d0_sha256": hashlib.sha256(d0_path.read_bytes()).hexdigest()}
    return run_simplified_active_learning(
        records, entry._configured_circuit_info(runtime.param_template, config, runtime),
        runtime.param_template, entry._load_yaml(paths["performance_template"]), targets,
        entry._load_adapter(circuit_type, circuit_id, runtime), runtime=runtime,
        output_dir=context["run_directory"], run_id=context["run_id"], settings=settings,
        llm_client=llm_client, context_k=active.get("context_k", 5),
        bank_path=bank_file("array_path"), bank_metadata_path=bank_file("metadata_path"), snapshot=snapshot)
