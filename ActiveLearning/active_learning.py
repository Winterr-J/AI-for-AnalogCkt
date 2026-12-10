"""Thin orchestration loop for Active Learning V1."""

import inspect
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path

from ActiveLearning.acquisition import select_next_candidate
from ActiveLearning.acquisition.acquisition import SEMANTIC_NEAR_TIE_TAU
from ActiveLearning.data_expansion import expand_candidates
from ActiveLearning.data_expansion.data_expander import ensure_candidates_in_domain
from ActiveLearning.experiment_logging import append_jsonl_record
from ActiveLearning.inverse_design import (
    call_inverse_design_llm,
    propose_inverse_design_seed,
)
from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec
from ActiveLearning.performance_prediction import predict_candidate_performance
from ActiveLearning.real_evaluation import evaluate_selected_candidate
from ActiveLearning.validity import ValidityMemory
from ActiveLearning.validity.validity_memory import VALIDITY_V1_DEFAULTS


__all__ = ["run_active_learning"]

_STAGE_NAMES = (
    "inverse_design",
    "data_expansion",
    "performance_prediction",
    "acquisition",
    "real_spice",
)
_TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")


def _save_jsonl(items, output_dir, filename):
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / filename
    with path.open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False, default=float) + "\n")
    return path


def _sum_token_usage(entries):
    return {
        field: sum(entry[field] for entry in entries)
        for field in _TOKEN_FIELDS
    }


def _has_required_success_gates(record, circuit_type=None):
    """Respect explicit validity verdicts; retain legacy performance-only AL records."""
    status = record.get("status")
    if not isinstance(status, Mapping):
        status = record
    if (status.get("parameter_valid") is not True
            or status.get("simulation_valid") is not True):
        return False
    # Measurement validity is a VREF-era field; absence in legacy records is
    # not an invented failure, but an explicit False/None cannot be bypassed.
    is_voltage_reference = (
        circuit_type == "VoltageReference"
        or record.get("circuit_type") == "VoltageReference"
    )
    is_ldo = circuit_type == "LDO" or record.get("circuit_type") == "LDO"
    is_sc_amplifier = circuit_type == "SCAmplifier" or record.get("circuit_type") == "SCAmplifier"
    is_oscillator = circuit_type == "Oscillator" or record.get("circuit_type") == "Oscillator"
    if is_oscillator:
        return (status.get("parameter_valid") is True
                and status.get("simulation_valid") is True
                and status.get("measurement_valid") is True
                and status.get("functional_valid") is True)
    if ((is_voltage_reference or is_ldo or is_sc_amplifier or "measurement_valid" in status)
            and status.get("measurement_valid") is not True):
        return False
    if (is_ldo or is_sc_amplifier) and status.get("functional_valid") is not True:
        return False
    if "functional_valid" in status:
        return (status["functional_valid"] is True
                and status.get("functional_feasible") is not False)
    # Legacy CurrentMirror performance-only records explicitly use None here.
    return ("functional_feasible" in status
            and (status["functional_feasible"] is True
                 or status["functional_feasible"] is None))


def _recompute_initial_meets_spec(records, target_specs, circuit_type=None, *,
                                  frequency_target_hz=None,
                                  require_full_joint_validity=False):
    """Refresh initial-record feasibility for the current experiment targets."""
    first_feasible = None
    for record in records:
        sc_filter_v2 = (
            circuit_type == "SCFilter"
            and isinstance(record.get("diagnostics"), Mapping)
            and record["diagnostics"].get("target_schema_version") == "scfilter_two_point_v2"
        )
        status = record.get("status")
        if isinstance(status, Mapping):
            simulation_valid = status.get("simulation_valid")
        else:
            simulation_valid = record.get("simulation_valid")

        metrics = record.get("metrics")
        if frequency_target_hz is not None:
            if (not isinstance(frequency_target_hz, (int, float))
                    or isinstance(frequency_target_hz, bool)
                    or not math.isfinite(frequency_target_hz)
                    or frequency_target_hz <= 0
                    or not isinstance(metrics, dict)):
                raise ValueError("Oscillator history requires a finite positive target and mutable metrics")
            frequency = metrics.get("oscillation_frequency_hz")
            metrics["frequency_error"] = (
                abs(float(frequency) - frequency_target_hz) / frequency_target_hz
                if isinstance(frequency, (int, float))
                and not isinstance(frequency, bool) and math.isfinite(frequency)
                else None
            )
        if simulation_valid is True and isinstance(metrics, Mapping):
            numerical_result = check_meets_spec(metrics, target_specs)["meets_spec"]
            meets_spec = (
                _has_required_success_gates(
                    record, "Oscillator" if require_full_joint_validity else circuit_type)
                if numerical_result is True else numerical_result
            )
        else:
            # The SCFilter V2 experiment explicitly relabels unavailable or
            # invalid historical measurements as failed, never as unevaluated.
            meets_spec = False if sc_filter_v2 else None
        if sc_filter_v2:
            meets_spec = meets_spec is True

        if isinstance(status, dict):
            status["meets_spec"] = meets_spec
        if "meets_spec" in record or not isinstance(status, Mapping):
            record["meets_spec"] = meets_spec

        if first_feasible is None and meets_spec is True:
            first_feasible = record
    return first_feasible


def _best_observed_metrics(records, target_specs):
    """Per-metric best among valid observations; no synthetic combined score."""
    if not isinstance(target_specs, Mapping):
        return {}
    best = {}
    for name, spec in target_specs.items():
        candidates = []
        for record in records:
            status = record.get("status")
            if not isinstance(status, Mapping):
                continue
            if (status.get("simulation_valid") is not True
                    or status.get("functional_valid") is False
                    or status.get("functional_feasible") is False):
                continue
            metrics = record.get("metrics")
            if not isinstance(metrics, Mapping):
                continue
            value = metrics.get(name)
            try:
                measured = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(measured):
                candidates.append(measured)
        if not candidates:
            continue
        operator = spec["operator"]
        if operator in {"<", "<="}:
            best[name] = min(candidates)
        elif operator in {">", ">="}:
            best[name] = max(candidates)
        elif operator == "==":
            target = float(spec["value"])
            best[name] = min(candidates, key=lambda value: abs(value - target))
    return best


def _best_ldo_observed_record(records, target_specs):
    """Rank only valid measured records: three hard constraints, then Iq."""
    constraints = ("output_voltage_error", "line_regulation_v_per_v", "load_regulation_ohm")
    objective = "iq_main_no_load_a"
    ranked = []
    for record in records:
        if not _has_required_success_gates(record, "LDO"):
            continue
        metrics = record.get("metrics") or {}
        try:
            values = {key: float(metrics[key]) for key in (*constraints, objective)}
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in values.values()):
            continue
        violation = max(
            max(0.0, (values[key] - float(target_specs[key]["value"]))
                / float(target_specs[key]["value"]))
            for key in constraints
        )
        ranked.append(((violation > 0.0, violation, values[objective]), record))
    return min(ranked, key=lambda pair: pair[0])[1] if ranked else None


def _analysis_totals(records):
    sources = {
        "analysis_count": "attempted_backend_calls",
        "completed_backend_calls": "completed_backend_calls",
        "native_run_attempts": "native_run_attempts",
        "native_run_returns": "native_run_returns",
    }
    totals = {prefix: {"op": 0, "ac": 0, "records_reporting": 0}
              for prefix in sources.values()}
    for record in records:
        diagnostics = record.get("diagnostics") or {}
        for source, prefix in sources.items():
            counts = diagnostics.get(source)
            if not isinstance(counts, Mapping):
                continue
            totals[prefix]["records_reporting"] += 1
            for kind in ("op", "ac"):
                value = counts.get(kind)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    totals[prefix][kind] += value
    for counts in totals.values():
        if counts["records_reporting"] != len(records):
            counts["complete_coverage"] = False
        else:
            counts["complete_coverage"] = True
        if counts["records_reporting"] == 0:
            counts["op"] = counts["ac"] = None
    return totals


def _improved_over_d0(d0_best, al_best, target_specs):
    """Compare each metric independently with the original D0 observations."""
    if not isinstance(target_specs, Mapping):
        return {}
    improvement = {}
    for name, spec in target_specs.items():
        if name not in d0_best or name not in al_best:
            improvement[name] = None
        elif spec["operator"] in {"<", "<="}:
            improvement[name] = al_best[name] < d0_best[name]
        elif spec["operator"] in {">", ">="}:
            improvement[name] = al_best[name] > d0_best[name]
        elif spec["operator"] == "==":
            target = float(spec["value"])
            improvement[name] = (
                abs(al_best[name] - target) < abs(d0_best[name] - target)
            )
    return improvement


def _make_logged_llm_client(client, usage_log, iteration, stage, *,
                            request_log=None, request_limit=None, request_path=None):
    if client is not None and not callable(client):
        return client

    parameters = {}
    if client is not None:
        try:
            parameters = inspect.signature(client).parameters
        except (TypeError, ValueError):
            pass
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    round_number = 0

    def logged(prompt):
        nonlocal round_number
        if request_log is not None and request_limit is not None and len(request_log) >= request_limit:
            raise RuntimeError("LDO LLM logical call budget exhausted")
        round_number += 1
        context = {
            "iteration": iteration,
            "stage": stage,
            "round": round_number,
        }
        started = time.perf_counter()
        usage_before = len(usage_log)
        try:
            if client is None:
                response = call_inverse_design_llm(
                    prompt, usage_log=usage_log, usage_context=context,
                )
            else:
                kwargs = {}
                if accepts_kwargs or "usage_log" in parameters:
                    kwargs["usage_log"] = usage_log
                if accepts_kwargs or "usage_context" in parameters:
                    kwargs["usage_context"] = context
                response = client(prompt, **kwargs)
        except Exception as error:
            event = {**context, "status": "error", "error_type": type(error).__name__,
                     "elapsed_seconds": time.perf_counter() - started,
                     "token_usage_recorded": len(usage_log) > usage_before}
            if request_log is not None:
                request_log.append(event)
                if request_path is not None:
                    append_jsonl_record(request_path, event)
            raise
        event = {**context, "status": "success",
                 "elapsed_seconds": time.perf_counter() - started,
                 "token_usage_recorded": len(usage_log) > usage_before}
        if request_log is not None:
            request_log.append(event)
            if request_path is not None:
                append_jsonl_record(request_path, event)
        return response

    return logged


def run_active_learning(
    records,
    circuit_info,
    parameter_template,
    performance_template,
    target_specs,
    adapter,
    *,
    runtime=None,
    max_iterations=10,
    stop_on_meets_spec=True,
    beta=0.7,
    acquisition_mode="conservative_feasibility",
    context_k=5,
    retrieval_k=3,
    committee_size=5,
    prediction_prompt_version="v1",
    data_expansion_seed=42,
    data_expansion_config=None,
    candidate_expander=None,
    output_dir=None,
    run_id=None,
    llm_client=None,
    validity_config=None,
    max_llm_logical_calls=None,
    execution_guard=None,
    frequency_target_hz=None,
    require_full_joint_validity=False,
):
    """Run the V1 loop and return records, logs, timing, and token usage."""
    if not isinstance(stop_on_meets_spec, bool):
        raise ValueError("stop_on_meets_spec must be a boolean")
    run_start = time.perf_counter()
    iteration_log = []
    llm_usage_log = []
    circuit_type = circuit_info.get("circuit_type")
    llm_request_log = [] if circuit_type in {"LDO", "SCAmplifier"} else None
    if llm_request_log is not None:
        if llm_client is not None and not callable(llm_client):
            raise TypeError("guarded LLM client must be callable")
        if max_llm_logical_calls is not None and (
                type(max_llm_logical_calls) is not int or max_llm_logical_calls < 1):
            raise ValueError("max_llm_logical_calls must be a positive integer")
    llm_request_path = (
        Path(output_dir) / "llm_requests.jsonl"
        if llm_request_log is not None and output_dir is not None else None
    )
    final_record = None
    stop_reason = "max_iterations"
    stage_totals = {f"{stage}_seconds": 0.0 for stage in _STAGE_NAMES}
    evaluation_counts = {
        "initial_d0_records_loaded": len(records),
        "new_real_spice_evaluations": 0,
        "real_spice_evaluations": 0,
    }
    validity_settings = {**VALIDITY_V1_DEFAULTS, **(validity_config or {})}
    expansion_config = data_expansion_config or {}
    expansion_mode = expansion_config.get("mode", "v1")
    if candidate_expander is None:
        if expansion_mode not in {"v1", "v2"}:
            raise ValueError("data_expansion.mode must be v1 or v2")
    elif not callable(candidate_expander):
        raise ValueError("candidate expander must be callable")
    elif circuit_type == "SCIntegrator" and expansion_mode == "sc_integrator_hybrid_v1":
        from ActiveLearning.sc_integrator_hybrid_expansion import (
            HybridCandidateExpander, QUOTAS, VERSION,
        )

        if (not isinstance(candidate_expander, HybridCandidateExpander)
                or expansion_config.get("strategy_version") != VERSION
                or expansion_config.get("generator_sha256") != candidate_expander.source_sha256
                or expansion_config.get("quotas") != QUOTAS):
            raise ValueError("SCIntegrator hybrid expander/config identity mismatch")
    elif circuit_type == "SCAmplifier" and expansion_mode == "sc_amplifier_0269_hybrid_v1":
        from ActiveLearning.sc_amplifier_hybrid_expansion import (
            HybridCandidateExpander, QUOTAS, VERSION,
        )

        if (not isinstance(candidate_expander, HybridCandidateExpander)
                or expansion_config.get("strategy_version") != VERSION
                or expansion_config.get("generator_sha256") != candidate_expander.source_sha256
                or expansion_config.get("quotas") != QUOTAS):
            raise ValueError("SCAmplifier hybrid expander/config identity mismatch")
    elif circuit_type == "SCFilter" and expansion_mode == "sc_filter_hybrid_v1":
        from ActiveLearning.sc_filter_hybrid_expansion import (
            HybridCandidateExpander, QUOTAS, VERSION, generator_sha256,
        )
        if circuit_info.get("circuit_id") == "circuit_0650":
            from ActiveLearning.sc_filter_0650_hybrid_expansion import (
                HybridCandidateExpander as Hybrid0650Expander,
                generator_sha256 as generator_0650_sha256,
                grouping_sha256,
            )
            valid = (type(candidate_expander) is Hybrid0650Expander
                     and expansion_config == {
                         "mode": "sc_filter_hybrid_v1", "strategy_version": VERSION,
                         "generator_sha256": generator_0650_sha256(),
                         "grouping_sha256": grouping_sha256(), "quotas": QUOTAS}
                     and candidate_expander.source_sha256 == generator_0650_sha256()
                     and candidate_expander.group_sha256 == grouping_sha256())
        else:
            valid = (type(candidate_expander) is HybridCandidateExpander
                     and expansion_config == {"mode": "sc_filter_hybrid_v1",
                                              "strategy_version": VERSION,
                                              "generator_sha256": generator_sha256(),
                                              "quotas": QUOTAS}
                     and candidate_expander.source_sha256 == generator_sha256())
        if not valid:
            raise ValueError("SCFilter hybrid expander/config identity mismatch")
    else:
        raise ValueError("candidate expander is restricted to reviewed Hybrid V1 modes")
    if validity_settings["mode"] not in {"performance_tiebreak", "semantic_near_tie"}:
        raise ValueError("unsupported validity mode")
    if (
        validity_settings["mode"] == "semantic_near_tie"
        and validity_settings.get("near_tie_tau", SEMANTIC_NEAR_TIE_TAU)
        != SEMANTIC_NEAR_TIE_TAU
    ):
        raise ValueError("semantic_near_tie requires frozen near_tie_tau=0.025")
    validity_memory = (
        ValidityMemory(
            records,
            parameter_template,
            performance_template,
            run_id=run_id,
            k=validity_settings["k"],
            epsilon=validity_settings["epsilon"],
        )
        if validity_settings["enabled"]
        else None
    )

    initial_feasible_record = _recompute_initial_meets_spec(
        records, target_specs, circuit_type,
        frequency_target_hz=frequency_target_hz,
        require_full_joint_validity=require_full_joint_validity,
    )
    d0_record_count = len(records)
    d0_meets_spec_count = sum(
        (
            record["status"].get("meets_spec")
            if isinstance(record.get("status"), Mapping)
            else record.get("meets_spec")
        ) is True and _has_required_success_gates(record, circuit_type)
        for record in records
    )
    d0_best_metrics = _best_observed_metrics(records, target_specs)
    if stop_on_meets_spec and initial_feasible_record is not None:
        return {
            "records": records,
            "iteration_log": iteration_log,
            "iterations_completed": 0,
            "stop_reason": "initial_d0_meets_spec",
            "stop_on_meets_spec": stop_on_meets_spec,
            "d0_meets_spec_count": d0_meets_spec_count,
            "al_meets_spec_count": 0,
            "d0_best_metrics": d0_best_metrics,
            "al_best_metrics": {},
            "al_improved_over_d0": _improved_over_d0(
                d0_best_metrics, {}, target_specs
            ),
            "best_or_final_record": (
                _best_ldo_observed_record(records, target_specs) or initial_feasible_record
                if circuit_type == "LDO" else initial_feasible_record
            ),
            "total_timing": {
                "total_seconds": time.perf_counter() - run_start,
                **stage_totals,
            },
            "total_tokens": _sum_token_usage(llm_usage_log),
            "llm_calls": 0,
            "llm_inference_seconds": 0.0,
            "llm_token_usage_complete": True,
            "evaluation_counts": evaluation_counts,
            "spice_analysis_counts": {"d0": _analysis_totals(records), "al": _analysis_totals([])},
        }

    for iteration_index in range(max_iterations):
        iteration = iteration_index + 1
        if execution_guard is not None:
            execution_guard.transition(iteration, "ITERATION_STARTED")
        history_size_before_iteration = len(records)
        validity_memory_size_before_iteration = (
            len(validity_memory.entries) if validity_memory is not None else 0
        )
        effective_expansion_seed = data_expansion_seed + iteration_index
        iteration_start = time.perf_counter()
        timing = {}

        inverse_client = _make_logged_llm_client(
            llm_client, llm_usage_log, iteration, "inverse_design",
            request_log=llm_request_log, request_limit=max_llm_logical_calls,
            request_path=llm_request_path,
        )
        start = time.perf_counter()
        inverse_result = propose_inverse_design_seed(
            records,
            circuit_info,
            parameter_template,
            target_specs,
            context_k=context_k,
            llm_client=inverse_client,
        )
        timing["inverse_design_seconds"] = time.perf_counter() - start
        if execution_guard is not None:
            execution_guard.transition(iteration, "INVERSE_DESIGN_COMPLETED")
        if inverse_result["parameter_valid"] is not True:
            raise ValueError("Inverse-design seed failed parameter validation")
        x_seed = inverse_result["x_seed"]
        inverse_context = inverse_result["inverse_context"]
        best_known_anchor = inverse_result.get("best_known_anchor")
        if best_known_anchor is None:
            inverse_anchor = None
        else:
            inverse_anchor = {
                "sample_id": best_known_anchor["sample_id"],
                "params": best_known_anchor["params"],
                "metrics": best_known_anchor["measured_metrics"],
                "joint_violation": best_known_anchor["joint_violation"],
            }

        start = time.perf_counter()
        candidates, expansion_diagnostics = (candidate_expander or expand_candidates)(
            x_seed,
            parameter_template,
            seed=effective_expansion_seed,
            historical_records=records,
            return_diagnostics=True,
            **({"mode": "v2", "v2_config": expansion_config} if expansion_mode == "v2" else {}),
        )
        if circuit_type == "LDO":
            ensure_candidates_in_domain(candidates, parameter_template)
        timing["data_expansion_seconds"] = time.perf_counter() - start
        if execution_guard is not None:
            execution_guard.transition(iteration, "EXPANSION_COMPLETED")

        prediction_client = _make_logged_llm_client(
            llm_client, llm_usage_log, iteration, "performance_prediction",
            request_log=llm_request_log, request_limit=max_llm_logical_calls,
            request_path=llm_request_path,
        )
        def persist_prediction_rejection(entry):
            if output_dir is not None:
                append_jsonl_record(
                    Path(output_dir) / "performance_prediction_rejections.jsonl",
                    {**({"run_id": run_id} if run_id is not None else {}), **entry},
                )
        start = time.perf_counter()
        predictions = predict_candidate_performance(
            candidates,
            records,
            circuit_info,
            performance_template,
            parameter_template=parameter_template,
            retrieval_k=retrieval_k,
            committee_size=committee_size,
            prompt_version=prediction_prompt_version,
            llm_client=prediction_client,
            **({
                "iteration": iteration,
                "usage_log": llm_usage_log,
                "retry_diagnostic_sink": persist_prediction_rejection,
            } if circuit_type == "Oscillator" else {}),
        )
        timing["performance_prediction_seconds"] = time.perf_counter() - start
        if execution_guard is not None:
            execution_guard.transition(iteration, "PREDICTION_COMPLETED")

        start = time.perf_counter()
        validity_by_candidate_id = (
            {
                candidate["candidate_id"]: validity_memory.risk(candidate)
                for candidate in candidates
            }
            if validity_memory is not None
            else None
        )
        x_next, scored_candidates = select_next_candidate(
            predictions,
            performance_template,
            target_specs,
            beta=beta,
            acquisition_mode=acquisition_mode,
            return_scored=True,
            validity_by_candidate_id=validity_by_candidate_id,
            validity_mode=(
                validity_settings["mode"]
                if validity_memory is not None else "performance_tiebreak"
            ),
            near_tie_tau=validity_settings.get(
                "near_tie_tau", SEMANTIC_NEAR_TIE_TAU
            ),
        )
        timing["acquisition_seconds"] = time.perf_counter() - start
        if execution_guard is not None:
            execution_guard.transition(iteration, "ACQUISITION_COMPLETED")

        predictions_by_id = {
            prediction["candidate_id"]: prediction for prediction in predictions
        }
        candidates_by_id = {
            candidate["candidate_id"]: candidate for candidate in candidates
        }
        candidate_diagnostics = [
            {
                **scored_candidate,
                **(
                    validity_by_candidate_id[scored_candidate["candidate_id"]]
                    if validity_by_candidate_id is not None
                    else {}
                ),
                "source": candidates_by_id[scored_candidate["candidate_id"]].get(
                    "sampling_source"
                ),
                **({"params": candidates_by_id[scored_candidate["candidate_id"]]["params"]}
                   if expansion_mode in {"sc_amplifier_0269_hybrid_v1", "sc_filter_hybrid_v1"} else {}),
                **({key: candidates_by_id[scored_candidate["candidate_id"]][key]
                    for key in ("candidate_fingerprint", "modified_parameters",
                                "normalized_distance", "source_anchor", "group_identity",
                                "hybrid_seed", "modified_before_after", "group_devices",
                                "family")
                    if key in candidates_by_id[scored_candidate["candidate_id"]]}
                   if expansion_mode == "sc_filter_hybrid_v1" else {}),
                **{
                    key: candidates_by_id[scored_candidate["candidate_id"]][key]
                    for key in ("requested_radius", "actual_seed_distance", "sampling_mode")
                    if key in candidates_by_id[scored_candidate["candidate_id"]]
                },
                "prediction": predictions_by_id[scored_candidate["candidate_id"]][
                    "prediction"
                ],
                "retrieval_context": predictions_by_id[
                    scored_candidate["candidate_id"]
                ].get("retrieval_context", []),
                "raw_predictions": predictions_by_id[
                    scored_candidate["candidate_id"]
                ].get("raw_predictions", []),
                "committee_attempt_counts": predictions_by_id[
                    scored_candidate["candidate_id"]
                ].get("committee_attempt_counts", []),
                "committee_unique_count": predictions_by_id[
                    scored_candidate["candidate_id"]
                ].get("committee_unique_count", {}),
            }
            for scored_candidate in scored_candidates
        ]
        selected_prediction = next(
            prediction
            for prediction in predictions
            if prediction["candidate_id"] == x_next["candidate_id"]
        )
        selected = next(
            candidate
            for candidate in candidates
            if candidate["candidate_id"] == x_next["candidate_id"]
        )
        evaluation_candidate = {
            **x_next,
            "candidate_id": f"iter_{iteration:03d}_{x_next['candidate_id']}",
            "normalized_params": selected["normalized_params"],
        }
        start = time.perf_counter()
        evaluation_options = {"run_functional": False}
        if runtime is not None:
            evaluation_options["runtime"] = runtime
        # Count a new logical evaluator call, including one that returns invalid.
        # Loaded D0 observations were evaluated in an earlier run.
        evaluation_counts["new_real_spice_evaluations"] += 1
        evaluation_counts["real_spice_evaluations"] += 1
        real_spice_evaluation_index = evaluation_counts["new_real_spice_evaluations"]
        if execution_guard is None:
            new_record = evaluate_selected_candidate(
                evaluation_candidate,
                adapter,
                target_specs,
                **evaluation_options,
            )
        else:
            execution_guard.commit_candidate(iteration, evaluation_candidate)
            new_record = execution_guard.evaluate_candidate(
                iteration, evaluation_candidate, adapter, target_specs,
                evaluation_options,
            )
        if circuit_type == "LDO":
            status = new_record["status"]
            status["meets_spec"] = (
                _has_required_success_gates(new_record, circuit_type)
                and check_meets_spec(new_record["metrics"], target_specs)["meets_spec"] is True
            ) if status.get("simulation_valid") is True else None
        if require_full_joint_validity:
            status = new_record["status"]
            status["meets_spec"] = bool(
                _has_required_success_gates(new_record, "Oscillator")
                and check_meets_spec(new_record["metrics"], target_specs)["meets_spec"] is True
            )
        if expansion_mode == "sc_amplifier_0269_hybrid_v1":
            new_record["candidate_source"] = selected["sampling_source"]
        timing["real_spice_seconds"] = time.perf_counter() - start
        new_record["iteration"] = iteration
        if (circuit_type == "SCFilter" and circuit_info.get("circuit_id") == "circuit_0650"
                and expansion_mode == "sc_filter_hybrid_v1"
                and getattr(candidate_expander, "experiment_id", None)
                == "sc_filter_0650_limited_al_hybrid_v1_clean_run_002"):
            # Bind only durable feedback from this isolated execution to the
            # proposal/dedup history. Numeric prediction filtering is unchanged.
            new_record["circuit_id"] = circuit_info["circuit_id"]
            new_record["al_experiment_id"] = candidate_expander.experiment_id
        if execution_guard is not None:
            execution_guard.commit_record(iteration, new_record, records)
        records.append(new_record)
        new_validity_entry = (
            validity_memory.append(new_record, source="AL", iteration=iteration)
            if validity_memory is not None
            else None
        )
        final_record = new_record
        timing["iteration_total_seconds"] = time.perf_counter() - iteration_start

        iteration_usage = [
            entry for entry in llm_usage_log if entry["iteration"] == iteration
        ]
        inverse_tokens = _sum_token_usage(
            [entry for entry in iteration_usage if entry["stage"] == "inverse_design"]
        )
        prediction_tokens = _sum_token_usage(
            [
                entry
                for entry in iteration_usage
                if entry["stage"] == "performance_prediction"
            ]
        )
        tokens = {
            "inverse_design": inverse_tokens,
            "performance_prediction": prediction_tokens,
            "iteration_total": _sum_token_usage(iteration_usage),
        }
        iteration_entry = {
                "iteration": iteration,
                "stop_on_meets_spec": stop_on_meets_spec,
                "history_size_before_iteration": history_size_before_iteration,
                "validity_memory_size_before_iteration": validity_memory_size_before_iteration,
                "validity_memory_size_after_iteration": (
                    len(validity_memory.entries) if validity_memory is not None else 0
                ),
                "new_record_binary_validity": (
                    new_validity_entry["binary_validity"]
                    if new_validity_entry is not None else None
                ),
                "data_expansion_seed": effective_expansion_seed,
                "data_expansion_mode": expansion_mode,
                **expansion_diagnostics,
                "inverse_context": inverse_context,
                "inverse_anchor": inverse_anchor,
                "x_seed": x_seed,
                "x_seed_vs_anchor": inverse_result.get("x_seed_vs_anchor"),
                "x_seed_anchor_distance": inverse_result.get(
                    "x_seed_anchor_distance"
                ),
                "candidate_count": len(candidates),
                "candidate_diagnostics": candidate_diagnostics,
                "selected_candidate_id": x_next["candidate_id"],
                "selected_performance_score": x_next["acquisition_score"],
                "selected_acquisition_score": x_next["acquisition_score"],
                "selected_validity_risk": (
                    validity_by_candidate_id[x_next["candidate_id"]]["validity_risk"]
                    if validity_by_candidate_id is not None else None
                ),
                "validity_tiebreak_applied": x_next.get(
                    "validity_tiebreak_applied", False
                ),
                "selection_changed_from_performance_only": x_next.get(
                    "selection_changed_from_performance_only",
                    x_next.get("validity_tiebreak_applied", False),
                ),
                "validity_selection_applied": x_next.get(
                    "validity_selection_applied",
                    x_next.get("validity_tiebreak_applied", False),
                ),
                "semantic_class_override_applied": x_next.get(
                    "semantic_class_override_applied", False
                ),
                "performance_only_winner_id": x_next.get(
                    "performance_only_winner_id", x_next["candidate_id"]
                ),
                "performance_only_winner": x_next.get(
                    "performance_only_winner_id", x_next["candidate_id"]
                ),
                "validity_selection_mode": (
                    validity_settings["mode"]
                    if validity_memory is not None else "disabled"
                ),
                "best_semantic_class": x_next.get("best_semantic_class"),
                "class_pool_candidate_ids": x_next.get("class_pool_candidate_ids"),
                "performance_winner_semantic_class": x_next.get(
                    "performance_winner_semantic_class"
                ),
                "winner_class_candidate_ids": x_next.get(
                    "winner_class_candidate_ids"
                ),
                "pool_score_max": x_next.get("pool_score_max"),
                "pool_score_min": x_next.get("pool_score_min"),
                "pool_score_span": x_next.get("pool_score_span"),
                "near_tie_tau": x_next.get("near_tie_tau"),
                "performance_equivalent_candidate_ids": x_next.get(
                    "performance_equivalent_candidate_ids"
                ),
                "v1_1_selected_candidate": x_next.get("v1_1_selected_candidate_id"),
                "v1_1_selected_candidate_id": x_next.get("v1_1_selected_candidate_id"),
                "v1_1_selection_changed": x_next.get("v1_1_selection_changed"),
                "selection_reason": x_next.get("selection_reason"),
                "performance_tie_candidate_ids": x_next.get(
                    "performance_tie_candidate_ids", [x_next["candidate_id"]]
                ),
                "performance_tie_validity_risks": x_next.get(
                    "performance_tie_validity_risks", {
                        x_next["candidate_id"]: (
                            validity_by_candidate_id[x_next["candidate_id"]]["validity_risk"]
                            if validity_by_candidate_id is not None else None
                        )
                    }
                ),
                "selected_prediction": selected_prediction["prediction"],
                "violation_score": x_next["violation_score"],
                "mean_violation_score": x_next.get(
                    "mean_violation_score", x_next["violation_score"]
                ),
                "uncertainty_score": x_next["uncertainty_score"],
                "risk_violation_score": x_next.get("risk_violation_score"),
                "mean_only_violation_score": x_next.get(
                    "mean_only_violation_score"
                ),
                "acquisition_mode": x_next.get("acquisition_mode"),
                "std_used_for_ranking": x_next.get("std_used_for_ranking"),
                "kappa": x_next.get("kappa"),
                "beta": x_next.get("beta"),
                "acquisition_score": x_next["acquisition_score"],
                "metric_scores": x_next["metric_scores"],
                "simulation_valid": new_record["status"]["simulation_valid"],
                "functional_valid": new_record["status"].get("functional_valid"),
                "measurement_valid": new_record["status"].get("measurement_valid"),
                "performance_constraints_met": new_record["status"].get("performance_constraints_met"),
                "meets_spec": new_record["status"]["meets_spec"],
                "failure_reasons": new_record.get("failure_reasons", []),
                "analysis_count": (new_record.get("diagnostics") or {}).get("analysis_count"),
                "real_spice_evaluation_index": real_spice_evaluation_index,
                "metrics": new_record["metrics"],
                "timing": timing,
                "tokens": tokens,
            }
        if run_id is not None:
            iteration_entry = {"run_id": run_id, **iteration_entry}
        iteration_log.append(iteration_entry)
        for key in stage_totals:
            stage_totals[key] += timing[key]

        if output_dir is not None:
            _save_jsonl(records, output_dir, "active_learning_records.jsonl")
            append_jsonl_record(
                Path(output_dir) / "iteration_log.jsonl",
                iteration_entry,
            )
            _save_jsonl(llm_usage_log, output_dir, "llm_usage.jsonl")
        if execution_guard is not None:
            execution_guard.transition(iteration, "ITERATION_COMPLETED")

        if (stop_on_meets_spec and new_record["status"]["meets_spec"] is True
                and _has_required_success_gates(new_record, circuit_type)):
            stop_reason = "meets_spec"
            break

    al_best_metrics = _best_observed_metrics(records[d0_record_count:], target_specs)
    total_timing = {
        "total_seconds": time.perf_counter() - run_start,
        **stage_totals,
    }
    return {
        "records": records,
        "iteration_log": iteration_log,
        "iterations_completed": len(iteration_log),
        "stop_reason": stop_reason,
        "stop_on_meets_spec": stop_on_meets_spec,
        "d0_meets_spec_count": d0_meets_spec_count,
        "al_meets_spec_count": sum(
            entry["simulation_valid"] is True and entry["meets_spec"] is True
            and _has_required_success_gates(record, circuit_type)
            for entry, record in zip(iteration_log, records[d0_record_count:])
        ),
        "d0_best_metrics": d0_best_metrics,
        "al_best_metrics": al_best_metrics,
        "al_improved_over_d0": _improved_over_d0(
            d0_best_metrics, al_best_metrics, target_specs
        ),
        "best_or_final_record": (
            _best_ldo_observed_record(records, target_specs)
            if circuit_type == "LDO" else final_record
        ),
        "total_timing": total_timing,
        "total_tokens": _sum_token_usage(llm_usage_log),
        "llm_calls": len(llm_request_log) if llm_request_log is not None else len(llm_usage_log),
        "llm_inference_seconds": (
            sum(entry["elapsed_seconds"] for entry in llm_request_log)
            if llm_request_log is not None else None
        ),
        "llm_token_usage_complete": (
            all(entry["token_usage_recorded"] for entry in llm_request_log)
            if llm_request_log is not None else True
        ),
        "evaluation_counts": evaluation_counts,
        "spice_analysis_counts": {
            "d0": _analysis_totals(records[:d0_record_count]),
            "al": _analysis_totals(records[d0_record_count:]),
        },
    }
