"""Orchestrate real evaluation of one selected Active Learning candidate."""

from ActiveLearning.InitializeD0.evaluator import evaluate_current_mirror
from ActiveLearning.InitializeD0.validation import (
    check_current_mirror_functionality,
    check_meets_spec,
)


__all__ = ["evaluate_selected_candidate"]


def _evaluate_structured_runtime(candidate, runtime, target_specs):
    """Use a runtime's structured evaluator/validator contract when available."""

    if runtime is None:
        return None
    if getattr(runtime, "circuit_type", None) == "LDO":
        from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_runtime_ldo_selection

        if dict(target_specs or {}) != compile_runtime_ldo_selection(runtime).target_specs:
            raise ValueError("LDO AL targets differ from the selected measurement contract")
    evaluator = runtime.create_evaluator()
    functional_validator = runtime.create_functional_validator()
    if not (
        hasattr(evaluator, "evaluate")
        and hasattr(functional_validator, "validate")
    ):
        return None

    params = candidate["params"]
    evaluation = evaluator.evaluate(params)
    validation = functional_validator.validate(
        params,
        evaluation,
        target_specs=target_specs,
    )
    status = dict(validation["status"])
    status["functional_feasible"] = status.get("functional_valid")
    record = {
        "sample_id": candidate["candidate_id"],
        "source": "active_learning_query",
        "params": params,
        "normalized_params": candidate.get("normalized_params"),
        "metrics": dict(validation.get("metrics") or {}),
        "functional_metrics": dict(validation.get("functional_metrics") or {}),
        "functional_checks": dict(validation.get("functional_checks") or {}),
        "failure_reasons": list(validation.get("failure_reasons") or []),
        "diagnostics": dict(validation.get("diagnostics") or {}),
        "status": status,
    }
    if (getattr(runtime, "circuit_type", None) == "Oscillator"
            and getattr(runtime, "circuit_id", None) == "circuit_0296"
            and runtime.testbench_config.get("measurement_window_mode") == "adaptive_v2"):
        record["history_interpretation"] = "adaptive_v2"
    if (getattr(runtime, "circuit_type", None) == "Oscillator"
            and getattr(runtime, "circuit_id", None) == "circuit_0970"
            and runtime.testbench_config.get("measurement_window_mode") == "fixed_v2"):
        record["history_interpretation"] = "osc0970_fixed_window_v2_history_v1"
    if getattr(runtime, "circuit_type", None) == "LDO":
        record.update({
            "circuit_id": runtime.circuit_id,
            "circuit_type": "LDO",
            "data_source": "active_learning_new_evaluation",
        })
    if getattr(runtime, "circuit_type", None) == "SCIntegrator":
        record.update({
            "circuit_id": runtime.circuit_id,
            "circuit_type": "SCIntegrator",
            "K_target": evaluator.k_target,
            "data_source": "active_learning_new_evaluation",
        })
    if getattr(runtime, "configuration_id", None) == "book625_ideal_current_core_fixed150u_v1":
        provider = runtime.runtime_provider
        if provider.target_profile_id is None or provider.target_reference_voltage_v is None:
            raise ValueError("Book625 AL evaluation requires a frozen target identity")
        record.update({
            "circuit_id": runtime.circuit_id,
            "circuit_type": runtime.circuit_type,
            "configuration_id": runtime.configuration_id,
            "target_profile_id": provider.target_profile_id,
            "reference_voltage_target_v": provider.target_reference_voltage_v,
            "data_source": "active_learning_new_evaluation",
        })
    elif getattr(runtime, "configuration_id", None) == "ag626_camenzind_fig7_20_area50_ideal_core_s0_v1":
        record.update({
            "circuit_id": runtime.circuit_id,
            "circuit_type": runtime.circuit_type,
            "configuration_id": runtime.configuration_id,
            "target_profile_id": "ag626_s0_vref0p20_err2pct_tc100ppm_v1",
            "reference_voltage_target_v": 0.2,
            "data_source": "active_learning_new_evaluation",
        })
    return record


def evaluate_selected_candidate(
    candidate,
    adapter,
    target_specs,
    *,
    runtime=None,
    run_functional=False,
    functional_config=None,
):
    """Return one measured record ready for the caller to add to Dt."""
    structured_record = _evaluate_structured_runtime(
        candidate,
        runtime,
        target_specs,
    )
    if structured_record is not None:
        return structured_record

    params = candidate["params"]
    record = {
        "sample_id": candidate["candidate_id"],
        "source": "active_learning_query",
        "params": params,
        "normalized_params": candidate.get("normalized_params"),
        "metrics": {
            "current_error": None,
            "output_resistance": None,
        },
        "functional_metrics": {
            "compliance_relative_variation": None,
            "tracking_max_error": None,
        },
        "status": {
            "parameter_valid": True,
            "simulation_valid": None,
            "functional_feasible": None,
            "meets_spec": None,
        },
    }

    current_error, output_resistance, simulation_valid = evaluate_current_mirror(
        params,
        adapter=adapter,
    )
    record["status"]["simulation_valid"] = simulation_valid
    if not simulation_valid:
        return record

    record["metrics"] = {
        "current_error": current_error,
        "output_resistance": output_resistance,
    }
    record["status"]["meets_spec"] = check_meets_spec(
        record["metrics"],
        target_specs,
    )["meets_spec"]

    if run_functional:
        functional = check_current_mirror_functionality(
            params,
            adapter=adapter,
            **(functional_config or {}),
        )
        record["status"]["functional_feasible"] = functional[
            "functional_feasible"
        ]
        record["functional_metrics"] = {
            "compliance_relative_variation": functional["compliance"][
                "relative_variation"
            ],
            "tracking_max_error": functional["reference_tracking"][
                "max_tracking_error"
            ],
        }

    return record
