"""Permissive LDO selected-measurement validity and S0 constraint check."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ActiveLearning.InitializeD0.evaluator.ldo_evaluator import LDOEvaluationResult, MEASURED, SIMULATION_FAILED
from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters
from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec


class LDOFunctionalValidator:
    def __init__(self, *, parameter_template: Mapping[str, Any] | None = None):
        self.parameter_template = parameter_template

    def validate(
        self,
        params: Mapping[str, Any],
        evaluation_result: LDOEvaluationResult,
        *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        parameter_check = (
            validate_parameters(params, self.parameter_template)
            if self.parameter_template is not None
            else {"parameter_valid": True, "violations": []}
        )
        statuses = dict(evaluation_result.metric_status)
        selected = tuple(evaluation_result.testbench_metadata["selected_metrics"])
        measured = all(statuses.get(key) == MEASURED for key in selected)
        simulation_valid = evaluation_result.simulation_valid is True and not any(
            statuses.get(key) == SIMULATION_FAILED for key in selected
        )
        parameter_valid = parameter_check["parameter_valid"] is True
        functional_valid = parameter_valid and simulation_valid and measured
        raw_spec = check_meets_spec(evaluation_result.metrics, target_specs)["meets_spec"]
        constraint_specs = {
            key: target_specs[key]
            for key in ("output_voltage_error", "line_regulation_v_per_v", "load_regulation_ohm")
            if target_specs is not None and key in target_specs
        }
        constraint_result = (
            check_meets_spec(evaluation_result.metrics, constraint_specs)["meets_spec"]
            if len(constraint_specs) == 3 else None
        )
        meets_spec = None if target_specs is None or not target_specs else functional_valid and raw_spec is True
        reasons = list(evaluation_result.failure_reasons)
        if not parameter_valid:
            reasons.append("parameter_invalid")
        return {
            "status": {
                "parameter_valid": parameter_valid,
                "simulation_valid": simulation_valid,
                "measurement_valid": measured,
                "functional_valid": functional_valid,
                "functional_feasible": functional_valid,
                "functional_status": "valid_selected_measurements" if functional_valid else "selected_measurement_unavailable",
                "performance_constraints_met": (
                    functional_valid and constraint_result is True
                    if constraint_result is not None else None
                ),
                "meets_spec": meets_spec,
            },
            "metrics": dict(evaluation_result.metrics),
            "functional_checks": {key: statuses.get(key) == MEASURED for key in selected},
            "failure_reasons": list(dict.fromkeys(reasons)),
            "unavailable_metric_reasons": dict(evaluation_result.unavailable_metric_reasons),
            "diagnostics": {
                **evaluation_result.diagnostics,
                "metric_status": statuses,
                "parameter_violations": list(parameter_check["violations"]),
            },
        }
