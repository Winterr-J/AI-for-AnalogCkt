"""Classify an already measured static Comparator without rerunning SPICE."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Mapping

from ActiveLearning.InitializeD0.evaluator.comparator_evaluator import (
    METRIC_NAMES,
    ComparatorEvaluationResult,
)

from .parameter_validator import validate_parameters
from .spec_validator import check_meets_spec


class ComparatorFunctionalValidator:
    def __init__(self, *, parameter_template: Mapping[str, Any]) -> None:
        self.parameter_template = parameter_template

    def __call__(
        self,
        params: Mapping[str, Any],
        evaluation_result: ComparatorEvaluationResult | Mapping[str, Any],
        *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.validate(params, evaluation_result, target_specs=target_specs)

    def validate(
        self,
        params: Mapping[str, Any],
        evaluation_result: ComparatorEvaluationResult | Mapping[str, Any],
        *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        parameter_check = validate_parameters(params, self.parameter_template)
        if isinstance(evaluation_result, Mapping):
            payload = evaluation_result
            metrics = dict(payload.get("metrics") or {})
            diagnostics = dict(payload.get("diagnostics") or {})
            simulation_valid = bool(payload.get("simulation_valid"))
            reasons = list(payload.get("failure_reasons") or ())
        else:
            metrics = asdict(evaluation_result.metrics)
            diagnostics = dict(evaluation_result.diagnostics)
            simulation_valid = bool(evaluation_result.simulation_valid)
            reasons = list(evaluation_result.failure_reasons)
        canonical = {name: metrics.get(name) for name in METRIC_NAMES}
        metrics_available = all(
            isinstance(value, (float, int))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in canonical.values()
        )
        cases = diagnostics.get("cases") or []
        four_cases_valid = bool(
            len(cases) == 4
            and all(isinstance(case, Mapping) and case.get("passed") is True for case in cases)
            and {case.get("expected") for case in cases} == {"LOW", "HIGH"}
        )
        if not parameter_check["parameter_valid"]:
            status_name = "invalid"
            reasons.append("parameter_invalid")
        elif not simulation_valid or not metrics_available:
            status_name = "not_evaluable"
            reasons.append("required_measurement_unavailable")
        elif not four_cases_valid:
            status_name = "invalid"
            reasons.append("functional_decision_failed")
        else:
            status_name = "valid"
        functional_valid = status_name == "valid"
        if not target_specs or set(target_specs) != set(METRIC_NAMES):
            meets_spec = None
            if target_specs:
                reasons.append("incomplete_or_unrecognized_target_specs")
        elif not functional_valid:
            meets_spec = False
        else:
            meets_spec = check_meets_spec(canonical, target_specs)["meets_spec"]
        status = {
            "parameter_valid": bool(parameter_check["parameter_valid"]),
            "simulation_valid": simulation_valid,
            "functional_valid": functional_valid,
            "functional_status": status_name,
            "functional_feasible": functional_valid,
            "meets_spec": meets_spec,
        }
        return {
            "status": status,
            "functional_checks": {
                "four_required_cases_pass": four_cases_valid,
                "formal_metrics_available": metrics_available,
                "cases": {str(item.get("case")): bool(item.get("passed")) for item in cases},
            },
            "metrics": canonical,
            "failure_reasons": list(dict.fromkeys(str(reason) for reason in reasons)),
            "diagnostics": {
                **diagnostics,
                "parameter_violations": list(parameter_check["violations"]),
            },
        }
