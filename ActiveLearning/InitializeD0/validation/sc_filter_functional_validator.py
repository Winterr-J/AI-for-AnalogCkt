"""Thin SC Filter adapter for the existing D0/AL functional-validator contract."""

from __future__ import annotations

from typing import Any, Mapping

from ActiveLearning.InitializeD0.evaluator.sc_filter_evaluator import METRIC_NAMES
from ActiveLearning.InitializeD0.evaluator.sc_filter_two_point import METRICS as TWO_POINT_METRICS, VALIDITY, SCHEMA_VERSION
from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec


class SCFilterFunctionalValidator:
    def validate(self, params: Mapping[str, Any], evaluation: Any, *,
                 target_specs: Mapping[str, Any] | None = None) -> dict[str, Any]:
        del params
        result = evaluation.to_dict() if hasattr(evaluation, "to_dict") else dict(evaluation)
        metrics = dict(result.get("metrics") or {})
        diagnostics = dict(result.get("diagnostics") or {})
        v2 = diagnostics.get("target_schema_version") == SCHEMA_VERSION
        expected = set(METRIC_NAMES + TWO_POINT_METRICS) if v2 else set(METRIC_NAMES)
        if set(metrics) != expected:
            raise ValueError("SCFilter metric identity mismatch")
        if target_specs and set(target_specs).difference(expected):
            raise ValueError("unsupported SCFilter target metric")
        parameter = bool(result.get("parameter_valid"))
        simulation = bool(result.get("simulation_valid"))
        functional = bool(result.get("functional_valid")) and parameter and simulation
        meets = None
        if target_specs:
            meets = bool(functional and check_meets_spec(metrics, target_specs)["meets_spec"])
        reasons = list(result.get("failure_reasons") or [])
        if target_specs and not meets:
            for name in target_specs:
                if metrics[name] is None:
                    reasons.append(f"required_target_metric_unavailable:{name}")
        status = {"parameter_valid": parameter, "simulation_valid": simulation,
                           "measurement_valid": functional, "functional_valid": functional,
                           "functional_status": "valid" if functional else "invalid",
                           "spec_evaluated": bool(target_specs), "meets_spec": meets}
        if v2:
            status.update({name: bool(diagnostics.get(name)) for name in VALIDITY})
        return {"metrics": metrics,
                "status": status,
                "failure_reasons": reasons,
                "diagnostics": {**diagnostics,
                                "frequency_response": result.get("frequency_response", []),
                                "cost": result.get("cost", {})}}
