"""Classify an already measured LPF without rerunning AC simulation."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping

from .parameter_validator import validate_parameters
from .spec_validator import check_meets_spec


class FilterLPFFunctionalValidator:
    def __init__(self, *, parameter_template: Mapping[str, Any]) -> None:
        self.parameter_template = parameter_template

    def __call__(
        self,
        params: Mapping[str, Any],
        evaluation_result: Any,
        *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.validate(params, evaluation_result, target_specs=target_specs)

    def validate(
        self,
        params: Mapping[str, Any],
        evaluation_result: Any,
        *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        parameter_check = validate_parameters(params, self.parameter_template)
        if isinstance(evaluation_result, Mapping):
            metrics = dict(evaluation_result.get("metrics") or {})
            checks = dict(evaluation_result.get("functional_checks") or {})
            diagnostics = dict(evaluation_result.get("diagnostics") or {})
            simulation_valid = bool(evaluation_result.get("simulation_valid"))
            functional_valid = evaluation_result.get("functional_valid")
            reasons = list(evaluation_result.get("failure_reasons") or ())
        else:
            metrics = asdict(evaluation_result.metrics)
            checks = dict(evaluation_result.functional_checks)
            diagnostics = dict(evaluation_result.diagnostics)
            simulation_valid = bool(evaluation_result.simulation_valid)
            functional_valid = evaluation_result.functional_valid
            reasons = list(evaluation_result.failure_reasons)
        if not parameter_check["parameter_valid"]:
            status = "invalid"
            reasons.append("parameter_invalid")
        elif not simulation_valid or functional_valid is None:
            status = "not_evaluable"
        elif functional_valid is False:
            status = "invalid"
        else:
            status = "valid"
        if not target_specs or status == "not_evaluable":
            meets_spec = None
        elif status == "invalid":
            meets_spec = False
        else:
            meets_spec = check_meets_spec(metrics, target_specs)["meets_spec"]
        spec_checks: dict[str, bool | None] = {}
        spec_failure_reasons: list[str] = []
        for name, spec in (target_specs or {}).items():
            if metrics.get(name) is None:
                spec_checks[name] = None
                spec_failure_reasons.append(f"{name}:measurement_unavailable")
            else:
                passed = check_meets_spec({name: metrics[name]}, {name: spec})["meets_spec"]
                spec_checks[name] = passed
                if passed is False:
                    spec_failure_reasons.append(f"{name}:threshold_not_met")
        if status == "not_evaluable":
            spec_failure_reasons.append("functional_measurement_unavailable")
        elif status == "invalid":
            spec_failure_reasons.append("functional_or_parameter_invalid")
        return {
            "status": {
                "parameter_valid": bool(parameter_check["parameter_valid"]),
                "simulation_valid": simulation_valid,
                "functional_valid": functional_valid,
                "functional_status": status,
                "functional_feasible": status == "valid",
                "meets_spec": meets_spec,
            },
            "functional_checks": checks,
            "spec_checks": spec_checks,
            "spec_failure_reasons": spec_failure_reasons,
            "metrics": metrics,
            "failure_reasons": list(dict.fromkeys(reasons)),
            "diagnostics": {
                **diagnostics,
                "parameter_violations": list(parameter_check["violations"]),
            },
        }
