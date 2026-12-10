"""Basic V1 validation for already measured Voltage Reference results.

This is intentionally not a Bandgap functional validator.  It combines the
existing parameter-template checks with numerical measurement and performance
constraint status under the approved V1 common-gate Boolean policy.
"""

from __future__ import annotations

from dataclasses import asdict
from collections.abc import Mapping
from typing import Any

from ActiveLearning.InitializeD0.evaluator.voltage_reference_evaluator import (
    VoltageReferenceEvaluationResult,
    VoltageReferenceMetrics,
    VoltageReferencePerformanceSpec,
    check_voltage_reference_parameters,
    evaluate_voltage_reference_constraints,
)


class VoltageReferenceValidator:
    """Apply the approved common numerical/measurement V1 validity gate."""

    def __init__(
        self,
        *,
        parameter_template: Mapping[str, Any] | None = None,
        performance_spec: VoltageReferencePerformanceSpec | None = None,
    ) -> None:
        self.parameter_template = parameter_template
        self.performance_spec = performance_spec or VoltageReferencePerformanceSpec()

    def __call__(
        self,
        params: Mapping[str, Any],
        evaluation_result: VoltageReferenceEvaluationResult | Mapping[str, Any],
        *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.validate(params, evaluation_result, target_specs=target_specs)

    def validate(
        self,
        params: Mapping[str, Any],
        evaluation_result: VoltageReferenceEvaluationResult | Mapping[str, Any],
        *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        parameter_check = check_voltage_reference_parameters(params, self.parameter_template)
        if isinstance(evaluation_result, Mapping):
            payload = evaluation_result
            metrics_dict = dict(payload.get("metrics") or {})
            metrics = VoltageReferenceMetrics(
                **{name: metrics_dict.get(name) for name in VoltageReferenceMetrics.__dataclass_fields__}
            )
            simulation_status = payload.get("simulation_valid")
            measurement_status = payload.get("measurement_valid")
            reasons = list(payload.get("failure_reasons") or ())
            diagnostics = dict(payload.get("diagnostics") or {})
            unavailable = dict(payload.get("unavailable_metric_reasons") or {})
        else:
            metrics = evaluation_result.metrics
            metrics_dict = asdict(metrics)
            simulation_status = evaluation_result.simulation_valid
            measurement_status = evaluation_result.measurement_valid
            reasons = list(evaluation_result.failure_reasons)
            diagnostics = dict(evaluation_result.diagnostics)
            unavailable = dict(evaluation_result.unavailable_metric_reasons)

        specs = self.performance_spec.target_specs() if target_specs is None else target_specs
        performance_met, spec_checks, spec_reasons = evaluate_voltage_reference_constraints(
            metrics, specs
        )
        reasons.extend(spec_reasons)
        parameter_valid = parameter_check["parameter_valid"] is True
        simulation_valid = simulation_status is True and type(simulation_status) is bool
        measurement_valid = measurement_status is True and type(measurement_status) is bool
        if type(simulation_status) is not bool:
            reasons.append("simulation_valid_not_boolean")
        if type(measurement_status) is not bool:
            reasons.append("measurement_valid_not_boolean")
        functional_valid = parameter_valid and simulation_valid and measurement_valid
        if not parameter_valid:
            status_name = "invalid_parameter"
            reasons.append("parameter_invalid")
        elif not simulation_valid or not measurement_valid:
            status_name = "not_evaluable"
        else:
            status_name = "valid_v1_common_checks"
        meets_spec = (
            functional_valid and performance_met is True if specs else None
        )

        return {
            "status": {
                "parameter_valid": parameter_valid,
                "simulation_valid": simulation_valid,
                "measurement_valid": measurement_valid,
                "functional_valid": functional_valid,
                "functional_status": status_name,
                "functional_feasible": functional_valid,
                "performance_constraints_met": performance_met,
                "meets_spec": meets_spec,
            },
            "functional_checks": {
                "subtype_functional_validation": None,
                "startup_validation": None,
                "ptat_ctat_mechanism_validation": None,
            },
            "spec_checks": spec_checks,
            "spec_failure_reasons": list(spec_reasons),
            "metrics": metrics_dict,
            "failure_reasons": list(dict.fromkeys(str(reason) for reason in reasons)),
            "unavailable_metric_reasons": unavailable,
            "diagnostics": {
                **diagnostics,
                "parameter_violations": list(parameter_check["violations"]),
                "functional_validation_scope": "v1_common_numerical_and_measurement_checks_only",
            },
        }


__all__ = ["VoltageReferenceValidator"]
