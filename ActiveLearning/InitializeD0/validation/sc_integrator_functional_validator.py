"""Translate SCIntegratorEvaluatorV1 output into the shared D0/AL record contract."""

from __future__ import annotations

from typing import Any, Mapping

from ActiveLearning.InitializeD0.evaluator.sc_integrator_evaluator import METRIC_NAMES
from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec


class SCIntegratorFunctionalValidator:
    """Keep parameter, simulation, function and specification layers separate."""

    def validate(
        self,
        params: Mapping[str, Any],
        evaluation: Any,
        *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del params  # Parameter validity is already explicit in the evaluator result.
        result = evaluation.to_dict() if hasattr(evaluation, "to_dict") else dict(evaluation)
        metrics = dict(result.get("metrics") or {})
        if set(metrics) != set(METRIC_NAMES):
            raise ValueError("SCIntegrator V1 requires all five metric fields")
        if target_specs is not None and set(target_specs) - set(METRIC_NAMES):
            raise ValueError("SCIntegrator target names must be V1 performance metrics")
        parameter_valid = bool(result.get("parameter_valid"))
        simulation_valid = bool(result.get("simulation_valid"))
        measurement_valid = bool(result.get("measurement_valid"))
        functional_valid = bool(result.get("functional_valid"))
        spec_evaluated = bool(target_specs)
        meets_spec = None
        if spec_evaluated:
            meets_spec = (
                check_meets_spec(metrics, target_specs)["meets_spec"]
                if parameter_valid and simulation_valid and measurement_valid and functional_valid
                else False
            )
        diagnostics = dict(result.get("diagnostics") or {})
        diagnostics["spec_evaluated"] = spec_evaluated
        functional_checks = dict(diagnostics.get("functional_checks") or {})
        return {
            "metrics": metrics,
            "status": {
                "parameter_valid": parameter_valid,
                "simulation_valid": simulation_valid,
                "measurement_valid": measurement_valid,
                "functional_valid": functional_valid,
                "functional_status": "valid" if functional_valid else "invalid",
                "meets_spec": meets_spec,
                "spec_evaluated": spec_evaluated,
            },
            "failure_reasons": list(result.get("failure_reasons") or []),
            "diagnostics": diagnostics,
            "functional_checks": functional_checks,
        }


__all__ = ["SCIntegratorFunctionalValidator"]
