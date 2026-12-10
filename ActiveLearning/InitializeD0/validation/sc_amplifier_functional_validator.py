"""Translate SC amplifier measurements into the existing D0/AL record schema."""

from __future__ import annotations

import math
from typing import Any, Mapping

from ActiveLearning.InitializeD0.evaluator.sc_amplifier_evaluator import METRIC_NAMES
from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec


class SCAmplifierFunctionalValidator:
    """Functional validity and numeric design specifications are independent."""

    def validate(
        self, params: Mapping[str, Any], evaluation: Any, *,
        target_specs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del params  # The evaluator has already checked the candidate.
        result = evaluation.to_dict() if hasattr(evaluation, "to_dict") else dict(evaluation)
        metrics = dict(result.get("metrics") or {})
        if set(metrics) != set(METRIC_NAMES):
            raise ValueError("SCAmplifier V1 requires all three metric fields")
        if target_specs:
            if set(target_specs) != {"gain_error", "output_headroom_v"}:
                raise ValueError("formal SCAmplifier spec requires gain error and headroom")
            if (target_specs["gain_error"].get("operator") != "<="
                    or target_specs["output_headroom_v"].get("operator") != ">="):
                raise ValueError("SCAmplifier target directions must be <= gain error and >= headroom")
        parameter_valid = bool(result.get("parameter_valid"))
        simulation_valid = bool(result.get("simulation_valid"))
        required_measured = ("sampled_gain_signed", "output_headroom_v") + (
            ("gain_error",) if target_specs else ()
        )
        measured_metrics_complete = all(
            isinstance(metrics[name], (int, float))
            and not isinstance(metrics[name], bool)
            and math.isfinite(float(metrics[name]))
            for name in required_measured
        )
        reported_measurement_valid = bool(result.get("measurement_valid"))
        measurement_valid = reported_measurement_valid and measured_metrics_complete
        functional_valid = bool(result.get("functional_valid"))
        if functional_valid and not (parameter_valid and simulation_valid and measurement_valid):
            functional_valid = False
        spec_evaluated = bool(target_specs)
        if (spec_evaluated and parameter_valid and simulation_valid
                and reported_measurement_valid and metrics["gain_error"] is None):
            raise ValueError("formal SCAmplifier spec requires a nonzero configured gain_target")
        meets_spec = None
        if spec_evaluated:
            meets_spec = (
                check_meets_spec(metrics, target_specs)["meets_spec"]
                if parameter_valid and simulation_valid and measurement_valid and functional_valid
                else False
            )
        diagnostics = dict(result.get("diagnostics") or {})
        diagnostics["spec_evaluated"] = spec_evaluated
        return {
            "metrics": metrics,
            "status": {
                "parameter_valid": parameter_valid,
                "simulation_valid": simulation_valid,
                "measurement_valid": measurement_valid,
                "functional_valid": functional_valid,
                "functional_status": "valid" if functional_valid else "invalid",
                "spec_evaluated": spec_evaluated,
                "meets_spec": meets_spec,
            },
            "functional_checks": dict(diagnostics.get("functional_checks") or {}),
            "failure_reasons": list(result.get("failure_reasons") or []),
            "diagnostics": diagnostics,
        }


__all__ = ["SCAmplifierFunctionalValidator"]
