"""Permissive PA validity and target gate; no performance cutoffs here."""

from __future__ import annotations

from typing import Any, Mapping

from .spec_validator import check_meets_spec


_METRICS = frozenset(("voltage_gain", "output_power_w", "dc_supply_power_w", "efficiency", "thd"))


class PAFunctionalValidator:
    def __init__(self, plan: Any):
        self.plan = plan

    def validate(self, params: Mapping[str, Any], evaluation: Mapping[str, Any], *,
                 target_specs: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if set(target_specs or ()) - _METRICS:
            raise ValueError("unsupported PA target metric")
        problems = self.plan.validate_params(params)
        result = dict(evaluation)
        metrics = dict(result.get("metrics") or {})
        if set(metrics) != _METRICS:
            raise ValueError("PA result metric identity mismatch")
        parameter = not problems and result.get("parameter_valid") is True
        simulation = result.get("simulation_valid") is True
        measurement = result.get("measurement_valid") is True and parameter and simulation
        functional = result.get("functional_valid") is True and measurement
        if not parameter:
            functional_status = "invalid"
        elif not simulation:
            functional_status = "not_evaluable"
        else:
            functional_status = "valid" if functional else "invalid"
        if not target_specs:
            meets = None
        elif not functional:
            meets = False
        else:
            meets = bool(check_meets_spec(metrics, target_specs)["meets_spec"])
        return {
            "metrics": metrics,
            "functional_metrics": dict(result.get("functional_metrics") or {}),
            "functional_checks": dict(result.get("functional_checks") or {}),
            "failure_reasons": list(problems) + list(result.get("failure_reasons") or ()),
            "diagnostics": {**dict(result.get("diagnostics") or {}),
                            "analysis_count": dict(result.get("analysis_count") or {}),
                            "analysis_timings_s": dict(result.get("analysis_timings_s") or {}),
                            "simulation_cost": dict(result.get("simulation_cost") or {}),
                            "fixture_provenance": dict(result.get("fixture_provenance") or {}),
                            "fixture_sha256": result.get("fixture_sha256")},
            "status": {
                "parameter_valid": parameter,
                "simulation_valid": simulation,
                "measurement_valid": measurement,
                "functional_valid": functional,
                "functional_status": functional_status,
                "functional_feasible": functional,
                "spec_evaluated": bool(target_specs),
                "meets_spec": meets,
            },
        }
