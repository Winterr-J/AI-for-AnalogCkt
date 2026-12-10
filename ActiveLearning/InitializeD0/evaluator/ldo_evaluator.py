"""Selected-metric LDO V1 measurements over a replaceable SPICE backend.

The backend boundary is deliberately small: offline tests inject deterministic
measurements, while production uses the existing PySpice/ngspice compatibility
classes. No circuit-specific node or numerical target is embedded here.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Protocol


MEASURED = "MEASURED"
NOT_EVALUATED = "NOT_EVALUATED"
NOT_MEASURABLE = "NOT_MEASURABLE"
SIMULATION_FAILED = "SIMULATION_FAILED"
_BASE_METRICS = {
    "output_voltage_error": ("dimensionless", "minimize"),
    "line_regulation_v_per_v": ("V/V", "minimize"),
    "load_regulation_ohm": ("ohm", "minimize"),
    "dropout_voltage_v": ("V", "minimize"),
    "iq_main_no_load_a": ("A", "minimize"),
}
DEFAULT_PSRR_FREQUENCIES_HZ = (100.0, 1000.0, 100000.0)


def _finite(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be finite") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _positive(value: Any, label: str) -> float:
    number = _finite(value, label)
    if number <= 0:
        raise ValueError(f"{label} must be positive")
    return number


def psrr_metric_key(frequency_hz: Any) -> str:
    """Injective, stable decimal-Hz scalar key for an AL constraint."""
    try:
        frequency = Decimal(str(frequency_hz))
    except (InvalidOperation, ValueError) as error:
        raise ValueError("PSRR frequency must be positive and finite") from error
    if not frequency.is_finite() or frequency <= 0:
        raise ValueError("PSRR frequency must be positive and finite")
    canonical = format(frequency.normalize(), "f")
    if "." in canonical:
        canonical = canonical.rstrip("0").rstrip(".")
    return f"psrr_db_at_{canonical.replace('.', 'p')}_hz"


@dataclass(frozen=True)
class LDOMeasurementPlan:
    """Immutable per-experiment protocol, shared by every candidate."""

    selected_metrics: tuple[str, ...]
    psrr_frequencies_hz: tuple[float, ...] = ()
    target_output_voltage_v: float | None = None
    nominal_vin_v: float | None = None
    nominal_load_a: float | None = None
    line_vin_range_v: tuple[float, float] | None = None
    load_range_a: tuple[float, float] | None = None
    dropout_min_vin_v: float | None = None
    dropout_baseline_check_delta_v: float = 0.05
    dropout_baseline_max_slope_v_per_v: float = 0.01
    dropout_min_baseline_vout_v: float = 1e-6
    dropout_monotonic_tolerance_v: float = 1e-6
    dropout_relative_tolerance: float = 0.05
    dropout_coarse_steps: int = 12
    dropout_resolution_v: float = 0.001
    max_op_analyses: int = 40
    max_ac_analyses: int = 8
    max_elapsed_seconds: float = 180.0
    minimum_ac_input_v: float = 1e-12
    minimum_ac_output_v: float = 1e-15

    def __post_init__(self) -> None:
        selected = tuple(self.selected_metrics)
        object.__setattr__(self, "selected_metrics", selected)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("selected_metrics must be nonempty and unique")
        frequencies = tuple(_positive(f, "PSRR frequency") for f in self.psrr_frequencies_hz)
        object.__setattr__(self, "psrr_frequencies_hz", frequencies)
        for name in ("line_vin_range_v", "load_range_a"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, tuple(value))
        expected_psrr = {psrr_metric_key(f) for f in frequencies}
        if len(expected_psrr) != len(frequencies):
            raise ValueError("duplicate PSRR frequency")
        if set(selected) - (set(_BASE_METRICS) | expected_psrr):
            raise ValueError("unsupported or unbound LDO metric")
        if expected_psrr != {name for name in selected if name.startswith("psrr_db_at_")}:
            raise ValueError("PSRR frequency and selected scalar mismatch")
        if self.nominal_vin_v is None or self.nominal_load_a is None:
            raise ValueError("nominal VIN and external load must be configured")
        _finite(self.nominal_vin_v, "nominal_vin_v")
        load = _finite(self.nominal_load_a, "nominal_load_a")
        if load < 0:
            raise ValueError("external load must be nonnegative")
        if "output_voltage_error" in selected:
            if self.target_output_voltage_v is None or _finite(self.target_output_voltage_v, "target_output_voltage_v") == 0:
                raise ValueError("output error requires explicit nonzero target_output_voltage_v")
        if "line_regulation_v_per_v" in selected:
            self._range(self.line_vin_range_v, "line_vin_range_v", nonnegative=False)
        if "load_regulation_ohm" in selected:
            self._range(self.load_range_a, "load_range_a", nonnegative=True)
        if "dropout_voltage_v" in selected:
            if self.dropout_min_vin_v is None or not 0 <= _finite(self.dropout_min_vin_v, "dropout_min_vin_v") < self.nominal_vin_v:
                raise ValueError("dropout requires min VIN below nominal VIN")
            if not 0 < _finite(self.dropout_relative_tolerance, "dropout_relative_tolerance") < 1:
                raise ValueError("dropout_relative_tolerance must be between 0 and 1")
            if self.dropout_baseline_check_delta_v <= 0 or self.nominal_vin_v - self.dropout_baseline_check_delta_v <= self.dropout_min_vin_v:
                raise ValueError("invalid dropout baseline check window")
            _positive(self.dropout_baseline_max_slope_v_per_v, "baseline slope limit")
            _positive(self.dropout_min_baseline_vout_v, "baseline output floor")
            _positive(self.dropout_monotonic_tolerance_v, "monotonic tolerance")
            _positive(self.dropout_resolution_v, "dropout resolution")
            if type(self.dropout_coarse_steps) is not int or self.dropout_coarse_steps < 2:
                raise ValueError("dropout_coarse_steps must be >= 2")
        for name in ("max_op_analyses", "max_ac_analyses"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_elapsed_seconds", "minimum_ac_input_v", "minimum_ac_output_v"):
            _positive(getattr(self, name), name)

    @staticmethod
    def _range(values: tuple[float, float] | None, label: str, *, nonnegative: bool) -> None:
        if values is None or len(values) != 2:
            raise ValueError(f"{label} requires two points")
        low, high = (_finite(v, label) for v in values)
        if low >= high or (nonnegative and low < 0):
            raise ValueError(f"{label} must be increasing and nonnegative where applicable")


@dataclass(frozen=True)
class LDOPorts:
    main_source: str
    vin_node: str
    vout_node: str
    load_node: str
    auxiliary_sources: tuple[str, ...] = ()
    bias_current_sources: tuple[str, ...] = ()
    reference_source: str | None = None
    feedback_node: str | None = None
    pass_device: str | None = None
    pass_gate_node: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "auxiliary_sources", tuple(self.auxiliary_sources))
        object.__setattr__(self, "bias_current_sources", tuple(self.bias_current_sources))
        if not all((self.main_source, self.vin_node, self.vout_node, self.load_node)):
            raise ValueError("main source, VIN, VOUT and load node mappings are required")
        sources = (self.main_source, *self.auxiliary_sources, *self.bias_current_sources)
        if len(set(s.casefold() for s in sources)) != len(sources):
            raise ValueError("source roles must be distinct")


class LDOBackend(Protocol):
    def operating_point(self, params: Mapping[str, float], vin_v: float, load_a: float) -> Mapping[str, Any]: ...
    def ac_point(self, params: Mapping[str, float], vin_v: float, load_a: float, frequency_hz: float) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class LDOEvaluationResult:
    metrics: Mapping[str, float | None]
    metric_status: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    simulation_valid: bool
    measurement_valid: bool
    functional_valid: bool
    failure_reasons: tuple[str, ...] = ()
    unavailable_metric_reasons: Mapping[str, str] = field(default_factory=dict)
    testbench_metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": dict(self.metrics), "metric_status": dict(self.metric_status),
            "diagnostics": dict(self.diagnostics), "simulation_valid": self.simulation_valid,
            "measurement_valid": self.measurement_valid, "functional_valid": self.functional_valid,
            "failure_reasons": list(self.failure_reasons),
            "unavailable_metric_reasons": dict(self.unavailable_metric_reasons),
            "testbench_metadata": dict(self.testbench_metadata),
        }


class _MeasurementUnavailable(Exception):
    def __init__(self, reason: str, *, diagnostics: Mapping[str, Any] | None = None):
        super().__init__(reason)
        self.diagnostics = dict(diagnostics or {})


class _BudgetExceeded(Exception):
    pass


class LDOEvaluator:
    """Run only selected analyses and preserve partial measurements."""

    def __init__(self, *, name: str, backend: LDOBackend, ports: LDOPorts, plan: LDOMeasurementPlan):
        self.name, self.backend, self.ports, self.plan = name, backend, ports, plan

    def evaluate(self, params: Mapping[str, float]) -> LDOEvaluationResult:
        plan = self.plan
        op_cache: dict[tuple[float, float], Mapping[str, Any]] = {}
        counts = {"op": 0, "ac": 0}
        completed_backend_calls = {"op": 0, "ac": 0}
        native_before = (
            {kind: dict(getattr(self.backend, kind)) for kind in ("native_run_attempts", "native_run_returns")}
            if hasattr(self.backend, "native_run_attempts") and hasattr(self.backend, "native_run_returns")
            else None
        )
        started = time.monotonic()
        metrics = {key: None for key in plan.selected_metrics}
        statuses = {key: NOT_EVALUATED for key in _BASE_METRICS}
        statuses.update({key: NOT_EVALUATED for key in plan.selected_metrics})
        details: dict[str, Any] = {}
        reasons: dict[str, str] = {}

        def budget(kind: str) -> None:
            limit = plan.max_op_analyses if kind == "op" else plan.max_ac_analyses
            if counts[kind] >= limit or time.monotonic() - started >= plan.max_elapsed_seconds:
                raise _BudgetExceeded(f"{kind}_analysis_or_elapsed_budget_exceeded")
            counts[kind] += 1  # Count an attempted call even if it fails.

        def op(vin: float, load: float) -> Mapping[str, Any]:
            key = (float(vin), float(load))
            if key not in op_cache:
                budget("op")
                point = self.backend.operating_point(params, *key)
                completed_backend_calls["op"] += 1
                if time.monotonic() - started >= plan.max_elapsed_seconds:
                    raise _BudgetExceeded("op_elapsed_budget_exceeded_after_call")
                actual_vin = _finite(point.get("vin_v"), "measured VIN")
                actual_load = _finite(point.get("external_load_a"), "measured external load")
                _finite(point.get("vout_v"), "measured VOUT")
                if not math.isclose(actual_vin, key[0], rel_tol=1e-8, abs_tol=1e-9) or not math.isclose(actual_load, key[1], rel_tol=1e-8, abs_tol=1e-12):
                    raise _MeasurementUnavailable("actual_stimulus_mismatch")
                op_cache[key] = point
            return op_cache[key]

        def run(key: str):
            if key == "output_voltage_error":
                point = op(plan.nominal_vin_v, plan.nominal_load_a)
                value = abs(point["vout_v"] - plan.target_output_voltage_v) / abs(plan.target_output_voltage_v)
                return value, {"nominal_vout_v": point["vout_v"], "target_output_voltage_v": plan.target_output_voltage_v,
                               "nominal_op": dict(point)}
            if key == "line_regulation_v_per_v":
                low, high = plan.line_vin_range_v
                first, last = op(low, plan.nominal_load_a), op(high, plan.nominal_load_a)
                slope = (last["vout_v"] - first["vout_v"]) / (last["vin_v"] - first["vin_v"])
                return abs(slope), {"signed_slope_v_per_v": slope, "vin_range_v": (first["vin_v"], last["vin_v"]), "vout_range_v": (first["vout_v"], last["vout_v"])}
            if key == "load_regulation_ohm":
                low, high = plan.load_range_a
                first, last = op(plan.nominal_vin_v, low), op(plan.nominal_vin_v, high)
                slope = (last["vout_v"] - first["vout_v"]) / (last["external_load_a"] - first["external_load_a"])
                return abs(slope), {"signed_slope_ohm": slope, "external_load_range_a": (low, high), "vout_range_v": (first["vout_v"], last["vout_v"])}
            if key == "iq_main_no_load_a":
                no_load = op(plan.nominal_vin_v, 0.0)
                raw = self._branch(no_load, self.ports.main_source)
                main = -raw  # SPICE voltage-source branch current enters its positive terminal.
                if main < 0:
                    raise _MeasurementUnavailable("main_source_current_reversed", diagnostics={"main_source_branch_current_a": raw})
                aux = {source: self._branch_optional(no_load, source) for source in self.ports.auxiliary_sources}
                bias = {source: self._branch_optional(no_load, source) for source in self.ports.bias_current_sources}
                reference = self._branch_optional(no_load, self.ports.reference_source) if self.ports.reference_source else None
                detail = {"accounting_boundary": "main_supply_no_external_output_load", "main_source": self.ports.main_source,
                          "main_source_branch_current_a": raw, "main_supply_current_a": main,
                          "auxiliary_source_branch_currents_a": aux, "bias_source_branch_currents_a": bias,
                          "bias_source_interfaces": dict(no_load.get("bias_source_interfaces") or {}),
                          "reference_source_branch_current_a": reference,
                          "external_load_current_a": 0.0,
                          "main_supply_power_w": no_load["vin_v"] * main,
                          "full_system_iq_a": None, "full_system_iq_status": NOT_MEASURABLE}
                if plan.nominal_load_a:
                    detail["main_supply_current_at_nominal_load_a"] = -self._branch(op(plan.nominal_vin_v, plan.nominal_load_a), self.ports.main_source)
                return main, detail
            if key == "dropout_voltage_v":
                return self._dropout(op)
            frequency = next(f for f in plan.psrr_frequencies_hz if psrr_metric_key(f) == key)
            budget("ac")
            response = self.backend.ac_point(params, plan.nominal_vin_v, plan.nominal_load_a, frequency)
            completed_backend_calls["ac"] += 1
            if time.monotonic() - started >= plan.max_elapsed_seconds:
                raise _BudgetExceeded("ac_elapsed_budget_exceeded_after_call")
            measured_f = _positive(response.get("frequency_hz"), "measured AC frequency")
            if not math.isclose(measured_f, frequency, rel_tol=1e-6):
                raise _MeasurementUnavailable("missing_requested_psrr_frequency")
            vin, vout = complex(response["vin_ac_v"]), complex(response["vout_ac_v"])
            if not all(math.isfinite(part) for part in (vin.real, vin.imag, vout.real, vout.imag)):
                raise _MeasurementUnavailable("nonfinite_ac_phasor")
            if abs(vin) < plan.minimum_ac_input_v or abs(vout) < plan.minimum_ac_output_v:
                raise _MeasurementUnavailable("ac_transfer_below_measurement_floor")
            value = 20 * math.log10(abs(vin / vout))
            return value, {"frequency_hz": measured_f, "supply_port": self.ports.main_source,
                           "nominal_vin_v": plan.nominal_vin_v, "nominal_external_load_a": plan.nominal_load_a,
                           "ac_scope": "ldo_core_with_other_sources_ac_zero", "input_ac_abs_v": abs(vin), "output_ac_abs_v": abs(vout)}

        for key in plan.selected_metrics:
            try:
                value, detail = run(key)
                metrics[key] = _finite(value, key)
                statuses[key] = MEASURED
                details[key] = detail
            except _MeasurementUnavailable as error:
                statuses[key] = NOT_MEASURABLE
                reasons[key] = str(error)
                details[key] = error.diagnostics
            except (_BudgetExceeded, KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
                # A solved-but-missing vector is a simulation-interface failure,
                # not a physically measured zero. Budget exhaustion is separate.
                statuses[key] = SIMULATION_FAILED
                reasons[key] = f"{type(error).__name__}: {error}"
            except Exception as error:
                statuses[key] = SIMULATION_FAILED
                reasons[key] = f"{type(error).__name__}: {error}"
        measured = all(statuses[key] == MEASURED for key in plan.selected_metrics)
        simulation_valid = all(statuses[key] != SIMULATION_FAILED for key in plan.selected_metrics)
        native_delta = (
            {name: {kind: getattr(self.backend, name)[kind] - before[kind]
                    for kind in ("op", "ac")}
             for name, before in native_before.items()}
            if native_before is not None else None
        )
        return LDOEvaluationResult(
            metrics=metrics, metric_status=statuses,
            diagnostics={"measurements": details, "analysis_count": counts,
                         "analysis_count_semantics": "attempted_backend_calls_not_completed_solver_analyses",
                         "completed_backend_calls": completed_backend_calls,
                         "native_run_attempts": native_delta["native_run_attempts"] if native_delta else None,
                         "native_run_returns": native_delta["native_run_returns"] if native_delta else None,
                         "operating_points": [dict(point) for point in op_cache.values()],
                         "elapsed_seconds": time.monotonic() - started,
                         "regulation_observed": None},
            simulation_valid=simulation_valid, measurement_valid=measured,
            functional_valid=measured,
            failure_reasons=tuple(f"{key}:{reason}" for key, reason in reasons.items()),
            unavailable_metric_reasons=reasons,
            testbench_metadata={"circuit_id": self.name, "selected_metrics": list(plan.selected_metrics),
                                "main_source": self.ports.main_source, "vin_node": self.ports.vin_node,
                                "vout_node": self.ports.vout_node, "load_node": self.ports.load_node},
        )

    @staticmethod
    def _branch(point: Mapping[str, Any], name: str) -> float:
        branches = point.get("branch_currents_a") or {}
        match = next((value for key, value in branches.items() if str(key).casefold() == str(name).casefold()), None)
        return _finite(match, f"branch current {name}")

    @staticmethod
    def _branch_optional(point: Mapping[str, Any], name: str) -> float | None:
        try:
            return LDOEvaluator._branch(point, name)
        except ValueError:
            return None

    def _dropout(self, op) -> tuple[float, dict[str, Any]]:
        p = self.plan
        high = p.nominal_vin_v
        baseline = op(high, p.nominal_load_a)
        vbase = baseline["vout_v"]
        if vbase < p.dropout_min_baseline_vout_v:
            raise _MeasurementUnavailable("no_positive_high_vin_baseline", diagnostics={"baseline_vout_v": vbase})
        check_vin = high - p.dropout_baseline_check_delta_v
        check = op(check_vin, p.nominal_load_a)
        slope = abs((vbase - check["vout_v"]) / (high - check["vin_v"]))
        if slope > p.dropout_baseline_max_slope_v_per_v:
            raise _MeasurementUnavailable("high_vin_baseline_not_flat", diagnostics={"baseline_slope_v_per_v": slope})
        level = (1 - p.dropout_relative_tolerance) * vbase
        points = [baseline]
        for index in range(1, p.dropout_coarse_steps + 1):
            vin = high + (p.dropout_min_vin_v - high) * index / p.dropout_coarse_steps
            points.append(op(vin, p.nominal_load_a))
        if any(
            later["vout_v"] > earlier["vout_v"] + p.dropout_monotonic_tolerance_v
            for earlier, later in zip(points, points[1:])
        ):
            raise _MeasurementUnavailable("nonmonotonic_dropout_response", diagnostics={
                "coarse_points": [(x["vin_v"], x["vout_v"]) for x in points]
            })
        below = [index for index, point in enumerate(points) if point["vout_v"] <= level]
        context = {"baseline_vin_v": high, "baseline_vout_v": vbase,
                   "criterion_relative_drop": p.dropout_relative_tolerance,
                   "criterion_vout_v": level, "coarse_points": [(x["vin_v"], x["vout_v"]) for x in points],
                   "resolution_v": p.dropout_resolution_v}
        if not below:
            context["vin_boundary_upper_bound_v"] = p.dropout_min_vin_v
            raise _MeasurementUnavailable("dropout_not_bracketed", diagnostics=context)
        first = below[0]
        if first == 0 or below != list(range(first, len(points))):
            raise _MeasurementUnavailable("nonmonotonic_or_multiple_dropout_crossings", diagnostics=context)
        upper, lower = points[first - 1], points[first]
        if not upper["vout_v"] > level >= lower["vout_v"]:
            raise _MeasurementUnavailable("invalid_dropout_bracket", diagnostics=context)
        while upper["vin_v"] - lower["vin_v"] > p.dropout_resolution_v:
            midpoint = op((upper["vin_v"] + lower["vin_v"]) / 2, p.nominal_load_a)
            if not (
                lower["vout_v"] - p.dropout_monotonic_tolerance_v
                <= midpoint["vout_v"]
                <= upper["vout_v"] + p.dropout_monotonic_tolerance_v
            ):
                context["nonmonotonic_refinement_point"] = (midpoint["vin_v"], midpoint["vout_v"])
                raise _MeasurementUnavailable("nonmonotonic_dropout_refinement", diagnostics=context)
            if midpoint["vout_v"] <= level:
                lower = midpoint
            else:
                upper = midpoint
        dropout = lower["vin_v"] - lower["vout_v"]
        context.update({"boundary_vin_v": lower["vin_v"], "boundary_vout_v": lower["vout_v"],
                        "bracket_vin_v": (lower["vin_v"], upper["vin_v"]),
                        "bracket_width_v": upper["vin_v"] - lower["vin_v"]})
        if not math.isfinite(dropout) or dropout < 0:
            raise _MeasurementUnavailable("negative_or_nonfinite_dropout", diagnostics=context)
        return dropout, context


class LDORealSpiceBackend:
    """Production adapter; never invoked by the offline unit tests."""

    def __init__(self, *, candidate_builder: Any, ports: LDOPorts, temperature_c: float = 25.0):
        self.candidate_builder, self.ports = candidate_builder, ports
        self.temperature_c = _finite(temperature_c, "temperature_c")
        self.native_run_attempts = {"op": 0, "ac": 0}
        self.native_run_returns = {"op": 0, "ac": 0}

    def _execute_analysis(self, simulator: Any, kind: str, **kwargs: Any) -> Any:
        try:
            return (simulator.operating_point() if kind == "op" else simulator.ac(**kwargs))
        finally:
            # The simulator records entry into its native run() separately from
            # backend calls that fail earlier in CFFI setup or deck loading.
            self.native_run_attempts[kind] += getattr(simulator, "native_run_attempts", 0)
            self.native_run_returns[kind] += getattr(simulator, "native_run_returns", 0)

    def _circuit(self, params: Mapping[str, float], vin_v: float, load_a: float, *, ac: bool):
        from ActiveLearning.onboarding.generic_testbench import GenericTestbenchDecorator, SourceSpecification

        circuit = self.candidate_builder.build_circuit(params)
        decorator = GenericTestbenchDecorator(circuit, mode="ldo_v1_ac" if ac else "ldo_v1_op")
        if ac:
            source_names = [str(name) for name in circuit.element_names if str(name)[:1].casefold() in {"v", "i"}]
            if self.ports.main_source.casefold() not in {name.casefold() for name in source_names}:
                raise ValueError("configured main input source is missing")
            decorator.apply_source_overrides({name: SourceSpecification(
                dc_value=vin_v if name.casefold() == self.ports.main_source.casefold() else None,
                ac_magnitude=1.0 if name.casefold() == self.ports.main_source.casefold() else 0.0,
                ac_phase_deg=0.0,
            ) for name in source_names})
        else:
            decorator.set_source_dc(self.ports.main_source, vin_v)
        if load_a > 0:
            existing = {str(name).casefold() for name in circuit.element_names}
            if {"ildov1ext", "vldov1loadsense"} & existing:
                raise ValueError("external load fixture name collision")
            sense_node = "LDOV1_LOAD_SENSE"
            if sense_node.casefold() in {str(node).casefold() for node in circuit.node_names}:
                raise ValueError("external load sense-node collision")
            circuit.V("LDOV1LOADSENSE", self.ports.load_node, sense_node, 0.0)
            circuit.I("LDOV1EXT", sense_node, circuit.gnd, load_a)
        return circuit

    def _simulator(self, circuit):
        from ActiveLearning.ngspice_compat import NgSpiceSharedNotesCompatible, NgSpiceSharedSingleRenderSimulator
        from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice

        configure_ngspice()
        return NgSpiceSharedSingleRenderSimulator(
            circuit,
            temperature=self.temperature_c, nominal_temperature=self.temperature_c,
            ngspice_shared=NgSpiceSharedNotesCompatible.new_instance(),
        )

    @staticmethod
    def _vector(section: Any, name: str) -> Any:
        for key, value in section.items():
            if str(key).casefold() == str(name).casefold():
                return value
        raise KeyError(f"missing SPICE vector {name}")

    @classmethod
    def _scalar(cls, section: Any, name: str) -> float:
        # PySpice 1.5 wraps some unitless ngspice MOS vectors with a missing
        # display unit; indexing that wrapper raises after a successful solve.
        # NumPy exposes the already returned raw scalar without fabricating it.
        import numpy as np

        values = np.asarray(cls._vector(section, name), dtype=float).reshape(-1)
        if values.size != 1:
            raise ValueError(f"expected one SPICE scalar for {name}")
        return _finite(values[0], name)

    def operating_point(self, params: Mapping[str, float], vin_v: float, load_a: float) -> Mapping[str, Any]:
        circuit = self._circuit(params, vin_v, load_a, ac=False)
        bias_interfaces = {}
        for name in self.ports.bias_current_sources:
            try:
                element = circuit[name]
                bias_interfaces[name] = {
                    "dc_source_value_a": _finite(element.dc_value, f"{name} source value"),
                    "positive_to_negative_nodes": tuple(str(node) for node in element.node_names),
                    "provenance": "independent_source_setpoint_not_bias_generator_consumption",
                }
            except (KeyError, TypeError, ValueError, AttributeError):
                bias_interfaces[name] = {"status": NOT_MEASURABLE}
        simulator = self._simulator(circuit)
        if self.ports.pass_device:
            simulator.save_internal_parameters(
                *(f"@{self.ports.pass_device}[{name}]" for name in ("id", "gm", "vgs", "vds"))
            )
        analysis = self._execute_analysis(simulator, "op")
        branches = {str(name): _finite(value[0], str(name)) for name, value in analysis.branches.items()}
        measured_load = 0.0
        if load_a > 0:
            measured_load = self._scalar(analysis.branches, "vldov1loadsense")
            if measured_load < 0 or not math.isclose(measured_load, load_a, rel_tol=1e-8, abs_tol=1e-12):
                raise ValueError("external load sense current has wrong sign or magnitude")
        result = {"vin_v": self._scalar(analysis.nodes, self.ports.vin_node),
                "vout_v": self._scalar(analysis.nodes, self.ports.vout_node),
                "external_load_a": measured_load, "branch_currents_a": branches,
                "bias_source_interfaces": bias_interfaces}
        if self.ports.feedback_node:
            result["feedback_v"] = self._scalar(analysis.nodes, self.ports.feedback_node)
        if self.ports.reference_source:
            source = circuit[self.ports.reference_source]
            result["reference_v"] = self._scalar(analysis.nodes, str(source.node_names[0]))
        if self.ports.pass_device:
            result["pass_device"] = {
                name: self._scalar(analysis.internal_parameters, f"@{self.ports.pass_device}[{name}]")
                for name in ("id", "gm", "vgs", "vds")
            }
        if self.ports.pass_gate_node:
            result["pass_gate_v"] = self._scalar(analysis.nodes, self.ports.pass_gate_node)
        return result

    def ac_point(self, params: Mapping[str, float], vin_v: float, load_a: float, frequency_hz: float) -> Mapping[str, Any]:
        import numpy as np

        circuit = self._circuit(params, vin_v, load_a, ac=True)
        analysis = self._execute_analysis(self._simulator(circuit), "ac",
            start_frequency=frequency_hz, stop_frequency=frequency_hz,
            number_of_points=1, variation="lin",
        )
        frequencies = list(analysis.frequency)
        if len(frequencies) != 1:
            raise ValueError("expected exactly one AC frequency point")
        def phasor(node: str) -> complex:
            # Indexing PySpice UnitValues may coerce a complex UnitValue to
            # float in 1.5; NumPy's raw array view preserves both components.
            values = np.asarray(self._vector(analysis.nodes, node), dtype=complex).reshape(-1)
            if values.size != 1:
                raise ValueError(f"expected one AC phasor for {node}")
            value = complex(values[0])
            if not math.isfinite(value.real) or not math.isfinite(value.imag):
                raise ValueError(f"nonfinite AC phasor for {node}")
            return value
        return {"frequency_hz": _finite(frequencies[0], "AC frequency"),
                "vin_ac_v": phasor(self.ports.vin_node),
                "vout_ac_v": phasor(self.ports.vout_node)}
