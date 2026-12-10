"""Static Comparator V1: four DC decisions and three formal metrics.

No topology is repaired here.  Source orientation is supplied by the existing
GenericPySpiceBuilder, and transient measurements are diagnostic only.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np

from ActiveLearning.onboarding.generic_adapter import GenericPySpiceBuilder
from ActiveLearning.onboarding.errors import BindingValidationError
from ActiveLearning.onboarding.generic_testbench import (
    GenericTestbenchDecorator,
    NativeOperatingPoint,
    capture_native_operating_point,
    probe_node_voltage,
    probe_voltage_source_branch_current,
)
from ActiveLearning.onboarding.models import ComparatorSemanticMapping
from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice
from .spice_compat import run_comparator_analysis


METRIC_NAMES = (
    "switching_threshold_error", "power_consumption", "output_swing",
)


@dataclass(frozen=True)
class ComparatorMetrics:
    switching_threshold_error: float | None = None
    power_consumption: float | None = None
    output_swing: float | None = None


@dataclass(frozen=True)
class ComparatorEvaluationResult:
    metrics: ComparatorMetrics
    diagnostics: Mapping[str, Any]
    simulation_valid: bool
    measurement_status: str
    failure_reasons: tuple[str, ...] = ()
    testbench_metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": asdict(self.metrics),
            "diagnostics": dict(self.diagnostics),
            "simulation_valid": self.simulation_valid,
            "measurement_status": self.measurement_status,
            "failure_reasons": list(self.failure_reasons),
            "testbench_metadata": dict(self.testbench_metadata),
        }


def _scalar(values: Mapping[str, Any], name: str) -> float | None:
    for key, value in values.items():
        if str(key).casefold() == name.casefold():
            result = float(value)
            return result if math.isfinite(result) else None
    return None


def _vector(values: Any, *, label: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float).reshape(-1)
    if vector.size < 2 or not np.all(np.isfinite(vector)):
        raise ValueError(f"{label} must contain at least two finite samples")
    return vector


def generate_four_test_points(
    semantic: ComparatorSemanticMapping,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    """Use reviewed provisional endpoints, never infer a rail-to-rail range."""

    low, high = semantic.provisional_input_range_v
    reference = semantic.reference_v
    radius = float(config["near_radius_v"])
    margin = float(config["endpoint_margin_v"])
    if not all(math.isfinite(v) for v in (low, high, reference, radius, margin)):
        raise ValueError("comparison test points must be finite")
    if radius <= 0 or margin < 0:
        raise ValueError("near radius must be positive and rail margin non-negative")
    if not (
        semantic.vss_v + margin <= low < reference - radius
        < reference + radius < high <= semantic.vdd_v - margin
    ):
        raise ValueError("provisional input range does not contain four valid cases")
    points = (
        ("low_extreme", low, "LOW"),
        ("low_near", reference - radius, "LOW"),
        ("high_near", reference + radius, "HIGH"),
        ("high_extreme", high, "HIGH"),
    )
    return tuple(
        {
            "case": name,
            "input_v": float(value),
            "reference_v": reference,
            "v_diff_v": float(value - reference),
            "expected": expected if semantic.polarity == "positive" else (
                "LOW" if expected == "HIGH" else "HIGH"
            ),
            "input_range_verified": semantic.input_range_verified,
        }
        for name, value, expected in points
    )


def extract_switching_threshold(
    input_v: np.ndarray,
    output_v: np.ndarray,
    *,
    output_crossing_v: float,
    rising_output: bool,
) -> float:
    """Interpolate one correctly directed crossing; reject missing/ambiguous data."""

    x = _vector(input_v, label="sweep input")
    y = _vector(output_v, label="sweep output")
    if x.size != y.size or not np.all(np.diff(x) != 0):
        raise ValueError("DC input/output traces are misaligned or degenerate")
    delta = y - output_crossing_v
    crossing = (
        np.flatnonzero((delta[:-1] < 0) & (delta[1:] >= 0))
        if rising_output else
        np.flatnonzero((delta[:-1] > 0) & (delta[1:] <= 0))
    )
    if crossing.size != 1:
        raise ValueError(f"expected one directed switching crossing, found {crossing.size}")
    index = int(crossing[0])
    fraction = (output_crossing_v - y[index]) / (y[index + 1] - y[index])
    return float(x[index] + fraction * (x[index + 1] - x[index]))


def static_source_power(
    op: NativeOperatingPoint,
    semantic: ComparatorSemanticMapping,
    params: Mapping[str, float],
) -> dict[str, Any]:
    """Signed power delivered through VDD and designated design-bias sources.

    Positive means delivered to the circuit; negative means absorbed.  Input
    stimulus sources are outside this boundary and are not silently counted.
    """

    supply_i = _scalar(op.branch_currents, semantic.supply_source)
    if supply_i is None:
        raise ValueError("supply branch current unavailable")
    contributions = {
        semantic.supply_source: -(
            semantic.vdd_v - semantic.vss_v
        ) * supply_i,
    }
    for name, source in semantic.bias_current_sources:
        node_v = _scalar(op.node_voltages, name)
        current = float(params[name])
        if node_v is None or not math.isfinite(current) or current >= 0:
            raise ValueError(f"design-bias source {name} is unavailable or reversed")
        # The reviewed topology has I(0, bias, negative); the builder reverses
        # its terminals without changing the value: I(bias, 0, negative).
        contributions[source] = -(node_v - semantic.vss_v) * current
    if not all(math.isfinite(value) for value in contributions.values()):
        raise ValueError("non-finite source power")
    delivered = sum(max(0.0, value) for value in contributions.values())
    absorbed = sum(max(0.0, -value) for value in contributions.values())
    net = delivered - absorbed
    if net < -1.0e-9:
        raise ValueError("net source power is negative")
    return {
        "source_delivered_w": contributions,
        "delivered_w": delivered,
        "absorbed_w": absorbed,
        "net_w": max(0.0, net),
        "boundary": "VDD voltage source plus reviewed design-bias current sources",
    }


class ComparatorEvaluator:
    def __init__(
        self,
        *,
        name: str,
        candidate_builder: GenericPySpiceBuilder,
        semantic_mapping: ComparatorSemanticMapping,
        testbench_config: Mapping[str, Any],
    ) -> None:
        self.name = name
        self.builder = candidate_builder
        self.semantic = semantic_mapping
        self.config = dict(testbench_config)

    def _circuit(self, params: Mapping[str, float], input_v: float | str) -> Any:
        return self.builder.build_circuit(
            params, argument_overrides={self.semantic.input_argument: input_v},
        )

    def _operating_point(
        self, params: Mapping[str, float], input_v: float,
        recovery_events: list[dict[str, Any]] | None = None,
        *, stage: str = "op",
    ) -> NativeOperatingPoint:
        simulator = self._circuit(params, input_v).simulator(
            temperature=float(self.config["temperature_c"]),
            nominal_temperature=float(self.config["temperature_c"]),
        )
        analysis = run_comparator_analysis(
            simulator, method="op", input_node=self.semantic.input_argument,
            output_node=self.semantic.output_node,
            supply_source=self.semantic.supply_source, input_v=input_v,
            stage=stage, recovery_events=recovery_events,
        )
        return capture_native_operating_point(analysis)

    def _continuation(
        self, params: Mapping[str, float], points: tuple[dict[str, Any], ...],
        recovery_events: list[dict[str, Any]] | None = None,
    ) -> dict[str, NativeOperatingPoint]:
        """One bounded high-to-low DC continuation for failed standalone OPs."""

        low, high = self.semantic.provisional_input_range_v
        step = float(self.config["continuation_step_v"])
        if not 0 < step <= 0.05:
            raise ValueError("continuation step must be in (0, 0.05] V")
        circuit = self._circuit(params, high)
        simulator = circuit.simulator(
            temperature=float(self.config["temperature_c"]),
            nominal_temperature=float(self.config["temperature_c"]),
        )
        analysis = run_comparator_analysis(
            simulator, method="dc", input_node=self.semantic.input_argument,
            output_node=self.semantic.output_node,
            supply_source=self.semantic.supply_source,
            source=self.semantic.input_source, sweep=slice(high, low, -step),
            stage="op_continuation", recovery_events=recovery_events,
        )
        x = _vector(probe_node_voltage(analysis, self.semantic.input_argument), label="continuation input")
        result = {}
        for case in points:
            index = int(np.argmin(abs(x - case["input_v"])))
            if abs(float(x[index]) - case["input_v"]) > step * 0.25:
                raise ValueError(f"continuation did not visit {case['case']}")
            nodes = {
                str(name): float(np.asarray(value, dtype=float).reshape(-1)[index])
                for name, value in analysis.nodes.items()
            }
            branches = {
                str(name): float(np.asarray(value, dtype=float).reshape(-1)[index])
                for name, value in analysis.branches.items()
            }
            result[case["case"]] = NativeOperatingPoint(nodes, branches, True)
        return result

    def _threshold(
        self, params: Mapping[str, float],
        recovery_events: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        semantic = self.semantic
        radius = float(self.config["threshold_sweep_radius_v"])
        step = float(self.config["threshold_step_v"])
        low = max(semantic.provisional_input_range_v[0], semantic.reference_v - radius)
        high = min(semantic.provisional_input_range_v[1], semantic.reference_v + radius)
        if not 0 < step <= 0.02 or high - low < 4 * step:
            raise ValueError("invalid threshold sweep window or resolution")
        crossing_v = semantic.vss_v + float(self.config["switch_output_ratio"]) * (
            semantic.vdd_v - semantic.vss_v
        )
        refine_step = float(self.config.get("threshold_refine_step_v", 0.0001))
        guard = float(self.config.get("threshold_refine_guard_v", 0.02))
        if not 0 < refine_step < step or guard < 2 * step:
            raise ValueError("invalid local threshold refinement resolution or guard")

        def sweep(
            start: float, stop: float, increment: float, stage: str,
            *, nodeset: Mapping[str, float] | None = None,
        ) -> tuple[float, np.ndarray, np.ndarray, Any]:
            circuit = self._circuit(params, start)
            if nodeset:
                GenericTestbenchDecorator(circuit, mode="comparator_fine_nodeset").apply_nodeset(nodeset)
            simulator = circuit.simulator(
                temperature=float(self.config["temperature_c"]),
                nominal_temperature=float(self.config["temperature_c"]),
            )
            analysis = run_comparator_analysis(
                simulator, method="dc", input_node=semantic.input_argument,
                output_node=semantic.output_node,
                supply_source=semantic.supply_source,
                source=semantic.input_source, sweep=slice(start, stop, increment),
                stage=stage, recovery_events=recovery_events,
            )
            x = _vector(probe_node_voltage(analysis, semantic.input_argument), label="sweep input")
            y = _vector(probe_node_voltage(analysis, semantic.output_node), label="sweep output")
            rising = (semantic.polarity == "positive") == (increment > 0)
            threshold = extract_switching_threshold(
                x, y, output_crossing_v=crossing_v, rising_output=rising,
            )
            return threshold, x, y, analysis

        coarse = []
        sweeps = []
        fine_seed = {}
        for direction, start, stop, increment in (
            ("forward", low, high, step), ("reverse", high, low, -step),
        ):
            estimate, coarse_x, coarse_y, coarse_analysis = sweep(
                start, stop, increment, f"coarse_{direction}",
            )
            coarse.append(estimate)
            # Continue from a settled region on the same side of the transition.
            # A local sweep starting exactly at the crossing could choose a
            # different DC branch on a regenerative comparator.
            # Align the fine grid to the fixed comparison reference. Abrupt
            # regenerative transitions can otherwise move by one fine step
            # merely because a parameter-dependent coarse estimate shifted
            # the local sweep's grid phase.
            bracket_start = max(
                low,
                semantic.reference_v + math.floor(
                    (estimate - guard - semantic.reference_v) / refine_step
                ) * refine_step,
            )
            bracket_stop = min(
                high,
                semantic.reference_v + math.ceil(
                    (estimate + guard - semantic.reference_v) / refine_step
                ) * refine_step,
            )
            if increment < 0:
                bracket_start, bracket_stop = bracket_stop, bracket_start
            # Each PySpice .dc() reloads the circuit.  Seed the fresh fine
            # circuit from the converged *same-direction* coarse point just
            # before its start; .nodeset is only an initial guess, not a
            # retained state or an imposed solution.
            eligible = np.flatnonzero(
                coarse_x <= bracket_start + 1e-9 if increment > 0
                else coarse_x >= bracket_start - 1e-9
            )
            if eligible.size == 0:
                raise ValueError("no pre-transition coarse state for fine sweep")
            seed_index = int(eligible[-1])
            if abs(float(coarse_x[seed_index]) - bracket_start) > step * 1.01:
                raise ValueError("fine sweep start is not covered by coarse state")
            rising = (semantic.polarity == "positive") == (increment > 0)
            if (float(coarse_y[seed_index]) < crossing_v) != rising:
                raise ValueError("coarse seed is already on post-transition branch")
            nodeset = {}
            for name, values in coarse_analysis.nodes.items():
                if str(name).casefold() == "v-sweep":
                    continue
                vector = np.asarray(values, dtype=float).reshape(-1)
                if vector.size != coarse_x.size or not np.all(np.isfinite(vector)):
                    raise ValueError("coarse node state is incomplete")
                nodeset[str(name)] = float(vector[seed_index])
            fine_seed[direction] = {
                "coarse_input_v": float(coarse_x[seed_index]),
                "fine_start_v": float(bracket_start),
                "nodeset_count": len(nodeset),
            }
            refined, _, fine_y, _ = sweep(
                bracket_start, bracket_stop,
                refine_step if increment > 0 else -refine_step,
                f"fine_{direction}",
                nodeset=nodeset,
            )
            if (float(fine_y[0]) < crossing_v) != rising:
                raise ValueError("fine sweep started on the wrong DC branch")
            if abs(float(fine_y[0]) - float(coarse_y[seed_index])) > 0.5 * (
                semantic.vdd_v - semantic.vss_v
            ):
                raise ValueError("fine sweep did not continue the coarse branch")
            if not min(bracket_start, bracket_stop) <= refined <= max(bracket_start, bracket_stop):
                raise ValueError("refined crossing is outside the local bracket")
            sweeps.append(refined)
        difference = abs(sweeps[0] - sweeps[1])
        tolerance = float(self.config["hysteresis_tolerance_v"])
        return {
            "forward_switch_v": sweeps[0],
            "reverse_switch_v": sweeps[1],
            "difference_v": difference,
            "resolution_v": refine_step,
            "coarse_resolution_v": step,
            "coarse_forward_switch_v": coarse[0],
            "coarse_reverse_switch_v": coarse[1],
            "fine_seed": fine_seed,
            "crossing_output_v": crossing_v,
            "potential_hysteresis": difference > tolerance,
            "switch_v": None if difference > tolerance else sum(sweeps) / 2,
        }

    def _transient(self, params: Mapping[str, float]) -> dict[str, Any]:
        cfg = self.config["transient"]
        low, high = self.semantic.provisional_input_range_v
        if cfg.get("start_high"):
            low, high = high, low
        wave = "PULSE({:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g})".format(
            low, high, float(cfg["delay_s"]), float(cfg["rise_s"]),
            float(cfg["fall_s"]), float(cfg["pulse_width_s"]), float(cfg["period_s"]),
        )
        try:
            analysis = self._circuit(params, wave).simulator(
                temperature=float(self.config["temperature_c"]),
                nominal_temperature=float(self.config["temperature_c"]),
            ).transient(step_time=float(cfg["step_s"]), end_time=float(cfg["end_s"]))
            time = _vector(analysis.time, label="transient time")
            output = _vector(probe_node_voltage(analysis, self.semantic.output_node), label="transient output")
            if time.size != output.size or not np.all(np.diff(time) > 0):
                raise ValueError("transient time/output traces are misaligned")
            switch_v = self.semantic.vss_v + 0.5 * (
                self.semantic.vdd_v - self.semantic.vss_v
            )
            rising = int(np.count_nonzero((output[:-1] < switch_v) & (output[1:] >= switch_v)))
            falling = int(np.count_nonzero((output[:-1] > switch_v) & (output[1:] <= switch_v)))
            first_end = float(cfg["delay_s"]) + float(cfg["rise_s"]) + float(cfg["pulse_width_s"])
            second_start = first_end + float(cfg["fall_s"])
            end = float(cfg["end_s"])
            stabilization = float(cfg["stabilization_time_s"])
            window = float(cfg["observation_window_s"])
            if stabilization < 0 or window <= 0:
                raise ValueError("transient stabilization/window must be non-negative/positive")
            first_start = max(
                float(cfg["delay_s"]) + float(cfg["rise_s"]) + stabilization,
                first_end - window,
            )
            second_tail_start = max(second_start + stabilization, end - window)
            first_tail = output[(time >= first_start) & (time < first_end)]
            second_tail = output[(time >= second_tail_start) & (time <= end)]
            if first_tail.size == 0 or second_tail.size == 0:
                raise ValueError("transient observation windows have no samples")
            tolerance = 0.05 * (self.semantic.vdd_v - self.semantic.vss_v)
            settled = bool(
                np.ptp(first_tail) <= tolerance and np.ptp(second_tail) <= tolerance
            )
            return {
                "status": "valid", "vout_min_v": float(output.min()),
                "vout_max_v": float(output.max()),
                "overshoot_above_vdd_v": max(0.0, float(output.max()) - self.semantic.vdd_v),
                "undershoot_below_vss_v": max(0.0, self.semantic.vss_v - float(output.min())),
                "output_rising_crossings": rising,
                "output_falling_crossings": falling,
                "bidirectional_switching_observed": bool(rising >= 1 and falling >= 1),
                "plateau_settled_within_5pct_vdd": settled,
                "first_plateau_tail_v": float(np.median(first_tail)),
                "second_plateau_tail_v": float(np.median(second_tail)),
                "stabilization_time_s": stabilization,
                "observation_window_s": window,
                "propagation_delay_rise": None,
                "propagation_delay_fall": None,
                "delay_unavailable_reason": "no standardized loaded-delay contract in Static V1",
                "stimulus": wave,
                "initial_input_state": "high" if cfg.get("start_high") else "low",
            }
        except Exception as error:
            return {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"}

    def evaluate(self, params: Mapping[str, float]) -> ComparatorEvaluationResult:
        semantic = self.semantic
        diagnostics: dict[str, Any] = {"cases": [], "power_states": {}}
        recovery_events: list[dict[str, Any]] = []
        diagnostics["spice_recovery"] = recovery_events
        reasons: list[str] = []
        try:
            points = generate_four_test_points(semantic, self.config)
        except Exception as error:
            return ComparatorEvaluationResult(
                ComparatorMetrics(), diagnostics, False, "invalid",
                (f"test_condition_outside_supported_range: {type(error).__name__}: {error}",),
            )
        try:
            # This validates Stage B bounds and executable bindings without simulation.
            self.builder.build_circuit(params)
        except BindingValidationError as error:
            category = (
                "invalid_candidate" if "parameter validation failed" in str(error)
                else "netlist_or_binding_error"
            )
            return ComparatorEvaluationResult(
                ComparatorMetrics(), diagnostics, False, "invalid",
                (f"{category}: {error}",),
            )
        except Exception as error:
            return ComparatorEvaluationResult(
                ComparatorMetrics(), diagnostics, False, "invalid",
                (f"netlist_or_model_error: {type(error).__name__}: {error}",),
            )
        try:
            configure_ngspice()
        except Exception as error:
            return ComparatorEvaluationResult(
                ComparatorMetrics(), diagnostics, False, "unavailable",
                (f"spice_backend_unavailable: {type(error).__name__}: {error}",),
            )
        op_by_case: dict[str, NativeOperatingPoint] = {}
        failed_op: list[str] = []
        for point in points:
            try:
                op = self._operating_point(
                    params, point["input_v"], recovery_events,
                    stage=f"op_{point['case']}",
                )
            except Exception as error:
                op = NativeOperatingPoint({}, {}, False, f"{type(error).__name__}: {error}")
            op_by_case[point["case"]] = op
            if not op.simulation_valid:
                failed_op.append(point["case"])
        fallback_used = False
        if failed_op and self.config.get("allow_dc_continuation", False) and all(
            str(op_by_case[name].error).startswith("NgSpiceCommandError:")
            for name in failed_op
        ):
            try:
                recovered = self._continuation(params, points, recovery_events)
                for name in failed_op:
                    op_by_case[name] = recovered[name]
                fallback_used = True
            except Exception as error:
                reasons.append(f"dc_continuation_failed: {type(error).__name__}: {error}")
        level = semantic.vdd_v - semantic.vss_v
        high_cutoff = semantic.vss_v + float(self.config["logic_high_ratio"]) * level
        low_cutoff = semantic.vss_v + float(self.config["logic_low_ratio"]) * level
        case_records: dict[str, dict[str, Any]] = {}
        for point in points:
            op = op_by_case[point["case"]]
            output = _scalar(op.node_voltages, semantic.output_node) if op.simulation_valid else None
            state = (
                "HIGH" if output is not None and output >= high_cutoff else
                "LOW" if output is not None and output <= low_cutoff else "UNRESOLVED"
            )
            in_range = output is not None and (
                semantic.vss_v - 0.05 * level <= output <= semantic.vdd_v + 0.05 * level
            )
            record = {
                **point, "measured_output_v": output, "measured_state": state,
                "passed": bool(op.simulation_valid and in_range and state == point["expected"]),
                "solver_status": "valid" if op.simulation_valid else str(op.error),
                "method": "dc_continuation" if fallback_used and point["case"] in failed_op else "op",
                "output_in_rails": in_range,
            }
            if not op.simulation_valid:
                reasons.append(
                    "op_run_failed_possible_nonconvergence"
                    if str(op.error).startswith("NgSpiceCommandError:")
                    else "op_or_model_analysis_failed"
                )
            elif not in_range:
                reasons.append("output_outside_supply_rails")
            elif not record["passed"]:
                reasons.append("functional_decision_failed")
            case_records[point["case"]] = record
            diagnostics["cases"].append(record)
        diagnostics["continuation_used"] = fallback_used

        threshold = None
        try:
            threshold = self._threshold(params, recovery_events)
            diagnostics["threshold"] = threshold
            if threshold["potential_hysteresis"]:
                reasons.append("potential_hysteresis_threshold_unavailable")
        except Exception as error:
            diagnostics["threshold"] = {"status": "unavailable", "reason": str(error)}
            reasons.append(
                "dc_sweep_failed" if type(error).__name__ == "NgSpiceCommandError"
                else "threshold_extraction_failed"
            )
        low_case = (
            "low_extreme" if semantic.polarity == "positive" else "high_extreme"
        )
        high_case = (
            "high_extreme" if semantic.polarity == "positive" else "low_extreme"
        )
        v_ol = case_records[low_case]["measured_output_v"]
        v_oh = case_records[high_case]["measured_output_v"]
        swing = (
            float(v_oh - v_ol)
            if v_ol is not None and v_oh is not None and v_oh > v_ol else None
        )
        diagnostics["stable_levels"] = {"v_ol_v": v_ol, "v_oh_v": v_oh}
        if swing is None:
            reasons.append("output_swing_unavailable")
        state_power = []
        for name in (low_case, high_case):
            try:
                power = static_source_power(op_by_case[name], semantic, params)
                diagnostics["power_states"][name] = power
                state_power.append(power["net_w"])
            except Exception as error:
                diagnostics["power_states"][name] = {"status": "unavailable", "reason": str(error)}
                reasons.append("power_unavailable")
        power_metric = sum(state_power) / 2 if len(state_power) == 2 else None
        threshold_error = (
            abs(float(threshold["switch_v"]) - semantic.reference_v)
            if threshold is not None and threshold["switch_v"] is not None else None
        )
        metrics = ComparatorMetrics(threshold_error, power_metric, swing)
        if self.config.get("transient", {}).get("enabled", False):
            diagnostics["transient"] = self._transient(params)
        required_op_valid = all(op.simulation_valid for op in op_by_case.values())
        simulation_valid = bool(
            required_op_valid and all(value is not None for value in asdict(metrics).values())
        )
        if not simulation_valid:
            reasons.append("required_measurement_unavailable")
        return ComparatorEvaluationResult(
            metrics=metrics, diagnostics=diagnostics,
            simulation_valid=simulation_valid,
            measurement_status="valid" if simulation_valid else "unavailable",
            failure_reasons=tuple(dict.fromkeys(reasons)),
            testbench_metadata={
                "input_range_source": self.config.get("input_range_source"),
                "input_range_verified": semantic.input_range_verified,
                "power_aggregation": "arithmetic_mean_of_LOW_and_HIGH_net_source_power",
                "transient_is_diagnostic_only": True,
            },
        )
