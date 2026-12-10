"""Configuration-driven Voltage Reference V1 OP and temperature evaluation.

V1 deliberately implements common numerical measurements only.  It does not
claim startup, PTAT/CTAT mechanism, bias-subtype, or device-region validity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
import logging
import math
from time import perf_counter
from typing import Any

from run.single_stage_amplifier.run_ideal_dataset_simulations import configure_ngspice


REFERENCE_VOLTAGE_METRIC = "reference_voltage_v"
REFERENCE_ERROR_METRIC = "reference_voltage_relative_error"
TEMPERATURE_COEFFICIENT_METRIC = "temperature_coefficient_ppm_per_c"
PEAK_TO_PEAK_METRIC = "reference_voltage_peak_to_peak_v"
METRIC_NAMES = (
    REFERENCE_VOLTAGE_METRIC,
    REFERENCE_ERROR_METRIC,
    TEMPERATURE_COEFFICIENT_METRIC,
    PEAK_TO_PEAK_METRIC,
)
CONSTRAINT_METRIC_NAMES = (REFERENCE_ERROR_METRIC, TEMPERATURE_COEFFICIENT_METRIC)


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def check_voltage_reference_parameters(
    params: Mapping[str, Any], parameter_template: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Reuse the existing template rules, or check supplied finite values."""

    if not isinstance(params, Mapping):
        return {"parameter_valid": False, "violations": ["params must be a mapping"]}
    if parameter_template is not None:
        from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters

        try:
            return validate_parameters(params, parameter_template)
        except OverflowError:
            return {"parameter_valid": False, "violations": ["parameter value is not finite"]}
    violations = []
    for name, value in params.items():
        try:
            _finite_float(value, str(name))
        except ValueError:
            violations.append(f"{name}={value!r} is not finite numeric")
    return {"parameter_valid": not violations, "violations": violations}


def _decimal(value: Any, name: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not result.is_finite():
        raise ValueError(f"{name} must be a finite real number")
    return result


def _temperature_key(value: Any) -> Decimal:
    return _decimal(value, "temperature_c").normalize()


@dataclass(frozen=True)
class TemperatureSweepConfig:
    nominal_c: float = 25.0
    min_c: float = -40.0
    max_c: float = 125.0
    step_c: float = 5.0
    explicit_temperatures_c: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        nominal = _finite_float(self.nominal_c, "nominal_c")
        minimum = _finite_float(self.min_c, "min_c")
        maximum = _finite_float(self.max_c, "max_c")
        step = _finite_float(self.step_c, "step_c")
        if maximum <= minimum:
            raise ValueError("temperature range must satisfy max_c > min_c")
        if step <= 0.0:
            raise ValueError("step_c must be positive")
        object.__setattr__(self, "nominal_c", nominal)
        object.__setattr__(self, "min_c", minimum)
        object.__setattr__(self, "max_c", maximum)
        object.__setattr__(self, "step_c", step)
        if self.explicit_temperatures_c is not None:
            explicit = tuple(
                _finite_float(value, "explicit temperature")
                for value in self.explicit_temperatures_c
            )
            if len(explicit) < 2:
                raise ValueError("explicit temperature grid must contain at least two points")
            if tuple(sorted(explicit)) != explicit or len(set(explicit)) != len(explicit):
                raise ValueError("explicit temperature grid must be strictly increasing")
            if not math.isclose(explicit[0], minimum, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("explicit temperature grid must include min_c as its first point")
            if not math.isclose(explicit[-1], maximum, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("explicit temperature grid must include max_c as its last point")
            object.__setattr__(self, "explicit_temperatures_c", explicit)
        # Build once during validation so impossible/oversized grids fail early.
        self.sweep_grid_c()

    def sweep_grid_c(self) -> tuple[float, ...]:
        if self.explicit_temperatures_c is not None:
            return self.explicit_temperatures_c
        minimum = _decimal(self.min_c, "min_c")
        maximum = _decimal(self.max_c, "max_c")
        step = _decimal(self.step_c, "step_c")
        span = maximum - minimum
        if span <= 0 or step <= 0:
            raise ValueError("invalid temperature range or step")
        estimated = int(span // step) + 2
        if estimated > 100_000:
            raise ValueError("temperature grid exceeds 100000 points")
        grid: list[Decimal] = []
        current = minimum
        while current <= maximum:
            grid.append(current)
            current += step
        if grid[-1] != maximum:
            grid.append(maximum)
        return tuple(float(value) for value in grid)

    def measurement_grid_c(self) -> tuple[float, ...]:
        """Return sweep temperatures plus an explicit off-grid nominal point."""

        values = {_temperature_key(value): float(value) for value in self.sweep_grid_c()}
        nominal_key = _temperature_key(self.nominal_c)
        values.setdefault(nominal_key, self.nominal_c)
        return tuple(values[key] for key in sorted(values))

    @property
    def nominal_added_to_sweep(self) -> bool:
        nominal_key = _temperature_key(self.nominal_c)
        return nominal_key not in {_temperature_key(value) for value in self.sweep_grid_c()}


@dataclass(frozen=True)
class VoltageReferenceMeasurementConfig:
    reference_output: str
    reference_ground: str = "0"
    fixed_operating_conditions: Mapping[str, Any] = field(default_factory=dict)
    required_device_models: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        output = str(self.reference_output).strip()
        ground = str(self.reference_ground).strip()
        if not output or not ground:
            raise ValueError("reference_output and reference_ground are required")
        if output.casefold() == ground.casefold():
            raise ValueError("reference_output and reference_ground must be different nodes")
        object.__setattr__(self, "reference_output", output)
        object.__setattr__(self, "reference_ground", ground)
        object.__setattr__(
            self, "fixed_operating_conditions", dict(self.fixed_operating_conditions)
        )
        object.__setattr__(
            self, "required_device_models", dict(self.required_device_models)
        )
        object.__setattr__(self, "provenance", dict(self.provenance))


@dataclass(frozen=True)
class VoltageReferencePerformanceSpec:
    target_reference_voltage_v: float | None = None
    max_reference_voltage_relative_error: float | None = None
    max_temperature_coefficient_ppm_per_c: float | None = None

    def __post_init__(self) -> None:
        target = self.target_reference_voltage_v
        if target is not None:
            target = _finite_float(target, "target_reference_voltage_v")
            if target == 0.0:
                raise ValueError("target_reference_voltage_v must be nonzero")
            object.__setattr__(self, "target_reference_voltage_v", target)
        for name in (
            "max_reference_voltage_relative_error",
            "max_temperature_coefficient_ppm_per_c",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            numeric = _finite_float(value, name)
            if numeric < 0.0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, numeric)
        if self.max_reference_voltage_relative_error is not None and target is None:
            raise ValueError(
                "target_reference_voltage_v is required when the relative-error "
                "constraint is configured"
            )

    def target_specs(self) -> dict[str, dict[str, float | str]]:
        specs: dict[str, dict[str, float | str]] = {}
        if self.max_reference_voltage_relative_error is not None:
            specs[REFERENCE_ERROR_METRIC] = {
                "operator": "<=",
                "value": self.max_reference_voltage_relative_error,
            }
        if self.max_temperature_coefficient_ppm_per_c is not None:
            specs[TEMPERATURE_COEFFICIENT_METRIC] = {
                "operator": "<=",
                "value": self.max_temperature_coefficient_ppm_per_c,
            }
        return specs


@dataclass(frozen=True)
class VoltageReferenceMetrics:
    reference_voltage_v: float | None = None
    reference_voltage_relative_error: float | None = None
    temperature_coefficient_ppm_per_c: float | None = None
    reference_voltage_peak_to_peak_v: float | None = None


@dataclass(frozen=True)
class VoltageReferenceMetricCalculation:
    metrics: VoltageReferenceMetrics
    measurement_valid: bool
    diagnostics: Mapping[str, Any]
    failure_reasons: tuple[str, ...] = ()
    unavailable_metric_reasons: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TemperaturePointResult:
    requested_temperature_c: float
    applied_temperature_c: float
    actual_measurement_temperature_c: float | None
    status: str
    vref_v: float | None
    output_voltage_v: float | None
    reference_ground_voltage_v: float | None
    simulator_setup_seconds: float
    operating_point_seconds: float
    extraction_seconds: float
    failure_reason: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class VoltageReferenceEvaluationResult:
    metrics: VoltageReferenceMetrics
    diagnostics: Mapping[str, Any]
    simulation_valid: bool
    measurement_valid: bool
    measurement_status: str
    functional_valid: bool
    performance_constraints_met: bool | None
    meets_spec: bool | None
    temperature_results: tuple[TemperaturePointResult, ...]
    failure_reasons: tuple[str, ...] = ()
    unavailable_metric_reasons: Mapping[str, str] = field(default_factory=dict)
    testbench_metadata: Mapping[str, Any] = field(default_factory=dict)
    runtime: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def to_dict(self, *, include_temperature_results: bool = True) -> dict[str, Any]:
        payload = {
            "metrics": asdict(self.metrics),
            "diagnostics": dict(self.diagnostics),
            "simulation_valid": self.simulation_valid,
            "measurement_valid": self.measurement_valid,
            "measurement_status": self.measurement_status,
            "functional_valid": self.functional_valid,
            "performance_constraints_met": self.performance_constraints_met,
            "meets_spec": self.meets_spec,
            "failure_reasons": list(self.failure_reasons),
            "unavailable_metric_reasons": dict(self.unavailable_metric_reasons),
            "testbench_metadata": dict(self.testbench_metadata),
            "runtime": dict(self.runtime),
            "warnings": list(self.warnings),
        }
        if include_temperature_results:
            payload["temperature_results"] = [
                asdict(result) for result in self.temperature_results
            ]
        return payload


def _coerce_temperature_measurements(
    measurements: Mapping[Any, Any],
) -> tuple[dict[Decimal, float], list[str]]:
    if not isinstance(measurements, Mapping):
        raise TypeError("temperature measurements must be a mapping")
    normalized: dict[Decimal, float] = {}
    invalid: list[str] = []
    for raw_temperature, raw_voltage in measurements.items():
        try:
            key = _temperature_key(raw_temperature)
        except ValueError:
            invalid.append(f"invalid_temperature:{raw_temperature!r}")
            continue
        if key in normalized:
            invalid.append(f"duplicate_temperature:{raw_temperature!r}")
            continue
        try:
            voltage = _finite_float(raw_voltage, "vref_v")
        except ValueError:
            invalid.append(f"nonfinite_vref_at_{float(key):g}C")
            continue
        normalized[key] = voltage
    return normalized, invalid


def calculate_voltage_reference_metrics(
    measurements: Mapping[Any, Any],
    temperature: TemperatureSweepConfig | None = None,
    *,
    target_reference_voltage_v: float | None = None,
    nominal_epsilon_v: float = 1.0e-12,
    provenance: Mapping[str, Any] | None = None,
) -> VoltageReferenceMetricCalculation:
    """Compute the four V1 metrics from explicit temperature/VREF samples."""

    config = temperature or TemperatureSweepConfig()
    epsilon = _finite_float(nominal_epsilon_v, "nominal_epsilon_v")
    if epsilon <= 0.0:
        raise ValueError("nominal_epsilon_v must be positive")
    target: float | None = None
    if target_reference_voltage_v is not None:
        target = _finite_float(target_reference_voltage_v, "target_reference_voltage_v")
        if target == 0.0:
            raise ValueError("target_reference_voltage_v must be nonzero")

    normalized, invalid_inputs = _coerce_temperature_measurements(measurements)
    nominal_key = _temperature_key(config.nominal_c)
    sweep_keys = tuple(_temperature_key(value) for value in config.sweep_grid_c())
    measurement_keys = tuple(_temperature_key(value) for value in config.measurement_grid_c())
    missing_keys = [key for key in measurement_keys if key not in normalized]
    nominal = normalized.get(nominal_key)
    failure_reasons = list(invalid_inputs)
    unavailable: dict[str, str] = {}

    if nominal is None:
        unavailable[REFERENCE_VOLTAGE_METRIC] = "nominal_temperature_measurement_unavailable"
        failure_reasons.append("nominal_temperature_measurement_unavailable")

    relative_error: float | None = None
    if target is None:
        unavailable[REFERENCE_ERROR_METRIC] = "target_reference_voltage_not_configured"
    elif nominal is None:
        unavailable[REFERENCE_ERROR_METRIC] = "nominal_temperature_measurement_unavailable"
    else:
        relative_error = abs(nominal - target) / abs(target)

    complete_sweep = not any(key not in normalized for key in sweep_keys)
    if missing_keys:
        missing_text = ",".join(f"{float(key):g}" for key in missing_keys)
        failure_reasons.append(f"incomplete_temperature_coverage:{missing_text}")
    vpp: float | None = None
    tc: float | None = None
    minimum_voltage: float | None = None
    maximum_voltage: float | None = None
    minimum_temperatures: list[float] = []
    maximum_temperatures: list[float] = []
    if complete_sweep:
        sweep_values = [normalized[key] for key in sweep_keys]
        minimum_voltage = min(sweep_values)
        maximum_voltage = max(sweep_values)
        vpp = maximum_voltage - minimum_voltage
        minimum_temperatures = [
            float(key) for key in sweep_keys if normalized[key] == minimum_voltage
        ]
        maximum_temperatures = [
            float(key) for key in sweep_keys if normalized[key] == maximum_voltage
        ]
    else:
        unavailable[PEAK_TO_PEAK_METRIC] = "incomplete_temperature_coverage"
        unavailable[TEMPERATURE_COEFFICIENT_METRIC] = "incomplete_temperature_coverage"

    span = config.max_c - config.min_c
    if complete_sweep and span <= 0.0:
        unavailable[TEMPERATURE_COEFFICIENT_METRIC] = "invalid_temperature_span"
        failure_reasons.append("invalid_temperature_span")
    elif complete_sweep and nominal is None:
        unavailable[TEMPERATURE_COEFFICIENT_METRIC] = (
            "nominal_temperature_measurement_unavailable"
        )
    elif complete_sweep and abs(nominal) <= epsilon:
        unavailable[TEMPERATURE_COEFFICIENT_METRIC] = "near_zero_nominal_reference_voltage"
        failure_reasons.append("near_zero_nominal_reference_voltage")
    elif complete_sweep:
        tc = vpp / (abs(nominal) * span) * 1.0e6

    metrics = VoltageReferenceMetrics(
        reference_voltage_v=nominal,
        reference_voltage_relative_error=relative_error,
        temperature_coefficient_ppm_per_c=tc,
        reference_voltage_peak_to_peak_v=vpp,
    )
    measurement_valid = bool(
        nominal is not None
        and complete_sweep
        and vpp is not None
        and tc is not None
        and not invalid_inputs
    )
    diagnostics = {
        "configured_sweep_grid_c": list(config.sweep_grid_c()),
        "required_measurement_grid_c": list(config.measurement_grid_c()),
        "received_temperature_grid_c": [float(key) for key in sorted(normalized)],
        "nominal_temperature_c": config.nominal_c,
        "nominal_added_to_sweep": config.nominal_added_to_sweep,
        "temperature_min_c": config.min_c,
        "temperature_max_c": config.max_c,
        "temperature_step_c": config.step_c,
        "temperature_grid_mode": (
            "explicit" if config.explicit_temperatures_c is not None else "range_step"
        ),
        "temperature_span_c": span,
        "complete_temperature_coverage": complete_sweep and nominal is not None,
        "missing_temperatures_c": [float(key) for key in missing_keys],
        "minimum_vref_v": minimum_voltage,
        "minimum_vref_temperatures_c": minimum_temperatures,
        "maximum_vref_v": maximum_voltage,
        "maximum_vref_temperatures_c": maximum_temperatures,
        "tc_method": "range_box",
        "nominal_denominator_epsilon_v": epsilon,
        "provenance": dict(provenance or {}),
    }
    return VoltageReferenceMetricCalculation(
        metrics=metrics,
        measurement_valid=measurement_valid,
        diagnostics=diagnostics,
        failure_reasons=tuple(dict.fromkeys(failure_reasons)),
        unavailable_metric_reasons=unavailable,
    )


def evaluate_voltage_reference_constraints(
    metrics: VoltageReferenceMetrics | Mapping[str, Any],
    target_specs: Mapping[str, Any] | None,
) -> tuple[bool | None, dict[str, bool | None], tuple[str, ...]]:
    """Check only the two approved V1 maximum-threshold constraints."""

    from ActiveLearning.InitializeD0.validation.spec_validator import check_meets_spec

    if target_specs is None or not target_specs:
        return None, {}, ()
    if not isinstance(target_specs, Mapping):
        raise TypeError("target_specs must be a mapping or None")
    metric_values = asdict(metrics) if isinstance(metrics, VoltageReferenceMetrics) else dict(metrics)
    unsupported = sorted(set(target_specs) - set(CONSTRAINT_METRIC_NAMES))
    if unsupported:
        raise ValueError(
            "unsupported Voltage Reference constraint metrics: " + ", ".join(unsupported)
        )
    checks: dict[str, bool | None] = {}
    reasons: list[str] = []
    for name, spec in target_specs.items():
        if not isinstance(spec, Mapping) or spec.get("operator") != "<=":
            raise ValueError(f"Voltage Reference constraint {name!r} must use '<='")
        value = metric_values.get(name)
        if value is None:
            checks[name] = None
            reasons.append(f"{name}:measurement_unavailable")
            continue
        passed = check_meets_spec({name: value}, {name: spec})["meets_spec"]
        checks[name] = passed
        if passed is False:
            reasons.append(f"{name}:threshold_not_met")
    met = all(value is True for value in checks.values())
    return met, checks, tuple(reasons)


def _is_ground_node(node: str) -> bool:
    # Only SPICE node 0 is guaranteed to be the reference.  A circuit can
    # contain ordinary nodes named GND or ground with nonzero potential.
    return node.strip() == "0"


def _node_scalar(analysis: Any, node: str) -> float:
    if _is_ground_node(node):
        return 0.0
    target = node.casefold()
    for key, vector in analysis.nodes.items():
        if str(key).casefold() != target:
            continue
        try:
            value = float(vector[0])
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError(f"node {node!r} is not a scalar voltage") from error
        if not math.isfinite(value):
            raise ValueError(f"node {node!r} voltage is not finite")
        return value
    raise KeyError(node)


class _WarningCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class VoltageReferenceEvaluator:
    """Run one nominal OP plus the configured reusable temperature protocol."""

    def __init__(
        self,
        *,
        name: str,
        candidate_builder: Any,
        measurement: VoltageReferenceMeasurementConfig,
        temperature: TemperatureSweepConfig | None = None,
        performance_spec: VoltageReferencePerformanceSpec | None = None,
        parameter_template: Mapping[str, Any] | None = None,
        nominal_epsilon_v: float = 1.0e-12,
    ) -> None:
        if not callable(getattr(candidate_builder, "build_circuit", None)):
            raise TypeError("candidate_builder must provide build_circuit(params)")
        self.name = str(name).strip() or type(candidate_builder).__name__
        self.candidate_builder = candidate_builder
        self.measurement = measurement
        self.temperature = temperature or TemperatureSweepConfig()
        self.performance_spec = performance_spec or VoltageReferencePerformanceSpec()
        self.parameter_template = parameter_template
        self.nominal_epsilon_v = _finite_float(nominal_epsilon_v, "nominal_epsilon_v")
        if self.nominal_epsilon_v <= 0.0:
            raise ValueError("nominal_epsilon_v must be positive")

    def _failure(
        self,
        reason: str,
        *,
        diagnostics: Mapping[str, Any] | None = None,
        warnings: Sequence[str] = (),
        wall_seconds: float = 0.0,
    ) -> VoltageReferenceEvaluationResult:
        return VoltageReferenceEvaluationResult(
            metrics=VoltageReferenceMetrics(),
            diagnostics=dict(diagnostics or {}),
            simulation_valid=False,
            measurement_valid=False,
            measurement_status="unavailable",
            functional_valid=False,
            performance_constraints_met=False if self.performance_spec.target_specs() else None,
            meets_spec=False if self.performance_spec.target_specs() else None,
            temperature_results=(),
            failure_reasons=(reason,),
            testbench_metadata=self._metadata(),
            runtime={
                "total_wall_seconds": wall_seconds,
                "simulator_invocations_attempted": 0,
                "successful_op_solutions": 0,
                "failed_op_solutions": 0,
            },
            warnings=tuple(dict.fromkeys(str(item) for item in warnings)),
        )

    def _metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "reference_output": self.measurement.reference_output,
            "reference_ground": self.measurement.reference_ground,
            "temperature": asdict(self.temperature),
            "temperature_sweep_grid_c": list(self.temperature.sweep_grid_c()),
            "temperature_measurement_grid_c": list(self.temperature.measurement_grid_c()),
            "nominal_added_to_sweep": self.temperature.nominal_added_to_sweep,
            "performance_spec": asdict(self.performance_spec),
            "fixed_operating_conditions": dict(
                self.measurement.fixed_operating_conditions
            ),
            "required_device_models": dict(self.measurement.required_device_models),
            "provenance": dict(self.measurement.provenance),
            "functional_validation_scope": "v1_common_numerical_and_measurement_checks_only",
        }

    def evaluate(self, params: Mapping[str, Any]) -> VoltageReferenceEvaluationResult:
        started = perf_counter()
        warning_capture = _WarningCapture()
        root_logger = logging.getLogger()
        root_logger.addHandler(warning_capture)
        try:
            parameter_check = check_voltage_reference_parameters(params, self.parameter_template)
            if parameter_check["parameter_valid"] is not True:
                return self._failure(
                    "parameter_invalid",
                    diagnostics={"parameter_violations": list(parameter_check["violations"])},
                    wall_seconds=perf_counter() - started,
                )
            try:
                library = configure_ngspice()
                circuit = self.candidate_builder.build_circuit(params)
            except Exception as error:
                return self._failure(
                    "circuit_setup_failed",
                    diagnostics={"error": f"{type(error).__name__}: {error}"},
                    warnings=warning_capture.messages,
                    wall_seconds=perf_counter() - started,
                )

            point_results: list[TemperaturePointResult] = []
            simulator_invocations = 0
            operating_point_seconds = 0.0
            required_nodes = [self.measurement.reference_output]
            if not _is_ground_node(self.measurement.reference_ground):
                required_nodes.append(self.measurement.reference_ground)
            required_nodes = list(dict.fromkeys(required_nodes))

            for temperature_c in self.temperature.measurement_grid_c():
                setup_started = perf_counter()
                try:
                    simulator = circuit.simulator(
                        temperature=temperature_c,
                        nominal_temperature=self.temperature.nominal_c,
                    )
                    # PySpice save() accepts one iterable.  Explicit node names
                    # prevent the extraction failure observed in the benchmark.
                    simulator.save(required_nodes)
                    setup_seconds = perf_counter() - setup_started
                    op_started = perf_counter()
                    simulator_invocations += 1
                    analysis = simulator.operating_point()
                    op_seconds = perf_counter() - op_started
                    operating_point_seconds += op_seconds
                    extraction_started = perf_counter()
                    output = _node_scalar(analysis, self.measurement.reference_output)
                    ground = _node_scalar(analysis, self.measurement.reference_ground)
                    vref = output - ground
                    if not math.isfinite(vref):
                        raise ValueError("differential VREF is not finite")
                    extraction_seconds = perf_counter() - extraction_started
                    point_results.append(TemperaturePointResult(
                        requested_temperature_c=temperature_c,
                        applied_temperature_c=temperature_c,
                        actual_measurement_temperature_c=None,
                        status="SUCCESS",
                        vref_v=vref,
                        output_voltage_v=output,
                        reference_ground_voltage_v=ground,
                        simulator_setup_seconds=setup_seconds,
                        operating_point_seconds=op_seconds,
                        extraction_seconds=extraction_seconds,
                        warnings=(),
                    ))
                except Exception as error:
                    point_results.append(TemperaturePointResult(
                        requested_temperature_c=temperature_c,
                        applied_temperature_c=temperature_c,
                        actual_measurement_temperature_c=None,
                        status="FAILED",
                        vref_v=None,
                        output_voltage_v=None,
                        reference_ground_voltage_v=None,
                        simulator_setup_seconds=perf_counter() - setup_started,
                        operating_point_seconds=0.0,
                        extraction_seconds=0.0,
                        failure_reason=f"{type(error).__name__}: {error}",
                        warnings=(),
                    ))

            successful = [point for point in point_results if point.status == "SUCCESS"]
            measured = {
                point.requested_temperature_c: point.vref_v for point in successful
            }
            calculation = calculate_voltage_reference_metrics(
                measured,
                self.temperature,
                target_reference_voltage_v=self.performance_spec.target_reference_voltage_v,
                nominal_epsilon_v=self.nominal_epsilon_v,
                provenance=self.measurement.provenance,
            )
            simulation_valid = len(successful) == len(point_results)
            reasons = list(calculation.failure_reasons)
            for point in point_results:
                if point.status != "SUCCESS":
                    reasons.append(
                        f"temperature_{point.requested_temperature_c:g}C_failed:"
                        f"{point.failure_reason}"
                    )
            performance_met, spec_checks, spec_reasons = evaluate_voltage_reference_constraints(
                calculation.metrics,
                self.performance_spec.target_specs(),
            )
            reasons.extend(spec_reasons)
            functional_valid = simulation_valid and calculation.measurement_valid
            meets_spec = (
                functional_valid and performance_met is True
                if self.performance_spec.target_specs() else None
            )
            diagnostics = {
                **dict(calculation.diagnostics),
                "spec_checks": spec_checks,
                "temperature_point_status": {
                    f"{point.requested_temperature_c:g}": point.status
                    for point in point_results
                },
                "actual_temperature_telemetry": (
                    "unavailable; requested temperature is passed explicitly to PySpice/ngspice"
                ),
                "ngspice_library": str(library),
            }
            total_wall = perf_counter() - started
            return VoltageReferenceEvaluationResult(
                metrics=calculation.metrics,
                diagnostics=diagnostics,
                simulation_valid=simulation_valid,
                measurement_valid=calculation.measurement_valid,
                measurement_status=(
                    "valid" if simulation_valid and calculation.measurement_valid else "unavailable"
                ),
                functional_valid=functional_valid,
                performance_constraints_met=performance_met,
                meets_spec=meets_spec,
                temperature_results=tuple(point_results),
                failure_reasons=tuple(dict.fromkeys(reasons)),
                unavailable_metric_reasons=calculation.unavailable_metric_reasons,
                testbench_metadata=self._metadata(),
                runtime={
                    "total_wall_seconds": total_wall,
                    "simulator_operating_point_seconds": operating_point_seconds,
                    "simulator_invocations_attempted": simulator_invocations,
                    "requested_op_solutions": len(point_results),
                    "successful_op_solutions": len(successful),
                    "failed_op_solutions": len(point_results) - len(successful),
                    "external_ngspice_os_processes": 0,
                    "invocation_definition": (
                        "one PySpice simulator.operating_point() call per requested "
                        "measurement temperature"
                    ),
                },
                warnings=tuple(dict.fromkeys(warning_capture.messages)),
            )
        finally:
            root_logger.removeHandler(warning_capture)


__all__ = [
    "CONSTRAINT_METRIC_NAMES",
    "METRIC_NAMES",
    "PEAK_TO_PEAK_METRIC",
    "REFERENCE_ERROR_METRIC",
    "REFERENCE_VOLTAGE_METRIC",
    "TEMPERATURE_COEFFICIENT_METRIC",
    "TemperaturePointResult",
    "TemperatureSweepConfig",
    "VoltageReferenceEvaluationResult",
    "VoltageReferenceEvaluator",
    "VoltageReferenceMeasurementConfig",
    "VoltageReferenceMetricCalculation",
    "VoltageReferenceMetrics",
    "VoltageReferencePerformanceSpec",
    "calculate_voltage_reference_metrics",
    "evaluate_voltage_reference_constraints",
]
