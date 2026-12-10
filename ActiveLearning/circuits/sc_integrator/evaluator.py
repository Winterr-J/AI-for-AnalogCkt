"""Reusable V1 evaluator core for fixed-topology switched-capacitor integrators.

The module is simulator-independent.  A native backend supplies the two
waveform cases; all fixture validation, phase-aligned extraction, metrics and
functional classification are shared by every supported topology.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence


METRIC_NAMES = (
    "integration_step_error_v",
    "accumulation_error_v",
    "zero_input_drift_v_per_cycle",
    "step_consistency_v",
    "virtual_ground_error_v",
)
TARGET_DEPENDENT_METRICS = METRIC_NAMES[:2]
TARGET_FREE_METRICS = METRIC_NAMES[2:]
PROTOCOL_INITIALIZATION_CYCLES = 8
PROTOCOL_MEASUREMENT_CYCLES = 6


class SCIntegratorFixtureError(ValueError):
    """The manually reviewable fixture is missing or internally inconsistent."""


class SCIntegratorWaveformError(ValueError):
    """A required transient waveform cannot support the frozen measurements."""


def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise SCIntegratorFixtureError(f"{name} must be numeric") from error
    if not math.isfinite(number):
        raise SCIntegratorFixtureError(f"{name} must be finite")
    return number


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class SCIntegratorFixture:
    schema_version: str
    circuit_id: str
    approval_status: str
    protocol_8p6_approved: bool
    source_provenance: Mapping[str, Any]
    operating_conditions: Mapping[str, Any]
    circuit_semantics: Mapping[str, Any]
    initialization: Mapping[str, Any]
    measurement: Mapping[str, Any]
    models: Mapping[str, Any]
    bounded_smoke: Mapping[str, Any]
    fixture_hash: str
    fixture_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FixturePreflight:
    valid: bool
    mode: str
    checks: Mapping[str, bool]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def require_valid(self) -> None:
        if not self.valid:
            raise SCIntegratorFixtureError("; ".join(self.errors))


@dataclass(frozen=True)
class SCIntegratorStimulusCase:
    case_id: str
    initialization_cycles: int
    measurement_cycles: int
    total_cycles: int
    zero_input_v: float
    delta_v: float
    perturbation_time_s: float | None
    end_time_s: float


@dataclass(frozen=True)
class SCIntegratorTransientResult:
    waveforms: Mapping[str, Sequence[float]] | None
    simulation_valid: bool
    attempted_analyses: int = 1
    completed_analyses: int = 1
    failure_reason: str | None = None
    diagnostics: Mapping[str, Any] | None = None


class SCIntegratorBackend(Protocol):
    """One call performs exactly one logical transient; retry belongs nowhere here."""

    def run_case(
        self,
        params: Mapping[str, float],
        fixture: SCIntegratorFixture,
        stimulus: SCIntegratorStimulusCase,
    ) -> SCIntegratorTransientResult | Mapping[str, Sequence[float]]: ...


@dataclass(frozen=True)
class SCIntegratorEvaluationResult:
    metrics: Mapping[str, float | None]
    metric_status: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    parameter_valid: bool
    simulation_valid: bool
    measurement_valid: bool
    functional_valid: bool
    meets_spec: bool | None
    failure_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fixture_payload(data: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version", "circuit_id", "approval_status", "protocol_8p6_approved",
        "source_provenance", "operating_conditions", "circuit_semantics",
        "initialization", "measurement", "models", "bounded_smoke",
    }
    missing = sorted(required - set(data))
    if missing:
        raise SCIntegratorFixtureError("fixture missing: " + ", ".join(missing))
    return {key: data[key] for key in required}


def load_fixture(path: str | Path) -> SCIntegratorFixture:
    """Load JSON/YAML without upgrading diagnostic evidence to an approval."""

    source = Path(path).resolve(strict=True)
    if source.suffix.casefold() == ".json":
        data = json.loads(source.read_text(encoding="utf-8"))
    else:
        import yaml

        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise SCIntegratorFixtureError("fixture root must be a mapping")
    payload = _fixture_payload(data)
    return SCIntegratorFixture(
        **payload,
        fixture_hash=_sha256(source),
        fixture_path=str(source),
    )


def _require_mapping(parent: Mapping[str, Any], name: str, errors: list[str]) -> Mapping[str, Any]:
    value = parent.get(name)
    if not isinstance(value, Mapping):
        errors.append(f"{name} must be a mapping")
        return {}
    return value


def preflight_fixture(
    fixture: SCIntegratorFixture,
    *,
    mode: str,
    k_target: float | None = None,
    repository_root: str | Path | None = None,
    require_execution_approval: bool = True,
    execution_scope: str = "production",
) -> FixturePreflight:
    """Validate the frozen 8+6 semantic contract before any formal run."""

    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, bool] = {}
    if execution_scope not in {"production", "bounded_nominal_smoke"}:
        errors.append("execution_scope must be production or bounded_nominal_smoke")
    checks["execution_scope_supported"] = execution_scope in {
        "production", "bounded_nominal_smoke",
    }
    if mode not in {"profiling", "d0_al"}:
        errors.append("mode must be profiling or d0_al")
    checks["mode_supported"] = mode in {"profiling", "d0_al"}
    checks["fixture_identity"] = bool(fixture.circuit_id and fixture.schema_version)
    if not checks["fixture_identity"]:
        errors.append("circuit_id and schema_version are required")
    checks["production_execution_approval"] = bool(fixture.protocol_8p6_approved)
    smoke = fixture.bounded_smoke
    checks["bounded_smoke_gate"] = (
        isinstance(smoke, Mapping)
        and smoke.get("status") == "SMOKE_REVIEW_READY"
        and smoke.get("production_approval_unchanged") is True
        and smoke.get("max_nominal_candidates") == 1
        and smoke.get("max_logical_transients") == 2
        and fixture.protocol_8p6_approved is False
    )
    if require_execution_approval:
        if execution_scope == "production" and not fixture.protocol_8p6_approved:
            errors.append("8+6 protocol fixture is not approved for production physical execution")
        elif execution_scope == "bounded_nominal_smoke" and not checks["bounded_smoke_gate"]:
            errors.append("bounded nominal smoke review gate is not satisfied")
    if not fixture.protocol_8p6_approved:
        warnings.append("fixture is not production-approved for Profiling, D0 or AL")

    provenance = fixture.source_provenance
    files = provenance.get("files")
    checks["source_file_manifest"] = isinstance(files, Sequence) and not isinstance(files, (str, bytes)) and bool(files)
    if not checks["source_file_manifest"]:
        errors.append("source_provenance.files must be a non-empty sequence")
    elif repository_root is not None:
        root = Path(repository_root).resolve(strict=True)
        for index, entry in enumerate(files):
            if not isinstance(entry, Mapping) or not entry.get("path") or not entry.get("sha256"):
                errors.append(f"source file entry {index} is incomplete")
                continue
            candidate = (root / str(entry["path"])).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                errors.append(f"source file unavailable: {entry['path']}")
            elif _sha256(candidate) != str(entry["sha256"]).casefold():
                errors.append(f"source file hash mismatch: {entry['path']}")
    checks["models_declared"] = bool(fixture.models) and bool(fixture.models.get("provenance"))
    if not checks["models_declared"]:
        errors.append("model definitions and provenance are required")

    conditions = fixture.operating_conditions
    try:
        period = _finite(conditions.get("clock_period_s"), "clock period")
        cycle_zero = _finite(conditions.get("cycle_zero_s"), "cycle zero")
        low = _finite(conditions.get("clock_low_v"), "clock low")
        high = _finite(conditions.get("clock_high_v"), "clock high")
        delta = _finite(conditions.get("delta_v"), "delta_v")
        zero = _finite(conditions.get("zero_input_v"), "zero input")
        checks["operating_conditions"] = period > 0 and cycle_zero >= 0 and high > low and delta != 0
        if not checks["operating_conditions"]:
            errors.append("clock, zero input or delta_v is invalid")
        biases = conditions.get("external_bias")
        checks["external_bias"] = isinstance(biases, Mapping) and bool(biases) and all(
            math.isfinite(float(value)) for value in biases.values()
        )
        if not checks["external_bias"]:
            errors.append("finite external_bias values are required")
    except (SCIntegratorFixtureError, TypeError, ValueError):
        period, cycle_zero, delta, zero = 0.0, 0.0, 0.0, 0.0
        checks["operating_conditions"] = False
        checks["external_bias"] = False
        errors.append("operating conditions are incomplete or non-finite")

    semantics = fixture.circuit_semantics
    nodes = set(str(item) for item in semantics.get("declared_nodes") or ())
    sources = set(str(item) for item in semantics.get("declared_sources") or ())
    needed_nodes = {
        str(semantics.get("input_node", "")), str(semantics.get("output_node", "")),
        str(semantics.get("virtual_ground_minus_node", "")),
        str(semantics.get("virtual_ground_plus_node", "")),
    }
    needed_sources = {str(semantics.get("input_source", ""))}
    phase_nodes = semantics.get("clock_control_nodes") or {}
    if not isinstance(phase_nodes, Mapping):
        phase_nodes = {}
    needed_nodes.update(str(value) for value in phase_nodes.values())
    checks["semantic_nodes"] = bool(nodes) and "" not in needed_nodes and needed_nodes <= nodes
    checks["semantic_sources"] = bool(sources) and "" not in needed_sources and needed_sources <= sources
    if not checks["semantic_nodes"]:
        errors.append("input/output/virtual-ground/clock nodes must be declared")
    if not checks["semantic_sources"]:
        errors.append("input source must be declared")
    phase_windows = semantics.get("phase_windows_relative_s")
    integration_phase = semantics.get("integration_phase")
    checks["clock_phases"] = isinstance(phase_windows, Mapping) and set(phase_nodes) == set(phase_windows) and integration_phase in phase_windows
    if not checks["clock_phases"]:
        errors.append("clock phases and integration_phase must be explicitly mapped")
        phase_windows = {}
    else:
        normalized = []
        for name, interval in phase_windows.items():
            try:
                start, stop = map(float, interval)
                if not (0 <= start < stop <= period):
                    raise ValueError
                normalized.append((start, stop, str(name)))
            except (TypeError, ValueError):
                errors.append(f"invalid phase interval: {name}")
        normalized.sort()
        if any(left[1] > right[0] for left, right in zip(normalized, normalized[1:])):
            errors.append("clock phases overlap")
        checks["clock_non_overlap"] = not any(
            left[1] > right[0] for left, right in zip(normalized, normalized[1:])
        )

    initialization = fixture.initialization
    checks["fixed_protocol"] = (
        initialization.get("method") in {"natural", "approved_explicit"}
        and initialization.get("cycles") == PROTOCOL_INITIALIZATION_CYCLES
        and fixture.measurement.get("cycles") == PROTOCOL_MEASUREMENT_CYCLES
        and initialization.get("adaptive_warmup") is False
    )
    if not checks["fixed_protocol"]:
        errors.append("V1 requires fixed natural/approved 8 initialization + 6 measurement cycles")
    if initialization.get("method") == "approved_explicit" and not initialization.get("explicit_initial_state_provenance"):
        errors.append("explicit initial state requires provenance")

    measurement = fixture.measurement
    try:
        start, stop = map(float, measurement.get("output_window_relative_s") or ())
        vg_start, vg_stop = map(float, measurement.get("virtual_ground_window_relative_s") or ())
        update_start, update_stop = map(float, semantics.get("input_update_window_relative_s") or ())
        update_at = _finite(semantics.get("perturbation_apply_relative_s"), "perturbation time")
        valid_low, valid_high = map(float, measurement.get("output_valid_range_v") or ())
        detect = _finite(measurement.get("minimum_detectable_step_v"), "detectable step")
        integration_start, integration_stop = map(float, phase_windows[integration_phase])
        checks["measurement_windows"] = (
            integration_start <= start < stop <= integration_stop
            and integration_start <= vg_start < vg_stop <= integration_stop
            and 0 <= update_start <= update_at <= update_stop < integration_start
            and valid_low < valid_high and detect > 0
        )
        if not checks["measurement_windows"]:
            errors.append("input update, output, virtual-ground or valid-output window is invalid")
        max_gap = _finite(measurement.get("maximum_waveform_gap_s"), "maximum waveform gap")
        checks["waveform_resolution"] = 0 < max_gap < min(stop - start, vg_stop - vg_start)
        if not checks["waveform_resolution"]:
            errors.append("maximum waveform gap must resolve both measurement windows")
    except (KeyError, TypeError, ValueError, SCIntegratorFixtureError):
        checks["measurement_windows"] = False
        checks["waveform_resolution"] = False
        errors.append("measurement and stimulus windows are incomplete")

    if mode == "d0_al":
        try:
            checks["k_target"] = math.isfinite(float(k_target))
        except (TypeError, ValueError):
            checks["k_target"] = False
        if not checks["k_target"]:
            errors.append("D0/AL mode requires a finite frozen K_target")
    else:
        checks["k_target"] = k_target is None or math.isfinite(float(k_target))
    checks["target_separation"] = "performance_specs" not in fixture.to_dict()

    return FixturePreflight(not errors, mode, checks, tuple(errors), tuple(warnings))


def build_protocol_cases(fixture: SCIntegratorFixture) -> tuple[SCIntegratorStimulusCase, SCIntegratorStimulusCase]:
    """Return the immutable A/B logical transient plan; no simulator is called."""

    conditions, semantics = fixture.operating_conditions, fixture.circuit_semantics
    period = float(conditions["clock_period_s"])
    cycle_zero = float(conditions["cycle_zero_s"])
    total = PROTOCOL_INITIALIZATION_CYCLES + PROTOCOL_MEASUREMENT_CYCLES
    end_time = cycle_zero + total * period
    update = (cycle_zero + PROTOCOL_INITIALIZATION_CYCLES * period
              + float(semantics["perturbation_apply_relative_s"]))
    common = dict(
        initialization_cycles=PROTOCOL_INITIALIZATION_CYCLES,
        measurement_cycles=PROTOCOL_MEASUREMENT_CYCLES,
        total_cycles=total,
        zero_input_v=float(conditions["zero_input_v"]),
        delta_v=float(conditions["delta_v"]),
        end_time_s=end_time,
    )
    return (
        SCIntegratorStimulusCase("zero_input_baseline", perturbation_time_s=None, **common),
        SCIntegratorStimulusCase("small_signal_perturbation", perturbation_time_s=update, **common),
    )


def _trace(waveforms: Mapping[str, Sequence[float]], requested: str) -> list[float]:
    target = requested.casefold()
    for name, values in waveforms.items():
        if str(name).casefold() == target:
            result = [float(value) for value in values]
            if any(not math.isfinite(value) for value in result):
                raise SCIntegratorWaveformError(f"non-finite trace: {requested}")
            return result
    raise SCIntegratorWaveformError(f"missing trace: {requested}")


def _time_trace(waveforms: Mapping[str, Sequence[float]]) -> list[float]:
    for name in ("time", "time_s"):
        try:
            time = _trace(waveforms, name)
            break
        except SCIntegratorWaveformError:
            continue
    else:
        raise SCIntegratorWaveformError("missing trace: time")
    if len(time) < 3 or any(right <= left for left, right in zip(time, time[1:])):
        raise SCIntegratorWaveformError("time must be finite and strictly increasing")
    return time


def _interpolate(time: Sequence[float], values: Sequence[float], at: float) -> float:
    import bisect

    index = bisect.bisect_left(time, at)
    if index < len(time) and time[index] == at:
        return values[index]
    if index == 0 or index == len(time):
        raise SCIntegratorWaveformError("trace does not cover measurement boundary")
    before, after = time[index - 1], time[index]
    weight = (at - before) / (after - before)
    return values[index - 1] + weight * (values[index] - values[index - 1])


def _window_points(
    time: Sequence[float], values: Sequence[float], start: float, stop: float, max_gap: float,
) -> tuple[list[float], list[float]]:
    if len(values) != len(time) or not start < stop:
        raise SCIntegratorWaveformError("trace length or measurement window is invalid")
    points_t = [start]
    points_v = [_interpolate(time, values, start)]
    for current_t, current_v in zip(time, values):
        if start < current_t < stop:
            points_t.append(current_t)
            points_v.append(current_v)
    points_t.append(stop)
    points_v.append(_interpolate(time, values, stop))
    if any(right - left > max_gap * (1 + 1e-12) for left, right in zip(points_t, points_t[1:])):
        raise SCIntegratorWaveformError("unresolved waveform gap in measurement window")
    return points_t, points_v


def _time_weighted_mean(
    time: Sequence[float], values: Sequence[float], start: float, stop: float, max_gap: float,
) -> float:
    points_t, points_v = _window_points(time, values, start, stop, max_gap)
    integral = sum((right_t - left_t) * (left_v + right_v) / 2
                   for left_t, right_t, left_v, right_v in
                   zip(points_t, points_t[1:], points_v, points_v[1:]))
    return integral / (stop - start)


def _time_weighted_rms_difference(
    time: Sequence[float], minus: Sequence[float], plus: Sequence[float],
    start: float, stop: float, max_gap: float,
) -> float:
    points_t, minus_v = _window_points(time, minus, start, stop, max_gap)
    plus_v = [_interpolate(time, plus, point) for point in points_t]
    integral = 0.0
    for left_t, right_t, left_m, right_m, left_p, right_p in zip(
        points_t, points_t[1:], minus_v, minus_v[1:], plus_v, plus_v[1:]
    ):
        left, right = left_m - left_p, right_m - right_p
        # Exact integral of the square of a linearly interpolated difference.
        integral += (right_t - left_t) * (left * left + left * right + right * right) / 3
    return math.sqrt(max(0.0, integral / (stop - start)))


def _extract_case(fixture: SCIntegratorFixture, waveforms: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    semantics, measurement = fixture.circuit_semantics, fixture.measurement
    conditions = fixture.operating_conditions
    traces = measurement["waveform_traces"]
    time = _time_trace(waveforms)
    output = _trace(waveforms, traces["output"])
    input_values = _trace(waveforms, traces["input"])
    minus = _trace(waveforms, traces["virtual_ground_minus"])
    plus = _trace(waveforms, traces["virtual_ground_plus"])
    clocks = {name: _trace(waveforms, trace) for name, trace in traces["clocks"].items()}
    if any(len(values) != len(time) for values in (output, input_values, minus, plus, *clocks.values())):
        raise SCIntegratorWaveformError("waveform trace lengths differ")
    period, cycle_zero = float(conditions["clock_period_s"]), float(conditions["cycle_zero_s"])
    max_gap = float(measurement["maximum_waveform_gap_s"])
    out_rel = tuple(map(float, measurement["output_window_relative_s"]))
    vg_rel = tuple(map(float, measurement["virtual_ground_window_relative_s"]))
    integration_phase = str(semantics["integration_phase"])
    low, high = float(conditions["clock_low_v"]), float(conditions["clock_high_v"])
    clock_mid = (low + high) / 2
    outputs, input_means, vg_rms = [], [], []
    cycle_indices = [PROTOCOL_INITIALIZATION_CYCLES - 1] + list(range(
        PROTOCOL_INITIALIZATION_CYCLES,
        PROTOCOL_INITIALIZATION_CYCLES + PROTOCOL_MEASUREMENT_CYCLES,
    ))
    for aligned_index, cycle in enumerate(cycle_indices):
        origin = cycle_zero + cycle * period
        out_start, out_stop = origin + out_rel[0], origin + out_rel[1]
        outputs.append(_time_weighted_mean(time, output, out_start, out_stop, max_gap))
        input_means.append(_time_weighted_mean(time, input_values, out_start, out_stop, max_gap))
        for phase, values in clocks.items():
            level = _time_weighted_mean(time, values, out_start, out_stop, max_gap)
            if phase == integration_phase and level <= clock_mid:
                raise SCIntegratorWaveformError("integration-phase clock is inactive in output window")
            if phase != integration_phase and level >= clock_mid:
                raise SCIntegratorWaveformError("non-integration clock is active in output window")
        if aligned_index:
            vg_start, vg_stop = origin + vg_rel[0], origin + vg_rel[1]
            vg_rms.append(_time_weighted_rms_difference(
                time, minus, plus, vg_start, vg_stop, max_gap,
            ))
    return {"output": outputs, "input": input_means, "virtual_ground_rms": vg_rms,
            "cycle_indices": cycle_indices}


def _empty_result(
    fixture: SCIntegratorFixture,
    reason: str,
    *,
    parameter_valid: bool,
    simulation_valid: bool,
    diagnostics: Mapping[str, Any] | None = None,
) -> SCIntegratorEvaluationResult:
    return SCIntegratorEvaluationResult(
        metrics={name: None for name in METRIC_NAMES},
        metric_status={name: "not_evaluated" for name in METRIC_NAMES},
        diagnostics={"fixture_hash": fixture.fixture_hash, "circuit_id": fixture.circuit_id,
                     **dict(diagnostics or {})},
        parameter_valid=parameter_valid,
        simulation_valid=simulation_valid,
        measurement_valid=False,
        functional_valid=False,
        meets_spec=None,
        failure_reasons=(reason,),
    )


def evaluate_waveform_cases(
    fixture: SCIntegratorFixture,
    baseline_waveforms: Mapping[str, Sequence[float]] | None,
    perturbed_waveforms: Mapping[str, Sequence[float]] | None,
    *,
    mode: str,
    k_target: float | None = None,
    parameter_valid: bool = True,
    simulation_valid: bool = True,
    synthetic: bool = False,
    native_simulator_attempts: int | None = None,
    native_simulator_returns: int | None = None,
) -> SCIntegratorEvaluationResult:
    """Evaluate two completed cases without invoking a simulator."""

    preflight = preflight_fixture(
        fixture, mode=mode, k_target=k_target, require_execution_approval=False,
    )
    if not preflight.valid:
        return _empty_result(
            fixture, "fixture_invalid:" + "; ".join(preflight.errors),
            parameter_valid=parameter_valid, simulation_valid=False,
            diagnostics={"fixture_preflight": asdict(preflight)},
        )
    if not parameter_valid:
        return _empty_result(fixture, "parameter_invalid", parameter_valid=False,
                             simulation_valid=False)
    if not simulation_valid or baseline_waveforms is None or perturbed_waveforms is None:
        return _empty_result(fixture, "simulation_invalid:both_cases_required",
                             parameter_valid=True, simulation_valid=False)
    try:
        baseline = _extract_case(fixture, baseline_waveforms)
        perturbed = _extract_case(fixture, perturbed_waveforms)
        zero = float(fixture.operating_conditions["zero_input_v"])
        delta = float(fixture.operating_conditions["delta_v"])
        tolerance = max(abs(delta) * 0.05, 1e-12)
        if any(abs(value - zero) > tolerance for value in baseline["input"]):
            raise SCIntegratorWaveformError("baseline input is not the approved zero-input condition")
        if abs(perturbed["input"][0] - zero) > tolerance:
            raise SCIntegratorWaveformError("perturbed case changed before the final initialization sample")
        expected_input = zero + delta
        if any(abs(value - expected_input) > tolerance for value in perturbed["input"][1:]):
            raise SCIntegratorWaveformError("perturbation is not aligned before the first measurement operation")
    except (SCIntegratorWaveformError, TypeError, ValueError, KeyError, IndexError) as error:
        return _empty_result(
            fixture, f"measurement_invalid:{error}", parameter_valid=True,
            simulation_valid=True,
            diagnostics={"fixture_preflight": asdict(preflight)},
        )

    va = [float(value) for value in baseline["output"]]
    vb = [float(value) for value in perturbed["output"]]
    y = [right - left for left, right in zip(va, vb)]
    dy = [y[index] - y[index - 1] for index in range(1, 7)]
    drift_values = [abs(va[index] - va[index - 1]) for index in range(1, 7)]
    mean_step = sum(dy) / 6
    consistency = math.sqrt(sum((value - mean_step) ** 2 for value in dy) / 6)
    vg_values = [float(value) for value in perturbed["virtual_ground_rms"]]
    metrics: dict[str, float | None] = {
        "integration_step_error_v": None,
        "accumulation_error_v": None,
        "zero_input_drift_v_per_cycle": sum(drift_values) / 6,
        "step_consistency_v": consistency,
        "virtual_ground_error_v": math.sqrt(sum(value * value for value in vg_values) / 6),
    }
    metric_status = {name: "not_evaluated" for name in METRIC_NAMES}
    for name in TARGET_FREE_METRICS:
        metric_status[name] = "measured"
    if k_target is not None:
        target_step = float(k_target) * float(fixture.operating_conditions["delta_v"])
        metrics["integration_step_error_v"] = sum(abs(value - target_step) for value in dy) / 6
        metrics["accumulation_error_v"] = sum(
            abs(y[index] - (y[0] + index * target_step)) for index in range(1, 7)
        ) / 6
        metric_status["integration_step_error_v"] = "measured"
        metric_status["accumulation_error_v"] = "measured"

    low, high = map(float, fixture.measurement["output_valid_range_v"])
    baseline_out = sum(not low <= value <= high for value in va[1:])
    perturbed_out = sum(not low <= value <= high for value in vb[1:])
    clamp_cycles = int(fixture.measurement.get("sustained_clamp_cycle_count", 4))
    clamped = baseline_out >= clamp_cycles or perturbed_out >= clamp_cycles
    detect = float(fixture.measurement["minimum_detectable_step_v"])
    positive = sum(value > detect for value in dy)
    negative = sum(value < -detect for value in dy)
    direction_count = max(positive, negative)
    required_direction = int(fixture.measurement.get("minimum_consistent_step_count", 4))
    accumulation = direction_count >= required_direction
    functional = not clamped and accumulation
    reasons: list[str] = []
    if clamped:
        reasons.append("functional_invalid:sustained_output_clamping")
    if not accumulation:
        reasons.append("functional_invalid:undetectable_or_directionally_inconsistent_accumulation")
    diagnostics = {
        "fixture_hash": fixture.fixture_hash,
        "fixture_path": fixture.fixture_path,
        "fixture_approval_status": fixture.approval_status,
        "fixture_preflight": asdict(preflight),
        "protocol": {"initialization_cycles": 8, "measurement_cycles": 6,
                     "logical_transient_cases": 2, "adaptive_warmup": False,
                     "adaptive_delta_v": False, "adaptive_clock": False},
        "synthetic": bool(synthetic),
        "native_simulator_attempts": native_simulator_attempts,
        "native_simulator_returns": native_simulator_returns,
        "aligned_outputs": {"VA": va, "VB": vb, "Y": y, "dY": dy},
        "virtual_ground_rms_per_cycle_v": vg_values,
        "K_measured": mean_step / float(fixture.operating_conditions["delta_v"]),
        "K_target": None if k_target is None else float(k_target),
        "spec_evaluated": False,
        "functional_checks": {
            "baseline_out_of_range_cycles": baseline_out,
            "perturbed_out_of_range_cycles": perturbed_out,
            "sustained_output_clamping": clamped,
            "detectable_positive_steps": positive,
            "detectable_negative_steps": negative,
            "consistent_direction_step_count": direction_count,
            "multi_cycle_accumulation": accumulation,
        },
        "cycle_indices": baseline["cycle_indices"],
    }
    return SCIntegratorEvaluationResult(
        metrics=metrics,
        metric_status=metric_status,
        diagnostics=diagnostics,
        parameter_valid=True,
        simulation_valid=True,
        measurement_valid=True,
        functional_valid=functional,
        meets_spec=None,
        failure_reasons=tuple(reasons),
    )


class SCIntegratorEvaluatorV1:
    """Execute the two-case V1 contract through one explicitly supplied backend."""

    def __init__(
        self,
        *,
        fixture: SCIntegratorFixture,
        backend: SCIntegratorBackend,
        mode: str,
        k_target: float | None = None,
        parameter_template: Mapping[str, Any] | None = None,
        repository_root: str | Path | None = None,
        require_execution_approval: bool = True,
        execution_scope: str = "production",
    ) -> None:
        self.fixture = fixture
        self.backend = backend
        self.mode = mode
        self.k_target = k_target
        self.parameter_template = parameter_template
        self.execution_scope = execution_scope
        self.preflight = preflight_fixture(
            fixture, mode=mode, k_target=k_target, repository_root=repository_root,
            require_execution_approval=require_execution_approval,
            execution_scope=execution_scope,
        )
        self.preflight.require_valid()

    def _parameter_valid(self, params: Mapping[str, Any]) -> tuple[bool, list[str]]:
        if self.parameter_template is not None:
            from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters

            result = validate_parameters(params, self.parameter_template)
            return bool(result["parameter_valid"]), list(result["violations"])
        if not isinstance(params, Mapping):
            return False, ["params must be a mapping"]
        invalid = [str(name) for name, value in params.items()
                   if type(value) not in (int, float) or not math.isfinite(float(value))]
        return not invalid, [f"non-finite parameter: {name}" for name in invalid]

    @staticmethod
    def _normalize_backend_result(value: Any) -> SCIntegratorTransientResult:
        if isinstance(value, SCIntegratorTransientResult):
            return value
        if isinstance(value, Mapping):
            return SCIntegratorTransientResult(value, True)
        raise TypeError("SCIntegrator backend must return waveforms or SCIntegratorTransientResult")

    def evaluate(self, params: Mapping[str, Any]) -> SCIntegratorEvaluationResult:
        valid, violations = self._parameter_valid(params)
        if not valid:
            return _empty_result(
                self.fixture, "parameter_invalid", parameter_valid=False,
                simulation_valid=False, diagnostics={"parameter_violations": violations},
            )
        baseline_plan, perturbed_plan = build_protocol_cases(self.fixture)
        attempted = completed = 0
        results: list[SCIntegratorTransientResult] = []
        for plan in (baseline_plan, perturbed_plan):
            try:
                raw = self.backend.run_case(params, self.fixture, plan)
                attempted += 1
                result = self._normalize_backend_result(raw)
                completed += int(bool(result.simulation_valid and result.completed_analyses))
                results.append(result)
            except Exception as error:
                attempted += 1
                return _empty_result(
                    self.fixture, f"simulation_invalid:{plan.case_id}:{type(error).__name__}:{error}",
                    parameter_valid=True, simulation_valid=False,
                    diagnostics={"native_simulator_attempts": attempted,
                                 "native_simulator_returns": completed,
                                 "failed_case": plan.case_id},
                )
            if not result.simulation_valid or result.waveforms is None:
                return _empty_result(
                    self.fixture, f"simulation_invalid:{plan.case_id}:{result.failure_reason or 'backend_failure'}",
                    parameter_valid=True, simulation_valid=False,
                    diagnostics={"native_simulator_attempts": attempted,
                                 "native_simulator_returns": completed,
                                 "failed_case": plan.case_id,
                                 "backend_diagnostics": dict(result.diagnostics or {})},
                )
        evaluated = evaluate_waveform_cases(
            self.fixture, results[0].waveforms, results[1].waveforms,
            mode=self.mode, k_target=self.k_target, parameter_valid=True,
            simulation_valid=True, synthetic=False,
            native_simulator_attempts=attempted, native_simulator_returns=completed,
        )
        return replace(
            evaluated,
            diagnostics={
                **dict(evaluated.diagnostics),
                "backend_cases": {
                    plan.case_id: dict(result.diagnostics or {})
                    for plan, result in zip((baseline_plan, perturbed_plan), results)
                },
                "execution_scope": self.execution_scope,
            },
        )


__all__ = [
    "METRIC_NAMES", "PROTOCOL_INITIALIZATION_CYCLES", "PROTOCOL_MEASUREMENT_CYCLES",
    "FixturePreflight", "SCIntegratorBackend", "SCIntegratorEvaluationResult",
    "SCIntegratorEvaluatorV1", "SCIntegratorFixture", "SCIntegratorFixtureError",
    "SCIntegratorStimulusCase", "SCIntegratorTransientResult", "SCIntegratorWaveformError",
    "build_protocol_cases", "evaluate_waveform_cases", "load_fixture", "preflight_fixture",
]
