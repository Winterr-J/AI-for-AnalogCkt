"""Reviewed PA fixtures and their Stage A/B-backed runtime configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Mapping
import yaml

from ActiveLearning.InitializeD0.evaluator.pa_measurement_core import (
    PAMeasurementConfig, PowerSource, ResistiveLoad, VoltageSignal,
)


ROOT = Path(__file__).resolve().parents[2]
_CANARIES = {
    "circuit_0444": "pa0444_canary_v1",
    "circuit_0446": "pa0446_canary_v1",
    "circuit_0454": "pa0454_canary_v1",
    "circuit_0946": "pa0946_canary_v1",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _node(name: str, negative: str | None = None) -> VoltageSignal:
    return VoltageSignal("node__" + name.casefold(),
                         None if negative is None or negative == "0" else "node__" + negative.casefold())


@dataclass(frozen=True)
class PAFixturePlan:
    circuit_id: str
    fixture_path: Path
    fixture_sha256: str
    source_path: Path
    builder_path: Path
    nominal: Mapping[str, Any]
    fixture: Mapping[str, Any]
    provenance: Mapping[str, Any]
    temperature_c: float
    constructor_defaults: Mapping[str, float]
    parameter_bounds: Mapping[str, tuple[float, float]]
    model_name: str
    model_parameters: Mapping[str, Any]
    model_kind: str
    input_sources: Mapping[str, Mapping[str, float]]
    appended_elements: tuple[Mapping[str, Any], ...]
    measurement: PAMeasurementConfig
    step_s: float
    max_step_s: float
    end_s: float
    worker_timeout_s: float
    settling_cycles: int
    measurement_cycles: int
    samples_per_cycle: int

    def with_cycle_policy(self, *, settling_cycles: int = 30,
                          measurement_cycles: int = 20,
                          samples_per_cycle: int = 50) -> PAFixturePlan:
        """Explicit per-circuit TRAN override; the reviewed default is 30+20/50."""
        if (any(type(value) is not int for value in
                (settling_cycles, measurement_cycles, samples_per_cycle))
                or settling_cycles < 0 or measurement_cycles < self.measurement.minimum_cycles
                or samples_per_cycle < 2):
            raise ValueError("invalid bounded PA transient cycle policy")
        period = 1.0 / self.measurement.frequency_hz
        step = period / samples_per_cycle
        return replace(
            self,
            measurement=replace(self.measurement,
                                window_start_s=settling_cycles * period,
                                window_end_s=(settling_cycles + measurement_cycles) * period),
            step_s=step, max_step_s=step,
            end_s=(settling_cycles + measurement_cycles) * period,
            settling_cycles=settling_cycles,
            measurement_cycles=measurement_cycles,
            samples_per_cycle=samples_per_cycle,
        )

    def validate_params(self, params: Mapping[str, Any]) -> list[str]:
        problems: list[str] = []
        if set(params) != set(self.constructor_defaults):
            problems.append("candidate parameter names differ from reviewed PA device arguments")
        for name, value in params.items():
            if name not in self.constructor_defaults:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                problems.append(f"{name} must be positive and finite")
            else:
                lower, upper = self.parameter_bounds[name]
                if not lower <= float(value) <= upper:
                    problems.append(f"{name}={value!r} is outside Stage B range [{lower}, {upper}]")
        return problems

    def nominal_candidate(self) -> dict[str, float]:
        return dict(self.constructor_defaults)

    def build_circuit(self, params: Mapping[str, Any]) -> Any:
        problems = self.validate_params(params)
        if problems:
            raise ValueError("; ".join(problems))
        spec = importlib.util.spec_from_file_location("reviewed_pa_source_" + self.circuit_id, self.builder_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("reviewed PA PySpice builder cannot be loaded")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kwargs: dict[str, Any] = dict(params)
        kwargs["VDD"] = float(self.nominal["vdd_v"])
        if "vb1_v" in self.nominal:
            kwargs["VB1"] = float(self.nominal["vb1_v"])
        for bias in ("VB2", "VB3"):
            key = bias.casefold() + "_v"
            if key in self.nominal:
                kwargs[bias] = float(self.nominal[key])
        for source, data in self.input_sources.items():
            dc = data["dc_v"]
            peak = data["peak_v"]
            frequency = data["frequency_hz"]
            phase = data.get("phase_deg")
            kwargs[source] = (f"DC {dc} SIN({dc} {peak} {frequency})" if phase is None else
                              f"DC {dc} SIN({dc} {peak} {frequency} 0 0 {phase})")
        kwargs[self.model_kind + "_MODEL"] = self.model_name
        circuit = module.build_circuit(**kwargs)
        circuit.model(self.model_name, self.model_kind, **self.model_parameters)
        for item in self.appended_elements:
            if item["kind"] == "C":
                circuit.C(item["name"], item["positive"], item["negative"], item["value"])
            elif item["kind"] == "R":
                circuit.R(item["name"], item["positive"], item["negative"], item["value"])
            else:
                raise ValueError("unrecognized reviewed PA fixture element")
        return circuit


def load_pa_fixture(circuit_id: str, *, repository_root: str | Path | None = None) -> PAFixturePlan:
    """Bind only a reviewed PA fixture; verify the unchanged source assets."""
    if circuit_id not in _CANARIES:
        raise ValueError(f"PA fixture is not approved for {circuit_id}")
    root = Path(repository_root).resolve() if repository_root else ROOT
    fixture_path = root / "ActiveLearning" / "diagnostics" / _CANARIES[circuit_id] / "fixture.json"
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    if raw["circuit_id"] != circuit_id:
        raise ValueError("reviewed PA fixture identity mismatch")
    source = root / "dataset" / circuit_id / "topology" / f"{circuit_id}.cir"
    builder = source.with_suffix(".py")
    ideal = root / "dataset" / circuit_id / "simulation" / "parameter" / "ideal_param.yaml"
    for asset, key in ((source, "source_sha256"), (builder, "builder_sha256"),
                       (ideal, "ideal_parameters_sha256")):
        if _sha256(asset) != raw["frozen_inputs"][key]:
            raise ValueError(f"reviewed PA {key} mismatch")
    n, f = raw["nominal"], raw["fixture"]
    frequency = float(n["drive_frequency_hz"])
    if circuit_id == "circuit_0444":
        defaults = {"L1": n["l1_h"], "L0": n["l0_h"], "W_M0": n["w_m0_m"],
                    "L_M0": n["l_m0_m"], "C1": n["c1_f"], "C0": n["c0_f"], "R0": n["r0_ohm"]}
    elif circuit_id == "circuit_0446":
        defaults = {"L0": n["l0_h"], "W_M1": n["w_m1_m"], "L_M1": n["l_m1_m"],
                    "W_M0": n["w_m0_m"], "L_M0": n["l_m0_m"]}
    elif circuit_id == "circuit_0454":
        defaults = {"L0": n["l0_h"], "L1": n["l1_h"],
                    **{f"W_M{i}": n["mos_width_m"] for i in range(6)},
                    **{f"L_M{i}": n["mos_length_m"] for i in range(6)},
                    **{f"R{i}": n["resistance_ohm"] for i in range(4)},
                    **{f"C{i}": n["capacitance_f"] for i in range(4)}}
    else:
        defaults = {"L0": n["l0_h"], "L1": n["l1_h"], "C0": n["c0_f"], "C1": n["c1_f"]}
    stage_b_path = root / "dataset" / circuit_id / "parameters" / "ideal_design_space.yaml"
    stage_a_path = root / "dataset" / circuit_id / "parameters" / "tunable_parameters.yaml"
    stage_a = yaml.safe_load(stage_a_path.read_text(encoding="utf-8"))
    stage_b = yaml.safe_load(stage_b_path.read_text(encoding="utf-8"))
    if stage_a.get("circuit_id") != circuit_id or stage_b.get("circuit_id") != circuit_id:
        raise ValueError("PA Stage A/B circuit identity mismatch")
    bounds: dict[str, tuple[float, float]] = {}
    for argument, nominal_value in defaults.items():
        if argument.startswith(("W_M", "L_M")):
            field, instance = argument[0], argument[2:]
        else:
            instance, field = argument, argument[0]
        declaration = stage_a["device_parameters"][instance]["tunable_parameters"][field]
        if declaration.get("optimizable") is not True:
            raise ValueError(f"PA {argument} is not a Stage A optimization parameter")
        item = stage_b["device_design_space"][instance]["parameters"][field]
        if item["data_type"] != "continuous":
            raise ValueError(f"PA {argument} is not a continuous Stage B parameter")
        factor = 1e-6 if item["unit"] == "um" else 1.0
        low, high = float(item["minimum"]) * factor, float(item["maximum"]) * factor
        if not low <= float(nominal_value) <= high:
            raise ValueError(f"reviewed PA nominal {argument} is outside Stage B range")
        bounds[argument] = (low, high)
    # The two-source phases and bias contributions come from the reviewed
    # fixtures, not from guessed node-name/power rules.
    if circuit_id == "circuit_0454":
        inputs = {source: {"dc_v": n["vin_common_mode_v"], "peak_v": n["vin_each_peak_v"],
                           "frequency_hz": frequency, "phase_deg": n[key]}
                  for source, key in (("VIN1", "vin1_phase_deg"), ("VIN2", "vin2_phase_deg"))}
        elements = tuple(item for side in ("P", "N") for item in (
            {"kind": "C", "name": "LOAD" + side, "positive": f["output_" + ("positive" if side == "P" else "negative") + "_node"],
             "negative": f["load_" + ("positive" if side == "P" else "negative") + "_node"], "value": f["coupling_capacitance_f"]},
            {"kind": "R", "name": "LOAD" + side, "positive": f["load_" + ("positive" if side == "P" else "negative") + "_node"],
             "negative": "0", "value": f["each_load_resistance_ohm"]}))
        input_signal = _node(f["input_positive_node"], f["input_negative_node"])
        output_signal = _node(f["output_positive_node"], f["output_negative_node"])
        loads = tuple(ResistiveLoad(side, _node(f["load_" + side + "_node"]),
                                    float(f["each_load_resistance_ohm"])) for side in ("positive", "negative"))
        load_mode, io_mode = "two_independent_resistors", "differential"
    else:
        inputs = {"VIN1": {"dc_v": n["vin_dc_v"], "peak_v": n["vin_peak_v"], "frequency_hz": frequency}}
        if circuit_id == "circuit_0946":
            elements = ({"kind": "R", "name": "LOAD", "positive": f["output_node"],
                         "negative": "0", "value": f["load_resistance_ohm"]},)
            observed = f["output_node"]
        else:
            elements = ({"kind": "C", "name": "LOAD", "positive": f["topology_output_node"],
                         "negative": f["load_measurement_node"], "value": f["coupling_capacitance_f"]},
                        {"kind": "R", "name": "LOAD", "positive": f["load_measurement_node"],
                         "negative": "0", "value": f["load_resistance_ohm"]})
            observed = f["load_measurement_node"]
        input_signal = _node(f.get("input_node", f.get("input_source_node", "VIN1")))
        output_signal = _node(observed)
        loads = (ResistiveLoad("load", _node(observed), float(f["load_resistance_ohm"])),)
        load_mode, io_mode = "single_resistor", "single_ended"
    sources = [PowerSource("VVDD", _node("VDD"), "branch__vvdd", "dc_supply")]
    if circuit_id == "circuit_0946":
        sources.extend((PowerSource("VVB1", _node("VB1"), "branch__vvb1", "dc_supply"),
                        PowerSource("VVIN1", _node("VIN1"), "branch__vvin1", "rf_stimulus")))
    else:
        sources.extend(PowerSource(name, _node(name[1:]), "branch__" + name.casefold(), "diagnostic_only")
                       for name in f.get("excluded_bias_sources", ()))
    transient = raw["transient"]
    measurement = PAMeasurementConfig(
        frequency_hz=frequency, window_start_s=float(transient["steady_start_s"]),
        window_end_s=float(transient["end_s"]), input_mode=io_mode,
        input_signal=input_signal, output_mode=io_mode, output_signal=output_signal,
        load_mode=load_mode, loads=loads, power_sources=tuple(sources),
        include_thd=bool(raw.get("thd_diagnostic", {}).get("enabled", False)),
    )
    model = dict(n["model"])
    model_name = model.pop("name")
    kind = "NPN" if circuit_id == "circuit_0946" else "NMOS"
    budget = raw["budget"]
    if budget["op_analyses"] != 1 or budget["transient_analyses"] != 1 or budget["automatic_retries"] != 0:
        raise ValueError("reviewed PA analysis budget mismatch")
    settling_cycles = round(float(transient["steady_start_s"]) * frequency)
    total_cycles = round(float(transient["end_s"]) * frequency)
    samples_per_cycle = round(1.0 / (float(transient["max_step_s"]) * frequency))
    if (not math.isclose(settling_cycles / frequency, float(transient["steady_start_s"]), rel_tol=1e-9)
            or not math.isclose(total_cycles / frequency, float(transient["end_s"]), rel_tol=1e-9)
            or not math.isclose(1.0 / (samples_per_cycle * frequency), float(transient["max_step_s"]), rel_tol=1e-9)
            or not math.isclose(float(transient["step_s"]), float(transient["max_step_s"]), rel_tol=1e-9)):
        raise ValueError("reviewed PA transient is not an integral cycle policy")
    return PAFixturePlan(circuit_id, fixture_path, _sha256(fixture_path), source, builder,
                         n, f, raw["provenance"], float(raw["temperature_c"]), defaults, bounds,
                         model_name, model, kind, inputs, elements, measurement,
                         float(transient["step_s"]), float(transient["max_step_s"]),
                         float(transient["end_s"]), float(budget["worker_timeout_s"]),
                         settling_cycles, total_cycles - settling_cycles, samples_per_cycle)


@dataclass(frozen=True)
class PAReviewedSemanticMapping:
    """Measurement roles are copied from the reviewed fixture, never inferred."""

    fixture_sha256: str
    input_mode: str
    output_mode: str
    load_mode: str
    input_signal: Mapping[str, Any]
    output_signal: Mapping[str, Any]
    loads: tuple[Mapping[str, Any], ...]
    power_sources: tuple[Mapping[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_pa_circuit_config(circuit_type: str, circuit_id: str, *,
                            repository_root: str | Path | None = None,
                            runtime_provider: Any) -> Any:
    """Expose the four reviewed physical PA bindings to standard AutoConfig/D0.

    The approved fixture supplies nominal values and operating conditions;
    Stage A/B supplies parameter identity and admissible ranges. The converted
    builder accepts MOS geometry in metres, so Stage B micrometres are scaled
    once at this boundary.
    """
    from .errors import AutoConfigError
    from .models import ActiveLearningCircuitConfig, RuntimeBinding, RuntimeParameter

    if circuit_type != "PA" or circuit_id not in _CANARIES:
        raise AutoConfigError(f"PA_UNREVIEWED_FIXTURE: {circuit_type}/{circuit_id}")
    root = Path(repository_root).resolve() if repository_root else ROOT
    try:
        plan = load_pa_fixture(circuit_id, repository_root=root)
        stage_a_path = root / "dataset" / circuit_id / "parameters" / "tunable_parameters.yaml"
        stage_b_path = root / "dataset" / circuit_id / "parameters" / "ideal_design_space.yaml"
        ideal_path = root / "dataset" / circuit_id / "simulation" / "parameter" / "ideal_param.yaml"
        stage_a = yaml.safe_load(stage_a_path.read_text(encoding="utf-8"))
        stage_b = yaml.safe_load(stage_b_path.read_text(encoding="utf-8"))
        if stage_a.get("circuit_id") != circuit_id or stage_b.get("circuit_id") != circuit_id:
            raise ValueError("Stage A/B circuit identity mismatch")
        performance = runtime_provider.performance_template_path(root / "ActiveLearning")
        if not performance.is_file():
            raise ValueError("PA performance template missing")
        parameters = []
        runtime_parameters = []
        for argument, nominal in plan.constructor_defaults.items():
            if argument.startswith(("W_M", "L_M")):
                field, instance = argument[0], argument[2:]
            else:
                instance, field = argument, argument[0]
            declaration = stage_a["device_parameters"][instance]["tunable_parameters"][field]
            bounds = stage_b["device_design_space"][instance]["parameters"][field]
            if declaration.get("optimizable") is not True or bounds.get("data_type") != "continuous":
                raise ValueError(f"{argument} is not an optimizable continuous Stage A/B variable")
            source_unit = bounds["unit"]
            conversion = 1e-6 if source_unit == "um" else 1.0
            if source_unit not in {"um", "H", "F", "Ohm"} or declaration["unit"] != source_unit:
                raise ValueError(f"{argument} has an unsupported or inconsistent Stage A/B unit")
            lower, upper = plan.parameter_bounds[argument]
            if (not math.isclose(lower, float(bounds["minimum"]) * conversion, rel_tol=1e-12)
                    or not math.isclose(upper, float(bounds["maximum"]) * conversion, rel_tol=1e-12)):
                raise ValueError(f"{argument} reviewed bounds differ from Stage B")
            unit = "m" if source_unit == "um" else source_unit
            binding = RuntimeBinding(f"{instance}.{field}", instance, field,
                                     argument, instance, "device_instance", True)
            parameters.append({
                "name": argument, "parameter_id": f"{instance}.{field}",
                "device_instance": instance, "parameter_kind": field,
                "nominal_value": float(nominal), "unit": unit,
                "source_unit": source_unit, "source_to_runtime_factor": conversion,
                "variable_type": "continuous", "optimization_eligible": True,
                "admissible_range": {"lower": lower, "upper": upper,
                                     "scale": bounds.get("scale"), "transform": None,
                                     "fixed_sign": None}, "discrete_options": [],
            })
            runtime_parameters.append(RuntimeParameter(
                argument, declaration.get("parameter_category"), float(nominal),
                lower, upper, "continuous", unit, bounds.get("scale"), None, None,
                (binding,),
            ))
        measurement = plan.measurement
        semantics = PAReviewedSemanticMapping(
            plan.fixture_sha256, measurement.input_mode, measurement.output_mode,
            measurement.load_mode, asdict(measurement.input_signal),
            asdict(measurement.output_signal), tuple(asdict(load) for load in measurement.loads),
            tuple(asdict(source) for source in measurement.power_sources),
        )
        parameter_template = {
            "schema_version": "parameter_template_v1",
            "circuit": {"circuit_id": circuit_id, "circuit_type": circuit_type,
                        "simulation_environment": "ideal",
                        "measurement_mode": measurement.output_mode,
                        "drive_frequency_hz": measurement.frequency_hz},
            "parameters": parameters,
            "optimization_space": {"variables": list(plan.constructor_defaults),
                                   "effective_dimension_after_binding": len(parameters)},
            "bindings": [], "constraints": [],
            "provenance": {"stage_a": str(stage_a_path), "stage_b": str(stage_b_path),
                           "reviewed_fixture": str(plan.fixture_path),
                           "fixture_sha256": plan.fixture_sha256},
        }
        testbench = {
            "fixture_path": str(plan.fixture_path), "fixture_sha256": plan.fixture_sha256,
            "measurement": asdict(measurement),
            "transient_cycle_policy": {
                "settling_cycles": plan.settling_cycles,
                "measurement_cycles": plan.measurement_cycles,
                "samples_per_cycle": plan.samples_per_cycle,
            },
            "physical_analyses_per_candidate_max": {"op": 1, "tran": 1},
            "automatic_retries": 0,
            "independent_d0_plan": {"sampling_mode": "v3", "seed": 42,
                                    "n_samples": 20, "n_local": 10, "n_global": 9},
            "target_status": "not_frozen",
        }
        return ActiveLearningCircuitConfig(
            circuit_id=circuit_id, circuit_type=circuit_type,
            topology_path=plan.builder_path, ideal_parameter_path=ideal_path,
            stage_a_rows=tuple(stage_a["device_parameters"].items()),
            stage_b_search_space=stage_b, runtime_parameters=tuple(runtime_parameters),
            param_template=parameter_template, semantic_mapping=semantics,
            adapter=None, candidate_builder=plan, runtime_provider=runtime_provider,
            operating_conditions={"nominal_fixture": str(plan.fixture_path),
                                  "nominal": dict(plan.nominal),
                                  "input_sources": dict(plan.input_sources)},
            testbench_config=testbench, performance_template_path=performance,
            auto_bound=len(parameters), unresolved=(),
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise AutoConfigError(f"PA_REVIEWED_FIXTURE_BINDING_FAILED: {circuit_id}: {error}") from error


@dataclass
class PAReviewedRuntime:
    """Evaluator-only runtime accepted by the existing structured record adapter."""

    circuit_id: str
    circuit_type: str
    candidate_builder: PAFixturePlan
    runtime_provider: Any
    testbench_config: dict[str, Any]

    def create_evaluator(self, *, testbench_overrides: Mapping[str, Any] | None = None) -> Any:
        return self.runtime_provider.create_evaluator(self, testbench_overrides=testbench_overrides)

    def create_functional_validator(self) -> Any:
        return self.runtime_provider.create_functional_validator(self)


def build_reviewed_pa_runtime(circuit_id: str, *, repository_root: str | Path | None = None) -> PAReviewedRuntime:
    """No D0/AL configuration is created; only four reviewed fixtures are accepted."""
    from .runtime_provider import resolve_runtime_provider

    plan = load_pa_fixture(circuit_id, repository_root=repository_root)
    return PAReviewedRuntime(circuit_id, "PA", plan, resolve_runtime_provider("PA"),
                             {"fixture_sha256": plan.fixture_sha256,
                              "auto_config_status": "not_integrated", "d0_status": "not_integrated"})
