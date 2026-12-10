"""Circuit-type runtime-provider registry for Active Learning onboarding.

A future circuit type is integrated by registering one provider containing its
Stage A/B structural builder, semantic/evaluator/validator factories, template
name, and testbench defaults.  Callers resolve that provider once instead of
adding circuit-type conditionals throughout ``main`` and the runtime models.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping

from .errors import AutoConfigError


@dataclass(frozen=True)
class CircuitTypeRuntimeProvider:
    """One registered circuit type's structural and executable components."""

    circuit_type: str
    semantic_resolver_name: str
    evaluator_name: str
    functional_validator_name: str
    performance_template_name: str
    testbench_defaults: Mapping[str, Any]
    structural_builder_name: str
    evaluator_factory: Callable[[Any, Mapping[str, Any] | None], Any]
    validator_factory: Callable[[Any], Any]
    nominal_smoke_factory: Callable[
        [Any, Mapping[str, Any] | None, Mapping[str, Any] | None],
        dict[str, Any],
    ] | None = None

    def build_config(
        self,
        circuit_id: str,
        *,
        repository_root: str | Path | None = None,
    ) -> Any:
        # The local import keeps the registry independent of the sizeable
        # Stage A/B implementation and prevents onboarding import cycles.
        from . import auto_config

        builder = getattr(auto_config, self.structural_builder_name)
        return builder(
            self.circuit_type,
            circuit_id,
            repository_root=repository_root,
            runtime_provider=self,
        )

    def performance_template_path(self, active_learning_root: Path) -> Path:
        return (
            active_learning_root
            / "circuit_types"
            / self.performance_template_name
            / "performance_template.yaml"
        )

    def create_evaluator(
        self,
        runtime: Any,
        *,
        testbench_overrides: Mapping[str, Any] | None = None,
    ) -> Any:
        return self.evaluator_factory(runtime, testbench_overrides)

    def create_functional_validator(self, runtime: Any) -> Any:
        return self.validator_factory(runtime)

    def evaluate_nominal(
        self,
        runtime: Any,
        *,
        target_specs: Mapping[str, Any] | None = None,
        testbench_overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.nominal_smoke_factory is None:
            raise AutoConfigError(
                f"No normalized nominal smoke path registered for {self.circuit_type!r}"
            )
        return self.nominal_smoke_factory(runtime, target_specs, testbench_overrides)


def _deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _current_mirror_evaluator_factory(
    runtime: Any,
    _testbench_overrides: Mapping[str, Any] | None,
) -> Any:
    from ActiveLearning.InitializeD0.evaluator import evaluate_current_mirror

    return partial(evaluate_current_mirror, adapter=runtime.adapter)


def _current_mirror_validator_factory(runtime: Any) -> Any:
    from ActiveLearning.InitializeD0.validation import (
        check_current_mirror_functionality,
    )

    return partial(check_current_mirror_functionality, adapter=runtime.adapter)


def _opamp_evaluator_factory(
    runtime: Any,
    testbench_overrides: Mapping[str, Any] | None,
) -> Any:
    from ActiveLearning.InitializeD0.evaluator.opamp_evaluator import OpAmpEvaluator

    config = _deep_merge(runtime.testbench_config, testbench_overrides or {})
    load = config["load"]
    ac = config["ac"]
    semantic = replace(
        runtime.semantic_mapping,
        load_definition=replace(
            runtime.semantic_mapping.load_definition,
            preserve_native=bool(load["preserve_native_elements"]),
            capacitance_f=(
                None
                if load.get("capacitance_f") is None
                else float(load["capacitance_f"])
            ),
            resistance_ohm=(
                None
                if load.get("resistance_ohm") is None
                else float(load["resistance_ohm"])
            ),
        ),
    )
    return OpAmpEvaluator(
        name=runtime.circuit_id,
        candidate_builder=runtime.candidate_builder,
        semantic_mapping=semantic,
        temperature_c=float(config.get("temperature_c", 25.0)),
        ac_start_hz=float(ac["start_hz"]),
        ac_stop_hz=float(ac["stop_hz"]),
        points_per_decade=int(ac["points_per_decade"]),
    )


def _opamp_validator_factory(runtime: Any) -> Any:
    from ActiveLearning.InitializeD0.validation.opamp_functional_validator import (
        OpAmpFunctionalValidator,
    )

    return OpAmpFunctionalValidator(
        parameter_template=runtime.param_template,
        semantic_mapping=runtime.semantic_mapping,
    )


def _opamp_nominal_smoke_factory(
    runtime: Any,
    target_specs: Mapping[str, Any] | None,
    testbench_overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    params = {item.name: item.nominal for item in runtime.runtime_parameters}
    evaluator = _opamp_evaluator_factory(runtime, testbench_overrides)
    evaluation = evaluator.evaluate(params)
    validation = _opamp_validator_factory(runtime).validate(
        params,
        evaluation,
        target_specs=target_specs,
    )
    return {
        "params": params,
        "evaluation": evaluation,
        "validation": validation,
    }


def _comparator_evaluator_factory(
    runtime: Any,
    testbench_overrides: Mapping[str, Any] | None,
) -> Any:
    from ActiveLearning.InitializeD0.evaluator.comparator_evaluator import ComparatorEvaluator

    return ComparatorEvaluator(
        name=runtime.circuit_id,
        candidate_builder=runtime.candidate_builder,
        semantic_mapping=runtime.semantic_mapping,
        testbench_config=_deep_merge(runtime.testbench_config, testbench_overrides or {}),
    )


def _comparator_validator_factory(runtime: Any) -> Any:
    from ActiveLearning.InitializeD0.validation.comparator_functional_validator import (
        ComparatorFunctionalValidator,
    )

    return ComparatorFunctionalValidator(parameter_template=runtime.param_template)


def _comparator_nominal_smoke_factory(
    runtime: Any,
    target_specs: Mapping[str, Any] | None,
    testbench_overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    params = {item.name: item.nominal for item in runtime.runtime_parameters}
    evaluation = _comparator_evaluator_factory(runtime, testbench_overrides).evaluate(params)
    validation = _comparator_validator_factory(runtime).validate(
        params, evaluation, target_specs=target_specs,
    )
    return {"params": params, "evaluation": evaluation, "validation": validation}


def _filter_lpf_evaluator_factory(
    runtime: Any,
    testbench_overrides: Mapping[str, Any] | None,
) -> Any:
    from ActiveLearning.InitializeD0.evaluator.filter_lpf_evaluator import FilterLPFEvaluator

    config = _deep_merge(runtime.testbench_config, testbench_overrides or {})
    measurement = config["measurement"]
    performance = config["performance"]
    ac = config["ac"]
    semantic = runtime.semantic_mapping
    return FilterLPFEvaluator(
        name=runtime.circuit_id,
        candidate_builder=runtime.candidate_builder,
        input_source=semantic.input_source,
        input_positive_node=semantic.input_positive_node,
        input_negative_node=semantic.input_negative_node,
        output_positive_node=semantic.output_positive_node,
        output_negative_node=semantic.output_negative_node,
        target_cutoff_frequency_hz=performance["target_cutoff_frequency_hz"],
        passband_measure_frequency_hz=measurement["passband_measure_frequency_hz"],
        stopband_measure_frequency_hz=measurement["stopband_measure_frequency_hz"],
        ac_start_frequency_hz=ac["start_hz"],
        ac_stop_frequency_hz=ac["stop_hz"],
        points_per_decade=ac["points_per_decade"],
        input_ac_magnitude_v=ac["input_magnitude_v"],
        input_ac_phase_deg=ac["input_phase_deg"],
        temperature_c=config["temperature_c"],
    )


def _filter_lpf_validator_factory(runtime: Any) -> Any:
    from ActiveLearning.InitializeD0.validation.filter_lpf_functional_validator import (
        FilterLPFFunctionalValidator,
    )

    return FilterLPFFunctionalValidator(parameter_template=runtime.param_template)


def _filter_lpf_nominal_smoke_factory(
    runtime: Any,
    target_specs: Mapping[str, Any] | None,
    testbench_overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    params = {item.name: item.nominal for item in runtime.runtime_parameters}
    evaluation = _filter_lpf_evaluator_factory(runtime, testbench_overrides).evaluate(params)
    validation = _filter_lpf_validator_factory(runtime).validate(
        params, evaluation, target_specs=target_specs,
    )
    return {"params": params, "evaluation": evaluation, "validation": validation}


def _ldo_evaluator_factory(
    runtime: Any,
    testbench_overrides: Mapping[str, Any] | None,
) -> Any:
    """Construct an LDO evaluator only from an explicit selected experiment."""
    from ActiveLearning.InitializeD0.evaluator.ldo_evaluator import (
        LDOEvaluator, LDOPorts, LDORealSpiceBackend,
    )
    from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_ldo_selection

    config = _deep_merge(runtime.testbench_config, testbench_overrides or {})
    ports = LDOPorts(**config["ports"])
    if testbench_overrides:
        import yaml
        with Path(runtime.performance_template_path).open(encoding="utf-8") as stream:
            template = yaml.safe_load(stream)
        selection = compile_ldo_selection(
            config["performance_requirements"], config["measurement"], template,
        )
    else:
        from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_runtime_ldo_selection
        selection = compile_runtime_ldo_selection(runtime)
    return LDOEvaluator(
        name=runtime.circuit_id,
        backend=LDORealSpiceBackend(
            candidate_builder=runtime.candidate_builder,
            ports=ports, temperature_c=config["measurement"].get("temperature_c", 25.0),
        ),
        ports=ports, plan=selection.plan,
    )


def _ldo_validator_factory(runtime: Any) -> Any:
    from ActiveLearning.InitializeD0.validation.ldo_functional_validator import (
        LDOFunctionalValidator,
    )

    return LDOFunctionalValidator(parameter_template=runtime.param_template)


def _sample_hold_evaluator_factory(runtime: Any, overrides: Mapping[str, Any] | None) -> Any:
    from .sample_hold import SampleHoldEvaluatorAdapter

    if overrides:
        raise AutoConfigError("SampleHold fixture overrides require a new reviewed source closure")
    executor = (runtime.testbench_config.get("_al_executor")
                or runtime.testbench_config.get("_d0_executor"))
    return SampleHoldEvaluatorAdapter(runtime, executor)


def _sample_hold_validator_factory(runtime: Any) -> Any:
    from .sample_hold import SampleHoldFunctionalValidator

    return SampleHoldFunctionalValidator()


def _sc_integrator_evaluator_factory(runtime: Any, overrides: Mapping[str, Any] | None) -> Any:
    from ActiveLearning.InitializeD0.evaluator.sc_integrator_evaluator import (
        SCIntegratorEvaluatorV1,
        load_fixture,
    )

    # Backends own attempt state; copying one would silently reset the physical
    # budget and candidate-directory sequence on a later AL iteration.
    serializable_config = {
        key: value for key, value in runtime.testbench_config.items()
        if key != "_sc_integrator_backend"
    }
    config = _deep_merge(serializable_config, {
        key: value for key, value in (overrides or {}).items()
        if key != "_sc_integrator_backend"
    })
    backend = (
        (overrides or {}).get("_sc_integrator_backend")
        if overrides and "_sc_integrator_backend" in overrides
        else runtime.testbench_config.get("_sc_integrator_backend")
    )
    fixture = load_fixture(config["fixture_path"])
    backend_output = config.get("_sc_integrator_output_directory")
    if backend is not None and backend_output and hasattr(backend, "output_directory"):
        if (Path(backend.output_directory).resolve() != Path(backend_output).resolve()
                or getattr(backend, "max_physical_attempts", None)
                != config.get("_sc_integrator_max_physical_attempts")):
            raise AutoConfigError("SC Integrator backend is bound to a different physical root or budget")
    if backend is None and backend_output:
        from ActiveLearning.InitializeD0.evaluator.sc_integrator_backend import (
            SCIntegratorWindowsNgSpiceBackend,
        )

        backend = SCIntegratorWindowsNgSpiceBackend(
            candidate_builder=runtime.candidate_builder,
            source_netlist_path=Path(runtime.topology_path).with_suffix(".cir"),
            output_directory=backend_output,
            execution_scope="production",
            max_physical_attempts=config.get("_sc_integrator_max_physical_attempts"),
        )
    if backend is None:
        raise AutoConfigError(
            "SC Integrator physical execution requires an explicit reviewed 8+6 backend "
            "or a production output-directory binding"
        )
    if not callable(getattr(backend, "run_case", None)):
        raise AutoConfigError("SC Integrator backend must provide callable run_case")
    evaluator = SCIntegratorEvaluatorV1(
        fixture=fixture, backend=backend,
        mode=str(config.get("mode", "profiling")), k_target=config.get("k_target"),
        parameter_template=runtime.param_template,
        repository_root=Path(runtime.topology_path).resolve().parents[3],
        require_execution_approval=True,
    )
    if not overrides and backend_output and "_sc_integrator_backend" not in runtime.testbench_config:
        runtime.testbench_config["_sc_integrator_backend"] = backend
    return evaluator


def _sc_integrator_validator_factory(runtime: Any) -> Any:
    from ActiveLearning.InitializeD0.validation.sc_integrator_functional_validator import (
        SCIntegratorFunctionalValidator,
    )

    return SCIntegratorFunctionalValidator()


def _sc_amplifier_evaluator_factory(runtime: Any, overrides: Mapping[str, Any] | None) -> Any:
    import math

    from ActiveLearning.InitializeD0.evaluator.sc_amplifier_evaluator import (
        SCAmplifierEvaluatorV1, SCAmplifierMeasurementConfig,
    )

    if overrides:
        raise AutoConfigError("SCAmplifier fixture overrides are not reviewed")
    config = runtime.testbench_config
    backend = config.get("_sc_amplifier_backend")
    if backend is None or not callable(getattr(backend, "run_case", None)):
        raise AutoConfigError("SCAmplifier physical backend is not bound to an approved execution")
    gain_target = config.get("gain_target")
    if (isinstance(gain_target, bool) or not isinstance(gain_target, (int, float))
            or not math.isfinite(gain_target) or gain_target == 0):
        raise AutoConfigError("SCAmplifier signed gain target must be explicitly bound")
    return SCAmplifierEvaluatorV1(
        SCAmplifierMeasurementConfig.from_json(config["measurement_path"]),
        backend, gain_target=gain_target, parameter_template=runtime.param_template,
    )


def _sc_amplifier_validator_factory(runtime: Any) -> Any:
    from ActiveLearning.InitializeD0.validation.sc_amplifier_functional_validator import (
        SCAmplifierFunctionalValidator,
    )

    return SCAmplifierFunctionalValidator()


def _sc_filter_evaluator_factory(runtime: Any, testbench_overrides: Mapping[str, Any] | None) -> Any:
    from ActiveLearning.InitializeD0.evaluator.sc_filter_evaluator import SCFilterEvaluatorV1

    if testbench_overrides:
        raise AutoConfigError("SCFilter fixture overrides are not reviewed")
    backend = runtime.testbench_config.get("_sc_filter_backend")
    if backend is None:
        raise AutoConfigError("SCFilter physical backend/ledger is not bound to an approved execution")
    return SCFilterEvaluatorV1(runtime.testbench_config["sc_filter_measurement_config"], backend)


def _sc_filter_validator_factory(runtime: Any) -> Any:
    from ActiveLearning.InitializeD0.validation.sc_filter_functional_validator import SCFilterFunctionalValidator

    return SCFilterFunctionalValidator()


def _oscillator_evaluator_factory(runtime: Any, overrides: Mapping[str, Any] | None) -> Any:
    from ActiveLearning.InitializeD0.evaluator.oscillator_evaluator import OscillatorEvaluator
    from .oscillator_parameters import OscillatorCandidateSchema

    if overrides:
        raise AutoConfigError("Oscillator V1 fixture overrides are not reviewed")
    schema = runtime.candidate_builder
    if not isinstance(schema, OscillatorCandidateSchema):
        raise AutoConfigError("Oscillator candidate binding is unresolved")
    backend = runtime.testbench_config.get("_oscillator_backend")
    if backend is None or not callable(getattr(backend, "run_transient", None)):
        raise AutoConfigError("Oscillator native physical backend is not explicitly bound")
    if getattr(backend, "schema", schema) is not schema:
        raise AutoConfigError("Oscillator backend/candidate schema mismatch")
    evaluator_cls = OscillatorEvaluator
    if schema.measurement.measurement_window_mode == "fixed_v2":
        from .oscillator_0970_fixed_v2 import Oscillator0970FixedV2Evaluator

        evaluator_cls = Oscillator0970FixedV2Evaluator
    return evaluator_cls(
        schema.measurement, backend, parameter_template=runtime.param_template,
        frequency_target_hz=runtime.testbench_config.get("frequency_target_hz"),
    )


def _oscillator_validator_factory(runtime: Any) -> Any:
    from .oscillator import OscillatorFunctionalValidator

    return OscillatorFunctionalValidator(runtime.candidate_builder.measurement.mode)


def _oscillator_nominal_smoke_factory(runtime: Any, target_specs: Mapping[str, Any] | None,
                                      overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    params = runtime.candidate_builder.nominal_candidate()
    evaluation = _oscillator_evaluator_factory(runtime, overrides).evaluate(params)
    validation = _oscillator_validator_factory(runtime).validate(
        params, evaluation, target_specs=target_specs)
    return {"params": params, "evaluation": evaluation, "validation": validation}


def _pa_evaluator_factory(runtime: Any, overrides: Mapping[str, Any] | None) -> Any:
    from ActiveLearning.InitializeD0.evaluator.pa_evaluator import PAEvaluator

    options = dict(overrides or {})
    policy_keys = {"settling_cycles", "measurement_cycles", "samples_per_cycle"}
    if set(options) - {"backend", "output_root"} - policy_keys:
        raise AutoConfigError("unsupported PA evaluator-only runtime override")
    plan = runtime.candidate_builder
    if set(options) & policy_keys:
        policy = {key: options.pop(key, getattr(plan, key)) for key in policy_keys}
        plan = plan.with_cycle_policy(**policy)
    return PAEvaluator(plan, **options)


def _pa_validator_factory(runtime: Any) -> Any:
    from ActiveLearning.InitializeD0.validation.pa_functional_validator import PAFunctionalValidator

    return PAFunctionalValidator(runtime.candidate_builder)


def _lna_evaluator_factory(runtime: Any, overrides: Mapping[str, Any] | None) -> Any:
    if overrides:
        raise AutoConfigError("LNA frozen physical conditions cannot be overridden")
    from .lna_runtime import LNAProductionEvaluator

    return LNAProductionEvaluator(runtime)


def _lna_validator_factory(runtime: Any) -> Any:
    from .lna_runtime import LNAFunctionalValidator

    return LNAFunctionalValidator(runtime)


def _mixer_evaluator_factory(runtime: Any, overrides: Mapping[str, Any] | None) -> Any:
    from .mixer import MixerProductionEvaluator

    if overrides:
        raise AutoConfigError("Mixer frozen physical fixture cannot be overridden")
    output_root = runtime.testbench_config.get("_mixer_output_root")
    if not output_root:
        raise AutoConfigError("Mixer production physical output root is not bound")
    return MixerProductionEvaluator(runtime.testbench_config, output_root)


def _mixer_validator_factory(runtime: Any) -> Any:
    from .mixer import MixerFunctionalValidator

    return MixerFunctionalValidator(runtime.param_template)


_PROVIDERS = {
    "Mixer": CircuitTypeRuntimeProvider(
        circuit_type="Mixer",
        semantic_resolver_name="reviewed_active_0365_or_passive_0363_mixer_v1",
        evaluator_name="MixerEvaluatorV1",
        functional_validator_name="MixerFunctionalValidator",
        performance_template_name="Mixer",
        testbench_defaults={},
        structural_builder_name="_build_mixer_circuit_config",
        evaluator_factory=_mixer_evaluator_factory,
        validator_factory=_mixer_validator_factory,
    ),
    "CurrentMirror": CircuitTypeRuntimeProvider(
        circuit_type="CurrentMirror",
        semantic_resolver_name="CurrentMirrorAutoConfigSemanticResolver",
        evaluator_name="CurrentMirrorEvaluator",
        functional_validator_name="CurrentMirrorFunctionalValidator",
        performance_template_name="CurrentMirror",
        testbench_defaults={},
        structural_builder_name="_build_current_mirror_circuit_config",
        evaluator_factory=_current_mirror_evaluator_factory,
        validator_factory=_current_mirror_validator_factory,
    ),
    "OpAmp": CircuitTypeRuntimeProvider(
        circuit_type="OpAmp",
        semantic_resolver_name="resolve_opamp_semantics",
        evaluator_name="OpAmpEvaluator",
        functional_validator_name="OpAmpFunctionalValidator",
        performance_template_name="OpAmp",
        testbench_defaults={
            "backend": "Ideal",
            "temperature_c": 25.0,
            "load": {
                "preserve_native_elements": True,
                "capacitance_f": 1.0e-12,
                "resistance_ohm": None,
            },
            "ac": {
                "start_hz": 1.0,
                "stop_hz": 1.0e9,
                "points_per_decade": 40,
            },
            "stabilization": {
                "floating_node_anchor_resistance_ohm": 1.0e12,
                "reference_voltage_v": None,
                "reference_source": None,
            },
        },
        structural_builder_name="_build_opamp_circuit_config",
        evaluator_factory=_opamp_evaluator_factory,
        validator_factory=_opamp_validator_factory,
        nominal_smoke_factory=_opamp_nominal_smoke_factory,
    ),
    "Comparator": CircuitTypeRuntimeProvider(
        circuit_type="Comparator",
        semantic_resolver_name="ComparatorStaticV1Roles",
        evaluator_name="ComparatorEvaluator",
        functional_validator_name="ComparatorFunctionalValidator",
        performance_template_name="Comparator",
        testbench_defaults={
            "temperature_c": 25.0,
            "near_radius_v": 0.1,
            "endpoint_margin_v": 0.05,
            "logic_high_ratio": 0.8,
            "logic_low_ratio": 0.2,
            "switch_output_ratio": 0.5,
            "threshold_sweep_radius_v": 0.2,
            "threshold_step_v": 0.002,
            "threshold_refine_step_v": 0.0001,
            "threshold_refine_guard_v": 0.02,
            "hysteresis_tolerance_v": 0.005,
            "continuation_step_v": 0.01,
            "allow_dc_continuation": True,
            "transient": {
                "enabled": False,
                "step_s": 2.0e-10,
                "delay_s": 2.0e-9,
                "rise_s": 1.0e-10,
                "fall_s": 1.0e-10,
                "pulse_width_s": 1.0e-7,
                "period_s": 3.0e-7,
                "end_s": 2.9e-7,
                "stabilization_time_s": 0.0,
                "observation_window_s": 2.0e-8,
                "start_high": False,
            },
        },
        structural_builder_name="_build_comparator_circuit_config",
        evaluator_factory=_comparator_evaluator_factory,
        validator_factory=_comparator_validator_factory,
        nominal_smoke_factory=_comparator_nominal_smoke_factory,
    ),
    "Filter": CircuitTypeRuntimeProvider(
        circuit_type="Filter",
        semantic_resolver_name="ReviewedFilterLPFPorts",
        evaluator_name="FilterLPFEvaluator",
        functional_validator_name="FilterLPFFunctionalValidator",
        performance_template_name="Filter",
        testbench_defaults={
            "temperature_c": 25.0,
            "ac": {
                "start_hz": 1.0e3,
                "stop_hz": 1.0e9,
                "points_per_decade": 100,
                "input_magnitude_v": 1.0,
                "input_phase_deg": 0.0,
            },
            "performance": {},
            "measurement": {},
        },
        structural_builder_name="_build_filter_lpf_circuit_config",
        evaluator_factory=_filter_lpf_evaluator_factory,
        validator_factory=_filter_lpf_validator_factory,
        nominal_smoke_factory=_filter_lpf_nominal_smoke_factory,
    ),
    "SampleHold": CircuitTypeRuntimeProvider(
        circuit_type="SampleHold",
        semantic_resolver_name="reviewed_sample_hold_mapping",
        evaluator_name="SampleHoldEvaluatorV1",
        functional_validator_name="SampleHoldFunctionalValidator",
        performance_template_name="SampleHold",
        testbench_defaults={},
        structural_builder_name="_build_sample_hold_circuit_config",
        evaluator_factory=_sample_hold_evaluator_factory,
        validator_factory=_sample_hold_validator_factory,
    ),
    "SCIntegrator": CircuitTypeRuntimeProvider(
        circuit_type="SCIntegrator",
        semantic_resolver_name="reviewed_sc_integrator_fixture_v1",
        evaluator_name="SCIntegratorEvaluatorV1",
        functional_validator_name="SCIntegratorFunctionalValidator",
        performance_template_name="SCIntegrator",
        testbench_defaults={},
        structural_builder_name="_build_sc_integrator_circuit_config",
        evaluator_factory=_sc_integrator_evaluator_factory,
        validator_factory=_sc_integrator_validator_factory,
    ),
    "SCAmplifier": CircuitTypeRuntimeProvider(
        circuit_type="SCAmplifier",
        semantic_resolver_name="reviewed_sc_amplifier_0269_fixture",
        evaluator_name="SCAmplifierEvaluatorV1",
        functional_validator_name="SCAmplifierFunctionalValidator",
        performance_template_name="SCAmplifier",
        testbench_defaults={},
        structural_builder_name="_build_sc_amplifier_circuit_config",
        evaluator_factory=_sc_amplifier_evaluator_factory,
        validator_factory=_sc_amplifier_validator_factory,
    ),
    "SCFilter": CircuitTypeRuntimeProvider(
        circuit_type="SCFilter",
        semantic_resolver_name="source_locked_sc_filter_fixture_v1",
        evaluator_name="SCFilterEvaluatorV1",
        functional_validator_name="SCFilterFunctionalValidator",
        performance_template_name="SCFilter",
        testbench_defaults={},
        structural_builder_name="_build_sc_filter_circuit_config",
        evaluator_factory=_sc_filter_evaluator_factory,
        validator_factory=_sc_filter_validator_factory,
    ),
    "LDO": CircuitTypeRuntimeProvider(
        circuit_type="LDO",
        semantic_resolver_name="reviewed_ldo_ports",
        evaluator_name="LDOEvaluator",
        functional_validator_name="LDOFunctionalValidator",
        performance_template_name="LDO",
        testbench_defaults={},
        structural_builder_name="_build_ldo_circuit_config",
        evaluator_factory=_ldo_evaluator_factory,
        validator_factory=_ldo_validator_factory,
    ),
    "Oscillator": CircuitTypeRuntimeProvider(
        circuit_type="Oscillator",
        semantic_resolver_name="reviewed_oscillator_native_v1",
        evaluator_name="OscillatorEvaluator",
        functional_validator_name="OscillatorFunctionalValidator",
        performance_template_name="Oscillator",
        testbench_defaults={},
        structural_builder_name="_build_oscillator_circuit_config",
        evaluator_factory=_oscillator_evaluator_factory,
        validator_factory=_oscillator_validator_factory,
        nominal_smoke_factory=_oscillator_nominal_smoke_factory,
    ),
    "PA": CircuitTypeRuntimeProvider(
        circuit_type="PA",
        semantic_resolver_name="reviewed_pa_fixture_v1",
        evaluator_name="PAEvaluator",
        functional_validator_name="PAFunctionalValidator",
        performance_template_name="PA",
        testbench_defaults={},
        structural_builder_name="_build_pa_circuit_config",
        evaluator_factory=_pa_evaluator_factory,
        validator_factory=_pa_validator_factory,
    ),
    "LNA": CircuitTypeRuntimeProvider(
        circuit_type="LNA",
        semantic_resolver_name="frozen_lna_ideal_stage_v1",
        evaluator_name="LNAEvaluatorV1Isolated",
        functional_validator_name="LNAFunctionalValidator",
        performance_template_name="LNA",
        testbench_defaults={},
        structural_builder_name="_build_lna_circuit_config",
        evaluator_factory=_lna_evaluator_factory,
        validator_factory=_lna_validator_factory,
    ),
}


def resolve_runtime_provider(circuit_type: str) -> CircuitTypeRuntimeProvider:
    try:
        return _PROVIDERS[str(circuit_type)]
    except KeyError as error:
        raise AutoConfigError(
            f"Unsupported AutoConfig circuit type: {circuit_type}"
        ) from error


def registered_circuit_types() -> tuple[str, ...]:
    return tuple(_PROVIDERS)


__all__ = [
    "CircuitTypeRuntimeProvider",
    "registered_circuit_types",
    "resolve_runtime_provider",
]
