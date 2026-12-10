"""Fail-closed SC Filter runtime adapter for source-reviewed native factories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .errors import AutoConfigError
from .models import ActiveLearningCircuitConfig, RuntimeBinding, RuntimeParameter
from ActiveLearning.InitializeD0.evaluator.sc_filter_factory import (
    ROOT, SCFilterParameterizedFactory, reviewed_measurement_config,
)


@dataclass(frozen=True)
class _SCFilterSemantics:
    circuit_id: str
    filter_type: str
    fixture_path: str

    def to_dict(self) -> dict[str, str]:
        return {"circuit_id": self.circuit_id, "filter_type": self.filter_type,
                "fixture_path": self.fixture_path}


def build_sc_filter_circuit_config(
    circuit_type: str, circuit_id: str, *, repository_root: str | Path | None = None,
    runtime_provider: Any,
) -> ActiveLearningCircuitConfig:
    if circuit_type != "SCFilter":
        raise AutoConfigError("SCFilter runtime requires SCFilter type")
    if repository_root is not None and Path(repository_root).resolve() != ROOT.resolve():
        raise AutoConfigError("SCFilter source-locked factory cannot use another repository root")
    factory = SCFilterParameterizedFactory(circuit_id)
    configuration = reviewed_measurement_config(factory)
    definitions = []
    runtime_parameters = []
    for item in factory.bindings:
        name = item["parameter"]
        low, high = item["bounds_si"]
        unit = "m" if item["physical_field"] in ("W", "L") else (
            "F" if item["physical_field"] == "C" else "ohm")
        definitions.append({"name": name, "parameter_id": f"{item['target_device']}.{item['physical_field']}",
                            "nominal_value": item["nominal_value_si"], "variable_type": "continuous",
                            "unit": unit,
                            "admissible_range": {"lower": low, "upper": high, "scale": "log"}})
        binding = RuntimeBinding(
            f"{item['target_device']}.{item['physical_field']}", item["target_device"],
            item["physical_field"], name, item["target_device"], "device_instance", True,
        )
        runtime_parameters.append(RuntimeParameter(name, "device_parameter",
            item["nominal_value_si"], low, high, "continuous", unit, "log", None, None,
            (binding,)))
    template = {"schema_version": "parameter_template_v1",
        "circuit": {"circuit_type": circuit_type, "circuit_id": circuit_id,
                    "simulation_environment": "ideal_device_parameters_only"},
        "parameters": definitions,
        "optimization_space": {"variables": list(factory.nominal_params),
                               "effective_dimension_after_binding": len(factory.nominal_params)},
        "bindings": [], "constraints": [],
        "provenance": {"stage_b": str(factory.space_path), "fixture": str(factory.fixture_path),
                       "topology": str(factory.topology_path)}}
    performance = runtime_provider.performance_template_path(ROOT / "ActiveLearning")
    if not performance.is_file():
        raise AutoConfigError("SCFilter performance template missing")
    return ActiveLearningCircuitConfig(
        circuit_id=circuit_id, circuit_type=circuit_type, topology_path=factory.topology_path,
        ideal_parameter_path=factory.ideal_path, stage_a_rows=(),
        stage_b_search_space=yaml.safe_load(factory.space_path.read_text(encoding="utf-8")),
        runtime_parameters=tuple(runtime_parameters), param_template=template,
        semantic_mapping=_SCFilterSemantics(circuit_id, configuration["filter_type"], str(factory.fixture_path)),
        adapter=None, candidate_builder=None, runtime_provider=runtime_provider,
        operating_conditions={"vdd_v": factory.fixture["vdd_v"], "clock": factory.fixture["clock"]},
        testbench_config={"sc_filter_measurement_config": configuration,
                          "_sc_filter_backend": None,
                          "native_backend_binding_required": True},
        performance_template_path=performance, auto_bound=len(runtime_parameters), unresolved=(),
        configuration_id=f"{circuit_id}_sc_filter_native_canary_v1",
    )
