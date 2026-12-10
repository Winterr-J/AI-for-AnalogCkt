"""Stage A/B binding for the two reviewed SC Integrator representatives.

The builder exposes inspectable runtimes while keeping physical execution
blocked until the separate 8+6 fixture approval and backend are supplied.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

import yaml

from ActiveLearning.InitializeD0.evaluator.sc_integrator_evaluator import (
    SCIntegratorFixture,
    load_fixture,
    preflight_fixture,
)
from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters

from .errors import AutoConfigError
from .models import ActiveLearningCircuitConfig, RuntimeBinding, RuntimeParameter


_FIXTURES = {
    "circuit_0662": "circuit_0662_production_v1.yaml",
    "circuit_0644": "circuit_0644_production_v1.yaml",
}

_FROZEN_S0 = {
    "circuit_0662": (-0.14, "2299117152eab94d614381808677119d1de023875c5168870a27abd285b116fb"),
    "circuit_0644": (0.14, "0e627d3955aecb6fb82c49b6adb861e923f49dceaf4e4d5ed0de995da2429294"),
}
_S0_SPECS = {
    "integration_step_error_v": {"operator": "<=", "value": 6e-5},
    "accumulation_error_v": {"operator": "<=", "value": 2.1e-4},
}


def historical_vector_overlaps(records: list[Mapping[str, Any]], circuit_id: str) -> list[dict[str, str]]:
    """Report exact vector reuse; never import historical measurements into D0."""
    evidence = Path(__file__).resolve().parents[2] / (
        "ActiveLearning/diagnostics/sc_integrator_target_analysis_v1/target_feasibility_analysis.json")
    historical = json.loads(evidence.read_text(encoding="utf-8"))["historical_candidates"]

    def vector(params: Mapping[str, Any]) -> tuple[tuple[str, float], ...]:
        return tuple(sorted((str(name), float(value)) for name, value in params.items()))

    by_vector = {
        vector(row["params"]): row["qualified_id"]
        for row in historical if row["circuit_id"] == circuit_id
    }
    return [
        {"d0_sample_id": str(row["sample_id"]),
         "historical_qualified_id": by_vector[vector(row["params"])]}
        for row in records if vector(row["params"]) in by_vector
    ]


def validate_sc_integrator_s0(
    config: Mapping[str, Any], circuit_id: str, *, runtime: Any | None = None,
) -> float:
    """Validate the two frozen exploratory trajectory contracts, without execution."""
    from ActiveLearning.InitializeD0.evaluator.sc_integrator_evaluator import (
        METRIC_NAMES, preflight_fixture,
    )

    if circuit_id not in _FROZEN_S0:
        raise AutoConfigError(f"No frozen SCIntegrator S0 for {circuit_id}")
    signed_k, fixture_hash = _FROZEN_S0[circuit_id]
    identity = config.get("circuit_info") or {}
    target = config.get("sc_integrator_target") or {}
    if (config.get("schema_version") != "sc_integrator_s0_d0_al_v1"
            or config.get("configuration_id") != f"sc_integrator_{circuit_id[-4:]}_s0_v1"
            or config.get("benchmark_version") != config.get("configuration_id")
            or config.get("status") != "FROZEN_EXPLORATORY_TARGET"
            or config.get("target_status") != "experimental_selected"
            or config.get("target_frozen") is not True
            or config.get("performance_target_selected") is not True
            or config.get("target_source") != "historical_profiling_feasibility_v1"
            or identity.get("circuit_type") != "SCIntegrator"
            or identity.get("circuit_id") != circuit_id
            or target.get("profile_id") != f"{circuit_id}_K_0.14_trajectory_exploratory"
            or target.get("mode") != "d0_al"
            or target.get("fixture_path") != f"ActiveLearning/circuit_types/SCIntegrator/fixtures/{_FIXTURES[circuit_id]}"
            or target.get("fixture_sha256") != fixture_hash
            or type(target.get("k_target")) not in (int, float)
            or not math.isfinite(target["k_target"])
            or target["k_target"] != signed_k
            or config.get("target_specs") != _S0_SPECS
            or set(target.get("measured_metrics") or ()) != set(METRIC_NAMES)
            or set(target.get("diagnostic_only_metrics") or ())
            != set(METRIC_NAMES) - set(_S0_SPECS)):
        raise AutoConfigError("SCIntegrator frozen signed S0 contract mismatch")
    provenance = config.get("target_provenance") or {}
    if (provenance.get("evidence") != "ActiveLearning/diagnostics/sc_integrator_target_analysis_v1/target_feasibility_analysis.json"
            or provenance.get("generated_config") != "s0_d0_al_v1.yaml"
            or provenance.get("evidence_sha256_lf") != "4a059433b1075b60377c813bc123c41123acf48efcf71e733a15165f82df82dc"
            or provenance.get("historical_profiling_used_for_target_design_only") is not True
            or provenance.get("historical_profiling_imported_into_d0") is not False
            or provenance.get("historical_joint_passes") != 3
            or provenance.get("historical_functional_valid") != 38
            or provenance.get("nominal_pass") is not False):
        raise AutoConfigError("SCIntegrator frozen target provenance mismatch")
    roles = config.get("target_roles") or {}
    if (set(roles) != set(METRIC_NAMES) or any(
            roles[name].get("direction") != "minimize"
            or roles[name].get("unit") != ("V/cycle" if name == "zero_input_drift_v_per_cycle" else "V")
            or roles[name].get("role") != ("hard_constraint" if name in _S0_SPECS else "diagnostic_only")
            for name in METRIC_NAMES)):
        raise AutoConfigError("SCIntegrator S0 metric roles, units or directions mismatch")
    data = config.get("data") or {}
    al = config.get("active_learning") or {}
    limits = config.get("sc_integrator_execution") or {}
    al5 = config.get("al_experiment_id") is not None
    hybrid = config.get("al_experiment_id") == f"sc_integrator_{circuit_id[-4:]}_al5_hybrid_v1"
    al5_v2 = config.get("al_experiment_id") == f"sc_integrator_{circuit_id[-4:]}_al5_v2"
    prompt_v2 = al5_v2 or hybrid
    expected_al_id = f"sc_integrator_{circuit_id[-4:]}_al5_{'hybrid_v1' if hybrid else 'v2' if al5_v2 else 'v1'}"
    expected_iterations = 5 if al5 else 1
    expected_attempts = 2 * expected_iterations
    if (data.get("d0_mode") != "independent"
            or data.get("d0_path_relative_to") != "config"
            or data.get("d0_path") != "d0/sc_integrator_s0_v3_seed42.jsonl"
            or data.get("initialize_if_missing") is not (False if al5 else True)
            or data.get("sampling_mode") != "v3"
            or data.get("seed") != 42
            or data.get("n_samples") != 20
            or data.get("n_local") != 10
            or data.get("n_global") != 9
            or data.get("local_factor") != 1.25
            or data.get("initial_anchor") != {"source": "nominal", "sample_id": "stage_b_nominal"}
            or (al5 and config.get("al_experiment_id") != expected_al_id)
            or type(al.get("max_iterations")) is not int
            or al["max_iterations"] != expected_iterations
            or type(al.get("stop_on_meets_spec")) is not bool
            or al.get("acquisition_mode") != "conservative_feasibility"
            or al.get("prediction_prompt_version") != ("sc_integrator_v2" if prompt_v2 else "v1")
            or limits.get("d0_max_physical_attempts") != 40
            or type(limits.get("al_max_physical_attempts")) is not int
            or limits["al_max_physical_attempts"] != expected_attempts):
        raise AutoConfigError("SCIntegrator D0/AL experiment bounds mismatch")
    if prompt_v2:
        from ActiveLearning.sc_integrator_prompt_v2 import template_hash

        if (identity.get("prompt_version") != "sc_integrator_v2"
                or identity.get("inverse_design_template_sha256") != template_hash("inverse_design")
                or identity.get("performance_prediction_template_sha256") != template_hash("performance_prediction")):
            raise AutoConfigError("SCIntegrator V2 prompt identity or template fingerprint mismatch")
    elif set(identity) != {"circuit_type", "circuit_id"}:
        raise AutoConfigError("SCIntegrator V1 prompt identity mismatch")
    if hybrid:
        from ActiveLearning.sc_integrator_hybrid_expansion import (
            MODE, QUOTAS, VERSION, generator_sha256,
        )

        expansion = config.get("data_expansion") or {}
        if (set(expansion) != {"mode", "strategy_version", "generator_sha256", "quotas"}
                or expansion.get("mode") != MODE
                or expansion.get("strategy_version") != VERSION
                or expansion.get("generator_sha256") != generator_sha256()
                or expansion.get("quotas") != QUOTAS
                or al.get("committee_size") != 5
                or al.get("retrieval_k", 3) != 3):
            raise AutoConfigError("SCIntegrator hybrid expansion identity or quota mismatch")
    elif config.get("data_expansion") is not None:
        raise AutoConfigError("SCIntegrator legacy expansion configuration changed")
    root = Path(__file__).resolve().parents[2]
    evidence_path = root / provenance["evidence"]
    if (not evidence_path.is_file() or hashlib.sha256(
            evidence_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != provenance["evidence_sha256_lf"]):
        raise AutoConfigError("SCIntegrator frozen target evidence fingerprint mismatch")
    output_root = (config.get("output") or {}).get("runs_root")
    expected_output = (root / "ActiveLearning" / "runs"
                       / ("sc_integrator_al5_hybrid_v1" if hybrid else
                          "sc_integrator_al5_v2" if al5_v2 else
                          "sc_integrator_al5_v1" if al5 else "sc_integrator_s0_v1"))
    if (not isinstance(output_root, str)
            or (root / output_root).resolve() != expected_output.resolve()):
        raise AutoConfigError("SCIntegrator AL runs root is not isolated")
    if runtime is not None:
        if (runtime.circuit_type, runtime.circuit_id) != ("SCIntegrator", circuit_id):
            raise AutoConfigError("SCIntegrator runtime and S0 identity mismatch")
        fixture_path = Path(runtime.testbench_config["fixture_path"])
        if (fixture_path.resolve() != (root / target["fixture_path"]).resolve()
                or hashlib.sha256(fixture_path.read_bytes()).hexdigest() != fixture_hash):
            raise AutoConfigError("SCIntegrator production fixture fingerprint mismatch")
        preflight_fixture(
            runtime.semantic_mapping.fixture, mode="d0_al", k_target=signed_k,
            repository_root=root, require_execution_approval=True,
        ).require_valid()
        runtime.testbench_config.update({"mode": "d0_al", "k_target": signed_k})
    return signed_k


@dataclass(frozen=True)
class SCIntegratorSemanticMapping:
    fixture: SCIntegratorFixture

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_id": self.fixture.circuit_id,
            "approval_status": self.fixture.approval_status,
            "protocol_8p6_approved": self.fixture.protocol_8p6_approved,
            **dict(self.fixture.circuit_semantics),
        }


class SCIntegratorCandidateBuilder:
    """Expand optimizer units to the topology constructor's physical units."""

    def __init__(self, template: Mapping[str, Any], fixed: Mapping[str, Any], scales: Mapping[str, float]):
        self.template = dict(template)
        self.fixed = dict(fixed)
        self.scales = dict(scales)

    def expand_candidate(self, params: Mapping[str, Any]) -> dict[str, Any]:
        result = validate_parameters(params, self.template)
        if not result["parameter_valid"]:
            raise ValueError("; ".join(result["violations"]))
        return {
            **self.fixed,
            **{name: float(params[name]) * self.scales[name] for name in self.scales},
        }


def _constructor_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "build_circuit"]
    if len(functions) != 1:
        raise AutoConfigError("SC Integrator converted topology constructor is ambiguous")
    return {item.arg for item in functions[0].args.kwonlyargs}


def _device_polarities(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(M\S+)\s+\([^)]*\)\s+(nmos4|pmos4)\s*$", line.strip())
        if match:
            result[match.group(1)] = match.group(2)
    if not result:
        raise AutoConfigError("SC Integrator source MOS inventory is unavailable")
    return result


def build_sc_integrator_circuit_config(
    circuit_type: str,
    circuit_id: str,
    *,
    repository_root: str | Path | None = None,
    runtime_provider: Any,
) -> ActiveLearningCircuitConfig:
    if circuit_id not in _FIXTURES:
        raise AutoConfigError(f"No reviewed SC Integrator fixture for {circuit_id}")
    root = (Path(repository_root) if repository_root else Path(__file__).resolve().parents[2]).resolve()
    dataset = root / "dataset" / circuit_id
    topology = dataset / "topology" / f"{circuit_id}.py"
    source_netlist = dataset / "topology" / f"{circuit_id}.cir"
    ideal = dataset / "simulation" / "parameter" / "ideal_param.yaml"
    stage_a_path = dataset / "parameters" / "tunable_parameters.yaml"
    stage_b_path = dataset / "parameters" / "ideal_design_space.yaml"
    fixture_path = (root / "ActiveLearning" / "circuit_types" / "SCIntegrator"
                    / "fixtures" / _FIXTURES[circuit_id])
    for path in (topology, source_netlist, ideal, stage_a_path, stage_b_path, fixture_path):
        if not path.is_file():
            raise AutoConfigError(f"SC Integrator required asset missing: {path}")
    fixture = load_fixture(fixture_path)
    structural = preflight_fixture(
        fixture, mode="profiling", repository_root=root,
        require_execution_approval=False,
    )
    if not structural.valid:
        raise AutoConfigError("SC Integrator fixture structural preflight failed: " + "; ".join(structural.errors))
    stage_a = yaml.safe_load(stage_a_path.read_text(encoding="utf-8"))
    stage_b = yaml.safe_load(stage_b_path.read_text(encoding="utf-8"))
    if stage_a.get("circuit_id") != circuit_id or stage_b.get("circuit_id") != circuit_id:
        raise AutoConfigError("SC Integrator Stage A/B identity mismatch")
    constructors = _constructor_names(topology)
    polarities = _device_polarities(source_netlist)
    geometry = fixture.models["nominal_geometry_m"]
    nominals: dict[str, float] = {}
    for instance, polarity in polarities.items():
        nominals[f"W_{instance}"] = float(
            geometry["nmos_width" if polarity == "nmos4" else "pmos_width"]
        )
        nominals[f"L_{instance}"] = float(geometry["mos_length"])
    for role in fixture.circuit_semantics["capacitor_roles"].values():
        nominals[str(role["instance"])] = float(role["nominal_F"])

    fixed: dict[str, Any] = {
        "VDD": float(fixture.operating_conditions["vdd_v"]),
        "VIN1": float(fixture.operating_conditions["zero_input_v"]),
        "VB1": float(fixture.operating_conditions["external_bias"]["VB1"]),
        "VB2": float(fixture.operating_conditions["external_bias"]["VB2"]),
        "VB3": float(fixture.operating_conditions["external_bias"]["VB3"]),
        "IB1": float(fixture.operating_conditions["external_bias"]["IB1_sink_A"]),
        "VCLK1": float(fixture.operating_conditions["clock_low_v"]),
        "VCLK2": float(fixture.operating_conditions["clock_low_v"]),
        "NMOS_MODEL": str(fixture.models["nmos"]["name"]),
        "PMOS_MODEL": str(fixture.models["pmos"]["name"]),
    }
    ranged: list[dict[str, Any]] = []
    runtime_parameters: list[RuntimeParameter] = []
    scales: dict[str, float] = {}
    for instance, fields in stage_a["device_parameters"].items():
        design = (stage_b.get("device_design_space") or {}).get(instance, {}).get("parameters") or {}
        for field, stage_a_item in fields["tunable_parameters"].items():
            if field not in {"W", "L", "C"} or not stage_a_item.get("optimizable"):
                continue
            argument = f"{field}_{instance}" if field in {"W", "L"} else instance
            bounds = design.get(field)
            if argument not in constructors or argument not in nominals or not isinstance(bounds, Mapping):
                continue
            low, high = float(bounds["minimum"]), float(bounds["maximum"])
            scale = 1e-6 if field in {"W", "L"} else 1.0
            nominal = float(nominals[argument]) / scale
            if not (math.isfinite(low) and math.isfinite(high) and low < high and low <= nominal <= high):
                raise AutoConfigError(f"{argument}: frozen diagnostic nominal is outside Stage B")
            scales[argument] = scale
            ranged.append({
                "name": argument, "parameter_id": f"{instance}.{field}",
                "device_instance": instance, "parameter_kind": field,
                "nominal_value": nominal, "unit": bounds.get("unit"),
                "variable_type": "continuous", "optimization_eligible": True,
                "admissible_range": {"lower": low, "upper": high,
                                     "scale": bounds.get("scale"), "transform": None,
                                     "fixed_sign": None},
                "discrete_options": [],
            })
            binding = RuntimeBinding(
                f"{instance}.{field}", instance, field, argument,
                instance, "device_instance", True,
            )
            runtime_parameters.append(RuntimeParameter(
                argument, "device_parameter", nominal, low, high,
                "continuous", bounds.get("unit"), bounds.get("scale"),
                None, None, (binding,),
            ))
    if not runtime_parameters:
        raise AutoConfigError("No physically bound SC Integrator Stage A/B parameters")
    fixed.update({name: value for name, value in nominals.items() if name not in scales})
    if not set(fixed) | set(scales) <= constructors:
        extra = sorted((set(fixed) | set(scales)) - constructors)
        raise AutoConfigError(f"SC Integrator constructor binding mismatch: {extra}")
    template = {
        "schema_version": "parameter_template_v1",
        "circuit": {"circuit_id": circuit_id, "circuit_type": circuit_type,
                    "simulation_environment": "ideal_diagnostic"},
        "parameters": ranged,
        "optimization_space": {"variables": list(scales),
                               "effective_dimension_after_binding": len(scales)},
        "bindings": [], "constraints": [],
        "provenance": {
            "stage_a": str(stage_a_path), "stage_b": str(stage_b_path),
            "fixture": str(fixture_path),
            "diagnostic_nominal_can_differ_from_stage_b_default": True,
            "capacitor_ratio_not_constrained": True,
        },
    }
    performance = runtime_provider.performance_template_path(root / "ActiveLearning")
    if not performance.is_file():
        raise AutoConfigError("SC Integrator performance template missing")
    testbench = {
        "fixture_path": str(fixture_path),
        "fixture_hash": fixture.fixture_hash,
        "fixture_approval_status": fixture.approval_status,
        "protocol_8p6_approved": fixture.protocol_8p6_approved,
        "mode": "profiling",
        "k_target": None,
        "protocol": {"initialization_cycles": 8, "measurement_cycles": 6,
                     "logical_transients_per_candidate": 2},
        "native_backend": "SCIntegratorWindowsNgSpiceBackend_production_v1",
        "native_backend_output_binding_required": True,
    }
    return ActiveLearningCircuitConfig(
        circuit_id=circuit_id, circuit_type=circuit_type,
        topology_path=topology, ideal_parameter_path=ideal,
        stage_a_rows=tuple(stage_a["device_parameters"].items()),
        stage_b_search_space=stage_b,
        runtime_parameters=tuple(runtime_parameters), param_template=template,
        semantic_mapping=SCIntegratorSemanticMapping(fixture), adapter=None,
        candidate_builder=SCIntegratorCandidateBuilder(template, fixed, scales),
        runtime_provider=runtime_provider,
        operating_conditions=dict(fixture.operating_conditions),
        testbench_config=testbench,
        performance_template_path=performance,
        auto_bound=len(runtime_parameters), unresolved=(),
    )


__all__ = [
    "SCIntegratorCandidateBuilder", "SCIntegratorSemanticMapping",
    "build_sc_integrator_circuit_config",
]
