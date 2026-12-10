"""Offline-only, fail-closed preparation for the corrected 2381 parameter domain.

This module has no simulator, D0, AL or provider execution path. The current
domain has no approved optimization windows, so only its nominal vector can be
expanded. Future approval must be represented by a separately reviewed artifact.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

import yaml

from ActiveLearning.diagnostics.ldo_2381_corrected_topology import parse_deck
from ActiveLearning.diagnostics.ldo_2381_namespace_audit import parse_generated_python
from ActiveLearning.onboarding.auto_config import _load_topology_factory, resolve_nominal_values
from param_extraction.stage_a import parse_pyspice_file, resolve_bindings, validate_candidates
from param_extraction.stage_a.integration.pipeline import build_stage_a_output_rows
from param_extraction.stage_b import construct_admissible_search_space
from param_extraction.stage_b.core import CircuitContext, OperatingContext, TechnologyContext
from param_extraction.stage_b.providers import IdealRangeProvider


ROOT = Path(__file__).resolve().parents[2]
DOMAIN_PATH = ROOT / "ActiveLearning/diagnostics/plans/ldo_2381_parameter_domain_v1.yaml"
CORRECTED_CIR = ROOT / "ActiveLearning/diagnostics/artifacts/ldo_2381_namespace_corrected_v1/corrected_circuit.cir"
CORRECTED_PY = ROOT / "ActiveLearning/diagnostics/artifacts/ldo_2381_namespace_corrected_v1/corrected_circuit.py"
IDEAL = ROOT / "dataset/circuit_2381/simulation/parameter/ideal_param.yaml"
S0_DRAFT = ROOT / "ActiveLearning/diagnostics/plans/ldo_2381_engineering_s0_draft_v1.yaml"
EXPECTED = {
    CORRECTED_CIR: "156b914e5c086abbd207b0b956ffb0323211f8ba36beb05f9e4c8f4571270f57",
    CORRECTED_PY: "c04c810b68e0260418a80d4fd5308d16e32c41817b88edc7cd9e1cb48538f424",
    IDEAL: "6818fcdce28f211114f548bb6eb7191afaa81fb261ae705b8b44931551a6b2b1",
    S0_DRAFT: "4d3569e98890e836ed2147b70f8db6c392701ab8c1b44058672137092a4d2039",
}
VARIANT = "engineering_reconstructed_topology"
SELECTED = {"W_M1": ("M1_dup3.W", "M1", 2e-5),
            "W_M3": ("M3_dup3.W", "M3", 2e-5),
            "W_M4": ("M4_dup2.W", "M4", 1e-5)}
FIXED_SOURCES = {"VDD": 2.8, "VREF1": 1.2, "VB1": 0.6, "VB2": 2.0,
                 "VB3": 1.65, "VB4": 1.65, "VB5": 1.65, "VB6": 1.65}


def _sha(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or linked immutable source: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_base(*, topology_variant: str, topology_path: str | Path | None = None) -> dict[str, Any]:
    if topology_variant != VARIANT:
        raise ValueError("explicit corrected topology variant is required")
    if topology_path is not None and Path(topology_path).resolve() != CORRECTED_PY.resolve():
        raise ValueError("defective or alternate topology path is prohibited")
    for path, expected in EXPECTED.items():
        if _sha(path) != expected:
            raise ValueError(f"immutable source or review draft hash mismatch: {path}")
    deck, values = parse_deck(CORRECTED_CIR.read_text(encoding="utf-8"))
    builder = parse_generated_python(CORRECTED_PY.read_text(encoding="utf-8"))
    if deck != builder or len(deck) != 31 or len(values["mos"]) != 27:
        raise ValueError("corrected deck/builder device graph or inventory mismatch")
    by_name = {device.name: device for device in deck}
    if (by_name["MM12"].nodes[0] != "AMP1__net12"
            or by_name["MM0"].nodes[0] != "AMP1__net12"
            or by_name["M1"].nodes[1] != "net12"
            or by_name["M0"].nodes[0] != "net12"
            or by_name["M2"].nodes[0] != "net12"
            or by_name["R0"].nodes != ("VOUT1", "net20")
            or by_name["R1"].nodes != ("net20", "VSS")
            or values["passives"]["R0"] != 10000
            or values["passives"]["R1"] != 10000):
        raise ValueError("corrected private node or fixed feedback identity changed")
    expected_sources = {f"V{name}": (name, "0", Decimal(str(value)))
                        for name, value in FIXED_SOURCES.items()}
    for name, (node, ground, value) in expected_sources.items():
        observed = values["sources"].get(name)
        if observed is None or observed != (node, ground, value):
            raise ValueError("fixed source identity changed")
    return {"topology_variant": VARIANT, "device_count": len(deck), "mos_count": len(values["mos"]),
            "topology_graph_sha256": hashlib.sha256(json.dumps(
                [(device.name, device.kind, device.nodes) for device in deck],
                separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()}


def load_domain(*, topology_variant: str, topology_path: str | Path | None = None,
                domain_path: str | Path = DOMAIN_PATH) -> dict[str, Any]:
    verify_base(topology_variant=topology_variant, topology_path=topology_path)
    path = Path(domain_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("domain artifact missing or linked")
    domain = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(domain, dict) or domain.get("schema_version") != "ldo_2381_parameter_domain_v1":
        raise ValueError("invalid domain schema")
    identity = domain.get("identity") or {}
    if (identity.get("circuit_type"), identity.get("circuit_id"), identity.get("topology_variant")) != ("LDO", "circuit_2381", VARIANT):
        raise ValueError("domain circuit/variant identity mismatch")
    for path, key in ((CORRECTED_CIR, "corrected_cir"), (CORRECTED_PY, "corrected_py"),
                      (IDEAL, "ideal_parameters")):
        if identity.get(key) != path.relative_to(ROOT).as_posix() or identity.get(key + "_sha256") != EXPECTED[path]:
            raise ValueError("domain source identity mismatch")
    if (identity.get("defective_original_allowed") is not False
            or domain.get("execution_authorized") is not False
            or domain.get("status") != "PARTIALLY_QUALIFIED_OPTIMIZATION_WINDOWS_PENDING_REVIEW"):
        raise ValueError("domain approval boundary changed")
    fixed = domain.get("fixed_context") or {}
    if (fixed.get("nominal_source_voltages_v") != FIXED_SOURCES
            or fixed.get("temperature_c") != 25.0
            or fixed.get("feedback_resistors_ohm") != {"R0": 10000.0, "R1": 10000.0}
            or fixed.get("device_models") != ["NMOS_IDEAL", "PMOS_IDEAL"]
            or fixed.get("evaluator_controls_only") != ["VDD", "external_load_a"]):
        raise ValueError("fixed conditions differ")
    variables = domain.get("selected_variables") or []
    if len(variables) != len(SELECTED) or {v.get("variable_id") for v in variables} != set(SELECTED):
        raise ValueError("selected optimization variable identity differs")
    for item in variables:
        name = item["variable_id"]
        target, device, nominal = SELECTED[name]
        if (item.get("stage_a_parameter_id") != target or item.get("binding_argument") != name
                or item.get("affected_device_instances") != [device]
                or item.get("affected_device_parameters") != [f"{device}.W"]
                or item.get("nominal_value") != nominal or item.get("unit") != "m"
                or item.get("admissible_bounds") != [1e-8, 1e-4]
                or item.get("admissible_provider") != "ideal_v1"
                or item.get("optimization_bounds") is not None
                or item.get("transformation_rule") != "direct_absolute_SI_width"
                or item.get("coupling_constraints") != []):
            raise ValueError(f"unreviewed variable binding/range change: {name}")
    gate = domain.get("qualification_gate") or {}
    if not (gate.get("local_optimization_windows_approved") is False
            and gate.get("non_nominal_candidate_generation_allowed") is False
            and gate.get("scout_execution_approved") is False):
        raise ValueError("unapproved candidate or scout gate changed")
    return domain


def stage_ab_snapshot() -> tuple[Any, Any, list[Any], Any, dict[str, float]]:
    verify_base(topology_variant=VARIANT)
    ir = resolve_bindings(parse_pyspice_file(CORRECTED_PY, circuit_id="circuit_2381", circuit_type="LDO"))
    rows = list(build_stage_a_output_rows(ir, validity=validate_candidates(ir)))
    factory = _load_topology_factory(CORRECTED_PY, "circuit_2381")
    nominals = resolve_nominal_values(rows, IDEAL, circuit_id="circuit_2381", circuit_type="LDO",
                                      circuit_ir=ir, topology_factory=factory)
    space = construct_admissible_search_space(
        rows, circuit_ir=ir, circuit_context=CircuitContext("circuit_2381", "LDO", nominal_values=nominals),
        operating_context=OperatingContext(vdd=2.8, vss=0.0, temperature=25.0, values=FIXED_SOURCES),
        technology_context=TechnologyContext("ideal"), range_provider=IdealRangeProvider())
    if len(rows) != 134 or sum(row.optimization_eligible for row in rows) != 62:
        raise ValueError("corrected Stage A inventory differs")
    if space.status.value != "VALID" or len(space.variables) != 62 or space.unresolved_targets or space.diagnostics:
        raise ValueError("corrected Stage B result differs")
    by_argument = {v.variable_id: v for v in space.variables}
    by_target = {row.parameter_id: row for row in rows}
    for name, (target, device, expected_nominal) in SELECTED.items():
        row, variable = by_target[target], by_argument[name]
        if (row.device_id != target.split(".")[0] or row.parameter_name != name
                or row.binding_status != "BOUND" or not row.optimization_eligible
                or variable.members != (target,) or variable.unit != "m"
                or variable.domain_type.value != "continuous"
                or variable.range_status.value != "VALID" or variable.range.lower != 1e-8
                or variable.range.upper != 1e-4 or variable.range.scale != "log"
                or variable.constraints or variable.dependent_targets
                or not 1e-8 < expected_nominal < 1e-4
                or not math.isclose(variable.nominal_value, expected_nominal, rel_tol=1e-12)):
            raise ValueError(f"uncertain corrected binding/range for {name}")
        source = ir.target(target).source_expression
        if source.expression_type != "symbol" or source.direct_symbol != name:
            raise ValueError(f"non-direct corrected builder binding for {name}")
    return ir, factory, rows, space, nominals


def classification_table() -> list[dict[str, Any]]:
    """Machine-readable 134-row table; no files are written."""
    ir, _factory, rows, space, nominals = stage_ab_snapshot()
    by_target = {member: variable for variable in space.variables for member in variable.members}
    selected_targets = {item[0] for item in SELECTED.values()}
    table = []
    for row in rows:
        target = ir.target(row.parameter_id)
        variable = by_target.get(row.parameter_id)
        if row.parameter_id in selected_targets:
            decision, reason = "OPTIMIZATION_CANDIDATE_PENDING_WINDOW", "direct corrected parent-FVF width; local window not approved"
        elif row.parameter_name in FIXED_SOURCES or row.parameter_id in FIXED_SOURCES:
            decision, reason = "FIXED_EXTERNAL_CONDITION", "frozen source; evaluator-only VIN stimuli do not enter x"
        elif row.parameter_name in {"R0", "R1"}:
            decision, reason = "FIXED_TOPOLOGY_PARAMETER", "preserve 1:1 feedback-divider ratio"
        elif row.binding_status != "BOUND":
            decision, reason = "UNSUPPORTED_OR_UNRESOLVED", "Stage A target is not bound to a builder argument"
        elif row.review_status == "NEEDS_REVIEW":
            decision, reason = "REQUIRES_MANUAL_REVIEW", "Stage A requires review; excluded from V1"
        else:
            decision, reason = "FIXED_TOPOLOGY_PARAMETER", "outside deliberately narrow first domain"
        table.append({
            "parameter_id": row.parameter_id, "device": row.device_id,
            "device_type": row.device_type, "parameter": row.parameter_name,
            "parameter_kind": row.parameter_kind, "nominal_si": nominals.get(row.parameter_id),
            "unit": variable.unit if variable else None, "semantic_category": row.semantic_category,
            "stage_a": {"binding_status": row.binding_status, "optimization_eligible": row.optimization_eligible,
                        "review_status": row.review_status},
            "stage_b_admissible": ({"lower": variable.range.lower, "upper": variable.range.upper,
                                    "scale": variable.range.scale, "status": variable.range_status.value}
                                   if variable else None),
            "optimization_range": None, "engineering_decision": decision,
            "decision_reason": reason,
            "binding_source": {"source_kind": row.source_kind, "expression": target.source_expression.source_text,
                               "root_argument": target.binding.binding_root_argument if target.binding else None},
        })
    return table


def validate_vector(vector: Mapping[str, Any], *, topology_variant: str,
                    domain_path: str | Path = DOMAIN_PATH) -> dict[str, float]:
    """Reject non-nominal vectors until independently approved local windows exist."""
    load_domain(topology_variant=topology_variant, domain_path=domain_path)
    if not isinstance(vector, Mapping) or set(vector) != set(SELECTED):
        raise ValueError("vector must contain exactly the three selected independent arguments")
    result = {}
    for name, (_target, _device, nominal) in SELECTED.items():
        value = vector[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("nonfinite or nonnumeric candidate width")
        value = float(value)
        if not 1e-8 <= value <= 1e-4:
            raise ValueError("candidate width outside Stage B admissible interval")
        if value != nominal:
            raise ValueError("non-nominal candidate blocked: optimization windows need review")
        result[name] = value
    return result


def prepared_nominal_assignment(*, topology_variant: str,
                                domain_path: str | Path = DOMAIN_PATH) -> dict[str, Any]:
    """Full, serializable builder argument map; never constructs/runs a simulator."""
    vector = validate_vector({name: item[2] for name, item in SELECTED.items()},
                             topology_variant=topology_variant, domain_path=domain_path)
    _ir, factory, _rows, _space, nominals = stage_ab_snapshot()
    from ActiveLearning.onboarding.auto_config import _model_definitions, _topology_arguments

    ideal = yaml.safe_load(IDEAL.read_text(encoding="utf-8"))
    all_args, _fixed = _topology_arguments(
        factory, optimization_nominals=vector, all_nominals={**nominals, **FIXED_SOURCES},
        output_parameter=None, vout_nominal=None, model_definitions=_model_definitions(ideal))
    if set(all_args) - set(nominals) - set(FIXED_SOURCES) - {"NMOS_MODEL", "PMOS_MODEL"}:
        raise ValueError("unexpected corrected builder argument")
    if any(all_args[name] != value for name, value in FIXED_SOURCES.items()):
        raise ValueError("fixed source changed")
    if all_args["R0"] != 10000 or all_args["R1"] != 10000:
        raise ValueError("feedback divider changed")
    return {"topology_variant": VARIANT, "execution_authorized": False,
            "optimization_vector": vector, "full_builder_arguments": all_args,
            "base_topology": verify_base(topology_variant=VARIANT),
            "candidate_kind": "nominal_static_preparation_only"}
