"""Offline-only, fail-closed preparation of the corrected 2381 local scout.

Importing this module does not initialize a simulator. There is deliberately no
native execution or approval/claim-writing entry point.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml

from ActiveLearning.diagnostics import ldo_2381_parameter_domain as base
from ActiveLearning.diagnostics.ldo_2381_corrected_topology import parse_deck
from ActiveLearning.onboarding.auto_config import _load_topology_factory

ROOT = base.ROOT
DOMAIN = ROOT / "ActiveLearning/diagnostics/plans/ldo_2381_local_optimization_domain_v1.yaml"
MANIFEST = ROOT / "ActiveLearning/diagnostics/plans/ldo_2381_s0_scout_candidates_v1.json"
PLAN = ROOT / "ActiveLearning/diagnostics/plans/ldo_2381_s0_feasibility_scout_v1.yaml"
OLD_DOMAIN_SHA = "a690ec86bd1d802c54e38d595caa4c0d61a3d31b6304c3e5a1b255fe708c8cc9"
WINDOWS = {"W_M1": (19e-6, 20e-6, 21e-6),
           "W_M3": (19e-6, 20e-6, 21e-6),
           "W_M4": (9.5e-6, 10e-6, 10.5e-6)}
CASES = (("LINE_LOW", 2.7, 0.0), ("NOMINAL_ZERO_LOAD", 2.8, 0.0),
         ("LINE_HIGH", 2.9, 0.0), ("LOAD_100UA", 2.8, 100e-6),
         ("LOAD_300UA", 2.8, 300e-6), ("LOAD_500UA", 2.8, 500e-6))
LIMITS = {"new_vectors": 4, "op_per_vector": 6, "maximum_new_native_op": 24,
          "ac": 0, "transient": 0, "llm_calls": 0, "automatic_retries": 0}
CONSTRAINTS = {"conservative": (0.001, 0.01, 2.0),
               "moderate": (0.0005, 0.005, 1.0)}
EVIDENCE = {
    "nominal_op": ("ActiveLearning/docs/reference_audit/evidence/ldo_2381_corrected_op/"
                   "supervised_20261019T162207/execution.json",
                   "758d23ca22c8d9089e1f71af0301ae59eb100e8b74794b32d1bda51ab49ca06a"),
    "line": ("ActiveLearning/docs/reference_audit/evidence/ldo_2381_corrected_line_load/"
             "supervised_20261019T171429/execution.json",
             "cde58d3f1f14da5cea2b77d9e9239357e90284c04383aff0a3d1b6060c1b5311"),
    "load": ("ActiveLearning/docs/reference_audit/evidence/ldo_2381_load_range/"
             "supervised_20261019T180637/execution.json",
             "3df9787f17533836ed3b6e37de8d9540f3ebb61c1d0a96fe444854440b4c6d7c"),
    "transient_context_only": ("ActiveLearning/docs/reference_audit/evidence/ldo_2381_transient/"
                               "manual_diagnostic_20261019T185643/execution.json",
                               "f78cd7f8fa95a51385a7ec173bbe27a2719fcf10b8ce94d2ea5b55fcf1098adf"),
}


def _sha(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or linked frozen artifact: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("ascii")).hexdigest()


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite raw-SI number")
    return float(value)


def load_local_domain(path: Path = DOMAIN) -> dict[str, Any]:
    base.load_domain(topology_variant=base.VARIANT)
    if _sha(base.DOMAIN_PATH) != OLD_DOMAIN_SHA:
        raise ValueError("Phase 2B.2 domain bytes changed")
    if path.resolve() != DOMAIN.resolve() or path.is_symlink():
        raise ValueError("unreviewed local-domain path")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    identity = data.get("identity", {})
    if (data.get("schema_version") != "ldo_2381_local_optimization_domain_v1"
            or data.get("status") != "DOMAIN_OFFLINE_QUALIFIED"
            or data.get("real_spice_execution_permission") != "NOT_AUTHORIZED_FOR_REAL_SPICE"
            or identity != {
                "circuit_type": "LDO", "circuit_id": "circuit_2381",
                "topology_variant": base.VARIANT,
                "corrected_cir_sha256": base.EXPECTED[base.CORRECTED_CIR],
                "corrected_py_sha256": base.EXPECTED[base.CORRECTED_PY],
                "phase2b2_domain_sha256": OLD_DOMAIN_SHA,
                "s0_draft_sha256": base.EXPECTED[base.S0_DRAFT]}):
        raise ValueError("local-domain identity or permission differs")
    fixed = data.get("fixed_context", {})
    if (fixed.get("source_voltages_v") != base.FIXED_SOURCES
            or fixed.get("temperature_c") != 25.0
            or fixed.get("resistors_ohm") != {"R0": 10000.0, "R1": 10000.0}
            or fixed.get("capacitors") != "fixed_to_verified_nominal"
            or fixed.get("models") != ["NMOS_IDEAL", "PMOS_IDEAL"]
            or fixed.get("evaluator_stimuli_only") != ["VDD", "external_load_a"]):
        raise ValueError("fixed engineering conditions changed")
    variables = data.get("variables", [])
    if len(variables) != 3 or [v.get("name") for v in variables] != list(WINDOWS):
        raise ValueError("only three reviewed independent variables are allowed")
    for item in variables:
        name = item["name"]
        target, device, nominal = base.SELECTED[name]
        low, _, high = WINDOWS[name]
        if (item.get("instance") != device or item.get("stage_a_id") != target
                or item.get("binding_argument") != name or item.get("unit") != "m"
                or item.get("coupling") != "none"
                or _number(item.get("nominal_si"), name) != nominal
                or item.get("stage_b_bounds_si") != [1e-8, 1e-4]
                or item.get("local_bounds_si") != [low, high]
                or not 1e-8 <= low < nominal < high <= 1e-4
                or not math.isclose(low / nominal, 0.95, rel_tol=1e-12)
                or not math.isclose(high / nominal, 1.05, rel_tol=1e-12)):
            raise ValueError(f"invalid Stage A/B binding or local window: {name}")
    if (data.get("excluded_from_vector") != ["VDD", "VREF1", "VB1", "VB2", "VB3", "VB4",
                                                  "VB5", "VB6", "external_load_a", "temperature_c",
                                                  "R0", "R1", "C0", "C1", "all_other_MOS_W_L",
                                                  "NMOS_IDEAL", "PMOS_IDEAL"]
            or data.get("structural_gate") !=
            "exact_terminal_labeled_graph_and_fixed_parameters_equal_to_corrected_nominal_builder"
            or data.get("qualification_scope") !=
            "source_hashes_stage_a_b_bounds_builder_application_and_static_graph_only"):
        raise ValueError("fixed-parameter or structural gate changed")
    # Re-evaluate the actual Stage A/B implementation, not only YAML declarations.
    base.stage_ab_snapshot()
    return data


def validate_vector(vector: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(vector, Mapping) or set(vector) != set(WINDOWS):
        raise ValueError("vector must contain exactly W_M1, W_M3, W_M4")
    result = {}
    for name, (low, _, high) in WINDOWS.items():
        value = _number(vector[name], name)
        if not low <= value <= high or not 1e-8 <= value <= 1e-4:
            raise ValueError(f"{name} outside local or Stage B bounds")
        result[name] = value
    return result


def candidate_vectors() -> dict[str, dict[str, float]]:
    x0 = {key: bounds[1] for key, bounds in WINDOWS.items()}
    changes = (("C1", "W_M1", 2), ("C2", "W_M1", 0),
               ("C3", "W_M3", 2), ("C4", "W_M4", 2))
    vectors = {}
    for cid, name, index in changes:
        vector = {**x0, name: WINDOWS[name][index]}
        validate_vector(vector)
        if vector == x0 or vector in vectors.values():
            raise ValueError("duplicate or nominal-only candidate")
        vectors[cid] = vector
    return vectors


def _device_snapshot(circuit: Any) -> dict[str, dict[str, Any]]:
    snapshot = {}
    for element in circuit.elements:
        name = str(element.name)
        entry = {"kind": type(element).__name__, "nodes": [str(node) for node in element.nodes]}
        if entry["kind"] == "Mosfet":
            entry.update(model=str(element.model), width_m=float(element.width),
                         length_m=float(element.length))
        elif entry["kind"] == "Resistor":
            entry["resistance_ohm"] = float(element.resistance)
        elif entry["kind"] == "Capacitor":
            entry["capacitance_f"] = float(element.capacitance)
        elif entry["kind"] == "VoltageSource":
            entry["voltage_v"] = float(element.dc_value)
        else:
            raise ValueError(f"unexpected base circuit element: {name}")
        if name in snapshot:
            raise ValueError("duplicate simulator-facing element")
        snapshot[name] = entry
    return snapshot


def _nominal_args() -> dict[str, Any]:
    return base.prepared_nominal_assignment(topology_variant=base.VARIANT)["full_builder_arguments"]


def construct_candidate(vector: Mapping[str, Any], *, nominal_args: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Construct PySpice Circuit objects, never a simulator or native OP."""
    values = validate_vector(vector)
    args = dict(_nominal_args() if nominal_args is None else nominal_args)
    if set(args) != set(_nominal_args()):
        raise ValueError("builder argument inventory changed")
    fixed_args = _nominal_args()
    if any(args[key] != fixed_args[key] for key in args):
        raise ValueError("nominal builder context changed")
    factory = _load_topology_factory(base.CORRECTED_PY, "circuit_2381")
    nominal = _device_snapshot(factory(**fixed_args))
    args.update(values)
    candidate = _device_snapshot(factory(**args))
    if len(nominal) != 39 or len(candidate) != 39 or set(candidate) != set(nominal):
        raise ValueError("corrected device/source/passive inventory changed")
    if sum(e["kind"] == "Mosfet" for e in candidate.values()) != 27:
        raise ValueError("MOS inventory changed")
    if sum(e["kind"] == "VoltageSource" for e in candidate.values()) != 8:
        raise ValueError("fixed source inventory changed")
    deck, _values = parse_deck(base.CORRECTED_CIR.read_text(encoding="utf-8"))
    for device in deck:
        actual = candidate[device.name]
        if actual["nodes"] != ["0" if node == "VSS" else node for node in device.nodes]:
            raise ValueError(f"candidate differs from corrected deck connectivity: {device.name}")
    for name in candidate:
        baseline, actual = nominal[name], candidate[name]
        if actual["kind"] != baseline["kind"] or actual["nodes"] != baseline["nodes"]:
            raise ValueError(f"terminal-labeled topology changed: {name}")
        for parameter in set(baseline) | set(actual):
            if (parameter == "width_m" and name in {"M1", "M3", "M4"}):
                if not math.isclose(actual[parameter], values[f"W_{name}"], rel_tol=1e-12):
                    raise ValueError(f"width did not reach simulator-facing {name}")
            elif actual.get(parameter) != baseline.get(parameter):
                raise ValueError(f"fixed simulator-facing parameter changed: {name}.{parameter}")
    if (candidate["MM12"]["nodes"][0] != "AMP1__net12"
            or candidate["MM0"]["nodes"][0] != "AMP1__net12"
            or candidate["M1"]["nodes"][1] != "net12"
            or candidate["R0"]["resistance_ohm"] != 10000
            or candidate["R1"]["resistance_ohm"] != 10000):
        raise ValueError("private AMP1 node or divider changed")
    graph = {name: {"kind": e["kind"], "nodes": e["nodes"]} for name, e in candidate.items()}
    fixed = {name: {k: v for k, v in e.items() if k != "width_m" or name not in {"M1", "M3", "M4"}}
             for name, e in candidate.items()}
    widths = {name: e["width_m"] for name, e in candidate.items() if e["kind"] == "Mosfet"}
    return {"vector": values, "device_widths_m": widths,
            "topology_graph_sha256": _digest(graph), "fixed_parameters_sha256": _digest(fixed),
            "expanded_circuit_sha256": _digest(candidate), "element_count": len(candidate)}


def expected_manifest() -> dict[str, Any]:
    load_local_domain()
    domain_sha = _sha(DOMAIN)
    args = _nominal_args()
    x0 = {name: item[1] for name, item in WINDOWS.items()}
    nominal = construct_candidate(x0, nominal_args=args)
    candidates = []
    for cid, vector in candidate_vectors().items():
        built = construct_candidate(vector, nominal_args=args)
        if (built["topology_graph_sha256"] != nominal["topology_graph_sha256"]
                or built["fixed_parameters_sha256"] != nominal["fixed_parameters_sha256"]):
            raise ValueError("candidate topology or fixed parameters differ from x0")
        candidates.append({"candidate_id": cid, "topology_variant": base.VARIANT,
                           "source_hashes": {"corrected_cir": base.EXPECTED[base.CORRECTED_CIR],
                                             "corrected_py": base.EXPECTED[base.CORRECTED_PY],
                                             "local_domain": domain_sha},
                           "parameter_vector_m": vector,
                           "parameter_delta_from_nominal_m": {name: vector[name] - x0[name] for name in x0},
                           "parameter_units": {name: "m" for name in x0},
                           "expanded_device_widths_m": built["device_widths_m"],
                           "fixed_parameter_validation": "PASS",
                           "topology_validation": "PASS",
                           "range_validation": "PASS",
                           "candidate_identity_sha256": _digest({"domain": domain_sha, "vector": vector}),
                           "expanded_circuit_sha256": built["expanded_circuit_sha256"],
                           "qualification_status": "OFFLINE_QUALIFIED"})
    return {"schema_version": "ldo_2381_s0_scout_candidates_v1",
            "identity": {"circuit_type": "LDO", "circuit_id": "circuit_2381",
                         "topology_variant": base.VARIANT},
            "local_domain_sha256": domain_sha, "real_spice_execution_authorized": False,
            "nominal_reference": {"candidate_id": "x0_saved_not_new",
                                  "parameter_vector_m": x0,
                                  "expanded_circuit_sha256": nominal["expanded_circuit_sha256"],
                                  "historical_evidence": {key: sha for key, (_, sha) in EVIDENCE.items()},
                                  "new_native_op_count": 0},
            "topology_graph_sha256": nominal["topology_graph_sha256"],
            "fixed_parameters_sha256": nominal["fixed_parameters_sha256"],
            "candidates": candidates, "new_candidate_count": 4}


def validate_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    if path.resolve() != MANIFEST.resolve() or path.is_symlink():
        raise ValueError("unreviewed candidate-manifest path")
    supplied = json.loads(path.read_text(encoding="utf-8"))
    if supplied != expected_manifest():
        raise ValueError("candidate manifest differs from reconstructed corrected circuits")
    return supplied


def construct_scout_case(candidate_id: str, case_name: str, *,
                         manifest: Mapping[str, Any] | None = None,
                         nominal_args: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate one simulator-facing circuit and load fixture; never run OP."""
    records = validate_manifest() if manifest is None else manifest
    by_id = {item["candidate_id"]: item for item in records["candidates"]}
    case_by_name = {name: (vdd, load) for name, vdd, load in CASES}
    if candidate_id not in by_id or case_name not in case_by_name:
        raise ValueError("unplanned candidate or OP case")
    record = by_id[candidate_id]
    args = dict(_nominal_args() if nominal_args is None else nominal_args)
    args.update(record["parameter_vector_m"])
    factory = _load_topology_factory(base.CORRECTED_PY, "circuit_2381")
    nominal_supply = _device_snapshot(factory(**args))
    if _digest(nominal_supply) != record["expanded_circuit_sha256"]:
        raise ValueError("candidate builder bytes differ from frozen manifest")
    vdd, load = case_by_name[case_name]
    args["VDD"] = vdd
    circuit = factory(**args)
    before_fixture = _device_snapshot(circuit)
    for name, actual in before_fixture.items():
        expected = nominal_supply[name]
        if name == "VVDD":
            expected = {**expected, "voltage_v": vdd}
        if actual != expected:
            raise ValueError(f"unapproved stimulus or topology change: {name}")
    if "L3D2_LOAD_SENSE" in {str(node) for node in circuit.node_names}:
        raise ValueError("external sense node collides with corrected topology")
    circuit.V("L3D2LOADSENSE", "VOUT1", "L3D2_LOAD_SENSE", 0.0)
    circuit.I("L3D2EXT", "L3D2_LOAD_SENSE", circuit.gnd, load)
    sense, sink = circuit["VL3D2LOADSENSE"], circuit["IL3D2EXT"]
    if (len(list(circuit.elements)) != 41
            or tuple(map(str, sense.nodes)) != ("VOUT1", "L3D2_LOAD_SENSE")
            or tuple(map(str, sink.nodes)) != ("L3D2_LOAD_SENSE", "0")
            or float(sense.dc_value) != 0.0 or float(sink.dc_value) != load):
        raise ValueError("external load fixture sign, amount or inventory differs")
    return {"candidate_id": candidate_id, "case_name": case_name, "vdd_v": vdd,
            "external_load_a": load, "base_element_count": 39,
            "fixture_element_count": 2, "native_op_calls": 0,
            "fixture_direction": "VOUT1_to_ground_via_zero_volt_sense"}


def validate_plan(path: Path = PLAN) -> dict[str, Any]:
    validate_manifest()
    if path.resolve() != PLAN.resolve() or path.is_symlink():
        raise ValueError("unreviewed scout-plan path")
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (plan.get("schema_version") != "ldo_2381_s0_feasibility_scout_v1"
            or plan.get("identity") != {"circuit_type": "LDO", "circuit_id": "circuit_2381",
                                            "topology_variant": base.VARIANT}
            or plan.get("status") != "LOCAL_DOMAIN_QUALIFIED_EXECUTOR_PENDING"
            or plan.get("execution_permission") != "NOT_AUTHORIZED_FOR_REAL_SPICE"
            or plan.get("source_sha256") != {"corrected_cir": base.EXPECTED[base.CORRECTED_CIR],
                                               "corrected_py": base.EXPECTED[base.CORRECTED_PY],
                                               "phase2b2_domain": OLD_DOMAIN_SHA,
                                               "local_domain": _sha(DOMAIN),
                                               "candidate_manifest": _sha(MANIFEST),
                                               "s0_draft": base.EXPECTED[base.S0_DRAFT]}
            or plan.get("new_candidate_ids") != list(candidate_vectors())
            or plan.get("cases") != [{"name": name, "vdd_v": vdd, "external_load_a": load}
                                         for name, vdd, load in CASES]
            or plan.get("limits") != LIMITS
            or plan.get("constraints") != {name: {"relative_output_error": values[0],
                                                  "line_regulation_v_per_v": values[1],
                                                  "load_regulation_ohm": values[2]}
                                             for name, values in CONSTRAINTS.items()}):
        raise ValueError("frozen scout identity, matrix, limits or S0 constraints changed")
    if (plan.get("fixed_context") != {"sources_v": base.FIXED_SOURCES, "temperature_c": 25.0,
                                       "resistors_ohm": {"R0": 10000.0, "R1": 10000.0}}
            or plan.get("load_fixture") != {"current_source": "IL3D2EXT",
                                               "sense_source": "VL3D2LOADSENSE",
                                               "positive_current_direction": "VOUT1_to_ground"}
            or plan.get("measurements") != "full_corrected_op_27_mos_all_nodes_branches_plus_external_load_sense"
            or plan.get("main_supply_current_definition") != "-I(VVDD)_at_2p8V_zero_load_minimize_no_threshold"
            or plan.get("nominal_reuse_sha256") != {key: sha for key, (_, sha) in EVIDENCE.items()}
            or plan.get("approval_required") is not True
            or plan.get("executor_review_required") is not True
            or plan.get("future_executor_requirements") != [
                "explicit_user_opt_in", "frozen_plan_and_manifest_hashes", "fresh_output_directory",
                "parent_enforced_per_case_timeout", "atomic_native_call_accounting",
                "fail_stop_on_ambiguity", "no_automatic_retries", "no_hidden_op",
                "complete_failure_logs"]):
        raise ValueError("scout measurement, fixture, approval or objective contract changed")
    return plan


def _validated_result(result: Mapping[str, Any], case: tuple[str, float, float],
                      *, historical_zero_load: bool = False,
                      historical_evidence: bool = False) -> dict[str, float]:
    name, vdd, load = case
    if (result.get("topology_identity") != base.VARIANT
            or result.get("simulation_status") != "success"
            or result.get("measurement_status") != "complete"
            or result.get("native_run_attempts") != 1
            or result.get("native_run_returns") != 1
            or result.get("missing_internal_vectors") != []):
        raise ValueError(f"incomplete or invalid native OP: {name}")
    nodes, branches, mos = result.get("nodes_v", {}), result.get("branches_a", {}), result.get("mos", {})
    if not historical_evidence and result.get("temperature_c") != 25.0:
        raise ValueError(f"temperature not recorded as 25 C: {name}")
    for node, expected in {"vdd": vdd, "vref1": 1.2, "vb1": 0.6, "vb2": 2.0,
                           "vb3": 1.65, "vb4": 1.65, "vb5": 1.65, "vb6": 1.65}.items():
        if not math.isclose(_number(nodes.get(node), node), expected, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"wrong fixed source or VDD: {name}.{node}")
    for node in ("vout1", "net20", "net12", "net8", "amp1__net12"):
        _number(nodes.get(node), node)
    fixture = result.get("load_fixture", {})
    if historical_zero_load:
        # The saved line endpoints used an unsensed zero-A source. Their
        # measurement definition is compatible, but no sensed reading exists.
        if (load != 0 or fixture.get("source") != "IL3D2EXT"
                or fixture.get("positive_node") != "VOUT1"
                or fixture.get("negative_node") != "ground"
                or fixture.get("sense_source") is not None
                or _number(result.get("configured_external_load_a"), "configured load") != 0
                or result.get("measured_external_load_a") is not None):
            raise ValueError(f"historical zero-load fixture differs: {name}")
    elif (fixture.get("positive_current_direction") != "VOUT1_to_ground"
          or fixture.get("source") != "IL3D2EXT"
          or fixture.get("sense_source") != "VL3D2LOADSENSE"
          or not math.isclose(_number(result.get("configured_external_load_a"), "configured load"),
                              load, rel_tol=0, abs_tol=1e-12)
          or not math.isclose(_number(result.get("measured_external_load_a"), "measured load"),
                              load, rel_tol=1e-8, abs_tol=1e-12)
          or not math.isclose(_number(branches.get("vl3d2loadsense"), "load-sense branch"),
                              load, rel_tol=1e-8, abs_tol=1e-12)):
        raise ValueError(f"load source sign, fixture or amount differs: {name}")
    raw_main = _number(branches.get("vvdd"), "raw VVDD current")
    main = _number(result.get("main_supply_current_a"), "main supply current")
    if not math.isclose(main, -raw_main, rel_tol=1e-8, abs_tol=1e-12) or main <= 0:
        raise ValueError(f"main supply current sign differs: {name}")
    auxiliary = result.get("auxiliary_source_branch_currents_a")
    if not isinstance(auxiliary, Mapping):
        raise ValueError(f"auxiliary source currents missing: {name}")
    for source in ("vvref1", "vvb1", "vvb2", "vvb3", "vvb4", "vvb5", "vvb6"):
        if not math.isclose(_number(auxiliary.get(source), source),
                            _number(branches.get(source), source), rel_tol=1e-8, abs_tol=1e-12):
            raise ValueError(f"auxiliary source current differs: {name}.{source}")
    feedback = result.get("feedback", {})
    _number(feedback.get("feedback_error_v"), "feedback error")
    if not math.isclose(nodes["net20"], nodes["vout1"] / 2, abs_tol=1e-6):
        raise ValueError(f"divider feedback differs: {name}")
    for device in ("M1", "M3", "M4", "MM0", "MM3"):
        values = mos.get(device, {})
        _number(values.get("raw_internal", {}).get("id"), f"{device}.id")
        if device in ("MM0", "MM3") and not isinstance(values.get("derived", {}).get("meaningful_conduction"), bool):
            raise ValueError(f"missing AMP1 input-pair status: {device}")
    kcl = result.get("output_kcl", {})
    if kcl.get("status") != "consistent" or abs(_number(kcl.get("residual_a"), "output KCL")) > 1e-8:
        raise ValueError(f"output KCL missing or inconsistent: {name}")
    return {"vout_v": nodes["vout1"], "main_supply_current_a": main}


def analyze_candidate(case_results: Mapping[str, Any], *, nominal_current_a: float) -> dict[str, Any]:
    """Analyze saved/mock results only; no simulator is imported or executed."""
    observations, failures = {}, []
    for case in CASES:
        name = case[0]
        result = case_results.get(name)
        if not isinstance(result, Mapping):
            failures.append(f"{name}: missing native OP result")
            continue
        try:
            observations[name] = _validated_result(result, case)
        except ValueError as exc:
            failures.append(str(exc))
    complete = len(observations) == len(CASES) and not failures
    simulation_valid = all(
        isinstance(case_results.get(name), Mapping)
        and case_results[name].get("simulation_status") == "success"
        and case_results[name].get("native_run_attempts") == 1
        and case_results[name].get("native_run_returns") == 1
        for name, _, _ in CASES)
    output = {"simulation_valid": simulation_valid, "functional_valid": complete,
              "complete_six_cases": complete, "failure_reasons": failures,
              "conservative_constraints_pass": None, "moderate_constraints_pass": None,
              "relative_output_error": None, "line_regulation_v_per_v": None,
              "load_regulation_ohm": None, "main_supply_current_a": None}
    if not complete:
        return output
    v = {name: item["vout_v"] for name, item in observations.items()}
    n = v["NOMINAL_ZERO_LOAD"]
    slopes = [(v["LOAD_100UA"] - n) / 100e-6,
              (v["LOAD_300UA"] - v["LOAD_100UA"]) / 200e-6,
              (v["LOAD_500UA"] - v["LOAD_300UA"]) / 200e-6]
    metrics = (abs(n - 2.4) / 2.4,
               abs(v["LINE_HIGH"] - v["LINE_LOW"]) / 0.2,
               abs(v["LOAD_500UA"] - n) / 500e-6)
    current = observations["NOMINAL_ZERO_LOAD"]["main_supply_current_a"]
    output.update(relative_output_error=metrics[0], line_regulation_v_per_v=metrics[1],
                  load_regulation_ohm=metrics[2], main_supply_current_a=current,
                  main_supply_current_change_from_x0_a=current - _number(nominal_current_a, "x0 current"),
                  vout_at_300ua_v=v["LOAD_300UA"],
                  signed_line_slopes_v_per_v=[(n - v["LINE_LOW"]) / 0.1,
                                             (v["LINE_HIGH"] - n) / 0.1],
                  signed_local_load_slopes_ohm=slopes,
                  local_load_slope_nonlinearity_ratio=(max(abs(s) for s in slopes)
                                                       / min(abs(s) for s in slopes)
                                                       if all(s != 0 for s in slopes) else None))
    output["sensitivity_warnings"] = (["local_load_slopes_are_not_uniform"]
                                      if max(slopes) - min(slopes) > 1e-9 else [])
    for label, thresholds in CONSTRAINTS.items():
        output[f"{label}_individual_pass"] = [value <= threshold
                                               for value, threshold in zip(metrics, thresholds)]
        output[f"{label}_constraints_pass"] = all(output[f"{label}_individual_pass"])
    return output


def summarize_scout(results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize future saved records; ambiguous native-call counts fail closed."""
    manifest = validate_manifest()
    expected = {entry["candidate_id"] for entry in manifest["candidates"]}
    if not isinstance(results, Mapping) or set(results) != expected:
        raise ValueError("missing or unplanned scout candidate result ledger")
    baseline = validated_nominal_reference()
    rows = []
    attempted = successful = 0
    for entry in manifest["candidates"]:
        cid = entry["candidate_id"]
        cases = results.get(cid, {})
        if not isinstance(cases, Mapping) or set(cases) != {case[0] for case in CASES}:
            raise ValueError(f"missing or unplanned native OP case ledger: {cid}")
        for name, _, _ in CASES:
            record = cases.get(name)
            if record == {"status": "unexecuted", "native_run_attempts": 0, "native_run_returns": 0}:
                continue
            if not isinstance(record, Mapping):
                raise ValueError(f"ambiguous native-call ledger: {cid}.{name}")
            count = record.get("native_run_attempts") if isinstance(record, Mapping) else None
            returns = record.get("native_run_returns") if isinstance(record, Mapping) else None
            if count not in (0, 1) or returns not in (0, 1) or returns > count:
                raise ValueError(f"ambiguous or excessive native-call count: {cid}.{name}")
            attempted += count
            successful += (record.get("simulation_status") == "success" and returns == 1)
        analysis = analyze_candidate(cases, nominal_current_a=baseline["main_supply_current_a"])
        rows.append({"candidate_id": cid, "parameter_vector_m": entry["parameter_vector_m"],
                     "parameter_valid": True, **analysis})
    if attempted > LIMITS["maximum_new_native_op"]:
        raise ValueError("native-call budget exceeded")
    summary = {"planned_candidates": 4, "evaluated_candidates": sum(
                   any(record.get("native_run_attempts") == 1 for record in results[cid].values())
                   for cid in expected),
               "attempted_native_op_calls": attempted, "successful_native_op_calls": successful,
               "failed_native_op_calls": attempted - successful,
               "unexecuted_op_cases": sum(
                   record.get("status") == "unexecuted"
                   for cases in results.values() for record in cases.values()),
               "complete_six_case_candidates": sum(row["complete_six_cases"] for row in rows),
               "nominal_reference": baseline, "new_candidates": rows,
               "interpretation": "local scout only; no global optimum or broad feasible-region claim"}
    for label in CONSTRAINTS:
        feasible = [row for row in rows if row[f"{label}_constraints_pass"] is True]
        best = min(feasible, key=lambda row: row["main_supply_current_a"]) if feasible else None
        summary[label] = {
            "joint_feasible_candidate_count": len(feasible),
            "individual_constraint_pass_counts": [sum(
                row.get(f"{label}_individual_pass", [False] * 3)[index]
                for row in rows if row.get(f"{label}_individual_pass") is not None)
                for index in range(3)],
            "best_feasible_candidate_id": best["candidate_id"] if best else None,
            "best_feasible_current_a": best["main_supply_current_a"] if best else None,
            "best_feasible_current_change_from_x0_a": (
                best["main_supply_current_change_from_x0_a"] if best else None),
            "most_common_violated_constraint": None,
        }
        violations = [sum(row.get(f"{label}_individual_pass", [True] * 3)[index] is False
                          for row in rows if row.get(f"{label}_individual_pass") is not None)
                      for index in range(3)]
        if any(violations):
            names = ("relative_output_error", "line_regulation_v_per_v", "load_regulation_ohm")
            summary[label]["most_common_violated_constraint"] = names[violations.index(max(violations))]
    return summary


def dry_run() -> dict[str, Any]:
    plan = validate_plan()
    nominal = validated_nominal_reference()
    manifest = validate_manifest()
    args = _nominal_args()
    prepared = [construct_scout_case(cid, case[0], manifest=manifest, nominal_args=args)
                for cid in plan["new_candidate_ids"] for case in CASES]
    if len(prepared) != 24 or any(item["native_op_calls"] for item in prepared):
        raise ValueError("offline fixture matrix incomplete or native call reported")
    return {"status": plan["status"], "execution_permission": plan["execution_permission"],
            "new_vectors": len(plan["new_candidate_ids"]), "cases_per_vector": len(plan["cases"]),
            "maximum_new_native_op": plan["limits"]["maximum_new_native_op"],
            "offline_constructed_case_circuits": len(prepared),
            "nominal_reused_not_rerun": nominal["complete_six_cases"],
            "nominal_conservative_feasible": nominal["conservative_constraints_pass"],
            "nominal_moderate_feasible": nominal["moderate_constraints_pass"]}


def validated_nominal_reference() -> dict[str, Any]:
    records = {}
    for key, (relative, sha) in EVIDENCE.items():
        path = ROOT / relative
        if _sha(path) != sha:
            raise ValueError(f"saved evidence hash changed: {key}")
        records[key] = json.loads(path.read_text(encoding="utf-8"))
        if records[key].get("topology_identity") != base.VARIANT:
            raise ValueError(f"saved evidence topology differs: {key}")
    nominal = records["nominal_op"]["attempt"]["result"]
    if nominal.get("external_load_a") != 0 or nominal.get("temperature_c") != 25:
        raise ValueError("saved nominal operating condition differs")
    by_name = {case["name"]: case["attempt"]["result"] for key in ("line", "load")
               for case in records[key]["cases"]}
    by_name["NOMINAL_ZERO_LOAD"] = nominal
    # Historical zero-load OP did not use a load-sense fixture. Validate its own
    # native/measurement provenance separately; do not invent a measured sense current.
    if (nominal.get("simulation_status") != "success" or nominal.get("measurement_status") != "complete"
            or nominal.get("native_run_attempts") != 1 or nominal.get("native_run_returns") != 1
            or not math.isclose(nominal["main_supply_current_a"], -nominal["branches_a"]["vvdd"],
                                rel_tol=1e-8, abs_tol=1e-12)):
        raise ValueError("saved zero-load OP incomplete or current sign differs")
    for case in CASES:
        if case[0] == "NOMINAL_ZERO_LOAD":
            continue
        _validated_result(by_name[case[0]], case,
                          historical_zero_load=case[0] in {"LINE_LOW", "LINE_HIGH"},
                          historical_evidence=True)
    v = {name: result["nodes_v"]["vout1"] for name, result in by_name.items()}
    metrics = (abs(v["NOMINAL_ZERO_LOAD"] - 2.4) / 2.4,
               abs(v["LINE_HIGH"] - v["LINE_LOW"]) / 0.2,
               abs(v["LOAD_500UA"] - v["NOMINAL_ZERO_LOAD"]) / 500e-6)
    return {"complete_six_cases": True, "relative_output_error": metrics[0],
            "line_regulation_v_per_v": metrics[1], "load_regulation_ohm": metrics[2],
            "main_supply_current_a": nominal["main_supply_current_a"],
            "conservative_constraints_pass": all(m <= t for m, t in zip(metrics, CONSTRAINTS["conservative"])),
            "moderate_constraints_pass": all(m <= t for m, t in zip(metrics, CONSTRAINTS["moderate"]))}
