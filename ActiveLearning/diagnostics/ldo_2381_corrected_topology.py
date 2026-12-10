"""Static, fail-closed validation for the isolated AG2541 net12 correction.

This module never imports PySpice, constructs a circuit, or invokes SPICE.
"""

from __future__ import annotations

import ast
import hashlib
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

from conversion.cadence_to_pyspice import CadenceDevice, parse_cadence_netlist
from ActiveLearning.diagnostics.ldo_2381_namespace_audit import audit, parse_generated_python


PRIVATE_NODE = "AMP1__net12"
CHANGES = (
    ("MM12", "D"), ("MM2", "G"), ("MM6", "G"), ("MM0", "D"),
)
TERMINALS = ("D", "G", "S", "B")
MOS_RE = re.compile(r"^(M\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+"
                    r"(NMOS_IDEAL|PMOS_IDEAL)\s+W=(\S+)\s+L=(\S+)$", re.I)
MODEL_RE = re.compile(r"^\.model\s+(NMOS_IDEAL|PMOS_IDEAL)\s+(NMOS|PMOS)\s+\((.*)\)$", re.I)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(value: str) -> Decimal:
    text = value.strip().lower()
    if text.endswith("u"):
        return Decimal(text[:-1]) * Decimal("1e-6")
    return Decimal(text)


def _norm(node: str) -> str:
    return "vss" if node.casefold() in {"vss", "0"} else node.casefold()


def parse_deck(text: str) -> tuple[list[CadenceDevice], dict[str, Any]]:
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("*")]
    if not lines or lines[-1].lower() != ".end":
        raise ValueError("corrected SPICE deck must terminate at .end")
    devices: list[CadenceDevice] = []
    mos_values: dict[str, dict[str, Any]] = {}
    passives: dict[str, Decimal] = {}
    sources: dict[str, tuple[str, str, Decimal]] = {}
    models: dict[str, dict[str, Decimal | str]] = {}
    for line in lines[:-1]:
        match = MODEL_RE.fullmatch(line)
        if match:
            name, kind, fields = match.groups()
            if name in models:
                raise ValueError("duplicate model")
            values = dict(part.split("=", 1) for part in fields.split())
            if set(values) != {"LEVEL", "VTO", "KP", "LAMBDA"}:
                raise ValueError("unexpected MOS model fields")
            models[name] = {"kind": kind, **{key: _number(value) for key, value in values.items()}}
            continue
        match = MOS_RE.fullmatch(line)
        if match:
            name, d, g, s, b, model, width, length = match.groups()
            if name in mos_values:
                raise ValueError("duplicate MOS identity")
            kind = "nmos4" if model == "NMOS_IDEAL" else "pmos4"
            devices.append(CadenceDevice(name, tuple("VSS" if x == "0" else x for x in (d, g, s, b)), kind))
            mos_values[name] = {"model": model, "W_m": _number(width), "L_m": _number(length)}
            continue
        fields = line.split()
        if len(fields) == 4 and fields[0].startswith(("R", "C")):
            name, first, second, value = fields
            if name in passives:
                raise ValueError("duplicate passive identity")
            kind = "resistor" if name.startswith("R") else "capacitor"
            devices.append(CadenceDevice(name, tuple("VSS" if x == "0" else x for x in (first, second)), kind))
            passives[name] = _number(value)
            continue
        if len(fields) == 4 and fields[0].startswith(("V", "I")):
            name, first, second, value = fields
            if name in sources:
                raise ValueError("duplicate source identity")
            sources[name] = (first, second, _number(value))
            continue
        raise ValueError(f"unsupported or extra SPICE deck statement: {line[:80]}")
    if len(devices) != 31 or len(mos_values) != 27 or len(passives) != 4:
        raise ValueError("corrected deck device inventory differs")
    return devices, {"mos": mos_values, "passives": passives, "sources": sources, "models": models}


def _builder_calls(text: str) -> tuple[str, list[ast.Call]]:
    tree = ast.parse(text)
    functions = [item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == "build_circuit"]
    if len(functions) != 1:
        raise ValueError("one build_circuit function is required")
    function = functions[0]
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)
             and isinstance(node.func.value, ast.Name)
             and node.func.value.id == "circuit" and node.func.attr in {"V", "MOSFET", "R", "C"}]
    return ast.dump(function.args, include_attributes=False), calls


def _check_builder_delta(original: str, corrected: str) -> None:
    original_signature, original_calls = _builder_calls(original)
    corrected_signature, corrected_calls = _builder_calls(corrected)
    if original_signature != corrected_signature or len(original_calls) != len(corrected_calls):
        raise ValueError("corrected PySpice builder signature or calls changed")
    for old, new in zip(original_calls, corrected_calls, strict=True):
        if not isinstance(old.func, ast.Attribute) or not isinstance(new.func, ast.Attribute):
            raise ValueError("invalid builder call")
        if old.func.attr != new.func.attr:
            raise ValueError("builder call kind changed")
        if old.func.attr == "MOSFET":
            old_name = old.args[0].value if isinstance(old.args[0], ast.Constant) else None
            full_name = "M" + old_name if isinstance(old_name, str) else None
            for terminal, old_node, new_node in zip(TERMINALS, old.args[1:5], new.args[1:5], strict=True):
                if (full_name, terminal) in CHANGES:
                    if (not isinstance(old_node, ast.Constant) or old_node.value != "net12"
                            or not isinstance(new_node, ast.Constant) or new_node.value != PRIVATE_NODE):
                        raise ValueError("approved PySpice node correction differs")
                elif ast.dump(old_node) != ast.dump(new_node):
                    raise ValueError("unapproved PySpice MOS terminal change")
            if ast.dump(old.args[0]) != ast.dump(new.args[0]) or len(old.args) != len(new.args):
                raise ValueError("PySpice MOS identity changed")
            if [ast.dump(item) for item in old.keywords] != [ast.dump(item) for item in new.keywords]:
                raise ValueError("PySpice MOS model or W/L changed")
        elif ast.dump(old, include_attributes=False) != ast.dump(new, include_attributes=False):
            raise ValueError("PySpice source or passive changed")

    # The approved generated module differs only in its descriptive title and
    # four MOS node literals. This also rejects uninspected extra Python code
    # that a device-call-only comparison could miss.
    old_tree, new_tree = ast.parse(original), ast.parse(corrected)
    if (not isinstance(old_tree.body[0], ast.Expr) or not isinstance(new_tree.body[0], ast.Expr)
            or not isinstance(old_tree.body[0].value, ast.Constant)
            or not isinstance(new_tree.body[0].value, ast.Constant)):
        raise ValueError("generated PySpice module docstring differs")
    new_tree.body[0].value.value = old_tree.body[0].value.value
    old_title = next(node.args[0].value for node in ast.walk(old_tree)
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                     and node.func.id == "Circuit" and node.args and isinstance(node.args[0], ast.Constant))
    for node in ast.walk(new_tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "Circuit":
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
                raise ValueError("corrected Circuit construction changed")
            node.args[0].value = old_title
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "MOSFET":
            name = "M" + node.args[0].value
            for offset, terminal in enumerate(TERMINALS, 1):
                if (name, terminal) in CHANGES:
                    node.args[offset].value = "net12"
    if ast.dump(old_tree, include_attributes=False) != ast.dump(new_tree, include_attributes=False):
        raise ValueError("unapproved generated-Python program change")


def validate(
    original_cir: str, original_py: str, corrected_deck: str, corrected_py: str,
    standalone_amp: str, parameters: Mapping[str, Any], case: Mapping[str, Any],
) -> dict[str, Any]:
    original = parse_cadence_netlist(original_cir)
    corrected, values = parse_deck(corrected_deck)
    python_devices = parse_generated_python(corrected_py)
    if len(original) != len(corrected) or [(d.name, d.kind) for d in original] != [(d.name, d.kind) for d in corrected]:
        raise ValueError("original/corrected device identity differs")
    if corrected != python_devices:
        raise ValueError("corrected SPICE deck and PySpice graph differ")
    changes = []
    for old, new in zip(original, corrected, strict=True):
        terms = TERMINALS if old.kind in {"nmos4", "pmos4"} else ("A", "B")
        for terminal, before, after in zip(terms, old.nodes, new.nodes, strict=True):
            if _norm(before) != _norm(after):
                changes.append({"device": old.name, "terminal": terminal, "from": before, "to": after})
    if {(item["device"], item["terminal"]) for item in changes} != set(CHANGES):
        raise ValueError("unexpected original-to-corrected terminal delta")
    if any(item["from"] != "net12" or item["to"] != PRIVATE_NODE for item in changes):
        raise ValueError("node correction differs from approved private net12 separation")
    _check_builder_delta(original_py, corrected_py)

    # Reuse the independent standalone AMP1 scoping proof. Its input dialect
    # is reconstructed from parsed devices; no production file is rewritten.
    reconstructed = "\n".join(f"{d.name} ({' '.join(d.nodes)}) {d.kind}" for d in corrected)
    scoped = audit(standalone_amp, reconstructed, corrected_py)
    if (scoped["private_to_parent_aliases"] or scoped["private_internal_merges"]
            or not scoped["correctly_scoped_graph_equivalent"]
            or not scoped["generated_python_matches_assembled_cir"]):
        raise ValueError("corrected AMP1 is not equivalent to the scoped standalone circuit")

    for device in corrected:
        entry = parameters["device_parameters"][device.name]
        if entry["device_type"] != device.kind:
            raise ValueError("parameter device kind differs")
        if device.kind in {"nmos4", "pmos4"}:
            present = values["mos"][device.name]
            if (entry["m"] != 1 or present["model"] != entry["model"]
                    or present["W_m"] != Decimal(str(entry["W_um"])) * Decimal("1e-6")
                    or present["L_m"] != Decimal(str(entry["L_um"])) * Decimal("1e-6")):
                raise ValueError("MOS model or W/L differs from production parameter identity")
        elif values["passives"][device.name] != Decimal(str(entry["R_ohm"] if device.kind == "resistor" else entry["C_F"])):
            raise ValueError("passive value differs from production parameter identity")
    for name, kind in (("NMOS_IDEAL", "NMOS"), ("PMOS_IDEAL", "PMOS")):
        observed = values["models"].get(name)
        reference = parameters["model_defaults"][name]
        if observed is None or observed["kind"] != kind or any(observed[key] != Decimal(str(reference[source])) for key, source in (
            ("LEVEL", "level"), ("VTO", "VTO_V"), ("LAMBDA", "LAMBDA_per_V")
        )):
            raise ValueError("model card differs from production parameter identity")
        if observed["KP"] != Decimal(str(reference["KP_uA_per_V2"])) * Decimal("1e-6"):
            raise ValueError("model KP differs from production parameter identity")
    expected_sources = {f"V{name}": (name, "0", Decimal(str(case[f"{name}_v"])))
                        for name in ("VDD", "VB1", "VB2", "VB3", "VB4", "VB5", "VB6", "VREF1")}
    expected_sources["IL3D2EXT"] = ("VOUT1", "0", Decimal(str(case["external_load_a"])))
    if values["sources"] != expected_sources:
        raise ValueError("engineering source or load value differs")
    return {
        "identity": "engineering_reconstructed_topology",
        "original_shared_node": "net12",
        "corrected_parent_node": "net12",
        "corrected_amp1_private_node": PRIVATE_NODE,
        "affected_terminals": changes,
        "amp_mos_count": scoped["amp_mos_count"],
        "main_mos_count": scoped["main_mos_count"],
        "passive_count": 4,
        "standalone_amp_graph_equivalent": True,
        "parent_fvf_unchanged": True,
        "corrected_deck_python_graph_equivalent": True,
        "unexpected_differences": [],
    }
