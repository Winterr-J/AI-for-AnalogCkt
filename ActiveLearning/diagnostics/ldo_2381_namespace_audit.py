"""Read-only, terminal-labelled graph audit of the AG2541 AMP1 assembly.

The standalone AMP1 file is a flat transistor list, not a SPICE .SUBCKT.
The interface below is inferred from the separate AMP1 file and the AG2541
schematic symbol.  No circuit is built or simulated by this module.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from conversion.cadence_to_pyspice import CadenceDevice, parse_cadence_netlist


AMP_PORT_MAP = {
    "VIN1": "VREF1", "VIN2": "net20", "VOUT1": "net8",
    "VDD": "VDD", "VSS": "VSS", "VB1": "VB1", "VB2": "VB2", "VB3": "VB3",
}
GLOBAL_PINS = frozenset({"VDD", "VSS", "VB1", "VB2", "VB3"})
MOS_TERMINALS = ("D", "G", "S", "B")


def _node_name(expr: ast.expr) -> str:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if (isinstance(expr, ast.Attribute) and expr.attr == "gnd"
            and isinstance(expr.value, ast.Name) and expr.value.id == "circuit"):
        return "VSS"
    raise ValueError("nonliteral PySpice node; static comparison cannot proceed")


def parse_generated_python(text: str) -> list[CadenceDevice]:
    """Extract literal M/R/C connectivity without importing or running PySpice."""
    devices = []
    for node in ast.walk(ast.parse(text)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"MOSFET", "R", "C"}):
            continue
        method = node.func.attr
        if not isinstance(node.func.value, ast.Name) or node.func.value.id != "circuit":
            raise ValueError("unexpected device construction target")
        if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
            raise ValueError("nonliteral PySpice device identity")
        prefix, count = {"MOSFET": ("M", 4), "R": ("R", 2), "C": ("C", 2)}[method]
        expected_argument_count = count + (1 if method == "MOSFET" else 2)
        if len(node.args) != expected_argument_count:
            raise ValueError("unexpected PySpice terminal count")
        name = prefix + node.args[0].value
        nodes = tuple(_node_name(arg) for arg in node.args[1:count + 1])
        if method == "MOSFET":
            model = next((kw.value for kw in node.keywords if kw.arg == "model"), None)
            if not isinstance(model, ast.Name) or model.id not in {"NMOS_MODEL", "PMOS_MODEL"}:
                raise ValueError("unknown PySpice MOS model")
            kind = "nmos4" if model.id == "NMOS_MODEL" else "pmos4"
        else:
            kind = "resistor" if method == "R" else "capacitor"
        devices.append(CadenceDevice(name, nodes, kind))
    return devices


def _partition(devices: Sequence[CadenceDevice]) -> frozenset[frozenset[str]]:
    """Node equivalence classes keyed by device identity and terminal role."""
    buckets: dict[str, set[str]] = defaultdict(set)
    for device in devices:
        terminals = MOS_TERMINALS if device.kind in {"nmos4", "pmos4"} else ("A", "B")
        for terminal, node in zip(terminals, device.nodes, strict=True):
            buckets[node.casefold()].add(f"{device.name}:{terminal}")
    return frozenset(frozenset(uses) for uses in buckets.values())


def audit(amp_text: str, assembled_text: str, python_text: str | None = None) -> dict:
    amp = parse_cadence_netlist(amp_text)
    assembled = parse_cadence_netlist(assembled_text)
    if len(amp) != 22 or len(assembled) != 31:
        raise ValueError("AG2541 22-MOS AMP1 / 31-device identity not present")
    if any(device.kind not in {"nmos4", "pmos4"} for device in amp):
        raise ValueError("AMP1 contains a non-MOS device")
    if [(d.name, d.kind) for d in amp] != [(d.name, d.kind) for d in assembled[:22]]:
        raise ValueError("AMP1 device identity/order differs in assembled circuit")
    if [d.name for d in assembled[22:27]] != ["M3", "M1", "M0", "M4", "M2"]:
        raise ValueError("main FVF device identity/order differs")

    parent = assembled[22:]
    amp_nodes = {node for device in amp for node in device.nodes}
    private = amp_nodes - set(AMP_PORT_MAP)
    parent_nodes = {node for device in parent for node in device.nodes}
    private_mapping: dict[str, str] = {}
    expected = []
    for source, actual in zip(amp, assembled[:22], strict=True):
        mapped = []
        for original, observed in zip(source.nodes, actual.nodes, strict=True):
            if original in AMP_PORT_MAP:
                if observed.casefold() != AMP_PORT_MAP[original].casefold():
                    raise ValueError(f"AMP1 port mapping differs: {original}")
                mapped.append(AMP_PORT_MAP[original])
            else:
                prior = private_mapping.setdefault(original, observed)
                if prior.casefold() != observed.casefold():
                    raise ValueError(f"inconsistent private-node rename: {original}")
                mapped.append(f"AMP1::{original}")
        expected.append(CadenceDevice(source.name, tuple(mapped), source.kind))
    expected.extend(parent)
    collisions = {original: observed for original, observed in private_mapping.items()
                  if observed.casefold() in {name.casefold() for name in parent_nodes}}
    inverse_private: dict[str, list[str]] = defaultdict(list)
    for original, observed in private_mapping.items():
        inverse_private[observed.casefold()].append(original)
    private_merges = {observed: sorted(names) for observed, names in inverse_private.items()
                      if len(names) > 1}

    python_matches = None
    if python_text is not None:
        generated = parse_generated_python(python_text)
        python_matches = [(d.name, d.kind, tuple(n.casefold() for n in d.nodes)) for d in generated] == [
            (d.name, d.kind, tuple(n.casefold() for n in d.nodes)) for d in assembled
        ]
    return {
        "amp_mos_count": len(amp),
        "main_mos_count": sum(d.kind in {"nmos4", "pmos4"} for d in parent),
        "amp_interface_mapping": AMP_PORT_MAP,
        "amp_private_nodes": sorted(private),
        "parent_nodes": sorted(parent_nodes),
        "private_to_parent_aliases": collisions,
        "private_internal_merges": private_merges,
        "correctly_scoped_graph_equivalent": _partition(expected) == _partition(assembled),
        "generated_python_matches_assembled_cir": python_matches,
        "comparison_limit": "parent FVF fragment comes from assembled .cir; original schematic connectivity is not machine-readable",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amp", type=Path, required=True)
    parser.add_argument("--assembled", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.amp.read_text(encoding="utf-8"),
                   args.assembled.read_text(encoding="utf-8"),
                   args.python.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
