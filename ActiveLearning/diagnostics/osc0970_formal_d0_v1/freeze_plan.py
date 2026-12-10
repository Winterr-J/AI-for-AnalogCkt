"""Offline-only reduced-space 0970 V3 candidate freeze. Never imports a SPICE backend."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import yaml

from ActiveLearning.InitializeD0.sampling.initial_sampler import (
    generate_v3_physical_local_global_samples,
)
from ActiveLearning.onboarding.oscillator_parameters import OscillatorCandidateSchema


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "ActiveLearning/experiments/Oscillator/circuit_0970/formal_d0_v1.yaml"
MANIFEST = CONFIG.with_name("formal_d0_v1_candidate_manifest.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _connectivity(lines: str, names: set[str]) -> dict[str, tuple[str, ...]]:
    result = {}
    for line in lines.splitlines():
        parts = line.split()
        if parts and parts[0].upper() in names:
            name = parts[0].upper()
            count = 3 if name.startswith("Q") else 2
            # Source Q notation includes the bulk as a fourth node.
            if name.startswith("Q"):
                count = 4
            result[name] = tuple(node.lower().replace("vss", "0")
                                 for node in parts[1:1 + count])
    return result


def build_plan() -> dict:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if (config["status"] != "FROZEN_PARAMETER_PLAN_NONEXECUTABLE"
            or config["physical_execution_authorized"] is not False
            or config["frequency_target_hz"] is not None
            or config["target_status"] != "UNSET_POST_D0_CALIBRATION_REQUIRED"):
        raise ValueError("0970 target/execution gate changed")
    schema = OscillatorCandidateSchema("circuit_0970")
    if (_sha(ROOT / config["source_fixture"]) != config["fixture_sha256"]
            or schema.measurement.fixture_sha256 != config["fixture_sha256"]):
        raise ValueError("0970 fixture identity changed")
    space = config["optimization_space"]
    selected = space["ordered_variables"]
    bounds = space["approved_bounds"]
    if (selected != ["L0_L_h", "C0_C_f"] or space["dimension"] != 2
            or list(bounds) != selected
            or space["tied_equalities"] != [["L0_L_h", "L1_L_h"],
                                            ["C0_C_f", "C1_C_f"]]):
        raise ValueError("0970 reduced-space identity changed")
    full_nominal = schema.nominal_candidate()
    if (set(space["frozen_primitives"]) != set(full_nominal) -
            {"L0_L_h", "L1_L_h", "C0_C_f", "C1_C_f"}):
        raise ValueError("0970 frozen primitive set changed")
    for name, value in space["frozen_primitives"].items():
        if value != full_nominal[name]:
            raise ValueError(f"0970 frozen nominal changed: {name}")
    template = {"optimization_space": {"variables": selected}, "parameters": []}
    for name in selected:
        entry = bounds[name]
        if not (entry["nominal"] == full_nominal[name]
                and entry["lower"] == entry["nominal"] / 2
                and entry["upper"] == entry["nominal"] * 2
                and entry["scale"] == "log"):
            raise ValueError(f"0970 approved bound changed: {name}")
        template["parameters"].append({
            "name": name, "variable_type": "continuous", "nominal": entry["nominal"],
            "nominal_value": entry["nominal"],
            "admissible_range": {"lower": entry["lower"], "upper": entry["upper"]},
        })
    sampling = config["sampling"]
    if sampling != {"mode": "v3", "seed": 42, "n_samples": 20, "n_nominal": 1,
                    "n_local": 10, "n_global": 9, "local_factor": 1.25,
                    "global_sampling_scale": "log", "sample_in_reduced_space": True}:
        raise ValueError("0970 sampling contract changed")
    samples = generate_v3_physical_local_global_samples(
        template, n_local=10, n_global=9, local_factor=1.25, seed=42,
        center_params={name: bounds[name]["nominal"] for name in selected},
        global_scale="log")
    source = (ROOT / "dataset/circuit_0970/topology/circuit_0970.cir").read_text(encoding="utf-8")
    original = {}
    for line in source.splitlines():
        match = re.match(r"^(\w+)\s+\(([^)]+)\)", line)
        if match:
            original[match.group(1).upper()] = tuple(
                node.lower().replace("vss", "0") for node in match.group(2).split())
    if len(original) != 13:
        raise ValueError("0970 source topology changed")
    rows = []
    for index, sample in enumerate(samples):
        reduced = sample["params"]
        full = dict(full_nominal)
        full.update(reduced)
        full["L1_L_h"] = reduced["L0_L_h"]
        full["C1_C_f"] = reduced["C0_C_f"]
        if (not all(math.isfinite(v) and v > 0 for v in full.values())
                or any(not bounds[n]["lower"] <= reduced[n] <= bounds[n]["upper"]
                       for n in selected)
                or full["L0_L_h"] != full["L1_L_h"]
                or full["C0_C_f"] != full["C1_C_f"]):
            raise ValueError(f"invalid 0970 candidate {index}")
        schema.validate(full)
        if schema.deserialize(schema.serialize(full)) != full:
            raise ValueError(f"0970 native serialization changed at {index}")
        deck = str(schema.build_circuit(full))
        if _connectivity(deck, set(original)) != original:
            raise ValueError(f"0970 topology changed at {index}")
        if (".model NPN_IDEAL NPN" not in deck
                or "PWL(0 0 1e-07 3.3 1e-06 3.3)" not in deck):
            raise ValueError(f"0970 model/supply changed at {index}")
        rows.append({
            "sample_id": sample["sample_id"],
            "sampling_source": "nominal" if index == 0 else sample["sampling_source"],
            "reduced_params": reduced,
            "params": {name: full[name] for name in space["full_native_order"]},
            "candidate_sha256": schema.candidate_sha256(full),
            "parameter_valid": True,
            "topology_valid": True,
        })
    if (len(rows) != 20 or len({row["sample_id"] for row in rows}) != 20
            or len({row["candidate_sha256"] for row in rows}) != 20
            or [row["sampling_source"] for row in rows] !=
            ["nominal"] + ["local"] * 10 + ["global"] * 9
            or rows[0]["params"] != full_nominal):
        raise ValueError("0970 frozen candidate composition/identity invalid")
    return {
        "schema": "osc0970_formal_d0_v1_offline_parameter_plan",
        "status": config["status"],
        "experiment_id": config["experiment_id"],
        "config_sha256": _sha(CONFIG),
        "native_candidate_schema_sha256": schema.schema_sha256,
        "fixture_sha256": config["fixture_sha256"],
        "source_topology_sha256": _sha(ROOT / "dataset/circuit_0970/topology/circuit_0970.cir"),
        "sampling": sampling,
        "ordered_reduced_variables": selected,
        "ordered_native_variables": space["full_native_order"],
        "candidates": rows,
    }


if __name__ == "__main__":
    payload = (json.dumps(build_plan(), indent=2, ensure_ascii=False,
                          allow_nan=False) + "\n").encode("utf-8")
    if MANIFEST.exists() and MANIFEST.read_bytes() != payload:
        raise SystemExit("frozen 0970 manifest differs; refusing overwrite")
    if not MANIFEST.exists():
        MANIFEST.write_bytes(payload)
    print(f"validated {len(build_plan()['candidates'])} offline candidates; manifest={MANIFEST}")
