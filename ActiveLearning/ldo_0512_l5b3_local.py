"""Deterministic L5-B3 candidates; no simulator or experiment is run here."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from ActiveLearning.InitializeD0.validation import validate_parameters


ROOT = Path(__file__).resolve().parent.parent
APPROVAL = ROOT / "ActiveLearning/circuit_types/LDO/circuit_0512_stage_ab_approval.yaml"
APPROVAL_SHA256 = "2f0d5571f509ee708bbc7487e7c2279b3f0b56afd36e92e89199ed34bcffc1b9"
PROPOSAL = ROOT / "dataset/circuit_0512/parameters/stage_ab_ideal_proposal.yaml"
PROPOSAL_SHA256 = "b35ffc9cfaf43d1fcef28db265005dc8025eb2c53cef436ec19447d936ec3c9b"
NOMINAL_SOURCE = "l5b2f_supervised_rerun/20261018T093935_676153Z"
FEEDBACK = (
    (9500.0, 9500.0), (10500.0, 10500.0),
    (10100.0, 10000.0), (9900.0, 10000.0),
    (10000.0, 10100.0), (10000.0, 9900.0),
    (9800.0, 10200.0), (10200.0, 9800.0),
)
MOS = (
    ("W_M2", 1.05), ("W_M2", 0.95),
    ("K_W_M4_M5", 1.05), ("K_W_M4_M5", 0.95),
    ("W_M6", 1.05), ("W_M6", 0.95),
    ("W_M0", 1.05), ("W_M0", 0.95),
)
MIXED_MOS = ("W_M2", "K_W_M4_M5", "W_M6", "W_M0", "L_M4", "L_M5")
DC_INACTIVE = ("R2", "C0", "C2")


def generate_l5b3_local_samples(runtime: Any, *, seed: int = 42) -> list[dict[str, Any]]:
    """Return 8+8+8 physical-space neighbors of the approved 22D nominal."""

    if runtime.circuit_type != "LDO" or runtime.circuit_id != "circuit_0512" or seed != 42:
        raise ValueError("L5-B3 requires approved LDO/circuit_0512 and seed 42")
    for path, expected in ((APPROVAL, APPROVAL_SHA256), (PROPOSAL, PROPOSAL_SHA256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"approved LDO parameter-space identity changed: {path}")
    provenance = runtime.param_template.get("provenance") or {}
    if (provenance.get("stage_ab_approval_sha256") != APPROVAL_SHA256
            or provenance.get("stage_ab_proposal_sha256") != PROPOSAL_SHA256
            or provenance.get("candidate_expansion_schema") != "ldo_shared_width_candidate_v1"):
        raise ValueError("L5-B3 AutoConfig provenance changed")
    parameters = tuple(runtime.runtime_parameters)
    nominal = {item.name: float(item.nominal) for item in parameters}
    if len(parameters) != 22 or len(nominal) != 22 or not validate_parameters(nominal, runtime.param_template)["parameter_valid"]:
        raise ValueError("L5-B3 nominal is not the approved 22D vector")
    if nominal["R0"] != 10000.0 or nominal["R1"] != 10000.0:
        raise ValueError("L5-B3 feedback nominal changed")

    samples: list[dict[str, Any]] = []

    def append(group: str, changes: dict[str, float], description: str) -> None:
        params = dict(nominal)
        params.update(changes)
        if params == nominal or not validate_parameters(params, runtime.param_template)["parameter_valid"]:
            raise ValueError("L5-B3 candidate is nominal or outside approved bounds")
        if any(params[name] != nominal[name] for name in DC_INACTIVE):
            raise ValueError("L5-B3 DC-inactive passives must remain nominal")
        physical = runtime.candidate_builder.expand_candidate(params)
        if len(physical) != 23:
            raise ValueError("L5-B3 candidate did not expand to 23 device arguments")
        normalized = {}
        for item in parameters:
            if item.scale != "log" or item.lower <= 0 or item.upper <= item.lower:
                raise ValueError("L5-B3 expects positive approved log-space parameters")
            normalized[item.name] = (math.log(params[item.name]) - math.log(item.lower)) / (
                math.log(item.upper) - math.log(item.lower)
            )
        index = 1 + sum(row["sampling_group"] == group for row in samples)
        samples.append({
            "sample_id": f"local_{group}_{index:02d}",
            "sampling_group": group,
            "perturbation_description": description,
            "nominal_reference_source": NOMINAL_SOURCE,
            "params": params,
            "physical_params": physical,
            "normalized_params": normalized,
        })

    for r0, r1 in FEEDBACK:
        append("feedback", {"R0": r0, "R1": r1}, f"R0={r0:g} ohm; R1={r1:g} ohm")
    for name, factor in MOS:
        append("mos", {name: nominal[name] * factor}, f"{name} x {factor:g}")

    rng = np.random.default_rng(seed)
    for _ in range(8):
        mos_log = rng.uniform(-0.04, 0.04, size=len(MIXED_MOS))
        common_log = float(rng.uniform(-0.02, 0.02))
        differential_log = float(rng.uniform(-0.005, 0.005))
        changes = {
            name: nominal[name] * math.exp(float(offset))
            for name, offset in zip(MIXED_MOS, mos_log)
        }
        changes["R0"] = nominal["R0"] * math.exp(common_log + differential_log)
        changes["R1"] = nominal["R1"] * math.exp(common_log - differential_log)
        append("mixed", changes, "seeded log-space U[-0.04,0.04] MOS; "
               f"R common={common_log:.17g}, differential={differential_log:.17g}")

    if len(samples) != 24 or len({tuple(row["params"].values()) for row in samples}) != 24:
        raise ValueError("L5-B3 requires 24 distinct non-nominal candidates")
    return samples
