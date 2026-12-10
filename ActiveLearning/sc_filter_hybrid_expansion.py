"""Reviewed, source-specific 0647 candidate expansion; no physical execution."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ActiveLearning.InitializeD0.sampling import normalize_parameters
from ActiveLearning.InitializeD0.validation import validate_parameters
from ActiveLearning.data_expansion.data_expander import expand_candidates
from ActiveLearning.InitializeD0.evaluator.sc_filter_factory import SCFilterParameterizedFactory, sha256

MODE = "sc_filter_hybrid_v1"
VERSION = 1
QUOTAS = {"full_local": 4, "global": 2, "passive_focused": 2, "grouped_mos": 2}
EXPECTED_D0_SHA256 = "b92ac306cdcc90b385ca0044a18e26dd64b89a126adef2ef3bb43bcc05ed8a55"
TOPOLOGY_SHA256 = "dffcf159bf186e132d0ac607732f0b40b5ab21d822e7cc7186e1ef8f15a81e2c"
# Each pair is a source-netlist left/right counterpart, not a new matching constraint.
MOS_GROUPS = {
    "input_phi1": ("M10", "M8"),
    "transfer_phi2": ("M11", "M9"),
    "output_phi2": ("M15", "M14"),
    "sampling_reset_phi1": ("M7", "M1"),
    "transfer_reset_phi1": ("M5", "M13"),
    "input_reset_phi2": ("M4", "M12"),
}
PASSIVE_GROUPS = {
    "input_coupling": ("C5", "C0"),
    "output_feedback": ("C6", "C1"),
    "sampling_transfer": ("C4", "C2", "C7", "C3"),
    "output_load": ("R1", "R0"),
    "emitter_return": ("R3", "R2"),
}


def generator_sha256() -> str:
    return sha256(Path(__file__))


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _vector(params, names):
    if not isinstance(params, dict) or set(params) != set(names):
        return None
    try:
        values = tuple(float(params[name]) for name in names)
    except (TypeError, ValueError, KeyError):
        return None
    return values if all(math.isfinite(value) for value in values) else None


def _equivalent(left, right):
    return all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
               for a, b in zip(left, right))


class HybridCandidateExpander:
    """Use only original frozen D0 plus feedback from this isolated AL run."""

    def __init__(self, circuit_id, d0_records, *, expected_generator_sha256,
                 d0_file_sha256):
        if circuit_id != "circuit_0647" or generator_sha256() != expected_generator_sha256:
            raise ValueError("SCFilter Hybrid circuit/generator fingerprint mismatch")
        if d0_file_sha256 != EXPECTED_D0_SHA256:
            raise ValueError("SCFilter Hybrid original D0 file fingerprint mismatch")
        if len(d0_records) != 20 or [row.get("sample_id") for row in d0_records] != [
                f"d0_v3_{i:03d}" for i in range(20)]:
            raise ValueError("SCFilter Hybrid requires exactly original 20-point D0")
        if any(row.get("circuit_id") != circuit_id for row in d0_records):
            raise ValueError("SCFilter Hybrid D0 circuit identity mismatch")
        self.circuit_id = circuit_id
        self.d0_records = deepcopy(d0_records)
        self.source_sha256 = expected_generator_sha256
        self.d0_file_sha256 = d0_file_sha256

    def __call__(self, x_seed, parameter_template, *, seed, historical_records,
                 return_diagnostics=False, **unexpected):
        if unexpected or return_diagnostics is not True or type(seed) is not int:
            raise ValueError("SCFilter Hybrid expansion call contract mismatch")
        if generator_sha256() != self.source_sha256:
            raise ValueError("SCFilter Hybrid generator changed during execution")
        factory = SCFilterParameterizedFactory("circuit_0647")
        if sha256(factory.topology_path) != TOPOLOGY_SHA256:
            raise ValueError("SCFilter Hybrid topology identity mismatch")
        names = tuple(parameter_template["optimization_space"]["variables"])
        expected = set(factory.nominal_params)
        passive = {name for group in PASSIVE_GROUPS.values() for name in group}
        mos = {f"{kind}_{device}" for group in MOS_GROUPS.values()
               for device in group for kind in ("W", "L")}
        if ((parameter_template.get("circuit") or {}).get("circuit_id") != self.circuit_id
                or len(names) != 36 or set(names) != expected or expected != passive | mos
                or set(factory.bindings[i]["parameter"] for i in range(len(factory.bindings))) != expected):
            raise ValueError("SCFilter Hybrid Stage B/source binding mismatch")
        if _vector(x_seed, names) is None or validate_parameters(
                x_seed, parameter_template)["parameter_valid"] is not True:
            raise ValueError("SCFilter Hybrid seed invalid")
        if (len(historical_records) < 20 or historical_records[:20] != self.d0_records
                or any(row.get("circuit_id") != self.circuit_id for row in historical_records)
                or any(not str(row.get("sample_id", "")).startswith(
                    f"iter_{index:03d}_iter_{index:03d}_hybrid_")
                    for index, row in enumerate(historical_records[20:], start=1))):
            raise ValueError("SCFilter Hybrid D0/history identity mismatch")
        old, old_diagnostics = expand_candidates(
            x_seed, parameter_template, seed=seed,
            historical_records=historical_records, return_diagnostics=True)
        selected = ([row for row in old if row["sampling_source"] == "local"][:4]
                    + [row for row in old if row["sampling_source"] == "global"][:2])
        if len(selected) != 6:
            raise ValueError("SCFilter Hybrid legacy family quota shortfall")
        previous = [_vector(row.get("params"), names) for row in historical_records]
        previous = [row for row in previous if row is not None]
        accepted, vectors, rejected = [], [], Counter()
        anchor = {name: float(x_seed[name]) for name in names}
        normalized_anchor = normalize_parameters(anchor, parameter_template)

        def add(params, family, *, group=None, origin=None):
            vector = _vector(params, names)
            if vector is None:
                rejected["incomplete_or_nonfinite"] += 1
                return False
            if validate_parameters(params, parameter_template)["parameter_valid"] is not True:
                rejected["bounds_or_constraints"] += 1
                return False
            if any(_equivalent(vector, row) for row in previous):
                rejected["history_duplicate"] += 1
                return False
            if any(_equivalent(vector, row) for row in vectors):
                rejected["pool_duplicate"] += 1
                return False
            normalized = normalize_parameters(params, parameter_template)
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in normalized.values()):
                rejected["normalization"] += 1
                return False
            ordinal = sum(row["sampling_source"] == family for row in accepted) + 1
            modified = [name for name in names if not math.isclose(
                float(params[name]), anchor[name], rel_tol=1e-12, abs_tol=1e-15)]
            accepted.append({
                "candidate_id": f"iter_{seed-41:03d}_hybrid_{family}_{ordinal:02d}",
                "sampling_source": family,
                "params": {name: float(params[name]) for name in names},
                "normalized_params": normalized,
                "hybrid_seed": seed,
                "modified_parameters": modified,
                "normalized_distance": float(np.linalg.norm([
                    normalized[name] - normalized_anchor[name] for name in names])),
                "source_anchor": "inverse_design_x_seed",
                "group_identity": group,
                "origin_candidate_id": origin,
                "candidate_fingerprint": _digest({name: float(params[name]) for name in names}),
            })
            vectors.append(vector)
            return True

        for row in selected:
            if not add(row["params"], "full_local" if row["sampling_source"] == "local" else "global",
                       origin=row["candidate_id"]):
                raise ValueError("SCFilter Hybrid selected generic candidate failed strict dedup")

        # Finite, same-family proposals; each move keeps all non-group seed values.
        factors = (0.92, 1.08, 0.88, 1.12, 0.84, 1.16, 0.8, 1.2)
        passive_names = tuple(PASSIVE_GROUPS)
        for group_name in ("input_coupling", "output_feedback"):
            for shift in range(len(passive_names) * len(factors)):
                chosen_group = passive_names[(passive_names.index(group_name) + shift // len(factors)) % len(passive_names)]
                factor = factors[(seed + shift) % len(factors)]
                params = dict(anchor)
                for name in PASSIVE_GROUPS[chosen_group]:
                    low, high = factory.parameter_bounds[name]
                    params[name] = min(high, max(low, anchor[name] * factor))
                if add(params, "passive_focused", group=chosen_group):
                    break
            else:
                raise ValueError("SCFilter Hybrid passive_focused quota shortfall")

        group_names = tuple(MOS_GROUPS)
        for family_index in range(2):
            for shift in range(len(group_names) * len(factors)):
                chosen_group = group_names[(seed + family_index + shift // len(factors)) % len(group_names)]
                factor = factors[(seed + family_index + shift) % len(factors)]
                params = dict(anchor)
                for device in MOS_GROUPS[chosen_group]:
                    for kind in ("W", "L"):
                        name = f"{kind}_{device}"
                        low, high = factory.parameter_bounds[name]
                        params[name] = min(high, max(low, anchor[name] * factor))
                if add(params, "grouped_mos", group=chosen_group):
                    break
            else:
                raise ValueError("SCFilter Hybrid grouped_mos quota shortfall")
        counts = Counter(row["sampling_source"] for row in accepted)
        if len(accepted) != 10 or dict(counts) != QUOTAS:
            raise ValueError(f"SCFilter Hybrid fixed quota failed: {dict(counts)}")
        return accepted, {
            "expansion_strategy": MODE, "expansion_strategy_version": VERSION,
            "expansion_generator_sha256": self.source_sha256,
            "source_quotas": dict(QUOTAS), "quotas_produced": dict(counts),
            "rejected": dict(rejected), "history_size": len(historical_records),
            "d0_sha256": self.d0_file_sha256, "seed": seed,
            "legacy_diagnostics": old_diagnostics,
            "candidate_pool_ids": [row["candidate_id"] for row in accepted],
            "candidate_pool_sha256": _digest([row["candidate_fingerprint"] for row in accepted]),
            "historical_prefix_sha256": _digest([
                {"sample_id": row.get("sample_id"), "params": row.get("params")}
                for row in historical_records]),
        }
