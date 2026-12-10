"""Source-locked 0650 grouping for the existing SCFilter Hybrid V1 mode.

The completed 0647 generator remains byte-for-byte frozen. This adapter uses
the same generic V1 local/global proposals and reviewed 0650 device groups.
"""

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
from ActiveLearning.InitializeD0.evaluator.sc_filter_factory import SCFilterParameterizedFactory, sha256
from ActiveLearning.data_expansion.data_expander import expand_candidates
from ActiveLearning.sc_filter_hybrid_expansion import MODE, VERSION, QUOTAS, _digest, _equivalent, _vector


ROOT = Path(__file__).resolve().parents[1]
GROUPS_PATH = ROOT / "ActiveLearning/sc_filter_0650_groups_v1.json"
EXPECTED_D0_SHA256 = "ed6048687234c8e8b46119c0bf61057287539bd6a9582ef508c3c1e99ca55d62"
TOPOLOGY_SHA256 = "b52531c4c434d6b70d8dc5c2ad5f4ccb396a2494750f507e3a4a69de3e024979"


def grouping_sha256() -> str:
    return sha256(GROUPS_PATH)


def generator_sha256() -> str:
    """Pin every executable component used for 0650 candidate generation."""
    paths = (Path(__file__), ROOT / "ActiveLearning/sc_filter_hybrid_expansion.py",
             ROOT / "ActiveLearning/data_expansion/data_expander.py")
    return _digest([sha256(path) for path in paths])


def _reviewed_groups(factory: SCFilterParameterizedFactory, names: tuple[str, ...]):
    groups = json.loads(GROUPS_PATH.read_text(encoding="utf-8"))
    if (groups.get("schema") != "sc_filter_0650_reviewed_groups_v1"
            or groups.get("circuit_id") != "circuit_0650"
            or groups.get("source_topology_sha256") != TOPOLOGY_SHA256
            or sha256(factory.topology_path) != TOPOLOGY_SHA256):
        raise ValueError("SCFilter 0650 topology/group identity mismatch")
    source = {}
    for line in (factory.root / "topology/circuit_0650.cir").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].startswith("("):
            source[parts[0]] = line.split("(", 1)[1].split(")", 1)[0].split()
    passive = groups["passive_groups"]
    mos = groups["mos_groups"]
    if not passive or not mos:
        raise ValueError("SCFilter 0650 reviewed groups empty")
    for item in passive.values():
        if (not item.get("rationale") or not item.get("parameters")
                or set(item["parameters"]) != set(item["branches"])):
            raise ValueError("SCFilter 0650 passive group malformed")
        for name, nodes in item["branches"].items():
            if name not in names or source.get(name) != nodes:
                raise ValueError("SCFilter 0650 passive branch mismatch")
    for item in mos.values():
        if not item.get("evidence") or not item.get("devices"):
            raise ValueError("SCFilter 0650 MOS group malformed")
        for device in item["devices"]:
            if (device not in source or not device.startswith("M")
                    or f"W_{device}" not in names or f"L_{device}" not in names):
                raise ValueError("SCFilter 0650 MOS binding mismatch")
    if (set(name for item in passive.values() for name in item["parameters"])
            != {name for name in names if name.startswith("C")}
            or set(device for item in mos.values() for device in item["devices"])
            != {name[2:] for name in names if name.startswith("W_")}
            or sum(len(item["parameters"]) for item in passive.values()) != 8
            or sum(len(item["devices"]) for item in mos.values()) != 32):
        raise ValueError("SCFilter 0650 group coverage/uniqueness mismatch")
    return passive, mos


class HybridCandidateExpander:
    """Require frozen D0 parameter identities and this execution's issued feedback."""

    EXPERIMENT_ID = "sc_filter_0650_limited_al_hybrid_v1_clean_run_002"

    def __init__(self, circuit_id, d0_records, *, expected_generator_sha256,
                 expected_grouping_sha256, d0_file_sha256):
        if (circuit_id != "circuit_0650" or generator_sha256() != expected_generator_sha256
                or grouping_sha256() != expected_grouping_sha256):
            raise ValueError("SCFilter 0650 Hybrid generator/group identity mismatch")
        if d0_file_sha256 != EXPECTED_D0_SHA256:
            raise ValueError("SCFilter 0650 Hybrid D0 fingerprint mismatch")
        if (len(d0_records) != 20
                or [row.get("sample_id") for row in d0_records]
                != [f"d0_v3_{index:03d}" for index in range(20)]
                or any(row.get("circuit_id") != circuit_id for row in d0_records)):
            raise ValueError("SCFilter 0650 Hybrid requires original 20-point D0")
        self.circuit_id = circuit_id
        self.d0_records = deepcopy(d0_records)
        self.d0_identity = tuple(
            (row["circuit_id"], row["sample_id"], _digest(row["params"]))
            for row in d0_records
        )
        self.issued_candidates = {}
        self.experiment_id = self.EXPERIMENT_ID
        self.source_sha256 = expected_generator_sha256
        self.group_sha256 = expected_grouping_sha256
        self.d0_file_sha256 = d0_file_sha256

    def __call__(self, x_seed, parameter_template, *, seed, historical_records,
                 return_diagnostics=False, **unexpected):
        if unexpected or return_diagnostics is not True or type(seed) is not int:
            raise ValueError("SCFilter 0650 Hybrid expansion call contract mismatch")
        if generator_sha256() != self.source_sha256 or grouping_sha256() != self.group_sha256:
            raise ValueError("SCFilter 0650 Hybrid source/group changed during execution")
        factory = SCFilterParameterizedFactory(self.circuit_id)
        names = tuple(parameter_template["optimization_space"]["variables"])
        if ((parameter_template.get("circuit") or {}).get("circuit_id") != self.circuit_id
                or len(names) != 72 or set(names) != set(factory.nominal_params)
                or {binding["parameter"] for binding in factory.bindings} != set(names)
                or "VCONT1" in names):
            raise ValueError("SCFilter 0650 Stage B/source binding mismatch")
        passive, mos = _reviewed_groups(factory, names)
        if (_vector(x_seed, names) is None
                or validate_parameters(x_seed, parameter_template)["parameter_valid"] is not True):
            raise ValueError("SCFilter 0650 Hybrid seed invalid")
        d0_prefix = historical_records[:20]
        try:
            prefix_identity = tuple(
                (row.get("circuit_id"), row.get("sample_id"), _digest(row["params"]))
                for row in d0_prefix
            )
        except (KeyError, TypeError, ValueError):
            prefix_identity = ()
        feedback_valid = True
        for index, row in enumerate(historical_records[20:], start=1):
            expected = self.issued_candidates.get(index)
            sample_id = row.get("sample_id")
            candidate_id = (sample_id[len(f"iter_{index:03d}_"):] if isinstance(sample_id, str)
                            and sample_id.startswith(f"iter_{index:03d}_") else None)
            try:
                params_identity = _digest(row["params"])
            except (KeyError, TypeError, ValueError):
                params_identity = None
            if (expected is None or candidate_id not in expected
                    or params_identity != expected[candidate_id]
                    or row.get("iteration") != index
                    or row.get("source") != "active_learning_query"
                    or row.get("circuit_id") != self.circuit_id
                    or row.get("al_experiment_id") != self.experiment_id
                    or not isinstance(row.get("status"), dict)
                    or not isinstance(row.get("metrics"), dict)):
                feedback_valid = False
                break
        if (len(historical_records) < 20 or len(historical_records) > 25
                or prefix_identity != self.d0_identity or not feedback_valid
                or len(historical_records[20:]) != seed - 42):
            raise ValueError("SCFilter 0650 Hybrid D0/history identity mismatch")
        generic, generic_diagnostics = expand_candidates(
            x_seed, parameter_template, seed=seed,
            historical_records=historical_records, return_diagnostics=True)
        old = ([row for row in generic if row["sampling_source"] == "local"][:4]
               + [row for row in generic if row["sampling_source"] == "global"][:2])
        if len(old) != 6:
            raise ValueError("SCFilter 0650 Hybrid local/global quota shortfall")
        previous = [_vector(row.get("params"), names) for row in historical_records]
        previous = [row for row in previous if row is not None]
        accepted, vectors, rejected = [], [], Counter()
        anchor = {name: float(x_seed[name]) for name in names}
        normalized_anchor = normalize_parameters(anchor, parameter_template)

        def add(params, family, *, group=None, origin=None, devices=None):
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
            if any(not math.isfinite(value) or not 0 <= value <= 1
                   for value in normalized.values()):
                rejected["normalization"] += 1
                return False
            ordinal = sum(row["sampling_source"] == family for row in accepted) + 1
            modified = [name for name in names if not math.isclose(
                float(params[name]), anchor[name], rel_tol=1e-12, abs_tol=1e-15)]
            accepted.append({
                "candidate_id": f"iter_{seed - 41:03d}_hybrid_{family}_{ordinal:02d}",
                "sampling_source": family, "family": family,
                "params": {name: float(params[name]) for name in names},
                "normalized_params": normalized, "hybrid_seed": seed,
                "modified_parameters": modified,
                "modified_before_after": {name: [anchor[name], float(params[name])] for name in modified},
                "normalized_distance": float(np.linalg.norm([
                    normalized[name] - normalized_anchor[name] for name in names])),
                "source_anchor": "inverse_design_x_seed", "group_identity": group,
                "group_devices": list(devices or ()), "origin_candidate_id": origin,
                "candidate_fingerprint": _digest({name: float(params[name]) for name in names}),
            })
            vectors.append(vector)
            return True

        for row in old:
            family = "full_local" if row["sampling_source"] == "local" else "global"
            if not add(row["params"], family, origin=row["candidate_id"]):
                raise ValueError(f"SCFilter 0650 Hybrid {family} quota shortfall: duplicate/invalid")
        factors = (0.92, 1.08, 0.88, 1.12, 0.84, 1.16, 0.8, 1.2)
        for family, groups in (("passive_focused", passive), ("grouped_mos", mos)):
            group_names = tuple(groups)
            for slot in range(2):
                for shift in range(len(group_names) * len(factors)):
                    group = group_names[(seed + slot + shift // len(factors)) % len(group_names)]
                    factor = factors[(seed + slot + shift) % len(factors)]
                    devices = groups[group].get("devices", [])
                    members = (groups[group]["parameters"] if family == "passive_focused"
                               else [f"{kind}_{device}" for device in devices for kind in ("W", "L")])
                    params = dict(anchor)
                    for name in members:
                        low, high = factory.parameter_bounds[name]
                        params[name] = min(high, max(low, anchor[name] * factor))
                    if add(params, family, group=group, devices=devices):
                        break
                else:
                    raise ValueError(f"SCFilter 0650 Hybrid {family} quota shortfall")
        counts = Counter(row["sampling_source"] for row in accepted)
        if len(accepted) != 10 or dict(counts) != QUOTAS:
            raise ValueError(f"SCFilter 0650 Hybrid fixed quota shortfall: {dict(counts)}")
        self.issued_candidates[seed - 41] = {
            row["candidate_id"]: row["candidate_fingerprint"] for row in accepted
        }
        return accepted, {
            "expansion_strategy": MODE, "expansion_strategy_version": VERSION,
            "expansion_generator_sha256": self.source_sha256,
            "grouping_sha256": self.group_sha256,
            "source_quotas": dict(QUOTAS), "quotas_produced": dict(counts),
            "rejected": dict(rejected), "history_size": len(historical_records),
            "d0_sha256": self.d0_file_sha256, "seed": seed,
            "legacy_diagnostics": generic_diagnostics,
            "candidate_pool_ids": [row["candidate_id"] for row in accepted],
            "candidate_pool_sha256": _digest([row["candidate_fingerprint"] for row in accepted]),
            "historical_prefix_sha256": _digest([
                {"sample_id": row.get("sample_id"), "params": row.get("params")}
                for row in historical_records]),
        }
