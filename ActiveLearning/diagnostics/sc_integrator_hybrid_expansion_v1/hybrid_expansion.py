"""Offline-only SCIntegrator hybrid candidate expansion prototype.

This module is deliberately not imported by the AL runtime. It reuses, but does
not change, the frozen generic V1 expansion for its six legacy candidates.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

from ActiveLearning.InitializeD0.sampling import normalize_parameters
from ActiveLearning.InitializeD0.validation import validate_parameters
from ActiveLearning.data_expansion.data_expander import expand_candidates


# Source-verified groups from sc_integrator_profiling_v2.py::GROUPS.
GROUPS = {
    "circuit_0662": ((11, 10), (9, 8), (5, 4, 7, 6), (1, 0, 3, 2)),
    "circuit_0644": ((15, 14, 13, 12), (9, 8), (5, 4, 7, 6), (1, 0, 3, 2)),
}
CAPS = {"circuit_0662": ("C0", "C4"), "circuit_0644": ("C0", "C1")}
QUOTAS = {"full_local": 4, "global": 2, "cap_focused": 2, "grouped_mos": 2}
RATIOS = (0.14, 0.13, 0.15, 0.12, 0.16, 0.135, 0.145, 0.125, 0.155)
FACTORS = (0.9, 1.1, 0.85, 1.15, 0.8, 1.2)


def _vector(params, names):
    if not isinstance(params, Mapping) or set(params) != set(names):
        return None
    try:
        result = tuple(float(params[name]) for name in names)
    except (TypeError, ValueError, KeyError):
        return None
    return result if all(math.isfinite(x) for x in result) else None


def _same(left, right):
    return all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
               for a, b in zip(left, right))


def _reference(d0_records, names):
    if not d0_records or any(
        not str(row.get("sample_id", "")).startswith("d0_v3_") for row in d0_records
    ):
        raise ValueError("reference set must contain only original D0 V3 records")
    valid = [row for row in d0_records if
             row.get("status", {}).get("parameter_valid") is True and
             row.get("status", {}).get("simulation_valid") is True and
             row.get("status", {}).get("functional_valid") is True and
             _vector(row.get("params"), names) is not None]
    valid.sort(key=lambda row: (row["sample_id"] != "d0_v3_000", row["sample_id"]))
    if not valid:
        raise ValueError("no functional-valid original D0 reference")
    return valid[0]


def hybrid_expand(x_seed: Mapping[str, float], parameter_template: Mapping,
                  d0_records: Sequence[Mapping], historical_records: Sequence[Mapping],
                  *, seed: int) -> tuple[list[dict], dict]:
    """Return exactly 4+2+2+2 full-vector candidates, else fail explicitly."""
    circuit_id = parameter_template["circuit"]["circuit_id"]
    if circuit_id not in GROUPS:
        raise ValueError("unsupported SCIntegrator topology")
    names = tuple(parameter_template["optimization_space"]["variables"])
    mos = {f"{kind}_M{device}" for group in GROUPS[circuit_id]
           for device in group for kind in ("W", "L")}
    if set(names) != mos | set(CAPS[circuit_id]):
        raise ValueError("template does not match source-verified topology inventory")
    if _vector(x_seed, names) is None:
        raise ValueError("incomplete x_seed")
    reference = _reference(d0_records, names)
    base = {name: float(reference["params"][name]) for name in names}
    old, old_diagnostics = expand_candidates(
        x_seed, parameter_template, seed=seed,
        historical_records=historical_records, return_diagnostics=True,
    )
    selected = ([row for row in old if row["sampling_source"] == "local"][:4] +
                [row for row in old if row["sampling_source"] == "global"][:2])
    if len(selected) != 6:
        raise ValueError("legacy expansion cannot satisfy 4 local + 2 global quota")
    history = []
    for row in (*d0_records, *historical_records):
        # Hybrid is stricter than generic V1: an attempted but failed vector
        # is still an evaluated historical point and must not be proposed again.
        vector = _vector(row.get("params"), names)
        if vector is not None:
            history.append(vector)
    accepted = []
    vectors = []
    rejected = Counter()

    def add(params, source, detail=None):
        vector = _vector(params, names)
        if vector is None:
            rejected["incomplete"] += 1
            return False
        if validate_parameters(params, parameter_template)["parameter_valid"] is not True:
            rejected["stage_b_or_constraints"] += 1
            return False
        if any(_same(vector, prior) for prior in history):
            rejected["historical_duplicate"] += 1
            return False
        if any(_same(vector, prior) for prior in vectors):
            rejected["pool_duplicate"] += 1
            return False
        index = sum(row["sampling_source"] == source for row in accepted)
        row = {
            "candidate_id": f"hybrid_{source}_{index:02d}",
            "sampling_source": source,
            "params": {name: float(params[name]) for name in names},
            "normalized_params": normalize_parameters(params, parameter_template),
        }
        if detail:
            row.update(detail)
        accepted.append(row)
        vectors.append(vector)
        return True

    for old_row in selected:
        source = "full_local" if old_row["sampling_source"] == "local" else "global"
        if not add(old_row["params"], source,
                   {"origin_candidate_id": old_row["candidate_id"]}):
            raise ValueError("selected legacy candidate failed hybrid integrity check")

    cs, cf = CAPS[circuit_id]
    # Two distinct, deterministic one-capacitor moves; finite ordered fallback
    # only within the same source quota, never another strategy.
    for mode in ("cs_only", "cf_only"):
        for ratio in RATIOS:
            params = dict(base)
            if mode == "cs_only":
                params[cs] = base[cf] * ratio
            else:
                params[cf] = base[cs] / ratio
            if add(params, "cap_focused", {"reference_sample_id": reference["sample_id"],
                                           "cap_mode": mode, "target_ratio": ratio}):
                break
        else:
            raise ValueError(f"cap_focused quota unavailable: {mode}")

    # Group membership is source-verified; correlated W moves are merely a
    # sampling choice, not a new Stage B matching constraint. L stays fixed.
    proposals = [(i, factor) for i in range(len(GROUPS[circuit_id])) for factor in FACTORS]
    offset = seed % len(proposals)
    proposals = proposals[offset:] + proposals[:offset]
    for group_index, factor in proposals:
        if sum(row["sampling_source"] == "grouped_mos" for row in accepted) == 2:
            break
        params = dict(base)
        for device in GROUPS[circuit_id][group_index]:
            name = f"W_M{device}"
            params[name] = base[name] * factor
        add(params, "grouped_mos", {"reference_sample_id": reference["sample_id"],
                                     "group": group_index + 1, "width_factor": factor})
    if sum(row["sampling_source"] == "grouped_mos" for row in accepted) != 2:
        raise ValueError("grouped_mos quota unavailable")
    counts = Counter(row["sampling_source"] for row in accepted)
    if len(accepted) != 10 or dict(counts) != QUOTAS:
        raise ValueError(f"hybrid fixed quota failed: {dict(counts)}")
    return accepted, {"reference_sample_id": reference["sample_id"],
                      "legacy_diagnostics": old_diagnostics, "rejected": dict(rejected)}
