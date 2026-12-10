"""Isolated 0269 Hybrid candidate generator; never changes formal 20D space."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from copy import deepcopy

from ActiveLearning.InitializeD0.sampling import normalize_parameters
from ActiveLearning.InitializeD0.validation import validate_parameters
from ActiveLearning.data_expansion.data_expander import expand_candidates


MODE = "sc_amplifier_0269_hybrid_v1"
VERSION = "1"
QUOTAS = {"local": 4, "global": 2, "cap_focused": 2, "grouped_mos": 2}
TOPOLOGY_SHA256 = "c6bb456b0915a4dd0eb43f1439940877b658448583272fc9394bcdd66da5b03e"
ROOT = Path(__file__).resolve().parents[1]
TOPOLOGY = ROOT / "dataset/circuit_0269/topology/circuit_0269.cir"
# Verified by mirrored endpoints and device roles in the original netlist:
# phi2 NMOS switches, output-core NMOS, phi1 PMOS switches, PMOS bias loads.
MOS_GROUPS = (("M4", "M2"), ("M3", "M5"), ("M7", "M1"), ("M8", "M9"))
CAP_GROUPS = {"feedback": ("C0_C_f", "C1_C_f"),
              "sampling": ("C2_C_f", "C3_C_f")}
LOG_STEPS = (math.log(1.15), math.log(1.10), math.log(1.05))
MOS_FACTORS = (1.10, 0.90, 1.05, 0.95)


def generator_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _vector(params, names):
    if not isinstance(params, dict) or set(params) != set(names):
        return None
    try:
        values = tuple(float(params[name]) for name in names)
    except (TypeError, ValueError, KeyError):
        return None
    return values if all(math.isfinite(value) and value > 0 for value in values) else None


def _same(left, right):
    return all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
               for a, b in zip(left, right))


def _check_template(template):
    if (template.get("circuit") or {}).get("circuit_id") != "circuit_0269":
        raise ValueError("Hybrid generator is restricted to circuit_0269")
    if hashlib.sha256(TOPOLOGY.read_bytes()).hexdigest() != TOPOLOGY_SHA256:
        raise ValueError("source topology changed; re-audit MOS groups")
    expected = {f"{device}_{kind}_um" for group in MOS_GROUPS
                for device in group for kind in ("W", "L")}
    expected.update(name for group in CAP_GROUPS.values() for name in group)
    names = tuple(template["optimization_space"]["variables"])
    if len(names) != 20 or set(names) != expected:
        raise ValueError("Hybrid generator requires the frozen 20D parameter inventory")
    return names


def hybrid_expand(x_seed, template, *, seed, historical_records,
                  return_diagnostics=False, **unexpected):
    if unexpected or return_diagnostics is not True:
        raise ValueError("Hybrid expansion call contract mismatch")
    names = _check_template(template)
    if _vector(dict(x_seed), names) is None:
        raise ValueError("Hybrid x_seed must be a complete positive 20D vector")
    base = {name: float(x_seed[name]) for name in names}
    standard, standard_diagnostics = expand_candidates(
        x_seed, template, seed=seed, historical_records=historical_records,
        return_diagnostics=True,
    )
    selected_standard = ([item for item in standard if item["sampling_source"] == "local"][:4] +
                         [item for item in standard if item["sampling_source"] == "global"][:2])
    if Counter(item["sampling_source"] for item in selected_standard) != {"local": 4, "global": 2}:
        raise ValueError("standard expansion cannot supply 4 local + 2 global")
    history = [_vector(row.get("params"), names) for row in historical_records]
    history = [item for item in history if item is not None]
    candidates, accepted_vectors, rejected = [], [], Counter()

    def add(params, source, detail=None):
        vector = _vector(params, names)
        if vector is None:
            rejected["incomplete"] += 1
            return False
        if validate_parameters(params, template)["parameter_valid"] is not True:
            rejected["stage_b_or_constraints"] += 1
            return False
        if any(_same(vector, item) for item in history):
            rejected["historical_duplicate"] += 1
            return False
        if any(_same(vector, item) for item in accepted_vectors):
            rejected["within_pool_duplicate"] += 1
            return False
        index = sum(item["sampling_source"] == source for item in candidates)
        candidate = {"candidate_id": f"hybrid_{source}_{index:02d}",
                     "sampling_source": source,
                     "params": {name: float(params[name]) for name in names},
                     "normalized_params": normalize_parameters(params, template)}
        if detail:
            candidate.update(detail)
        candidates.append(candidate)
        accepted_vectors.append(vector)
        return True

    for item in selected_standard:
        if not add(item["params"], item["sampling_source"],
                   {"origin_candidate_id": item["candidate_id"]}):
            raise ValueError("standard candidate conflicted with Hybrid duplicate/domain gates")

    # Two independent group-preserving log moves around the *current seed*.
    # The ordered fallback remains bounded and never clips a Stage B bound.
    for group_name, direction in (("feedback", -1), ("sampling", 1)):
        for step in (*LOG_STEPS, *(-value for value in LOG_STEPS)):
            params = dict(base)
            factor = math.exp(direction * step)
            for name in CAP_GROUPS[group_name]:
                params[name] = base[name] * factor
            if add(params, "cap_focused", {"cap_group": group_name,
                                            "log_shift": direction * step}):
                break
        else:
            raise ValueError(f"no legal cap_focused candidate for {group_name}")

    # Coherent W-only moves of source-verified symmetric branches. L and other
    # dimensions remain at seed values; no new equality constraints are added.
    proposals = [(group, factor) for group in MOS_GROUPS for factor in MOS_FACTORS]
    offset = int(seed) % len(proposals)
    proposals = proposals[offset:] + proposals[:offset]
    used_groups = set()
    for group, factor in proposals:
        if sum(item["sampling_source"] == "grouped_mos" for item in candidates) == 2:
            break
        if group in used_groups:
            continue
        params = dict(base)
        for device in group:
            params[f"{device}_W_um"] = base[f"{device}_W_um"] * factor
        if add(params, "grouped_mos", {"mos_group": list(group), "width_factor": factor}):
            used_groups.add(group)
    if Counter(item["sampling_source"] for item in candidates) != QUOTAS:
        raise ValueError(f"Hybrid quotas unavailable: {dict(Counter(item['sampling_source'] for item in candidates))}")
    return candidates, {"expansion_strategy": MODE, "expansion_strategy_version": VERSION,
                        "expansion_generator_sha256": generator_sha256(),
                        "source_quotas": dict(QUOTAS),
                        "standard_diagnostics": standard_diagnostics,
                        "hybrid_rejected": dict(rejected),
                        "candidate_pool_sha256": hashlib.sha256(json.dumps(
                            [{"candidate_id": item["candidate_id"], "sampling_source": item["sampling_source"],
                              "params": item["params"]} for item in candidates],
                            sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()}


class HybridCandidateExpander:
    """Runtime binder for the existing 0269 D0 and a source-pinned generator."""

    def __init__(self, circuit_id, d0_records, *, expected_generator_sha256):
        if circuit_id != "circuit_0269" or generator_sha256() != expected_generator_sha256:
            raise ValueError("0269 Hybrid generator identity mismatch")
        if (len(d0_records) != 20 or
                {row.get("sample_id") for row in d0_records} !=
                {f"d0_v3_{index:03d}" for index in range(20)} or
                any(row.get("circuit_id") != circuit_id for row in d0_records)):
            raise ValueError("0269 Hybrid requires the frozen 20-point D0")
        self.d0_params = [deepcopy(row["params"]) for row in d0_records]
        self.source_sha256 = expected_generator_sha256

    def __call__(self, x_seed, parameter_template, *, seed, historical_records,
                 return_diagnostics=False, **unexpected):
        if generator_sha256() != self.source_sha256:
            raise ValueError("0269 Hybrid generator changed during execution")
        if (len(historical_records) < 20 or
                [row.get("params") for row in historical_records[:20]] != self.d0_params):
            raise ValueError("0269 Hybrid D0/history parameter identity mismatch")
        return hybrid_expand(x_seed, parameter_template, seed=seed,
                             historical_records=historical_records,
                             return_diagnostics=return_diagnostics, **unexpected)
