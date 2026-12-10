"""Explicit, fail-closed runtime adapter for the SCIntegrator hybrid V1 pool."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

from ActiveLearning.diagnostics.sc_integrator_hybrid_expansion_v1 import (
    hybrid_expansion as prototype,
)


MODE = "sc_integrator_hybrid_v1"
VERSION = "1"
QUOTAS = dict(prototype.QUOTAS)


def generator_sha256():
    return hashlib.sha256(Path(prototype.__file__).read_bytes()).hexdigest()


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class HybridCandidateExpander:
    """Bind exactly one original independent D0 to the offline-validated generator."""

    def __init__(self, circuit_id, d0_records, *, expected_generator_sha256):
        if circuit_id not in prototype.GROUPS:
            raise ValueError("unsupported SCIntegrator hybrid circuit")
        if generator_sha256() != expected_generator_sha256:
            raise ValueError("SCIntegrator hybrid generator source fingerprint mismatch")
        if (len(d0_records) != 20 or
                {row.get("sample_id") for row in d0_records} !=
                {f"d0_v3_{i:03d}" for i in range(20)} or
                any(row.get("circuit_id") != circuit_id for row in d0_records)):
            raise ValueError("SCIntegrator hybrid requires the original 20-point D0")
        self.circuit_id = circuit_id
        self.d0_records = deepcopy(d0_records)
        self.source_sha256 = expected_generator_sha256

    def __call__(self, x_seed, parameter_template, *, seed, historical_records,
                 return_diagnostics=False, **unexpected):
        if unexpected or return_diagnostics is not True:
            raise ValueError("SCIntegrator hybrid expansion call contract mismatch")
        if generator_sha256() != self.source_sha256:
            raise ValueError("SCIntegrator hybrid generator changed during execution")
        if ((parameter_template.get("circuit") or {}).get("circuit_id") != self.circuit_id
                or len(historical_records) < 20
                or historical_records[:20] != self.d0_records):
            raise ValueError("SCIntegrator hybrid D0/history identity mismatch")
        candidates, diagnostics = prototype.hybrid_expand(
            x_seed, parameter_template, self.d0_records, historical_records,
            seed=seed,
        )
        source_counts = Counter(item["sampling_source"] for item in candidates)
        if len(candidates) != 10 or dict(source_counts) != QUOTAS:
            raise ValueError("SCIntegrator hybrid candidate quota mismatch")
        pool_identity = [{"candidate_id": item["candidate_id"],
                          "source": item["sampling_source"],
                          "params": item["params"]} for item in candidates]
        return candidates, {
            **diagnostics,
            "expansion_strategy": MODE,
            "expansion_strategy_version": VERSION,
            "expansion_generator_sha256": self.source_sha256,
            "source_quotas": dict(QUOTAS),
            "candidate_pool_ids": [item["candidate_id"] for item in candidates],
            "candidate_pool_sha256": _digest(pool_identity),
            "historical_prefix_sha256": _digest([
                {"sample_id": row.get("sample_id"), "params": row.get("params"),
                 "status": row.get("status")} for row in historical_records
            ]),
        }
