"""Chunked full-bank retrieval followed by the unchanged shared MMR."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from time import perf_counter

import numpy as np

from ActiveLearning.common.mmr import select_mmr
from .candidate_bank import _check, positive_integer
from .geometry import Geometry

DEFAULT_SHORTLIST_SIZE = 5_000
DEFAULT_SELECTED_COUNT = 5
DEFAULT_MMR_LAMBDA = .7


def _nearest(distances, count):
    """Partial selection with deterministic membership even at boundary ties."""
    count = min(count, len(distances))
    subset = np.argpartition(distances, count - 1)[:count]
    boundary = np.max(distances[subset])
    below = np.flatnonzero(distances < boundary)
    tied = np.flatnonzero(distances == boundary)[:count - len(below)]
    indices = np.concatenate((below, tied))
    return indices[np.lexsort((indices, distances[indices]))]


def retrieve_shortlist(bank, x_seed, parameter_template, *, shortlist_size=DEFAULT_SHORTLIST_SIZE,
                       excluded_bank_indices=(), evaluated_records=(), chunk_size=65536,
                       max_validation_candidates=None):
    """Return exactly M eligible objects or raise (never silently shrink M).

    Full distance storage is O(N); temporary distance work is O(chunk_size*d).
    Validation progresses through geometrically increasing nearest prefixes.
    An optional cap bounds Python validation work and fails explicitly.
    Evaluated history excludes parameter matches regardless of validity flags.
    """
    m = positive_integer(shortlist_size, "shortlist_size")
    chunk_size = positive_integer(chunk_size, "chunk_size")
    geometry = Geometry(parameter_template)
    seed = geometry.to_features(x_seed)
    _check(bank, geometry)
    n = len(bank.features)
    if m > n:
        raise ValueError("shortlist_size exceeds bank size")
    cap = n if max_validation_candidates is None else positive_integer(
        max_validation_candidates, "max_validation_candidates")
    excluded = set(excluded_bank_indices)
    for index in excluded:
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < n:
            raise ValueError("Excluded bank index outside bank")
    history = []
    for record in evaluated_records:
        if not isinstance(record, Mapping):
            raise ValueError("Evaluated history must contain parameter records")
        if "bank_index" in record:
            index = record["bank_index"]
            if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < n:
                raise ValueError("History bank index outside bank")
            excluded.add(index)
        params = record.get("params")
        if params is not None:
            try:
                vector = np.asarray([params[name] for name in geometry.order], dtype=float)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Incomplete evaluated parameter history") from error
            if not np.all(np.isfinite(vector)):
                raise ValueError("Non-finite evaluated parameter history")
            history.append(vector)
        elif "bank_index" not in record:
            raise ValueError("Evaluated record needs params or bank_index")
    history = np.asarray(history, dtype=float)
    distances = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        delta = np.asarray(bank.features[start:start + chunk_size], dtype=np.float64) - seed
        distances[start:start + len(delta)] = np.sqrt(np.einsum('ij,ij->i', delta, delta))
    if excluded:
        distances[list(excluded)] = np.inf
    accepted, vectors = [], set()
    seen = set()
    prefix_size, inspected = min(n, m), 0
    while True:
        for index in _nearest(distances, prefix_size):
            index = int(index)
            if index in seen or not np.isfinite(distances[index]):
                continue
            if inspected >= cap:
                raise ValueError(f"Validation budget exhausted; only {len(accepted)} eligible shortlist candidates")
            seen.add(index)
            inspected += 1
            features = bank.features[index]
            params = geometry.to_physical(features)
            if not geometry.validate(params)["parameter_valid"]:
                continue
            vector = np.asarray([params[name] for name in geometry.order])
            if history.size and np.any(np.all(np.isclose(history, vector, rtol=1e-12, atol=1e-15), axis=1)):
                continue
            key = tuple(vector)
            if key in vectors:
                continue
            vectors.add(key)
            distance = float(distances[index])
            accepted.append({"candidate_id": f"bank_{index:010d}",
                             "sampling_source": "global_candidate_bank", "bank_index": index,
                             "params": params, "normalized_params": geometry.normalize(params),
                             "distance_to_seed": distance, "seed_relevance": 1. / (1. + distance),
                             "feature_vector": features.tolist()})
            if len(accepted) == m:
                return accepted
        if prefix_size == n:
            raise ValueError(f"Insufficient eligible candidates: need shortlist M={m}, found {len(accepted)}")
        prefix_size = min(n, 2 * prefix_size)


def select_candidates(bank, x_seed, parameter_template, *, shortlist_size=DEFAULT_SHORTLIST_SIZE,
                      selected_count=DEFAULT_SELECTED_COUNT, mmr_lambda=DEFAULT_MMR_LAMBDA,
                      return_diagnostics=False,
                      **retrieval_options):
    """Select exactly q points; only the M-point shortlist enters shared MMR."""
    q = positive_integer(selected_count, "selected_count")
    m = positive_integer(shortlist_size, "shortlist_size")
    if q > m:
        raise ValueError("selected_count q must not exceed shortlist_size M")
    if not np.isfinite(mmr_lambda) or not 0 <= mmr_lambda <= 1:
        raise ValueError("mmr_lambda must be finite and in [0,1]")
    started = perf_counter()
    shortlist = retrieve_shortlist(bank, x_seed, parameter_template,
                                   shortlist_size=m, **retrieval_options)
    retrieval_seconds = perf_counter() - started
    started = perf_counter()
    indices = select_mmr([c["seed_relevance"] for c in shortlist],
                         [c["feature_vector"] for c in shortlist],
                         k=q, lambda_weight=mmr_lambda)
    result = []
    for index in indices:
        candidate = dict(shortlist[index])
        candidate.pop("feature_vector")
        result.append(candidate)
    if return_diagnostics:
        return result, {"candidate_retrieval_seconds": retrieval_seconds,
                        "mmr_selection_seconds": perf_counter() - started}
    return result
