"""Generic deterministic Maximal Marginal Relevance selection."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np


def select_mmr(
    relevance_scores: Sequence[float],
    feature_vectors: Sequence[Sequence[float]],
    k: int,
    lambda_weight: float = 0.7,
) -> list[int]:
    """Return exact greedy MMR indices without all-pairs storage.

    Distances are computed only to the latest selected point. Keeping the
    maximum similarity to the selected set gives the same greedy scores as
    the full pairwise implementation, in O(k*n*d) time and O(n*d+n) memory.
    """

    if isinstance(k, bool) or not isinstance(k, Integral):
        raise TypeError("k must be an integer")
    if k < 0:
        raise ValueError("k must be non-negative")
    if not 0.0 <= lambda_weight <= 1.0:
        raise ValueError("lambda_weight must be within [0, 1]")

    relevance = np.asarray(relevance_scores, dtype=float)
    features = np.asarray(feature_vectors, dtype=float)

    if relevance.ndim != 1:
        raise ValueError("relevance must be 1D")
    if features.ndim == 0:
        raise ValueError("features must be two-dimensional")
    if len(relevance) != len(features):
        raise ValueError("relevance and features must have equal length")
    if relevance.size == 0:
        return []
    if features.ndim != 2:
        raise ValueError("features must be two-dimensional")
    if not np.all(np.isfinite(relevance)) or not np.all(np.isfinite(features)):
        raise ValueError("inputs must be finite")
    if np.any((relevance < 0) | (relevance > 1)):
        raise ValueError("relevance must be within [0, 1]")

    limit = min(k, len(relevance))
    if limit == 0:
        return []

    selected = [int(np.argmax(relevance))]
    remaining = [i for i in range(len(relevance)) if i not in selected]
    max_similarity_to_selected = np.zeros(len(relevance), dtype=float)

    while len(selected) < limit:
        # Use the same subtraction and Euclidean norm reduction as before;
        # a dot-product identity would introduce different near-tie rounding.
        distances = np.linalg.norm(features - features[selected[-1]], axis=1)
        similarities = 1.0 / (1.0 + distances)
        np.maximum(max_similarity_to_selected, similarities,
                   out=max_similarity_to_selected)
        chosen = max(
            remaining,
            key=lambda i: (
                lambda_weight * relevance[i]
                - (1 - lambda_weight)
                * max_similarity_to_selected[i],
                -i,
            ),
        )

        selected.append(chosen)
        remaining.remove(chosen)

    return selected
