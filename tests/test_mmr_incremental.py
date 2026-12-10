"""Exact compatibility with the pre-M2.5 implementation (test-only reference)."""

from collections.abc import Sequence
from numbers import Integral
import unittest
from unittest.mock import patch

import numpy as np

from ActiveLearning.common import mmr


def reference_mmr(
    relevance_scores: Sequence[float],
    feature_vectors: Sequence[Sequence[float]],
    k: int,
    lambda_weight: float = 0.7,
) -> list[int]:
    """Frozen old full-pairwise code; never used by production."""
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
    distances = np.linalg.norm(
        features[:, None, :] - features[None, :, :], axis=2,
    )
    similarities = 1.0 / (1.0 + distances)
    selected = [int(np.argmax(relevance))]
    remaining = [i for i in range(len(relevance)) if i not in selected]
    while len(selected) < limit:
        chosen = max(
            remaining,
            key=lambda i: (
                lambda_weight * relevance[i]
                - (1 - lambda_weight)
                * max(similarities[i, j] for j in selected),
                -i,
            ),
        )
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


class IncrementalMMRTests(unittest.TestCase):
    def test_exact_randomized_reference_equivalence(self):
        # 6 * 4 * 5 * 4 * 3 = 1,440 comparisons, including repeated k values.
        for seed in (42, 137, 2026):
            rng = np.random.default_rng(seed)
            for n in (1, 2, 5, 10, 25, 100):
                for d in (1, 2, 5, 20):
                    features, relevance = rng.normal(size=(n, d)), rng.random(n)
                    for k in (1, 2, 5, n, n + 3):
                        for weight in (0., .3, .7, 1.):
                            with self.subTest(seed=seed, n=n, d=d, k=k, weight=weight):
                                self.assertEqual(mmr.select_mmr(relevance, features, k, weight),
                                                 reference_mmr(relevance, features, k, weight))

    def test_ties_duplicates_symmetry_and_near_ties(self):
        cases = [
            ([.5]*8, np.zeros((8, 3))),
            ([1., .8, .8, .8, .8], [[0,0],[1,0],[-1,0],[0,1],[0,-1]]),
            ([.5]*5, [[0],[1],[1],[-1],[-1]]),
            ([.9, .9, .3, .3], [[0,0],[0,0],[1,1],[1,1]]),
            ([.7, np.nextafter(.7, 1.), .7, np.nextafter(.7, 0.)],
             [[0.,0.],[1e-16,0.],[-1e-16,0.],[0.,1e-16]]),
        ]
        for relevance, features in cases:
            for weight in (0., .3, .7, 1.):
                for k in (1, 2, len(relevance), len(relevance)+1):
                    with self.subTest(features=features, weight=weight, k=k):
                        self.assertEqual(mmr.select_mmr(relevance, features, k, weight),
                                         reference_mmr(relevance, features, k, weight))
        for weight in (0., .3, .7, 1.):
            self.assertEqual(mmr.select_mmr([.5]*8, np.zeros((8,3)), 20, weight), list(range(8)))
        self.assertEqual(mmr.select_mmr([1.,.8,.8,.8,.8], cases[1][1], 2, 0.), [0,1])

    def test_dtype_layout_zero_dimension_and_extreme_values(self):
        rng = np.random.default_rng(954)
        base = rng.normal(size=(25, 40))
        arrays = [base, base.astype(np.float32), np.asfortranarray(base),
                  base[:, ::2], base[::-1], np.empty((25,0)), base*1e150, base*1e-150]
        relevance = rng.random(25)
        for array in arrays:
            for weight in (0., .3, .7, 1.):
                with self.subTest(strides=array.strides, dtype=array.dtype, weight=weight):
                    self.assertEqual(mmr.select_mmr(relevance, array, 30, weight),
                                     reference_mmr(relevance, array, 30, weight))

    def test_validation_behavior_matches_reference(self):
        cases = [([], [], 5, .7), ([], np.empty((0,2,2)), 5, .7),
                 ([.5], [[0]], 0, .7), ([.5], [[0]], True, .7),
                 ([.5], [[0]], -1, .7), ([.5], [[0]], 1.5, .7),
                 ([.5], [[0]], np.int64(1), .7),
                 ([[.5]], [[0]], 1, .7), ([.5], 0., 1, .7),
                 ([.5,.4], [[0]], 1, .7), ([.5], [0.], 1, .7),
                 ([.5], [[[0.]]], 1, .7), ([float('nan')], [[0]], 1, .7),
                 ([.5], [[float('inf')]], 1, .7), ([1.1], [[0]], 1, .7),
                 ([.5], [[0]], 1, float('nan')), ([.5], [[0]], 1, -1),
                 ([.5], [[0]], 1, True), ([.5], [[0]], 1, 'bad')]
        def outcome(function, args):
            try:
                return ('result', function(*args))
            except Exception as error:
                return (type(error), str(error))
        for args in cases:
            with self.subTest(args=args):
                self.assertEqual(outcome(mmr.select_mmr, args), outcome(reference_mmr, args))

    def test_only_candidate_to_one_selected_point_arrays(self):
        rng = np.random.default_rng(20261209)
        features = rng.random((5000, 60))
        relevance = rng.random(5000)
        original_norm = np.linalg.norm
        shapes = []
        def checked_norm(array, *args, **kwargs):
            shapes.append(array.shape)
            self.assertEqual(array.shape, (5000, 60))
            self.assertEqual(kwargs.get('axis'), 1)
            return original_norm(array, *args, **kwargs)
        with patch.object(mmr.np.linalg, 'norm', side_effect=checked_norm):
            result = mmr.select_mmr(relevance, features, 5, .7)
        self.assertEqual(len(result), 5)
        self.assertEqual(len(set(result)), 5)
        self.assertEqual(len(shapes), 4)


if __name__ == '__main__':
    unittest.main()
