from __future__ import annotations

import math
import unittest

from ActiveLearning.common import select_mmr


class MMRTests(unittest.TestCase):
    def test_empty_input_returns_empty(self) -> None:
        self.assertEqual(select_mmr([], [], k=5), [])

    def test_zero_k_returns_empty(self) -> None:
        self.assertEqual(select_mmr([0.9], [[0.0, 0.0]], k=0), [])

    def test_k_larger_than_population_selects_every_index_once(self) -> None:
        selected = select_mmr(
            [0.9, 0.8, 0.7],
            [[0.0], [0.5], [1.0]],
            k=10,
        )

        self.assertEqual(len(selected), 3)
        self.assertEqual(set(selected), {0, 1, 2})

    def test_lambda_one_is_stable_relevance_ranking(self) -> None:
        selected = select_mmr(
            [0.4, 0.9, 0.9, 0.2],
            [[0.0], [0.1], [1.0], [0.5]],
            k=4,
            lambda_weight=1.0,
        )

        self.assertEqual(selected, [1, 2, 0, 3])

    def test_toy_example_selects_distant_candidate_second(self) -> None:
        relevance = [1.00, 0.99, 0.90]
        features = [
            [0.10, 0.10],
            [0.11, 0.10],
            [0.90, 0.90],
        ]

        selected = select_mmr(relevance, features, k=2, lambda_weight=0.7)

        self.assertEqual(selected, [0, 2])

    def test_diversity_changes_selection_from_pure_relevance(self) -> None:
        relevance = [1.00, 0.99, 0.90]
        features = [[0.10, 0.10], [0.11, 0.10], [0.90, 0.90]]

        pure_relevance = select_mmr(relevance, features, k=2, lambda_weight=1.0)
        diversified = select_mmr(relevance, features, k=2, lambda_weight=0.7)

        self.assertEqual(pure_relevance, [0, 1])
        self.assertEqual(diversified, [0, 2])

    def test_returned_indices_never_repeat(self) -> None:
        selected = select_mmr(
            [0.8, 0.8, 0.8, 0.8],
            [[0.0], [0.25], [0.5], [1.0]],
            k=20,
        )

        self.assertEqual(len(selected), len(set(selected)))

    def test_repeated_calls_are_identical(self) -> None:
        relevance = [0.7, 0.9, 0.8, 0.6]
        features = [[0.0, 0.0], [0.2, 0.3], [0.8, 0.9], [1.0, 1.0]]

        results = [select_mmr(relevance, features, k=3) for _ in range(10)]

        self.assertTrue(all(result == results[0] for result in results))

    def test_equal_scores_use_smaller_original_index(self) -> None:
        selected = select_mmr(
            [0.5, 0.5, 0.5],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            k=3,
        )

        self.assertEqual(selected, [0, 1, 2])

    def test_mismatched_candidate_counts_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "equal length"):
            select_mmr([0.9, 0.8], [[0.0]], k=1)
        with self.assertRaisesRegex(ValueError, "equal length"):
            select_mmr([], [[]], k=1)

    def test_invalid_lambda_raises(self) -> None:
        for weight in (-0.1, 1.1, math.nan, math.inf):
            with self.subTest(weight=weight):
                with self.assertRaisesRegex(ValueError, "lambda_weight"):
                    select_mmr([0.9], [[0.0]], k=1, lambda_weight=weight)

    def test_non_finite_relevance_or_features_raise(self) -> None:
        cases = (
            ([math.nan], [[0.0]]),
            ([math.inf], [[0.0]]),
            ([0.9], [[math.nan]]),
            ([0.9], [[math.inf]]),
        )
        for relevance, features in cases:
            with self.subTest(relevance=relevance, features=features):
                with self.assertRaisesRegex(ValueError, "finite"):
                    select_mmr(relevance, features, k=1)

    def test_invalid_k_relevance_range_and_feature_shape_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            select_mmr([0.9], [[0.0]], k=-1)
        with self.assertRaisesRegex(TypeError, "integer"):
            select_mmr([0.9], [[0.0]], k=1.5)
        with self.assertRaisesRegex(ValueError, "within \[0, 1\]"):
            select_mmr([1.1], [[0.0]], k=1)
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            select_mmr([0.9, 0.8], [0.0, 1.0], k=1)


if __name__ == "__main__":
    unittest.main()
