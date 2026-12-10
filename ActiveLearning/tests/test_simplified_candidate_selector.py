"""No physical or LLM execution: controlled bank retrieval and real shared MMR."""

import unittest
from unittest.mock import patch

import numpy as np

from ActiveLearning.common.mmr import select_mmr
from ActiveLearning.simplified import retrieve_shortlist, select_candidates
from ActiveLearning.simplified import candidate_selector
from ActiveLearning.simplified.geometry import Geometry
from ActiveLearning.tests.test_simplified_candidate_bank import template, controlled_bank

SEED = {"P": 10., "N": -10., "Z": 0.}
ROWS = [[.5,.5,.5], [.6,.5,.5], [.4,.5,.5], [.5,.9,.5], [0,0,0], [1,1,1]]


class CandidateSelectorTests(unittest.TestCase):
    def test_nearest_ties_are_stable_across_partial_selection_boundary(self):
        # Exactly representable binary distances guarantee a real boundary tie.
        bank = controlled_bank([[.5,.5,.5], [.75,.5,.5], [.25,.5,.5], [1,1,1]])
        for _ in range(3):
            shortlist = retrieve_shortlist(bank, SEED, template(), shortlist_size=2, chunk_size=1)
            self.assertEqual([x['bank_index'] for x in shortlist], [0,1])
            self.assertGreater(shortlist[0]['seed_relevance'], shortlist[1]['seed_relevance'])

    def test_real_mmr_is_forwarded_and_schema_roundtrips(self):
        bank = controlled_bank(ROWS)
        shortlist = retrieve_shortlist(bank, SEED, template(), shortlist_size=4)
        with patch.object(candidate_selector, 'select_mmr', wraps=select_mmr) as shared:
            result = select_candidates(bank, SEED, template(), shortlist_size=4,
                                       selected_count=3, mmr_lambda=.3)
        self.assertEqual(shared.call_args.kwargs, {'k':3, 'lambda_weight':.3})
        expected = select_mmr([x['seed_relevance'] for x in shortlist],
                              [x['feature_vector'] for x in shortlist], 3, .3)
        self.assertEqual([x['bank_index'] for x in result], [shortlist[i]['bank_index'] for i in expected])
        self.assertEqual(result[0]['bank_index'], 0)
        self.assertEqual(len({x['bank_index'] for x in result}), 3)
        for row in result:
            self.assertNotIn('feature_vector', row)
            self.assertEqual(row['candidate_id'], f"bank_{row['bank_index']:010d}")
            self.assertEqual(row['sampling_source'], 'global_candidate_bank')
            np.testing.assert_allclose(Geometry(template()).to_features(row['params']),
                                       bank.features[row['bank_index']], atol=1e-12)
        self.assertEqual(result, select_candidates(bank, SEED, template(), shortlist_size=4,
                                                   selected_count=3, mmr_lambda=.3))

    def test_exclusions_include_failed_evaluations_and_physical_duplicates(self):
        bank = controlled_bank(ROWS)
        physical = Geometry(template()).to_physical(bank.features[1])
        result = retrieve_shortlist(bank, SEED, template(), shortlist_size=3,
                                    excluded_bank_indices=[0],
                                    evaluated_records=[{'params':physical,'status':{'simulation_valid':False}}])
        self.assertTrue({0,1}.isdisjoint(x['bank_index'] for x in result))
        again = retrieve_shortlist(bank, SEED, template(), shortlist_size=3,
                                   evaluated_records=[{'bank_index':0}, {'bank_index':1}])
        self.assertEqual(result, again)
        duplicate = controlled_bank([[.5]*3,[.5]*3,[.6]*3,[.7]*3])
        result = retrieve_shortlist(duplicate, SEED, template(), shortlist_size=3)
        self.assertEqual([x['bank_index'] for x in result], [0,2,3])

    def test_existing_relation_validator_filters_then_retrieval_extends(self):
        spec = template()
        spec['constraints'] = [{'relation_type':'ratio','dependent':'N','independent':'P','ratio':-1.}]
        bank = controlled_bank([[.5,.5,.5],[.55,.5,.5],[.7,.7,.5],[.8,.8,.5]], spec)
        result = retrieve_shortlist(bank, SEED, spec, shortlist_size=3)
        self.assertEqual([x['bank_index'] for x in result], [0,2,3])
        with self.assertRaisesRegex(ValueError, 'budget'):
            retrieve_shortlist(bank, SEED, spec, shortlist_size=3, max_validation_candidates=2)

    def test_short_pools_and_invalid_inputs_fail_explicitly(self):
        bank = controlled_bank(ROWS)
        for options in [dict(shortlist_size=0), dict(selected_count=0),
                        dict(shortlist_size=2, selected_count=3),
                        dict(shortlist_size=7), dict(shortlist_size=4, selected_count=2,
                             excluded_bank_indices=range(5)), dict(mmr_lambda=float('nan'))]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                select_candidates(bank, SEED, template(), **options)
        for seed in [dict(SEED,P=float('nan')), dict(SEED,P=101.), {'P':10.}, dict(SEED,extra=1)]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                retrieve_shortlist(bank, seed, template(), shortlist_size=2)
        for excluded in [[-1],[99],[True]]:
            with self.assertRaises(ValueError):
                retrieve_shortlist(bank, SEED, template(), shortlist_size=2, excluded_bank_indices=excluded)

    def test_changed_template_or_bank_bounds_rejected(self):
        bank = controlled_bank(ROWS)
        spec = template(); spec['optimization_space']['variables'].reverse()
        with self.assertRaises(ValueError):
            retrieve_shortlist(bank, SEED, spec, shortlist_size=2)
        bad = controlled_bank([[.5]*3, [float('nan'),0,0]])
        with self.assertRaises(ValueError):
            retrieve_shortlist(bad, SEED, template(), shortlist_size=1)

    def test_diversity_uses_shared_semantics_not_just_top_q(self):
        bank = controlled_bank([[.5,.5,.5],[.51,.5,.5],[.9,.9,.9]])
        pure = select_candidates(bank, SEED, template(), shortlist_size=3, selected_count=2, mmr_lambda=1.)
        diverse = select_candidates(bank, SEED, template(), shortlist_size=3, selected_count=2, mmr_lambda=0.)
        self.assertEqual([r['bank_index'] for r in pure], [0,1])
        self.assertEqual([r['bank_index'] for r in diverse], [0,2])
