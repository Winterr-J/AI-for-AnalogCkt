"""Synthetic, offline candidate-bank and dependency-isolation checks."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from ActiveLearning.simplified import (CandidateBank, generate_candidate_bank,
                                      load_candidate_bank, save_candidate_bank)
from ActiveLearning.simplified.candidate_bank import _array_hash
from ActiveLearning.simplified.geometry import Geometry


def template():
    # Deliberately different definition order versus optimization order.
    return {"optimization_space": {"variables": ["P", "N", "Z"]}, "parameters": [
        {"name": "Z", "variable_type": "continuous", "nominal_value": 0.,
         "admissible_range": {"lower": -5., "upper": 5., "scale": "linear"}},
        {"name": "N", "variable_type": "continuous", "nominal_value": -10.,
         "admissible_range": {"lower": -100., "upper": -1., "scale": "log-magnitude",
                              "transform": "log_magnitude", "fixed_sign": "negative"}},
        {"name": "P", "variable_type": "continuous", "nominal_value": 10.,
         "admissible_range": {"lower": 1., "upper": 100., "scale": "log"}}]}


def controlled_bank(rows, spec=None):
    spec = template() if spec is None else spec
    original = generate_candidate_bank(spec, bank_size=len(rows))
    features = np.asarray(rows, dtype=np.float32)
    features.flags.writeable = False
    metadata = {**original.metadata, "array_sha256": _array_hash(features)}
    return CandidateBank(features, metadata)


class CandidateBankTests(unittest.TestCase):
    def test_shape_bounds_order_seed_and_dense_readonly_storage(self):
        bank = generate_candidate_bank(template(), bank_size=37)
        self.assertEqual(bank.features.shape, (37, 3))
        self.assertEqual(bank.features.dtype, np.float32)
        self.assertFalse(bank.features.flags.writeable)
        self.assertTrue(np.all((bank.features >= 0) & (bank.features <= 1)))
        self.assertEqual(bank.metadata["parameter_order"], ["P", "N", "Z"])
        repeated = generate_candidate_bank(template(), bank_size=37)
        np.testing.assert_array_equal(bank.features, repeated.features)
        self.assertEqual(bank.metadata, repeated.metadata)
        self.assertFalse(np.array_equal(bank.features, generate_candidate_bank(
            template(), bank_size=37, random_seed=43).features))

    def test_geometry_and_legacy_normalization_are_distinct(self):
        geometry = Geometry(template())
        physical = {"Z": 0., "N": -10., "P": 10.}
        np.testing.assert_allclose(geometry.to_features(physical), [.5, .5, .5])
        np.testing.assert_allclose(list(geometry.to_physical([.5]*3).values()), [10., -10., 0.])
        self.assertAlmostEqual(geometry.normalize(physical)["P"], 9/99)
        self.assertAlmostEqual(geometry.normalize(physical)["N"], 90/99)

    def test_roundtrip_mmap_and_no_overwrite(self):
        bank = generate_candidate_bank(template(), bank_size=23)
        with tempfile.TemporaryDirectory() as directory:
            array, meta = Path(directory)/"candidate_bank.npy", Path(directory)/"candidate_bank.meta.json"
            save_candidate_bank(bank, array, meta)
            loaded = load_candidate_bank(template(), array, meta)
            self.assertIsInstance(loaded.features, np.memmap)
            self.assertFalse(loaded.features.flags.writeable)
            np.testing.assert_array_equal(loaded.features, bank.features)
            self.assertEqual(loaded.metadata, bank.metadata)
            with self.assertRaises(FileExistsError):
                save_candidate_bank(bank, array, meta)
            with self.assertRaises(ValueError):
                load_candidate_bank(template(), array, meta, mmap_mode="r+")
            loaded.close()

    def test_metadata_and_bytes_mismatch_fail_closed(self):
        bank = generate_candidate_bank(template(), bank_size=7)
        with tempfile.TemporaryDirectory() as directory:
            array, meta = Path(directory)/"b.npy", Path(directory)/"b.json"
            save_candidate_bank(bank, array, meta)
            for key, value in [("dimension", 8), ("parameter_order", ["Z","N","P"]),
                               ("dtype", "float64"), ("random_seed", -1),
                               ("geometry", {}), ("parameter_template_sha256", "wrong")]:
                meta.write_text(json.dumps({**bank.metadata, key: value}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    load_candidate_bank(template(), array, meta)
            meta.write_text(json.dumps(bank.metadata))
            changed = bank.features.copy(); changed[0,0] = .12345
            np.save(array, changed)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                load_candidate_bank(template(), array, meta)

    def test_invalid_space_and_sizes(self):
        for size in [0, -1, True, 2.5]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                generate_candidate_bank(template(), bank_size=size)
        for seed in [-1, True, 2.5]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                generate_candidate_bank(template(), bank_size=2, random_seed=seed)
        spec = template(); spec["parameters"][0]["variable_type"] = "discrete"
        with self.assertRaisesRegex(ValueError, "continuous"):
            generate_candidate_bank(spec, bank_size=2)
        spec = template(); spec["parameters"][2]["admissible_range"]["lower"] = -1
        with self.assertRaises(ValueError):
            generate_candidate_bank(spec, bank_size=2)

    def test_bank_does_not_depend_on_caller_template_mutation(self):
        spec = template(); geometry = Geometry(spec)
        old = geometry.fingerprint
        spec["parameters"][0]["nominal_value"] = 1.
        self.assertEqual(geometry.fingerprint, old)

    def test_clean_process_has_no_physical_prediction_or_llm_imports(self):
        script = '''
import sys
from ActiveLearning.simplified import generate_candidate_bank, select_candidates
from ActiveLearning.tests.test_simplified_candidate_bank import template
b=generate_candidate_bank(template(), bank_size=24)
select_candidates(b, {"P":10.,"N":-10.,"Z":0.}, template(), shortlist_size=8, selected_count=2)
bad=[m for m in sys.modules if any(s in m.lower() for s in
 ("performance_prediction", "acquisition", "pyspice", "ngspice", "llm_client", "real_evaluation", "openai"))]
assert not bad, bad
assert "ActiveLearning.profiling" not in sys.modules
assert "ActiveLearning.focused_profiling" not in sys.modules
'''
        result = subprocess.run([sys.executable, "-B", "-c", script],
                                cwd=Path(__file__).resolve().parents[2],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
