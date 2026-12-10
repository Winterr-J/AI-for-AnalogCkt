"""Fixed, seed-independent transformed-uniform candidate banks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from .geometry import Geometry

DEFAULT_BANK_SIZE = 1_000_000
DEFAULT_BANK_SEED = 42


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _array_hash(array):
    digest = hashlib.sha256()
    for start in range(0, len(array), 65536):
        digest.update(np.ascontiguousarray(array[start:start + 65536]).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class CandidateBank:
    features: np.ndarray
    metadata: dict

    def close(self):
        """Release a loaded mmap (needed before removing its file on Windows).

        No feature views may be used after closing the bank.
        """
        if isinstance(self.features, np.memmap):
            self.features._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _check(bank, geometry):
    a, meta = bank.features, bank.metadata
    if not isinstance(a, np.ndarray) or a.ndim != 2 or not len(a):
        raise ValueError("Bank must be a nonempty two-dimensional ndarray")
    expected = {"bank_size": len(a), "dimension": len(geometry.order),
                "parameter_order": geometry.order, "dtype": str(a.dtype),
                "sampling_distribution": "independent_uniform_0_1",
                "geometry": geometry.identity, "parameter_template_sha256": geometry.fingerprint}
    if a.shape[1] != len(geometry.order) or a.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError("Incompatible bank dimension or dtype")
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Incompatible bank metadata: {key}")
    if type(meta.get("random_seed")) is not int or meta["random_seed"] < 0:
        raise ValueError("Invalid bank random_seed metadata")
    for start in range(0, len(a), 65536):
        chunk = a[start:start + 65536]
        if not np.all(np.isfinite(chunk)) or np.any(chunk < 0) or np.any(chunk > 1):
            raise ValueError("Bank coordinates must be finite and inside [0,1]")


def generate_candidate_bank(parameter_template, *, bank_size=DEFAULT_BANK_SIZE,
                            random_seed=DEFAULT_BANK_SEED):
    size = positive_integer(bank_size, "bank_size")
    if isinstance(random_seed, bool) or not isinstance(random_seed, Integral) or random_seed < 0:
        raise ValueError("random_seed must be a nonnegative integer")
    geometry = Geometry(parameter_template)
    features = np.random.default_rng(random_seed).random((size, len(geometry.order)), dtype=np.float32)
    features.flags.writeable = False
    metadata = {"schema_version": 1, "bank_size": size, "dimension": len(geometry.order),
                "dtype": "float32", "random_seed": int(random_seed),
                "parameter_order": geometry.order,
                "sampling_distribution": "independent_uniform_0_1",
                "geometry": geometry.identity, "parameter_template_sha256": geometry.fingerprint,
                "array_sha256": _array_hash(features), "numpy_version": np.__version__,
                "bit_generator": "PCG64"}
    return CandidateBank(features, metadata)


def save_candidate_bank(bank, array_path, metadata_path):
    """Save to explicit new files; never overwrite an existing bank or receipt."""
    array_path, metadata_path = Path(array_path), Path(metadata_path)
    if array_path.resolve() == metadata_path.resolve():
        raise ValueError("Array and metadata paths must differ")
    if array_path.exists() or metadata_path.exists():
        raise FileExistsError("Candidate bank output already exists")
    if _array_hash(bank.features) != bank.metadata.get("array_sha256"):
        raise ValueError("Bank bytes no longer match their identity")
    created = []
    try:
        with array_path.open("xb") as stream:
            created.append(array_path)
            np.save(stream, bank.features, allow_pickle=False)
        with metadata_path.open("x", encoding="utf-8") as stream:
            created.append(metadata_path)
            json.dump(bank.metadata, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except Exception:
        for path in created:
            path.unlink()
        raise


def load_candidate_bank(parameter_template, array_path, metadata_path, *, mmap_mode="r"):
    if mmap_mode not in (None, "r"):
        raise ValueError("Only read-only mmap loading is supported")
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported bank metadata schema")
    features = np.load(array_path, mmap_mode=mmap_mode, allow_pickle=False)
    bank = CandidateBank(features, metadata)
    try:
        _check(bank, Geometry(parameter_template))
        if _array_hash(features) != metadata.get("array_sha256"):
            raise ValueError("Bank array SHA256 mismatch")
    except Exception:
        bank.close()
        raise
    features.flags.writeable = False
    return bank
