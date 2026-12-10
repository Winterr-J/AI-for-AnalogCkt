"""Thin source adapter for existing pure functions, without physical imports.

The V2 geometry helpers live in profiling modules whose module-level imports
load physical evaluators. Compile only their actual function ASTs, unchanged,
with postponed annotations. Likewise load the existing pure validator without
executing validation/__init__.py (which imports physical validation). This is
source reuse, not a second implementation of their formulas. Function AST
hashes are part of the persisted geometry identity; source drift fails loading.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _pure_functions(relative_path, names, *, whole_module=False):
    path = ROOT / relative_path
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    if not whole_module:
        tree.body = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        if {node.name for node in tree.body} != set(names):
            raise RuntimeError(f"Reusable functions missing from {path}")
        tree.body.insert(0, ast.ImportFrom(module="__future__",
                         names=[ast.alias(name="annotations")], level=0))
        ast.fix_missing_locations(tree)
    digest = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    namespace = {"math": math, "np": np, "__name__": __name__, "__file__": str(path)}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace, digest


_forward, _forward_hash = _pure_functions("focused_profiling.py", ["_physical_to_unit"])
_inverse, _inverse_hash = _pure_functions("profiling.py", ["_unit_to_physical"])
_normalization, _normalization_hash = _pure_functions(
    "InitializeD0/sampling/initial_sampler.py", ["_extract_space", "normalize_parameters"])
_validation, _validator_hash = _pure_functions(
    "InitializeD0/validation/parameter_validator.py", [], whole_module=True)


class Geometry:
    """Immutable template snapshot with the same transforms used by V2."""

    def __init__(self, parameter_template):
        self.template = deepcopy(parameter_template)
        self.order = list(self.template["optimization_space"]["variables"])
        if not self.order or len(set(self.order)) != len(self.order):
            raise ValueError("Optimization variables must be nonempty and unique")
        definitions = {p["name"]: p for p in self.template["parameters"]}
        self.space = []
        for name in self.order:
            definition = definitions[name]
            if definition["variable_type"] != "continuous":
                raise ValueError(f"Simplified V1 supports continuous variables only: {name}")
            bounds = definition["admissible_range"]
            lo, hi = float(bounds["lower"]), float(bounds["upper"])
            if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
                raise ValueError(f"Invalid finite bounds for {name}")
            item = {"name": name, "lower": lo, "upper": hi,
                    **{key: bounds.get(key) for key in ("scale", "transform", "fixed_sign")}}
            # Check both directions, including incompatible sign/scale settings.
            for z in (0., .5, 1.):
                physical = _inverse["_unit_to_physical"](z, item)
                back = _forward["_physical_to_unit"](physical, item)
                if not math.isclose(back, z, abs_tol=1e-10):
                    raise ValueError(f"Non-invertible geometry for {name}")
            self.space.append(item)
        # Also validate nominal/bounds assumptions of legacy normalization.
        _normalization["_extract_space"](self.template)

    @property
    def identity(self):
        return {"version": "simplified_v1_v2_geometry", "forward_sha256": _forward_hash,
                "inverse_sha256": _inverse_hash, "normalization_sha256": _normalization_hash,
                "validator_sha256": _validator_hash}

    @property
    def fingerprint(self):
        payload = json.dumps(self.template, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def validate(self, params):
        return _validation["validate_parameters"](params, self.template)

    def to_features(self, params):
        result = self.validate(params)
        if not result["parameter_valid"]:
            raise ValueError(f"Invalid x_seed: {result['violations']}")
        return np.asarray([_forward["_physical_to_unit"](params[p["name"]], p)
                           for p in self.space], dtype=np.float64)

    def to_physical(self, features):
        return {p["name"]: _inverse["_unit_to_physical"](float(z), p)
                for p, z in zip(self.space, features)}

    def normalize(self, params):
        return _normalization["normalize_parameters"](params, self.template)
