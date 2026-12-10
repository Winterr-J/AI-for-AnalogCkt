"""Compatibility alias for the relocated SCIntegrator evaluator module."""

from __future__ import annotations

import sys

from ActiveLearning.circuits.sc_integrator import evaluator as _implementation

sys.modules[__name__] = _implementation
