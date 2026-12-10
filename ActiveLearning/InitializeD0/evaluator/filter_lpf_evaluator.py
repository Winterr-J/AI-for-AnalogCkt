"""Compatibility alias for the Filter LPF evaluator module.

The historical and circuit-specific import paths share one module object so
patches to module globals on either path affect the same implementation.
"""

from __future__ import annotations

import sys

from ActiveLearning.circuits.filter_lpf import evaluator as _implementation

sys.modules[__name__] = _implementation
