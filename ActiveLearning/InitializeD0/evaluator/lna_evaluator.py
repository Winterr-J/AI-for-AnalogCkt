"""Compatibility alias for the relocated LNA evaluator module.

Both import paths share one module object, preserving patches to module globals.
"""

from __future__ import annotations

import sys

from ActiveLearning.circuits.lna import evaluator as _implementation

sys.modules[__name__] = _implementation
