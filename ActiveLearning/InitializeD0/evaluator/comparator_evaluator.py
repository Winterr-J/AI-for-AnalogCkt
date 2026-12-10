"""Compatibility alias for the Comparator evaluator module.

Both import paths resolve to the same module object, preserving patches to
module globals on the historical path.
"""

from __future__ import annotations

import sys

from ActiveLearning.circuits.comparator import evaluator as _implementation

sys.modules[__name__] = _implementation
