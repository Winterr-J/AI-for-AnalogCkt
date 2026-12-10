"""Compatibility alias for the CurrentMirror evaluator module.

Both import paths intentionally resolve to the same module object so patches to
module globals on the historical path affect the canonical implementation.
"""

from __future__ import annotations

import sys

from ActiveLearning.circuits.current_mirror import evaluator as _implementation

sys.modules[__name__] = _implementation
