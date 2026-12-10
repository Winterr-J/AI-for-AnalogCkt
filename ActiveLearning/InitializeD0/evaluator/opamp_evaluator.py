"""Compatibility alias for the canonical OpAmp evaluator module.

The historical and canonical paths share one module object and one set of
module globals, including configure_ngspice for existing monkeypatch callers.
"""

from __future__ import annotations

import sys

from ActiveLearning.circuits.opamp import evaluator as _implementation

sys.modules[__name__] = _implementation
