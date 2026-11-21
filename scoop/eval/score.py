"""Compatibility import for scoop.evaluation.score."""

import sys as _sys
from scoop.evaluation import score as _implementation

_sys.modules[__name__] = _implementation
