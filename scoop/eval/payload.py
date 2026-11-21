"""Compatibility import for scoop.evaluation.payload."""

import sys as _sys
from scoop.evaluation import payload as _implementation

_sys.modules[__name__] = _implementation
