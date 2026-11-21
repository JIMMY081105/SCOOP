"""Compatibility import for scoop.optimize.timing."""

import sys as _sys
from scoop.optimize import timing as _implementation

_sys.modules[__name__] = _implementation
