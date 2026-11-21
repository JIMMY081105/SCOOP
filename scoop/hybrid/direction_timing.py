"""Compatibility import for scoop.experimental.hybrid.direction_timing."""

import sys as _sys
from scoop.experimental.hybrid import direction_timing as _implementation

_sys.modules[__name__] = _implementation
