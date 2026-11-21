"""Compatibility import for scoop.optimize.shortcut_cached."""

import sys as _sys
from scoop.optimize import shortcut_cached as _implementation

_sys.modules[__name__] = _implementation
