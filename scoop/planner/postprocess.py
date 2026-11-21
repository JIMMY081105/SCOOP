"""Compatibility import for scoop.optimize.shortcut."""

import sys as _sys
from scoop.optimize import shortcut as _implementation

_sys.modules[__name__] = _implementation
