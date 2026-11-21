"""Compatibility import for scoop.execution.cartesian."""

import sys as _sys
from scoop.execution import cartesian as _implementation

_sys.modules[__name__] = _implementation
