"""Compatibility import for scoop.execution.initialize."""

import sys as _sys
from scoop.execution import initialize as _implementation

_sys.modules[__name__] = _implementation
