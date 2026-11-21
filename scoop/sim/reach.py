"""Compatibility import for scoop.execution.reach."""

import sys as _sys
from scoop.execution import reach as _implementation

_sys.modules[__name__] = _implementation
