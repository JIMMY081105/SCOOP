"""Compatibility import for scoop.execution.state."""

import sys as _sys
from scoop.execution import state as _implementation

_sys.modules[__name__] = _implementation
