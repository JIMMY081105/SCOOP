"""Compatibility import for scoop.execution.reference."""

import sys as _sys
from scoop.execution import reference as _implementation

_sys.modules[__name__] = _implementation
