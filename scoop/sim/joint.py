"""Compatibility import for scoop.execution.joint."""

import sys as _sys
from scoop.execution import joint as _implementation

_sys.modules[__name__] = _implementation
