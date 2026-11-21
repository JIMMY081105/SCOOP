"""Compatibility import for scoop.execution.build."""

import sys as _sys
from scoop.execution import build as _implementation

_sys.modules[__name__] = _implementation
