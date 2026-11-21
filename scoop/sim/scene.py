"""Compatibility import for scoop.execution.scene."""

import sys as _sys
from scoop.execution import scene as _implementation

_sys.modules[__name__] = _implementation
