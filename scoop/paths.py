"""Compatibility import for scoop.core.paths."""

import sys as _sys
from scoop.core import paths as _implementation

_sys.modules[__name__] = _implementation
