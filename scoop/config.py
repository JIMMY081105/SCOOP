"""Compatibility import for scoop.core.config."""

import sys as _sys
from scoop.core import config as _implementation

_sys.modules[__name__] = _implementation
