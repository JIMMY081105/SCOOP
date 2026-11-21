"""Compatibility import for scoop.core.io."""

import sys as _sys
from scoop.core import io as _implementation

_sys.modules[__name__] = _implementation
