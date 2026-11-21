"""Compatibility import for scoop.experimental.hybrid.language."""

import sys as _sys
from scoop.experimental.hybrid import language as _implementation

_sys.modules[__name__] = _implementation
