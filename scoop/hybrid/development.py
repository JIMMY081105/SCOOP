"""Compatibility import for scoop.experimental.hybrid.development."""

import sys as _sys
from scoop.experimental.hybrid import development as _implementation

_sys.modules[__name__] = _implementation
