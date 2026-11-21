"""Compatibility import for scoop.experimental.hybrid.outcomes."""

import sys as _sys
from scoop.experimental.hybrid import outcomes as _implementation

_sys.modules[__name__] = _implementation
