"""Compatibility import for scoop.experimental.hybrid.pipeline."""

import sys as _sys
from scoop.experimental.hybrid import pipeline as _implementation

_sys.modules[__name__] = _implementation
