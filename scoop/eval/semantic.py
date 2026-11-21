"""Compatibility import for scoop.evaluation.semantic."""

import sys as _sys
from scoop.evaluation import semantic as _implementation

_sys.modules[__name__] = _implementation
