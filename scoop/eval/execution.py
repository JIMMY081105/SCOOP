"""Compatibility import for scoop.evaluation.execution."""

import sys as _sys
from scoop.evaluation import execution as _implementation

_sys.modules[__name__] = _implementation
