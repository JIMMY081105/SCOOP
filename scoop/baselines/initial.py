"""Compatibility import for scoop.experimental.baselines.initial."""

import sys as _sys
from scoop.experimental.baselines import initial as _implementation

_sys.modules[__name__] = _implementation
