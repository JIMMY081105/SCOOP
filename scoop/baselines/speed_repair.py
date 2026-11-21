"""Compatibility import for scoop.experimental.baselines.speed_repair."""

import sys as _sys
from scoop.experimental.baselines import speed_repair as _implementation

_sys.modules[__name__] = _implementation
