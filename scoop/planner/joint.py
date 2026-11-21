"""Compatibility import for scoop.planners.rrt_connect."""

import sys as _sys
from scoop.planners import rrt_connect as _implementation

_sys.modules[__name__] = _implementation
