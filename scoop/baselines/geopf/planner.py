"""Compatibility import for scoop.experimental.baselines.geopf.planner."""

import sys as _sys
from scoop.experimental.baselines.geopf import planner as _implementation

_sys.modules[__name__] = _implementation
