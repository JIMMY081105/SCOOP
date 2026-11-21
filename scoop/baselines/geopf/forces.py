"""Compatibility import for scoop.experimental.baselines.geopf.forces."""

import sys as _sys
from scoop.experimental.baselines.geopf import forces as _implementation

_sys.modules[__name__] = _implementation
