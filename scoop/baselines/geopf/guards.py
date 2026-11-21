"""Compatibility import for scoop.experimental.baselines.geopf.guards."""

import sys as _sys
from scoop.experimental.baselines.geopf import guards as _implementation

_sys.modules[__name__] = _implementation
