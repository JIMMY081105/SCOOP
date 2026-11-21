"""Compatibility import for scoop.experimental.baselines.geopf.tracking."""

import sys as _sys
from scoop.experimental.baselines.geopf import tracking as _implementation

_sys.modules[__name__] = _implementation
