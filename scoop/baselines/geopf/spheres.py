"""Compatibility import for scoop.experimental.baselines.geopf.spheres."""

import sys as _sys
from scoop.experimental.baselines.geopf import spheres as _implementation

_sys.modules[__name__] = _implementation
