"""Compatibility import for scoop.experimental.baselines.geopf.compatible_forces."""

import sys as _sys
from scoop.experimental.baselines.geopf import compatible_forces as _implementation

_sys.modules[__name__] = _implementation
