"""Compatibility import for scoop.experimental.baselines.geopf.compiled_forces."""

import sys as _sys
from scoop.experimental.baselines.geopf import compiled_forces as _implementation

_sys.modules[__name__] = _implementation
