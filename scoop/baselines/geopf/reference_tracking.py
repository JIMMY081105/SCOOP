"""Compatibility import for scoop.experimental.baselines.geopf.reference_tracking."""

import sys as _sys
from scoop.experimental.baselines.geopf import reference_tracking as _implementation

_sys.modules[__name__] = _implementation
