"""Compatibility import for scoop.experimental.baselines.geopf.arm."""

import sys as _sys
from scoop.experimental.baselines.geopf import arm as _implementation

_sys.modules[__name__] = _implementation
