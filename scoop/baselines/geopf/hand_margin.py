"""Compatibility import for scoop.experimental.baselines.geopf.hand_margin."""

import sys as _sys
from scoop.experimental.baselines.geopf import hand_margin as _implementation

_sys.modules[__name__] = _implementation
