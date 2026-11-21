"""Compatibility import for scoop.experimental.baselines.shared_geometry."""

import sys as _sys
from scoop.experimental.baselines import shared_geometry as _implementation

_sys.modules[__name__] = _implementation
