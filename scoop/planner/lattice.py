"""Compatibility import for scoop.planners.lattice."""

import sys as _sys
from scoop.planners import lattice as _implementation

_sys.modules[__name__] = _implementation
