"""Compatibility import for scoop.planners._cached."""

import sys as _sys
from scoop.planners import _cached as _implementation
from scoop.planners import registry as _registry

_sys.modules[__name__] = _implementation
