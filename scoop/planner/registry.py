"""Compatibility import for scoop.planners._standard."""

import sys as _sys
from scoop.planners import _standard as _implementation
from scoop.planners import registry as _registry

_sys.modules[__name__] = _implementation
