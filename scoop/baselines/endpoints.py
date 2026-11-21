"""Compatibility import for scoop.experimental.baselines.endpoints."""

import sys as _sys
from scoop.experimental.baselines import endpoints as _implementation

_sys.modules[__name__] = _implementation
