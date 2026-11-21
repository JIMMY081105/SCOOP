"""Compatibility import for scoop.experimental.baselines.gelato_original."""

import sys as _sys
from scoop.experimental.baselines import gelato_original as _implementation

_sys.modules[__name__] = _implementation
