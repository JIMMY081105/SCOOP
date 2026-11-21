"""Compatibility import for scoop.experimental.baselines.pipeline."""

import sys as _sys
from scoop.experimental.baselines import pipeline as _implementation

_sys.modules[__name__] = _implementation
