"""Compatibility import for scoop.tasks.scene.functions."""

import sys as _sys
from scoop.tasks.scene import functions as _implementation

_sys.modules[__name__] = _implementation
