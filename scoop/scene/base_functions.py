"""Compatibility import for scoop.tasks.scene.base_functions."""

import sys as _sys
from scoop.tasks.scene import base_functions as _implementation

_sys.modules[__name__] = _implementation
