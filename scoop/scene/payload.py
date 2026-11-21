"""Compatibility import for scoop.tasks.scene.payload."""

import sys as _sys
from scoop.tasks.scene import payload as _implementation

_sys.modules[__name__] = _implementation
