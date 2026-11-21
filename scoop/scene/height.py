"""Compatibility import for scoop.tasks.scene.height."""

import sys as _sys
from scoop.tasks.scene import height as _implementation

_sys.modules[__name__] = _implementation
