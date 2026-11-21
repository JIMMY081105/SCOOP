"""Compatibility import for scoop.tasks.scene.tcp."""

import sys as _sys
from scoop.tasks.scene import tcp as _implementation

_sys.modules[__name__] = _implementation
