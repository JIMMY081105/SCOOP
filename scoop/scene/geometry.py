"""Compatibility import for scoop.tasks.scene.geometry."""

import sys as _sys
from scoop.tasks.scene import geometry as _implementation

_sys.modules[__name__] = _implementation
