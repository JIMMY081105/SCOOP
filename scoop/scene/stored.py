"""Compatibility import for scoop.tasks.scene.stored."""

import sys as _sys
from scoop.tasks.scene import stored as _implementation

_sys.modules[__name__] = _implementation
