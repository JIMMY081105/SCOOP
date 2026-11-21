"""Compatibility import for scoop.tasks.scene.graph."""

import sys as _sys
from scoop.tasks.scene import graph as _implementation

_sys.modules[__name__] = _implementation
