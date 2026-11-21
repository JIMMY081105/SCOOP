"""Compatibility import for scoop.tasks.scene.top_grasp."""

import sys as _sys
from scoop.tasks.scene import top_grasp as _implementation

_sys.modules[__name__] = _implementation
