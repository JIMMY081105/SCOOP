"""Compatibility import for scoop.tasks.scene.mesh_import."""

import sys as _sys
from scoop.tasks.scene import mesh_import as _implementation

_sys.modules[__name__] = _implementation
