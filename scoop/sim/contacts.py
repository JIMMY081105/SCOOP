"""Compatibility import for scoop.execution.contacts."""

import sys as _sys
from scoop.execution import contacts as _implementation

_sys.modules[__name__] = _implementation
