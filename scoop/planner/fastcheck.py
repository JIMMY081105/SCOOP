"""Compatibility import for scoop.checking.cached."""

import sys as _sys
from scoop.checking import cached as _implementation
from scoop.checking.clearance import ClearanceProbe, clearance_rule


_implementation.ClearanceProbe = ClearanceProbe
_implementation.clearance_rule = clearance_rule
_sys.modules[__name__] = _implementation
