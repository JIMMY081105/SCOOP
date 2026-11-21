"""Compatibility import for scoop.core.assets."""

import sys as _sys
from scoop.core import assets as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    _sys.modules[__name__] = _implementation
