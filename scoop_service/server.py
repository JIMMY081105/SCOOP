"""Compatibility import for scoop.service.server."""

import sys as _sys
from scoop.service import server as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    _sys.modules[__name__] = _implementation
