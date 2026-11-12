"""Validated exact ambiguity branch; all other legacy force paths retained."""

from __future__ import annotations
from typing import Any
import hashlib
import numpy as np
from . import compiled_forces as legacy
from . import exact_forces as exact

EXPECTED_DLL_SHA256 = "57b87772bf676b5c2d718c79dddc9f039d79ec3319fee1398cc305adff7b69e5"
DLL_SHA256 = hashlib.sha256(exact._libraries[0].read_bytes()).hexdigest()
if np.__version__ != "1.26.4" or DLL_SHA256 != EXPECTED_DLL_SHA256:
    raise RuntimeError(
        "exact ambiguity backend has not been validated for this NumPy runtime"
    )
plane_force = legacy.plane_force
cylinder_force = legacy.cylinder_force
sphere_force = legacy.sphere_force


def cubic_force(vertices: Any, p: Any, v: Any, goal: Any, k: Any) -> Any:
    """Cubic force using the frozen runtime contract."""
    value, norms = legacy._cubic_force(vertices, p, v, goal, k)
    ordered = np.sort(norms)
    if ordered[1] - ordered[0] < 1e-12:
        return exact.cubic_force(vertices, p, v, goal, k)
    return value


def backend_info() -> Any:
    """Backend info using the frozen runtime contract."""
    return dict(
        policy="legacy compiled force except exact NumPy ambiguity branch",
        numpy_version=np.__version__,
        numpy_blas_sha256=DLL_SHA256,
        ambiguity_threshold=1e-12,
    )
