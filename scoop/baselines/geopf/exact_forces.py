"""Cached CPU compilation of the unchanged GeoPF force equations.

Loops replace array-of-array comprehensions for Numba compatibility. The
upstream face mapping and exact-equality tie rule are intentionally retained.
The compiled equations retain the original force ordering and tie rule.
"""

from __future__ import annotations
from typing import Any
import os
from pathlib import Path

os.environ.setdefault(
    "NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[3] / "data/cache/numba")
)
import numpy as np
from numba import njit
import ctypes

_libraries = sorted(
    (Path(np.__file__).parent.parent / "numpy.libs").glob("*openblas*.dll")
)
if len(_libraries) != 1:
    raise RuntimeError("exact NumPy DLL required")
_library = ctypes.CDLL(str(_libraries[0]))
_ddot = getattr(_library, "cblas_ddot64_")
_pointer = ctypes.POINTER(ctypes.c_double)
_ddot.argtypes = [
    ctypes.c_longlong,
    _pointer,
    ctypes.c_longlong,
    _pointer,
    ctypes.c_longlong,
]
_ddot.restype = ctypes.c_double


@njit(cache=False)
def blas_dot(a: np.ndarray, b: np.ndarray) -> float:
    """Blas dot with the frozen numerical ordering."""
    if len(a) != 3 or len(b) != 3 or a.strides[0] != 8 or (b.strides[0] != 8):
        raise ValueError("exact force dot requires contiguous float64 xyz")
    return _ddot(3, a.ctypes, 1, b.ctypes, 1)


@njit(cache=False)
def norm(v: np.ndarray) -> float:
    """Norm with the frozen numerical ordering."""
    return np.sqrt(blas_dot(v, v))


@njit(cache=False)
def row_norm(v: np.ndarray) -> float:
    """Row norm with the frozen numerical ordering."""
    return np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


@njit(cache=False)
def unit(v: np.ndarray) -> np.ndarray:
    """Unit with the frozen numerical ordering."""
    n = norm(v)
    return v / n if n > 1e-14 else np.zeros(3)


@njit(cache=False)
def perpendicular_force(
    delta: np.ndarray,
    p: np.ndarray,
    v: np.ndarray,
    goal: np.ndarray,
    k: float,
    threshold: float,
) -> np.ndarray:
    """Perpendicular force with the frozen numerical ordering."""
    distance = norm(delta)
    if distance >= threshold or norm(v) == 0:
        return np.zeros(3)
    direction = unit(goal - p)
    normal = unit(delta)
    return (
        k
        / max(distance, 1e-14)
        * unit(normal - direction * blas_dot(normal, direction))
    )


@njit(cache=False)
def sphere_force(
    center: np.ndarray,
    radius: float,
    p: np.ndarray,
    v: np.ndarray,
    goal: np.ndarray,
    k: float,
    rng: Any,
) -> np.ndarray:
    """Sphere force with the frozen numerical ordering."""
    d = norm(p - center) - radius
    if d >= 0.05 or norm(v) == 0:
        return np.zeros(3)
    direction = unit(goal - p)
    normal = unit(p - center)
    force = unit(normal - direction * blas_dot(normal, direction))
    if d < 0:
        force = unit(-np.ones(3) + 2 * rng.uniform(-1.0, 1.0, 3))
    return k / (d if abs(d) > 1e-14 else 1e-14) * force


@njit(cache=False)
def line_dist_obs(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> Any:
    """Line dist obs with the frozen numerical ordering."""
    direction = unit(a - b)
    moment = np.cross(a, direction)
    toward = unit(p - a)
    orth_dir = unit(np.cross(np.cross(direction, toward), direction))
    orthogonal = norm(np.cross(p, direction) - moment) * orth_dir
    root = p - orthogonal
    length = norm(b - a)
    if norm(root - a) < length and norm(root - b) < length:
        return orthogonal
    left, right = (p - a, p - b)
    return left if norm(left) <= norm(right) else right


@njit(cache=False)
def plane_data(vertices: np.ndarray, p: np.ndarray) -> Any:
    """Plane data with the frozen numerical ordering."""
    edges = np.empty((4, 3))
    for i in range(4):
        edges[i] = line_dist_obs(vertices[i], vertices[(i + 1) % 4], p)
    normal = unit(np.cross(vertices[3] - vertices[1], vertices[3] - vertices[2]))
    ortho = (blas_dot(p, normal) - blas_dot(vertices[0], normal)) * normal
    lower = np.empty(3)
    upper = np.empty(3)
    for j in range(3):
        lower[j] = np.min(vertices[:, j]) - 0.0001
        upper[j] = np.max(vertices[:, j]) + 0.0001
    root = p - ortho
    inside = np.all(lower < root) and np.all(root < upper)
    index = 0
    for i in range(1, 4):
        if row_norm(edges[i]) < row_norm(edges[index]):
            index = i
    delta = ortho if inside else edges[index]
    return (delta, edges, normal, ortho, lower, upper)


@njit(cache=False)
def _plane(
    vertices: np.ndarray,
    p: np.ndarray,
    v: np.ndarray,
    goal: np.ndarray,
    k: float,
    closest_goal: np.ndarray,
) -> Any:
    """Plane with the frozen numerical ordering."""
    delta, edges, normal, ortho, lower, upper = plane_data(vertices, p)
    force = perpendicular_force(delta, p, v, goal, k, 0.1)
    intersects = False
    if norm(delta) < 0.1 and norm(v) != 0:
        toward = unit(goal - p)
        intersection_delta = delta if closest_goal else ortho
        den = blas_dot(-intersection_delta, toward)
        if abs(den) > 1e-28:
            intersection = (
                p + toward * blas_dot(intersection_delta, intersection_delta) / den
            )
            intersects = np.all(lower < intersection) and np.all(intersection < upper)
        if intersects:
            distances = edges.copy()
            if closest_goal:
                for j in range(4):
                    distances[j] = line_dist_obs(
                        vertices[j], vertices[(j + 1) % 4], goal
                    )
            i = 0
            for j in range(1, 4):
                if row_norm(distances[j]) < row_norm(distances[i]):
                    i = j
            close_line = unit(vertices[i] - vertices[(i - 1) % 4])
            edge_line = unit(vertices[(i + 1) % 4] - vertices[i])
            parallel = np.cross(normal, edge_line)
            parallel *= np.sign(blas_dot(close_line, parallel))
            force = k / max(norm(delta), 1e-14) * parallel
    return (force, intersects)


@njit(cache=False)
def plane_force(
    vertices: np.ndarray, p: np.ndarray, v: np.ndarray, goal: np.ndarray, k: float
) -> np.ndarray:
    """Plane force with the frozen numerical ordering."""
    return _plane(vertices, p, v, goal, k, False)[0]


@njit(cache=False)
def _cubic_force(
    vertices: np.ndarray, p: np.ndarray, v: np.ndarray, goal: np.ndarray, k: float
) -> Any:
    """Cubic force with the frozen numerical ordering."""
    faces = np.array(
        (
            (0, 1, 2, 3),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (4, 0, 3, 7),
            (3, 2, 6, 7),
            (1, 5, 6, 2),
        )
    )
    mapping = np.array((0, 1, 5, 3, 4, 2))
    norms = np.empty(6)
    for i in range(6):
        norms[i] = norm(plane_data(vertices[faces[i]], p)[0])
    nearest = np.min(norms)
    result = np.empty((6, 3))
    checks = np.empty(6)
    n = 0
    for i in range(6):
        if norms[i] == nearest:
            force, check = _plane(vertices[faces[mapping[i]]], p, v, goal, k, True)
            result[n] = force
            checks[n] = 1.0 if check else 0.0
            n += 1
    smallest = np.min(checks[:n])
    count = 0
    for i in range(n):
        if checks[i] == smallest:
            count += 1
    total = np.zeros(3)
    for i in range(count):
        total += result[i]
    return (total / count, norms)


def cubic_force(
    vertices: np.ndarray, p: np.ndarray, v: np.ndarray, goal: np.ndarray, k: float
) -> np.ndarray:
    """Cubic force with the frozen numerical ordering."""
    return _cubic_force(vertices, p, v, goal, k)[0]


@njit(cache=False)
def cylinder_force(
    a: np.ndarray,
    b: np.ndarray,
    radius: float,
    p: np.ndarray,
    v: np.ndarray,
    goal: np.ndarray,
    k: float,
) -> np.ndarray:
    """Cylinder force with the frozen numerical ordering."""
    axis = unit(a - b)
    to_start = unit(p - a)
    radial = unit(np.cross(np.cross(axis, to_start), axis))
    moment = np.cross(a, axis)
    ortho = (norm(np.cross(p, axis) - moment) - radius) * radial
    root = p - ortho
    start_edge, end_edge = (a + radial * radius, b + radial * radius)
    d2, d3 = (p - start_edge, p - end_edge)
    length = norm(start_edge - end_edge)
    cap = True
    if norm(root - start_edge) <= length and norm(root - end_edge) <= length:
        delta = ortho
        cap = False
        center = a
    elif blas_dot(axis, to_start) < 0.99:
        closer = norm(d2) < norm(d3)
        center = a if closer else b
        normal = axis if closer else -axis
        cap_delta = blas_dot(p - center, normal) * normal
        delta = cap_delta if norm(p - cap_delta - center) < radius else d2
    else:
        closer = norm(d2) <= norm(d3)
        delta = d2 if closer else d3
        center = a if closer else b
    force = perpendicular_force(delta, p, v, goal, k, 0.1)
    if cap and norm(delta) < 0.1 and (norm(v) != 0):
        other = unit(np.cross(radial, axis))
        x1, x2, x3 = (
            center + other * radius,
            center + radial * radius,
            center - other * radius,
        )
        normal = unit(np.cross(x3 - x1, x3 - x2))
        robot_obs = blas_dot(p - x1, normal) * normal
        toward = unit(goal - p)
        den = blas_dot(-robot_obs, toward)
        if abs(den) > 1e-28:
            intersect = p + toward * blas_dot(robot_obs, robot_obs) / den
            if norm(intersect - center) < radius:
                direction = np.cross(np.cross(axis, unit(p - center)), axis)
                force = k / max(norm(delta), 1e-14) * unit(direction)
    return force
