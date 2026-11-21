"""Function-by-function translation of GeoPF C++ force_*.cpp at 579467d.

Zero-length normalizations return zero instead of NaN; no new force is added.
All queries and force formulas are in metres. See SOURCE_NOTES.md.
"""

from __future__ import annotations
from typing import Any
import numpy as np


def unit(v: Any) -> Any:
    """Unit using the frozen runtime contract."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-14 else np.zeros(3)


def attr_force(goal: Any, robot_pos: Any, k_attr: Any) -> Any:
    """Attr force using the frozen runtime contract."""
    return unit(np.asarray(goal) - robot_pos) * k_attr


def perpendicular_force(
    delta: Any, robot_pos: Any, robot_vel: Any, goal: Any, k: Any, threshold: Any
) -> Any:
    """Perpendicular force using the frozen runtime contract."""
    distance = np.linalg.norm(delta)
    if distance >= threshold or np.linalg.norm(robot_vel) == 0:
        return np.zeros(3)
    direction = unit(goal - robot_pos)
    normal = unit(delta)
    return (
        k / max(distance, 1e-14) * unit(normal - direction * np.dot(normal, direction))
    )


def sphere_force(
    center: Any, radius: Any, p: Any, v: Any, goal: Any, k: Any, rng: Any = None
) -> Any:
    """Sphere force using the frozen runtime contract."""
    d = np.linalg.norm(p - center) - radius
    if d >= 0.05 or np.linalg.norm(v) == 0:
        return np.zeros(3)
    direction = unit(goal - p)
    normal = unit(p - center)
    f = unit(normal - direction * np.dot(normal, direction))
    if d < 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        f = unit(-np.ones(3) + 2 * rng.uniform(-1, 1, 3))
    return k / (d if abs(d) > 1e-14 else 1e-14) * f


def boundary_force(
    center: Any, radius: Any, p: Any, v: Any, goal: Any, k: Any, rng: Any = None
) -> Any:
    """Boundary force using the frozen runtime contract."""
    d = radius - np.linalg.norm(p - center)
    if d >= 0.05 or np.linalg.norm(v) == 0:
        return np.zeros(3)
    direction = unit(goal - p)
    normal = unit(p - center)
    f = unit(normal - direction * np.dot(normal, direction))
    if d < 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        f = unit(-np.ones(3) + 2 * rng.uniform(-1, 1, 3))
    return -k / (d if abs(d) > 1e-14 else 1e-14) * f


def line_dist_obs(a: Any, b: Any, p: Any) -> Any:
    """Line dist obs using the frozen runtime contract."""
    direction = unit(a - b)
    moment = np.cross(a, direction)
    toward = unit(p - a)
    orthogonal_direction = unit(np.cross(np.cross(direction, toward), direction))
    orthogonal = np.linalg.norm(np.cross(p, direction) - moment) * orthogonal_direction
    root = p - orthogonal
    length = np.linalg.norm(b - a)
    if np.linalg.norm(root - a) < length and np.linalg.norm(root - b) < length:
        return orthogonal
    left, right = (p - a, p - b)
    return left if np.linalg.norm(left) <= np.linalg.norm(right) else right


def line_force(a: Any, b: Any, p: Any, v: Any, goal: Any, k: Any) -> Any:
    """Line force using the frozen runtime contract."""
    return perpendicular_force(line_dist_obs(a, b, p), p, v, goal, k, 0.05)


def plane_data(vertices: Any, p: Any) -> Any:
    """Plane data using the frozen runtime contract."""
    a, b, c, d = vertices
    edges = np.array(
        [
            line_dist_obs(x, y, p)
            for x, y in zip(vertices, np.roll(vertices, -1, axis=0))
        ]
    )
    normal = unit(np.cross(d - b, d - c))
    orthogonal = (np.dot(p, normal) - np.dot(a, normal)) * normal
    lower, upper = (vertices.min(axis=0) - 0.0001, vertices.max(axis=0) + 0.0001)
    root = p - orthogonal
    inside = np.all(lower < root) and np.all(root < upper)
    delta = orthogonal if inside else edges[np.argmin(np.linalg.norm(edges, axis=1))]
    return (delta, edges, normal, orthogonal, lower, upper)


def plane_dist_obs(vertices: Any, p: Any) -> Any:
    """Plane dist obs using the frozen runtime contract."""
    return plane_data(vertices, p)[0]


def _plane(vertices: Any, p: Any, v: Any, goal: Any, k: Any, closest_goal: Any) -> Any:
    """Plane using the frozen runtime contract."""
    delta, edges, normal, ortho, lower, upper = plane_data(vertices, p)
    force = perpendicular_force(delta, p, v, goal, k, 0.1)
    intersects = False
    if np.linalg.norm(delta) < 0.1 and np.linalg.norm(v) != 0:
        toward = unit(goal - p)
        intersection_delta = delta if closest_goal else ortho
        den = np.dot(-intersection_delta, toward)
        if abs(den) > 1e-28:
            intersection = (
                p + toward * np.dot(intersection_delta, intersection_delta) / den
            )
            intersects = bool(
                np.all(lower < intersection) and np.all(intersection < upper)
            )
        if intersects:
            distances = (
                [
                    line_dist_obs(x, y, goal)
                    for x, y in zip(vertices, np.roll(vertices, -1, axis=0))
                ]
                if closest_goal
                else edges
            )
            i = int(np.argmin(np.linalg.norm(distances, axis=1)))
            close_line = unit(vertices[i] - vertices[(i - 1) % 4])
            edge_line = unit(vertices[(i + 1) % 4] - vertices[i])
            parallel = np.cross(normal, edge_line)
            parallel *= np.sign(np.dot(close_line, parallel))
            force = k / max(np.linalg.norm(delta), 1e-14) * parallel
    return (force, intersects)


def plane_force(vertices: Any, p: Any, v: Any, goal: Any, k: Any) -> Any:
    """Plane force using the frozen runtime contract."""
    return _plane(vertices, p, v, goal, k, False)[0]


def plane_force_closest_goal(vertices: Any, p: Any, v: Any, goal: Any, k: Any) -> Any:
    """Plane force closest goal using the frozen runtime contract."""
    f, check = _plane(vertices, p, v, goal, k, True)
    return np.r_[f, float(check)]


def cubic_force(vertices: Any, p: Any, v: Any, goal: Any, k: Any) -> Any:
    """Cubic force using the frozen runtime contract."""
    distances = [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (4, 0, 3, 7),
        (3, 2, 6, 7),
        (1, 5, 6, 2),
    ]
    force_faces = [
        distances[0],
        distances[1],
        distances[5],
        distances[3],
        distances[4],
        distances[2],
    ]
    norms = np.array(
        [np.linalg.norm(plane_dist_obs(vertices[list(face)], p)) for face in distances]
    )
    indices = np.flatnonzero(norms == norms.min())
    results = np.array(
        [
            plane_force_closest_goal(vertices[list(force_faces[i])], p, v, goal, k)
            for i in indices
        ]
    )
    count = np.count_nonzero(results[:, 3] == results[:, 3].min())
    return results[:count, :3].mean(axis=0)


def cylinder_force(
    a: Any, b: Any, radius: Any, p: Any, v: Any, goal: Any, k: Any
) -> Any:
    """Cylinder force using the frozen runtime contract."""
    axis = unit(a - b)
    to_start = unit(p - a)
    radial = unit(np.cross(np.cross(axis, to_start), axis))
    moment = np.cross(a, axis)
    ortho = (np.linalg.norm(np.cross(p, axis) - moment) - radius) * radial
    root = p - ortho
    start_edge, end_edge = (a + radial * radius, b + radial * radius)
    d2, d3 = (p - start_edge, p - end_edge)
    length = np.linalg.norm(start_edge - end_edge)
    cap = True
    if (
        np.linalg.norm(root - start_edge) <= length
        and np.linalg.norm(root - end_edge) <= length
    ):
        delta = ortho
        cap = False
        center = a
    elif np.dot(axis, to_start) < 0.99:
        center = a if np.linalg.norm(d2) < np.linalg.norm(d3) else b
        normal = axis if np.linalg.norm(d2) < np.linalg.norm(d3) else -axis
        cap_delta = np.dot(p - center, normal) * normal
        delta = cap_delta if np.linalg.norm(p - cap_delta - center) < radius else d2
    else:
        delta, center = (d2, a) if np.linalg.norm(d2) <= np.linalg.norm(d3) else (d3, b)
    force = perpendicular_force(delta, p, v, goal, k, 0.1)
    if cap and np.linalg.norm(delta) < 0.1 and (np.linalg.norm(v) != 0):
        other = unit(np.cross(radial, axis))
        x1, x2, x3 = (
            center + other * radius,
            center + radial * radius,
            center - other * radius,
        )
        normal = unit(np.cross(x3 - x1, x3 - x2))
        robot_obs = np.dot(p - x1, normal) * normal
        toward = unit(goal - p)
        den = np.dot(-robot_obs, toward)
        if abs(den) > 1e-28:
            intersect = p + toward * np.dot(robot_obs, robot_obs) / den
            if np.linalg.norm(intersect - center) < radius:
                direction = np.cross(np.cross(axis, unit(p - center)), axis)
                force = k / max(np.linalg.norm(delta), 1e-14) * unit(direction)
    return force
