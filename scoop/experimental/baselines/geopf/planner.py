"""Acceleration integration and stop rule translated from SingleAgent.cpp."""

from __future__ import annotations
from typing import Any
from dataclasses import asdict
import time
import numpy as np
from . import forces as f
from scoop.core.config import GeoPFParams as Params, BASELINE_CONFIG


def obstacle_force(
    obs: Any,
    p: Any,
    v: Any,
    goal: Any,
    params: Any,
    rng: Any,
    vertices: Any = None,
    endpoints: Any = None,
) -> Any:
    """Obstacle force using the frozen runtime contract."""
    kind = obs.kind
    if kind == "sphere":
        return f.sphere_force(
            obs.center, obs.radius + params.margin, p, v, goal, params.k_circ, rng
        )
    if kind == "line":
        return f.line_force(*obs.endpoints, p, v, goal, params.k_line)
    if kind == "plane":
        return f.plane_force(
            vertices if vertices is not None else obs.vertices(params.margin),
            p,
            v,
            goal,
            params.k_plane,
        )
    if kind == "cube":
        return f.cubic_force(
            vertices if vertices is not None else obs.vertices(params.margin),
            p,
            v,
            goal,
            params.k_cubic,
        )
    if kind == "cylinder":
        a, b = endpoints if endpoints is not None else obs.axis_endpoints(params.margin)
        return f.cylinder_force(
            a, b, obs.radius + params.margin, p, v, goal, params.k_cylinder
        )
    if kind == "mesh":
        delta = p - obs.closest_point(p)
        delta = f.unit(delta) * max(np.linalg.norm(delta) - params.margin, 1e-14)
        return f.perpendicular_force(delta, p, v, goal, params.k_plane, 0.1)
    raise ValueError(kind)


def plan(start: Any, goal: Any, obstacles: Any, params: Any = None) -> Any:
    """Plan using the frozen runtime contract."""
    params = Params(**params) if isinstance(params, dict) else params or Params()
    p, goal = (np.asarray(start, float).copy(), np.asarray(goal, float))
    if p.shape != (3,) or goal.shape != (3,) or (not np.isfinite(np.r_[p, goal]).all()):
        raise ValueError("start/goal must be finite xyz")
    start_clock = time.perf_counter()
    rng = np.random.default_rng(params.seed)
    points, velocity, e = ([p.copy()], np.zeros(3), 1111.0)
    prepared = []
    for obs in obstacles:
        vertices = (
            obs.vertices(params.margin) if obs.kind in ("cube", "plane") else None
        )
        endpoints = (
            obs.axis_endpoints(params.margin) if obs.kind == "cylinder" else None
        )
        if vertices is not None:
            lower, upper = (vertices.min(axis=0), vertices.max(axis=0))
        else:
            lower = upper = None
        prepared.append((obs, vertices, endpoints, lower, upper))
    status = "MAX_STEPS"
    if np.linalg.norm(goal - p) <= BASELINE_CONFIG.point_goal_tolerance_m:
        return (
            np.array(points),
            dict(
                status="REACHED",
                reached=True,
                steps=0,
                elapsed_s=0.0,
                params=asdict(params),
            ),
        )
    for step in range(params.max_steps):
        force = f.attr_force(goal, p, params.k_attr)
        force += f.boundary_force(
            np.asarray(params.boundary_center),
            params.boundary_radius,
            p,
            velocity,
            goal,
            params.k_boundary,
            rng,
        )
        for obs, vertices, endpoints, lower, upper in prepared:
            if (
                lower is not None
                and np.linalg.norm(np.maximum(np.maximum(lower - p, p - upper), 0))
                >= 0.100000001
            ):
                continue
            force += obstacle_force(
                obs, p, velocity, goal, params, rng, vertices, endpoints
            )
        if not np.isfinite(force).all():
            status = "NONFINITE_FORCE"
            break
        acceleration = force / params.mass
        velocity += acceleration * params.dt
        speed = np.linalg.norm(velocity)
        if speed > params.v_max:
            velocity *= params.v_max / speed
        if e < 0.1:
            velocity *= 10 * e
        p = p + 0.5 * acceleration * params.dt**2 + velocity * params.dt
        points.append(p.copy())
        e = np.linalg.norm(goal - p)
        if e <= BASELINE_CONFIG.point_goal_tolerance_m:
            status = "REACHED"
            break
        if step % 100 == 0 and time.perf_counter() - start_clock > params.time_limit_s:
            status = "TIME_LIMIT"
            break
    points = np.array(points)
    return (
        points,
        dict(
            status=status,
            reached=status == "REACHED",
            steps=len(points) - 1,
            goal_error_m=float(np.linalg.norm(p - goal)),
            elapsed_s=time.perf_counter() - start_clock,
            path_length_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            params=asdict(params),
        ),
    )
