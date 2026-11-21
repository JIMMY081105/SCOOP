"""Preserve the original GELATO endpoint postprocessing policy."""

from __future__ import annotations
from typing import Any
import numpy as np

VARIANTS = ("endpoints", "clearance", "slow1_5")


def repair(
    traj: Any,
    times: Any,
    obstacles: Any,
    start: Any,
    goal: Any,
    variant: Any,
    *,
    margin: Any = 0.05,
    tracking_failed: Any = False,
) -> Any:
    """Return a copy plus an explicit trigger/change audit; no GELATO rerun."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    old = np.asarray(traj, float)
    old_times = np.asarray(times, float)
    if len(old) < 2 or old.shape[1] < 4 or (not np.isfinite(old).all()):
        raise ValueError("invalid trajectory")
    fixed = old.copy()
    clock = old_times.copy()
    if np.any(np.diff(clock) <= 0):
        raise ValueError("nonmonotonic input times")
    info = dict(
        variant=variant,
        margin_m=margin,
        algorithm="independent_postprocess_v1",
        triggered=False,
    )
    targets = np.array([start, goal], float)
    errors = np.linalg.norm(old[[0, -1], :3] - targets, axis=1)
    info["input_endpoint_errors_m"] = errors.tolist()
    if variant == "endpoints" and max(errors) > 0.01:
        info["triggered"] = True
        width = min(len(old), max(3, int(np.ceil(len(old) * 0.25))))
        u = np.linspace(0, 1, width)
        weight = 1 - 3 * u * u + 2 * u * u * u
        fixed[:width, :3] += weight[:, None] * (targets[0] - old[0, :3])
        fixed[-width:, :3] += weight[::-1, None] * (targets[1] - old[-1, :3])
        fixed[0, :3] = targets[0]
        fixed[-1, :3] = targets[1]
        info["transition_waypoints"] = width
    elif variant == "clearance":

        def deficits(points: Any) -> Any:
            """Deficits using the frozen runtime contract."""
            return np.array(
                [
                    max([margin - o.distance(p) for o in obstacles], default=0.0)
                    for p in points
                ]
            )

        before = deficits(fixed[:, :3])
        info["input_violating_points"] = int(np.sum(before > 1e-06))
        info["triggered"] = bool(np.any(before > 1e-06))
        updates = 0
        degenerate = 0
        iterations = 0
        if info["triggered"]:
            for iteration in range(20):
                iterations = iteration + 1
                for i, p in enumerate(fixed[:, :3]):
                    for obstacle in obstacles:
                        distance = obstacle.distance(p)
                        if distance >= margin - 1e-06:
                            continue
                        closest = obstacle.closest_point(p)
                        normal = p - closest
                        if distance < 0:
                            normal = -normal
                        norm = float(np.linalg.norm(normal))
                        if norm < 1e-12:
                            delta = 1e-05
                            normal = np.array(
                                [
                                    (
                                        obstacle.distance(p + np.eye(3)[k] * delta)
                                        - obstacle.distance(p - np.eye(3)[k] * delta)
                                    )
                                    / (2 * delta)
                                    for k in range(3)
                                ]
                            )
                            norm = float(np.linalg.norm(normal))
                            degenerate += 1
                        if norm < 1e-12:
                            primitive = getattr(obstacle, "primitive", obstacle)
                            normal = closest - primitive.center
                            norm = float(np.linalg.norm(normal))
                        if norm < 1e-12:
                            raise ValueError(
                                "undefined signed-distance projection normal"
                            )
                        p += (margin - distance + 1e-06) * normal / norm
                        updates += 1
                if iteration < 19:
                    points = fixed[:, :3].copy()
                    fixed[1:-1, :3] = 0.85 * points[1:-1] + 0.075 * (
                        points[:-2] + points[2:]
                    )
                if np.max(deficits(fixed[:, :3]), initial=0.0) <= 1e-06:
                    break
        after = deficits(fixed[:, :3])
        info.update(
            iterations=iterations,
            point_obstacle_updates=updates,
            degenerate_normal_fallbacks=degenerate,
            output_violating_points=int(np.sum(after > 1e-06)),
            maximum_remaining_deficit_m=float(max(0.0, np.max(after, initial=0.0))),
        )
    elif variant == "slow1_5" and tracking_failed:
        info["triggered"] = True
        info["time_factor"] = 1.5
        clock *= 1.5
        fixed[:, 3] /= 1.5
    if not np.isfinite(fixed).all():
        raise ValueError("postprocessing produced nonfinite coordinates")
    info.update(
        changed=not (np.array_equal(fixed, old) and np.array_equal(clock, old_times)),
        max_position_change_m=float(
            np.max(np.linalg.norm(fixed[:, :3] - old[:, :3], axis=1))
        ),
        output_endpoint_errors_m=np.linalg.norm(
            fixed[[0, -1], :3] - targets, axis=1
        ).tolist(),
    )
    return (fixed, clock, info)
