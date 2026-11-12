"""Create baseline initial paths with the frozen fallback order and resampling."""

from __future__ import annotations
from typing import Any
from pathlib import Path
from dataclasses import replace
import numpy as np
from scoop.baselines.geopf import plan, Params


def resample(points: Any, count: Any = 161) -> Any:
    """Resample using the frozen runtime contract."""
    points = np.asarray(points, float)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-10]
    points = points[keep]
    if len(points) == 1:
        return np.repeat(points, count, axis=0)
    if len(points) < 1:
        raise ValueError("trajectory has no positions")
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.column_stack(
        [np.interp(np.linspace(0, arc[-1], count), arc, points[:, i]) for i in range(3)]
    )


def lift(start: Any, goal: Any, obstacles: Any) -> Any:
    """Lift using the frozen runtime contract."""
    highest = max(
        (
            float(o.record["center"][2]) + float(o.record["extent"][2]) / 2
            for o in obstacles
        ),
        default=0.2,
    )
    height = max(0.36, highest + 0.16, start[2], goal[2])
    return resample(
        [start, [start[0], start[1], height], [goal[0], goal[1], height], goal]
    )


def path(
    scene: Any,
    start: Any,
    goal: Any,
    obstacles: Any,
    method: Any = "geopf",
    params: Any = None,
    fallback: Any = True,
) -> Any:
    """Path using the frozen runtime contract."""
    params = params or Params()
    if method == "generator":
        with np.load(Path(scene) / "traj/initial.npz") as z:
            points = z["robot_pos"].copy()
        return (
            points,
            dict(
                requested=method,
                used=method,
                reached=bool(np.linalg.norm(points[-1] - goal) < 0.01),
                generator_original_unchanged=True,
                fallbacks=[],
            ),
        )
    if method == "straight":
        return (
            np.linspace(start, goal, 161),
            dict(requested=method, used=method, reached=True, fallbacks=[]),
        )
    if method == "lift":
        return (
            lift(start, goal, obstacles),
            dict(requested=method, used=method, reached=True, fallbacks=[]),
        )
    if method != "geopf":
        raise ValueError(method)
    points, info = plan(start, goal, obstacles, params)
    attempts = [dict(attempt="default", info=info)]
    fallbacks = []
    if not info["reached"] and fallback:
        rng = np.random.default_rng(params.seed)
        for i in range(5):
            perturbation = rng.uniform(-0.01, 0.01, 3)
            trial, trial_info = plan(
                start + perturbation,
                goal,
                obstacles,
                replace(params, seed=params.seed + i + 1),
            )
            attempts.append(
                dict(
                    attempt=f"perturb_{i + 1}",
                    start_perturbation_m=perturbation.tolist(),
                    info=trial_info,
                )
            )
            fallbacks.append(
                dict(
                    problem="geopf_unreached",
                    choice="start_perturbation",
                    attempt=i + 1,
                    seed=params.seed + i + 1,
                )
            )
            if trial_info["reached"]:
                points = np.vstack([start, trial])
                info = trial_info
                break
        if not info["reached"]:
            highest = max(
                (
                    float(o.record["center"][2]) + float(o.record["extent"][2]) / 2
                    for o in obstacles
                ),
                default=0.2,
            )
            high = np.array(
                [start[0], start[1], max(0.36, highest + 0.16, start[2], goal[2])]
            )
            trial, trial_info = plan(high, goal, obstacles, params)
            attempts.append(dict(attempt="safe_height_geopf", info=trial_info))
            fallbacks.append(
                dict(problem="geopf_unreached", choice="safe_height_geopf")
            )
            if trial_info["reached"]:
                points = np.vstack([start, high, trial])
                info = trial_info
            else:
                points = lift(start, goal, obstacles)
                info = dict(reached=True, status="LIFT_FALLBACK")
                fallbacks.append(dict(problem="geopf_unreached", choice="lift"))
    return (
        points,
        dict(
            requested=method,
            used="lift" if info["status"] == "LIFT_FALLBACK" else "geopf",
            reached=info["reached"],
            geopf=info,
            attempts=attempts,
            fallbacks=fallbacks,
        ),
    )
