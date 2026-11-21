"""New point planner with measured-hand inflation and goal-distance taper.

Historical planner.py is untouched. Coefficients, integrator and stop rule are
copied from that implementation; only the obstacle margin is position dependent.
"""

from __future__ import annotations
from scoop.core.config import BASELINE_CONFIG
from typing import Any
from dataclasses import asdict, replace
import time, numpy as np
from .planner import Params, obstacle_force
from . import forces as f


def margin_at(p: Any, goal: Any, r_hand: Any, d_taper: Any) -> Any:
    """Margin at using the frozen runtime contract."""
    if r_hand < BASELINE_CONFIG.hand_margin_m or d_taper <= 0:
        raise ValueError("r_hand>=default0.05 and d_taper>0 required")
    return BASELINE_CONFIG.hand_margin_m + (
        r_hand - BASELINE_CONFIG.hand_margin_m
    ) * min(1.0, np.linalg.norm(np.asarray(goal) - p) / d_taper)


def plan(
    start: Any,
    goal: Any,
    obstacles: Any,
    params: Any = None,
    *,
    r_hand: Any,
    d_taper: Any,
) -> Any:
    """Plan using the frozen runtime contract."""
    params = params or Params()
    p = np.asarray(start, float).copy()
    goal = np.asarray(goal, float)
    if p.shape != (3,) or goal.shape != (3,) or (not np.isfinite(np.r_[p, goal]).all()):
        raise ValueError("finite xyz required")
    rng = np.random.default_rng(params.seed)
    points = [p.copy()]
    velocity = np.zeros(3)
    e = 1111.0
    tick = time.perf_counter()
    status = "MAX_STEPS"
    if np.linalg.norm(goal - p) <= BASELINE_CONFIG.point_goal_tolerance_m:
        return (
            np.array(points),
            dict(status="REACHED", reached=True, steps=0, elapsed_s=0.0),
        )
    for step in range(params.max_steps):
        local = replace(params, margin=float(margin_at(p, goal, r_hand, d_taper)))
        force = f.attr_force(goal, p, params.k_attr) + f.boundary_force(
            np.asarray(params.boundary_center),
            params.boundary_radius,
            p,
            velocity,
            goal,
            params.k_boundary,
            rng,
        )
        for obs in obstacles:
            force += obstacle_force(obs, p, velocity, goal, local, rng)
        if not np.isfinite(force).all():
            status = "NONFINITE_FORCE"
            break
        acc = force / params.mass
        velocity += acc * params.dt
        speed = np.linalg.norm(velocity)
        if speed > params.v_max:
            velocity *= params.v_max / speed
        if e < 0.1:
            velocity *= 10 * e
        p = p + 0.5 * acc * params.dt**2 + velocity * params.dt
        points.append(p.copy())
        e = np.linalg.norm(goal - p)
        if e <= BASELINE_CONFIG.point_goal_tolerance_m:
            status = "REACHED"
            break
        if step % 100 == 0 and time.perf_counter() - tick > params.time_limit_s:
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
            elapsed_s=time.perf_counter() - tick,
            path_length_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            params=asdict(params),
            r_hand=r_hand,
            d_taper=d_taper,
            margin_policy="0.05+(r_hand-0.05)*min(1,distance_to_B/d_taper)",
        ),
    )


def path(
    scene: Any,
    start: Any,
    goal: Any,
    obstacles: Any,
    *,
    r_hand: Any,
    d_taper: Any,
    params: Any = None,
) -> Any:
    """Path using the frozen runtime contract."""
    from scoop.experimental.baselines.initial import lift

    p = params or Params(time_limit_s=BASELINE_CONFIG.initial_budget_s)
    points, info = plan(start, goal, obstacles, p, r_hand=r_hand, d_taper=d_taper)
    attempts = [dict(label="primary", info=info)]
    fallbacks = []
    if not info["reached"]:
        rng = np.random.default_rng(p.seed)
        for i in range(BASELINE_CONFIG.start_retries):
            perturbation = rng.uniform(
                -BASELINE_CONFIG.start_perturb_m, BASELINE_CONFIG.start_perturb_m, 3
            )
            trial, detail = plan(
                start + perturbation,
                goal,
                obstacles,
                replace(p, seed=p.seed + i + 1),
                r_hand=r_hand,
                d_taper=d_taper,
            )
            attempts.append(dict(label=f"perturb_{i + 1}", info=detail))
            fallbacks.append(dict(choice="start_perturbation", attempt=i + 1))
            if detail["reached"]:
                points = np.vstack([start, trial])
                info = detail
                break
        if not info["reached"]:
            highest = max(
                (
                    float(o.record["center"][2]) + float(o.record["extent"][2]) / 2
                    for o in obstacles
                ),
                default=BASELINE_CONFIG.empty_obstacle_top_m,
            )
            high = np.array(
                [
                    start[0],
                    start[1],
                    max(
                        BASELINE_CONFIG.lift_min_z_m,
                        highest + BASELINE_CONFIG.lift_margin_m,
                        start[2],
                        goal[2],
                    ),
                ]
            )
            trial, detail = plan(
                high, goal, obstacles, p, r_hand=r_hand, d_taper=d_taper
            )
            attempts.append(dict(label="safe_height_geopf", info=detail))
            fallbacks.append(dict(choice="safe_height_geopf"))
            if detail["reached"]:
                points = np.vstack([start, high, trial])
                info = detail
            else:
                points = lift(start, goal, obstacles)
                info = dict(status="LIFT_FALLBACK", reached=True)
                fallbacks.append(dict(choice="lift"))
    return (
        points,
        dict(
            requested="geopf_hand_margin",
            used="lift" if info["status"] == "LIFT_FALLBACK" else "geopf_hand_margin",
            reached=info["reached"],
            geopf=info,
            attempts=attempts,
            fallbacks=fallbacks,
        ),
    )
