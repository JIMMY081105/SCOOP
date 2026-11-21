"""Frozen densify + retime + write step, factored out of ``joint.plan`` unchanged.

The body below is copied line for line from ``scoop/planner/joint.py::plan``
(everything after the random shortcut loop). ``joint.py`` itself is not edited,
because R1 requires its output to stay bitwise identical. A test must prove
that ``finalize`` on the RRT path reproduces ``joint.plan`` bitwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import time

import numpy as np

from scoop.core.io import write, sha
from scoop.core.config import CONFIG


def finalize(out: Path, spec: dict, g: Any, path: list, r: dict, tick: float,
             source: Path, label: str) -> dict:
    """Densify, retime with the frozen speed policy and write the planner outputs."""
    path = [np.asarray(q) for q in path]
    # The matching frozen timing block is in scoop.planners.rrt_connect.plan.
    dense = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        dense.extend(
            np.linspace(
                a,
                b,
                max(1, int(np.ceil(np.max(abs(b - a)) / CONFIG.edge_step_rad))) + 1,
            )[1:]
        )
    q = np.asarray(dense)
    poses = [g.set(v) for v in q]
    positions = np.array([p for p, h in poses])
    quats = np.array([h for p, h in poses])
    body_positions = []
    for v in q:
        g.set(v)
        body_positions.append(g.data.xpos[g.body].copy())
    body_positions = np.asarray(body_positions)
    baseline = spec["baseline_speed"]
    speed = baseline * spec["how"].get("speed_scale", 1.0)
    if not speed or speed <= 0:
        raise ValueError("Planning requires a measured matched baseline speed")
    dt = np.maximum(
        CONFIG.minimum_segment_s,
        np.maximum(
            np.linalg.norm(np.diff(body_positions, axis=0), axis=1)
            / (speed * CONFIG.speed_reserve),
            np.linalg.norm(np.diff(positions, axis=0), axis=1)
            / (speed * CONFIG.speed_reserve),
        ),
    )
    dt = np.maximum(
        dt, np.max(np.abs(np.diff(q, axis=0)), axis=1) / CONFIG.joint_speed_rad_s
    )
    times = np.r_[0.0, np.cumsum(dt)]
    v = np.r_[np.linalg.norm(np.diff(positions, axis=0), axis=1) / dt, 0.0]
    traj = np.c_[positions, v, np.full(len(q), 50.0)]
    arrays = dict(
        robot_pos=positions,
        robot_quat=quats,
        q=q,
        time_s=times,
        timestamps=times,
        target_positions=positions,
    )
    np.savez_compressed(out / "whole_reference.npz", **arrays)
    np.savez_compressed(out / "planned.npz", **arrays, traj_ori=traj, traj=traj)
    write(
        out / "planned.json",
        dict(parsed=dict(constraints=[]), source=label),
    )
    r.update(
        elapsed_s=time.monotonic() - tick,
        shortcut_points=len(path),
        reference_points=len(q),
        duration_s=float(times[-1]),
        edge_max_step_rad=float(np.max(np.abs(np.diff(q, axis=0)))),
        time_policy="body/hand segment speed <=.9*speed_scale*measured baseline; max joint speed .35rad/s; original native gates unchanged",
        **g.report(),
    )
    write(out / "joint_plan.json", r)
    write(
        out / "plan_result.json",
        dict(
            plan_status="PLANNED",
            measurement_only=False,
            source_sha256=sha(source),
            planned_sha256=sha(out / "planned.npz"),
        ),
    )
    return dict(q=q, hand=positions)
