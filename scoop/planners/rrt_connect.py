"""Plan native-contact-safe joint paths with RRT-Connect and frozen retiming."""

from __future__ import annotations
from typing import Any
from pathlib import Path
import copy
import time
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scoop.core.io import read, write, sha, now
from scoop.core.config import CONFIG
from scoop.checking.state import StateChecker




def search(spec: Any, seed: Any, deadline: Any) -> Any:
    """Search using the frozen runtime contract."""
    g = StateChecker(spec)
    rng = np.random.default_rng(seed)
    start = g.q0

    def done(status: Any, reason: Any, path: Any = None) -> Any:
        """Done using the frozen runtime contract."""
        return (
            dict(
                utc=now(),
                status=status,
                reason=reason,
                seed=seed,
                measurement_only=False,
                **g.report(),
            ),
            path,
            g,
        )

    if not g.valid(start):
        return done("PLAN_INFEASIBLE", "INITIAL_NATIVE_OR_SEMANTIC_STATE_REJECTED")
    goals = g.goal_states(rng, deadline)
    if not goals:
        return done(
            "TIMEOUT" if time.monotonic() >= deadline else "PLAN_INFEASIBLE",
            "NO_VALID_FREE_ORIENTATION_GOAL",
        )
    for goal in goals:
        if time.monotonic() >= deadline:
            return done("TIMEOUT", "JOINT_SEARCH_BUDGET")
        if g.edge(start, goal):
            return done("PLANNED", "DIRECT_JOINT_EDGE", [start, goal])
    trees = [
        dict(nodes=[start.copy()], parents=[-1], start=True),
        dict(nodes=[q.copy() for q in goals], parents=[-1] * len(goals), start=False),
    ]

    def extend(tree: Any, target: Any) -> Any:
        """Extend using the frozen runtime contract."""
        if time.monotonic() >= deadline:
            return (None, False)
        distances = np.max(np.abs(np.asarray(tree["nodes"]) - target), axis=1)
        near = int(np.argmin(distances))
        a = tree["nodes"][near]
        delta = np.asarray(target) - a
        length = float(np.max(abs(delta)))
        b = a + delta * min(1.0, CONFIG.extension_rad / max(length, 1e-12))
        if not g.edge(a, b):
            return (None, False)
        tree["nodes"].append(b)
        tree["parents"].append(near)
        return (len(tree["nodes"]) - 1, length <= CONFIG.extension_rad)

    def chain(tree: Any, index: Any) -> Any:
        """Chain using the frozen runtime contract."""
        path = []
        while index != -1:
            path.append(tree["nodes"][index])
            index = tree["parents"][index]
        return path[::-1]

    iteration = 0
    while time.monotonic() < deadline:
        a, b = trees if iteration % 2 == 0 else trees[::-1]
        iteration += 1
        target = (
            b["nodes"][int(rng.integers(len(b["nodes"])))]
            if rng.random() < CONFIG.goal_bias
            else rng.uniform(g.limits[:, 0], g.limits[:, 1])
        )
        ia, _ = extend(a, target)
        if ia is None:
            continue
        for _ in range(256):
            ib, reached = extend(b, a["nodes"][ia])
            if ib is None:
                break
            if reached:
                pa, pb = (chain(a, ia), chain(b, ib))
                path = pa + pb[-2::-1] if a["start"] else pb + pa[-2::-1]
                return done("PLANNED", "RRT_CONNECT", path)
    return done("TIMEOUT", "JOINT_SEARCH_BUDGET")


def plan(out: Any, seed: Any) -> Any:
    """Plan using the frozen runtime contract."""
    spec = read(out / "spec.json")
    tick = time.monotonic()
    deadline = tick + CONFIG.budget_s
    r, path, g = search(spec, seed, deadline)
    if path is None:
        write(out / "joint_plan.json", dict(r, elapsed_s=time.monotonic() - tick))
        return
    rng = np.random.default_rng(seed)
    path = [np.asarray(q) for q in path]
    for _ in range(CONFIG.shortcut_attempts):
        if len(path) < 3 or time.monotonic() > deadline:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j > i + 1 and g.edge(path[i], path[j]):
            path = path[: i + 1] + path[j:]
    # The matching frozen timing block is in scoop.optimize.timing.finalize.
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
        dict(parsed=dict(constraints=[]), source="SCOOP joint-space planner"),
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
            source_sha256=sha(__file__),
            planned_sha256=sha(out / "planned.npz"),
        ),
    )
