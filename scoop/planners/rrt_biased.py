"""Frozen RRT-Connect search with optional endpoint-box sampling."""

from __future__ import annotations
from typing import Any
from math import isfinite
import time
import numpy as np
from scoop.core.io import now
from scoop.core.config import CONFIG
from scoop.checking.state import StateChecker




def search(
    spec: Any, seed: Any, deadline: Any, *, p_box: float = 0.5, m: float = 0.3,
    goals=None, rng=None, checker=None, start_checked: bool = False,
) -> Any:
    """Run the frozen search with an independent endpoint-box sampling stream.

    A caller reusing IK goals can also pass the generator after IK. This
    preserves the tree's original random stream without repeating the solve.
    """
    if not isfinite(p_box) or not 0 <= p_box <= 1:
        raise ValueError("p_box must be between zero and one")
    if not isfinite(m) or m < 0:
        raise ValueError("m must be finite and nonnegative")
    g = StateChecker(spec) if checker is None else checker
    rng = np.random.default_rng(seed) if rng is None else rng
    box_rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 7919]) if p_box else None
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

    if not start_checked and not g.valid(start):
        return done("PLAN_INFEASIBLE", "INITIAL_NATIVE_OR_SEMANTIC_STATE_REJECTED")
    goals = g.goal_states(rng, deadline) if goals is None else list(goals)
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

    if box_rng is not None:
        endpoints = np.asarray(goals)
        box_lo = np.maximum(np.minimum(start, endpoints) - m, g.limits[:, 0])
        box_hi = np.minimum(np.maximum(start, endpoints) + m, g.limits[:, 1])

    def sample_uniform():
        if box_rng is not None and box_rng.random() < p_box:
            index = int(box_rng.integers(len(goals)))
            return box_rng.uniform(box_lo[index], box_hi[index])
        return rng.uniform(g.limits[:, 0], g.limits[:, 1])

    iteration = 0
    while time.monotonic() < deadline:
        a, b = trees if iteration % 2 == 0 else trees[::-1]
        iteration += 1
        target = (
            b["nodes"][int(rng.integers(len(b["nodes"])))]
            if rng.random() < CONFIG.goal_bias
            else sample_uniform()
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
