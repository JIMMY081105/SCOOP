"""Planner registry for the comparison: frozen RRT, RRT + optimisation, A*, Lazy A*.

Every entry has the same signature ``plan(out, seed, settings) -> None`` and writes
the same files as ``joint.plan`` (``joint_plan.json``, ``whole_reference.npz``,
``planned.npz``, ``planned.json``, ``plan_result.json``). The fairness rules are:
- one ``StateChecker`` per run, built from the unchanged ``spec.json``;
- identical start check, identical IK goal set (``goal_states`` with
  ``default_rng(seed)``) and identical direct-edge test, as in ``joint.search``;
- one wall-clock budget (``CONFIG.budget_s``) counted from before the checker is built;
  ``settings['budget_s']`` may shorten it in development sweeps only, never on test sets;
- one retiming (``timing.finalize``).
GCS will register here later with the same signature. It is not implemented now.
"""

from __future__ import annotations

from dataclasses import asdict
from contextlib import contextmanager
import hashlib
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from scoop._io import read, write, now
from scoop.config import CONFIG
from scoop.planner.lattice import LatticeConfig, lattice_search
from scoop.planner.postprocess import PostConfig, certify, optimise
from scoop.planner.timing import finalize


def goal_set_sha256(goals) -> str:
    """Hash the ordered, unmodified float64 IK goal set (including an empty set)."""
    values = np.asarray(goals, dtype="<f8").reshape(-1, 7)
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def _reference_edge(checker, a, b) -> bool:
    """Strict midpoint diagnostic, separate from the frozen sample-point gate.

    Floating-point steps can marginally exceed edge_step_rad, so a subsequent
    StateChecker.edge on a dense segment may introduce an additional midpoint.
    These extra samples are diagnostic only and are not a planner or score gate.
    """
    a, b = np.asarray(a), np.asarray(b)
    n = max(1, int(np.ceil(np.max(np.abs(b-a))/CONFIG.edge_step_rad)))
    points = np.linspace(a, b, n+1)
    return certify(points, checker.edge)


@contextmanager
def _observe_goals():
    """Observe the original call once; never solve IK twice or change its RNG."""
    from scoop.planner.joint import StateChecker

    original = StateChecker.goal_states
    info = dict(goal_count=0, goal_set_sha256=goal_set_sha256([]), goal_generation_called=False)

    def observed(checker, rng, deadline):
        goals = original(checker, rng, deadline)
        info.update(goal_count=len(goals), goal_set_sha256=goal_set_sha256(goals), goal_generation_called=True)
        return goals

    with patch.object(StateChecker, "goal_states", observed):
        yield info


def _fail(out: Path, r: dict, tick: float) -> None:
    write(out / "joint_plan.json", dict(r, elapsed_s=time.monotonic() - tick))


def plan_rrt(out: Path, seed: int, settings: dict | None = None) -> None:
    """The frozen M8 planner, untouched."""
    from scoop.planner import joint

    if float((settings or {}).get("budget_s", CONFIG.budget_s)) != CONFIG.budget_s:
        raise ValueError("The frozen RRT budget must remain CONFIG.budget_s")
    original = joint.search
    search_info = {}

    def observed_search(spec, seed, deadline):
        tick = time.monotonic()
        result = original(spec, seed, deadline)
        r, path, checker = result
        search_info.update(search_s=time.monotonic()-tick, search_predicate_calls=checker.calls,
                           raw_waypoints=0 if path is None else len(path))
        return result

    with _observe_goals() as goals, patch.object(joint, "search", observed_search):
        joint.plan(out, seed)
    r = read(out / "joint_plan.json")
    r.update(goals, **search_info, planner="rrt", budget_s=CONFIG.budget_s)
    r.update(post_s=max(0.0, r["elapsed_s"]-r["search_s"]),
             post_predicate_calls=r["state_queries"]-r["search_predicate_calls"],
             waypoints_after=r.get("shortcut_points", 0))
    write(out / "joint_plan.json", r)


def plan_rrt_opt(out: Path, seed: int, settings: dict | None = None) -> None:
    """Frozen RRT-Connect search + frozen random shortcut, then the shared optimisation."""
    from scoop.planner.joint import search

    settings = settings or {}
    post = PostConfig(**settings.get("post", {}))
    spec = read(out / "spec.json")
    budget = float(settings.get("budget_s", CONFIG.budget_s))  # override only in dev sweeps
    tick = time.monotonic()
    deadline = tick + budget
    with _observe_goals() as goals:
        r, path, g = search(spec, seed, deadline)
    r.update(goals, raw_waypoints=0 if path is None else len(path))
    r["budget_s"] = budget
    r["search_s"] = time.monotonic() - tick
    r["search_predicate_calls"] = g.calls
    if path is None:
        r.update(planner="rrt-opt")
        _fail(out, r, tick)
        return
    rng = np.random.default_rng(seed)
    path = [np.asarray(q) for q in path]
    shortcut_tick, shortcut_calls = time.monotonic(), g.calls
    for _ in range(CONFIG.shortcut_attempts):  # identical to joint.plan
        if len(path) < 3 or time.monotonic() > deadline:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j > i + 1 and g.edge(path[i], path[j]):
            path = path[: i + 1] + path[j:]
    r.update(frozen_shortcut_s=time.monotonic()-shortcut_tick,
             frozen_shortcut_predicate_calls=g.calls-shortcut_calls)
    post_rng = np.random.default_rng([seed, 1])
    path, info = optimise(path, g.edge, lambda: g.calls, post_rng, post, deadline)
    r.update(info, planner="rrt-opt", post_config=asdict(post))
    if not certify(path, g.edge):
        r.update(status="PLAN_INVALID", reason="POSTPROCESS_CERTIFICATION_FAILED", **g.report())
        _fail(out, r, tick)
        return
    finalize(out, spec, g, path, r, tick, Path(__file__), "SCOOP rrt-opt planner")


def plan_lattice(out: Path, seed: int, settings: dict | None = None) -> None:
    """Joint-lattice A* (``lazy=False``) or Lazy weighted A* (``lazy=True``)."""
    from scoop.planner.joint import StateChecker

    settings = settings or {}
    lattice = LatticeConfig(**settings.get("lattice", {}))
    post = PostConfig(**settings.get("post", {}))
    if lattice.edge_step_rad != CONFIG.edge_step_rad:
        raise ValueError("Lattice edge discretisation must equal CONFIG.edge_step_rad")
    name = "lazy-astar" if lattice.lazy else "astar"
    spec = read(out / "spec.json")
    budget = float(settings.get("budget_s", CONFIG.budget_s))  # override only in dev sweeps
    tick = time.monotonic()
    deadline = tick + budget
    g = StateChecker(spec)
    rng = np.random.default_rng(seed)
    start = g.q0
    r = dict(utc=now(), seed=seed, measurement_only=False, planner=name, budget_s=budget,
             goal_count=0, goal_set_sha256=goal_set_sha256([]), goal_generation_called=False,
             lattice_config=asdict(lattice), post_config=asdict(post))
    if not g.valid(start):  # same order as joint.search
        r.update(status="PLAN_INFEASIBLE", reason="INITIAL_NATIVE_OR_SEMANTIC_STATE_REJECTED", **g.report())
        _fail(out, r, tick)
        return
    goals = g.goal_states(rng, deadline)
    r["goal_count"] = len(goals)
    r.update(goal_set_sha256=goal_set_sha256(goals), goal_generation_called=True)
    if not goals:
        r.update(status="TIMEOUT" if time.monotonic() >= deadline else "PLAN_INFEASIBLE",
                 reason="NO_VALID_FREE_ORIENTATION_GOAL", **g.report())
        _fail(out, r, tick)
        return
    path = None
    for goal in goals:  # same direct-edge test as joint.search
        if time.monotonic() >= deadline:
            break
        if g.edge(start, goal):
            path = [start, goal]
            r.update(status="PLANNED", reason="DIRECT_JOINT_EDGE")
            break
    if path is None:
        found = lattice_search(g.valid, g.limits, start, goals, lattice, deadline)
        r.update(status=found["status"], reason=found["reason"], lattice_stats=found["stats"],
                 lattice_cost=found["cost"])
        path = found["path"]
    r["search_s"] = time.monotonic() - tick
    r["search_predicate_calls"] = g.calls
    if path is None:
        r.update(**g.report())
        _fail(out, r, tick)
        return
    r["raw_waypoints"] = len(path)
    post_rng = np.random.default_rng([seed, 1])
    path, info = optimise(path, g.edge, lambda: g.calls, post_rng, post, deadline)
    r.update(info)
    if not certify(path, g.edge):
        r.update(status="PLAN_INVALID", reason="POSTPROCESS_CERTIFICATION_FAILED", **g.report())
        _fail(out, r, tick)
        return
    finalize(out, spec, g, path, r, tick, Path(__file__), f"SCOOP {name} planner")


PLANNERS = {
    "rrt": plan_rrt,
    "rrt-opt": plan_rrt_opt,
    "astar": lambda out, seed, settings=None: plan_lattice(
        out, seed, {**(settings or {}), "lattice": {**(settings or {}).get("lattice", {}), "lazy": False}}),
    "lazy-astar": lambda out, seed, settings=None: plan_lattice(
        out, seed, {**(settings or {}), "lattice": {**(settings or {}).get("lattice", {}), "lazy": True}}),
}
