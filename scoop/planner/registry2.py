"""Cached optimisers for the unchanged RRT-Connect and Lazy A* searches."""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import time

import numpy as np

from scoop._io import now, read
from scoop.config import CONFIG
from scoop.planner.fastcheck import CachedChecker, ClearanceProbe, clearance_rule
from scoop.planner.lattice import LatticeConfig, lattice_search
from scoop.planner.postprocess import PostConfig, certify
from scoop.planner.postprocess2 import optimise
from scoop.planner.registry import PLANNERS as ORIGINAL_PLANNERS
from scoop.planner.registry import _fail, _observe_goals, goal_set_sha256
from scoop.planner.timing import finalize


def _settings(settings):
    post = dict(settings.get("post", {}))
    if "partial_attempts" in settings:
        if "partial_attempts" in post and settings["partial_attempts"] != post["partial_attempts"]:
            raise ValueError("Conflicting partial_attempts settings")
        post["partial_attempts"] = settings["partial_attempts"]
    clearance = settings.get("clearance_m")
    if clearance is not None:
        clearance = float(clearance)
        if not math.isfinite(clearance) or clearance <= 0:
            raise ValueError("clearance_m must be finite and positive")
    return PostConfig(**post), clearance, float(settings.get("budget_s", CONFIG.budget_s))


def _context(checker, clearance, path):
    cached = CachedChecker(checker)
    if clearance is None or len(path) < 3:
        return cached, None, None
    probe = ClearanceProbe(checker.spec, clearance)
    return cached, probe, clearance_rule(probe, cached)


def _finish(out, spec, checker, path, report, cached, probe, accept, post, seed, tick, deadline):
    rng = np.random.default_rng([seed, 1])
    path, info = optimise(path, cached, rng, post, deadline, accept)
    certified = certify(path, cached.edge)
    report.update(info, cache_state_hits=cached.state_hits, cache_edge_hits=cached.edge_hits,
                  clearance_probe_calls=0 if probe is None else probe.calls)
    if not certified:
        report.update(status="PLAN_INVALID", reason="POSTPROCESS_CERTIFICATION_FAILED", **checker.report())
        _fail(out, report, tick)
        return
    finalize(out, spec, checker, path, report, tick, Path(__file__), f"SCOOP {report['planner']} planner")


def plan_rrt_opt2(out: Path, seed: int, settings: dict | None = None) -> None:
    """Frozen RRT search and random shortcut sequence with cached edge checks."""
    from scoop.planner.joint import search

    post, clearance, budget = _settings(settings or {})
    spec = read(out / "spec.json")
    tick = time.monotonic()
    deadline = tick + budget
    with _observe_goals() as goals:
        report, path, checker = search(spec, seed, deadline)
    report.update(goals, planner="rrt-opt2", budget_s=budget, post_config=asdict(post),
                  clearance_m=clearance, raw_waypoints=0 if path is None else len(path),
                  search_s=time.monotonic() - tick, search_predicate_calls=checker.calls,
                  cache_state_hits=0, cache_edge_hits=0)
    if path is None:
        _fail(out, report, tick)
        return

    cached, probe, accept = _context(checker, clearance, path)
    rng = np.random.default_rng(seed)
    path = [np.asarray(q) for q in path]
    shortcut_tick, shortcut_calls = time.monotonic(), checker.calls
    for _ in range(CONFIG.shortcut_attempts):
        if len(path) < 3 or time.monotonic() > deadline:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j > i + 1 and cached.edge(path[i], path[j]):
            if accept is None or accept([path[i], path[j]], path[i:j + 1]):
                path = path[:i + 1] + path[j:]
    report.update(frozen_shortcut_s=time.monotonic() - shortcut_tick,
                  frozen_shortcut_predicate_calls=checker.calls - shortcut_calls)
    _finish(out, spec, checker, path, report, cached, probe, accept, post, seed, tick, deadline)


def plan_lazy_astar2(out: Path, seed: int, settings: dict | None = None) -> None:
    """Search using the original Lazy A* core and optimise with cached checks."""
    from scoop.planner.joint import StateChecker

    settings = settings or {}
    post, clearance, budget = _settings(settings)
    lattice = LatticeConfig(**{**settings.get("lattice", {}), "lazy": True})
    if lattice.edge_step_rad != CONFIG.edge_step_rad:
        raise ValueError("Lattice edge discretisation must equal CONFIG.edge_step_rad")
    spec = read(out / "spec.json")
    tick = time.monotonic()
    deadline = tick + budget
    checker = StateChecker(spec)
    start = checker.q0
    rng = np.random.default_rng(seed)
    report = dict(utc=now(), seed=seed, measurement_only=False, planner="lazy-astar2",
                  budget_s=budget, lattice_config=asdict(lattice), post_config=asdict(post),
                  clearance_m=clearance, goal_count=0, goal_set_sha256=goal_set_sha256([]),
                  goal_generation_called=False, cache_state_hits=0, cache_edge_hits=0)
    if not checker.valid(start):
        report.update(status="PLAN_INFEASIBLE", reason="INITIAL_NATIVE_OR_SEMANTIC_STATE_REJECTED",
                      **checker.report())
        _fail(out, report, tick)
        return

    goals = checker.goal_states(rng, deadline)
    report.update(goal_count=len(goals), goal_set_sha256=goal_set_sha256(goals),
                  goal_generation_called=True)
    if not goals:
        report.update(status="TIMEOUT" if time.monotonic() >= deadline else "PLAN_INFEASIBLE",
                      reason="NO_VALID_FREE_ORIENTATION_GOAL", **checker.report())
        _fail(out, report, tick)
        return

    path = None
    for goal in goals:
        if time.monotonic() >= deadline:
            break
        if checker.edge(start, goal):
            path = [start, goal]
            report.update(status="PLANNED", reason="DIRECT_JOINT_EDGE")
            break
    if path is None:
        found = lattice_search(checker.valid, checker.limits, start, goals, lattice, deadline)
        report.update(status=found["status"], reason=found["reason"],
                      lattice_stats=found["stats"], lattice_cost=found["cost"])
        path = found["path"]
    report.update(search_s=time.monotonic() - tick, search_predicate_calls=checker.calls)
    if path is None:
        report.update(**checker.report())
        _fail(out, report, tick)
        return

    report["raw_waypoints"] = len(path)
    cached, probe, accept = _context(checker, clearance, path)
    _finish(out, spec, checker, path, report, cached, probe, accept, post, seed, tick, deadline)


PLANNERS = {**ORIGINAL_PLANNERS, "rrt-opt2": plan_rrt_opt2, "lazy-astar2": plan_lazy_astar2}
