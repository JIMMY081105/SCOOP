"""Cached, clearance-aware planners using the unchanged native checker."""

from dataclasses import asdict
import hashlib
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from scoop.checking.cached import CachedChecker
from scoop.checking.clearance_lean import LeanClearanceProbe, lean_clearance_rule
from scoop.checking.state import StateChecker
from scoop.core.config import CONFIG
from scoop.core.io import now, read, write
from scoop.optimize.shortcut import certify
from scoop.optimize.shortcut_cached import optimise
from scoop.optimize.timing import finalize
from scoop.planners import rrt_connect
from scoop.planners._cached import _settings
from scoop.planners._standard import _fail, _observe_goals, goal_set_sha256
from scoop.planners.lattice import LatticeConfig, lattice_search


class _Handoff(Exception):
    """The lattice predicate limit was crossed before a path was confirmed."""


def _summary(name, seed, budget, post, clearance):
    return dict(
        utc=now(), seed=seed, measurement_only=False, planner=name,
        budget_s=budget, post_config=asdict(post), clearance_m=clearance,
        goal_count=0, goal_set_sha256=goal_set_sha256([]), goal_generation_called=False,
        cache_state_hits=0, cache_edge_hits=0, prefilled_states=0,
        probe_s=0.0, valid_s=0.0, clearance_probe_calls=0,
        handoff=False, handoff_pre_calls=0, handoff_pre_s=0.0, handoff_rrt_calls=0,
    )


def _finish(out, spec, checker, path, report, post, clearance, seed, tick, deadline,
            states, rrt_shortcut=False):
    predecessor_calls = report["handoff_pre_calls"]
    if path is None:
        report.update(checker.report())
        report["state_queries"] += predecessor_calls
        _fail(out, report, tick)
        return

    raw = np.asarray(path, dtype="<f8")
    report.update(raw_waypoints=len(raw), raw_path_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
    cached = CachedChecker(checker)
    cached.state_cache.update(states)
    report["prefilled_states"] = len(cached.state_cache)
    probe = None if clearance is None or len(path) < 3 else LeanClearanceProbe(spec, clearance)
    accept = None if probe is None else lean_clearance_rule(probe, cached)
    valid = checker.valid
    valid_s = 0.0

    def timed_valid(q):
        nonlocal valid_s
        before = time.perf_counter()
        try:
            return valid(q)
        finally:
            valid_s += time.perf_counter() - before

    with patch.object(checker, "valid", timed_valid):
        if rrt_shortcut:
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
        rng = np.random.default_rng([seed, 1])
        path, info = optimise(path, cached, rng, post, deadline, accept)
        certified = certify(path, cached.edge)

    report.update(
        info, cache_state_hits=cached.state_hits, cache_edge_hits=cached.edge_hits,
        clearance_probe_calls=0 if probe is None else probe.calls,
        probe_s=0.0 if probe is None else probe.seconds, valid_s=valid_s,
    )
    if certified:
        finalize(out, spec, checker, path, report, tick, Path(__file__), f"SCOOP {report['planner']} planner")
        if predecessor_calls:
            report["state_queries"] += predecessor_calls
            write(out / "joint_plan.json", report)
    else:
        report.update(status="PLAN_INVALID", reason="POSTPROCESS_CERTIFICATION_FAILED", **checker.report())
        report["state_queries"] += predecessor_calls
        _fail(out, report, tick)
    np.save(out / "raw_search_path.npy", raw, allow_pickle=False)


def plan_rrt_opt_lean(out, seed, settings=None):
    """Apply the lean clearance rule to the cached RRT optimiser."""
    post, clearance, budget = _settings(settings or {})
    spec = read(out / "spec.json")
    tick = time.monotonic()
    deadline = tick + budget
    with _observe_goals() as observed:
        result, path, checker = rrt_connect.search(spec, seed, deadline)
    report = _summary("rrt-opt-lean", seed, budget, post, clearance)
    report.update(result, **observed, search_s=time.monotonic() - tick,
                  search_predicate_calls=checker.calls, raw_waypoints=0)
    _finish(out, spec, checker, path, report, post, clearance, seed, tick, deadline, {},
            rrt_shortcut=True)


def plan_lattice_lean(out, seed, settings, search, name):
    """Run a lazy lattice search and reuse its exact valid results in the optimiser."""
    settings = settings or {}
    post, clearance, budget = _settings(settings)
    lattice = LatticeConfig(**{**settings.get("lattice", {}), "lazy": True})
    if lattice.edge_step_rad != CONFIG.edge_step_rad:
        raise ValueError("Lattice edge discretisation must equal CONFIG.edge_step_rad")
    limit = settings.get("handoff_calls")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("handoff_calls must be a positive integer or null")
    spec = read(out / "spec.json")
    tick = time.monotonic()
    deadline = tick + budget
    checker = StateChecker(spec)
    start = checker.q0
    rng = np.random.default_rng(seed)
    report = _summary(name, seed, budget, post, clearance)
    report.update(lattice_config=asdict(lattice), handoff_calls=limit, raw_waypoints=0)
    if not checker.valid(start):
        report.update(status="PLAN_INFEASIBLE", reason="INITIAL_NATIVE_OR_SEMANTIC_STATE_REJECTED",
                      search_s=time.monotonic() - tick, search_predicate_calls=checker.calls)
        _finish(out, spec, checker, None, report, post, clearance, seed, tick, deadline, {})
        return
    goals = checker.goal_states(rng, deadline)
    report.update(goal_count=len(goals), goal_set_sha256=goal_set_sha256(goals), goal_generation_called=True)
    if not goals:
        report.update(status="TIMEOUT" if time.monotonic() >= deadline else "PLAN_INFEASIBLE",
                      reason="NO_VALID_FREE_ORIENTATION_GOAL", search_s=time.monotonic() - tick,
                      search_predicate_calls=checker.calls)
        _finish(out, spec, checker, None, report, post, clearance, seed, tick, deadline, {})
        return

    path, states = None, {}
    for goal in goals:
        if time.monotonic() >= deadline:
            break
        if checker.edge(start, goal):
            path = [start, goal]
            report.update(status="PLANNED", reason="DIRECT_JOINT_EDGE")
            break

    def record_valid(q):
        result = bool(checker.valid(q))
        states[q.tobytes()] = result
        if limit is not None and checker.calls > limit:
            raise _Handoff
        return result

    if path is None:
        try:
            found = search(record_valid, checker.limits, start, goals, lattice, deadline)
        except _Handoff:
            report.update(handoff=True, handoff_pre_calls=checker.calls, handoff_pre_s=time.monotonic() - tick)
            states.clear()
            with _observe_goals() as observed:
                result, path, checker = rrt_connect.search(spec, seed, deadline)
            report.update(handoff_rrt_calls=checker.calls, handoff_goal_set_sha256=observed["goal_set_sha256"],
                          status=result["status"], reason=result["reason"])
            if observed["goal_set_sha256"] != report["goal_set_sha256"]:
                raise RuntimeError("RRT handoff did not reproduce the ordered IK goal set")
        else:
            report.update(status=found["status"], reason=found["reason"],
                          lattice_stats=found["stats"], lattice_cost=found["cost"])
            path = found["path"]

    report.update(search_s=time.monotonic() - tick,
                  search_predicate_calls=checker.calls + report["handoff_pre_calls"])
    _finish(out, spec, checker, path, report, post, clearance, seed, tick, deadline, states,
            rrt_shortcut=report["handoff"])


def plan_lazy_astar_lean(out, seed, settings=None):
    """Search the frozen Lazy A* lattice and optimise with exact caching."""
    plan_lattice_lean(out, seed, settings, lattice_search, "lazy-astar-lean")
