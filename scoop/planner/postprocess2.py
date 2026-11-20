"""Cached, clearance-aware path optimisation using the frozen state predicate."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np

from scoop.planner.fastcheck import CachedChecker
from scoop.planner.postprocess import PostConfig, _collinear_indices, densify, weighted_length

Accept = Callable[[Sequence[np.ndarray], Sequence[np.ndarray]], bool]


def _checked_collinear(path, replace, budget_left, deadline):
    kept = _collinear_indices(path)
    out = [path[0]]
    for first, last in zip(kept[:-1], kept[1:]):
        if last == first + 1:
            out.append(path[last])
        elif time.monotonic() < deadline and budget_left() and replace(
            [path[first], path[last]], path[first:last + 1]
        ):
            out.append(path[last])
        else:
            out.extend(path[first + 1:last + 1])
    return out


def _greedy_shortcut(path, replace, budget_left, deadline):
    out = [path[0]]
    first = 0
    while first < len(path) - 1:
        last = len(path) - 1
        while last > first + 1:
            if time.monotonic() >= deadline or not budget_left():
                last = first + 1
                break
            if replace([path[first], path[last]], path[first:last + 1]):
                break
            last -= 1
        out.append(path[last])
        first = last
    return out


def _dense_path(path, step, accept, deadline):
    if accept is None:
        return densify(path, step)
    # Subdivision changes the actual sample grid of the resulting short edges.
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        if time.monotonic() >= deadline:
            out.append(b)
            continue
        dense = densify([a, b], step)
        if len(dense) > 2 and accept(dense, [a, b]):
            out.extend(dense[1:])
        else:
            out.append(b)
    return np.asarray(out)


def _partial_shortcut(path, replace, rng, cfg, budget_left, deadline, accept):
    weights = np.asarray(cfg.joint_weights, dtype=float)
    dense = _dense_path(path, cfg.dense_step_rad, accept, deadline)
    accepted = 0
    for _ in range(cfg.partial_attempts):
        if time.monotonic() >= deadline or not budget_left() or len(dense) < 3:
            break
        i = int(rng.integers(0, len(dense) - 2))
        j = int(min(len(dense) - 1, i + 2 + rng.integers(0, cfg.partial_window - 1)))
        if j - i < 2:
            continue
        d = int(rng.integers(0, dense.shape[1]))
        window = dense[i:j + 1]
        candidate = window.copy()
        candidate[:, d] = np.linspace(window[0, d], window[-1, d], j - i + 1)
        if weighted_length(candidate, weights) >= weighted_length(window, weights) - 1e-9:
            continue
        if replace(candidate, window):
            dense[i:j + 1] = candidate
            accepted += 1
    return [q for q in dense], accepted


def optimise(path, cached: CachedChecker, rng: np.random.Generator, cfg: PostConfig,
             deadline: float, accept: Accept | None = None) -> tuple[list[np.ndarray], dict]:
    """Apply the original five stages, certifying the changed edges of each."""
    tick, first_calls = time.monotonic(), cached.calls

    def budget_left():
        return cached.calls - first_calls < cfg.max_predicate_calls

    def replace(new, old):
        if not all(cached.edge(a, b) for a, b in zip(new[:-1], new[1:])):
            return False
        return accept is None or accept(new, old)

    weights = np.asarray(cfg.joint_weights, dtype=float)
    before = weighted_length(path, weights)
    p = [np.asarray(q, dtype=float) for q in path]
    stages, rollbacks = [], []
    accepted, attempted_partial = 0, 0

    def stage(name, operation):
        nonlocal p
        if time.monotonic() >= deadline or not budget_left():
            stages.append(dict(name=name, skipped=True, reason="BUDGET_OR_DEADLINE"))
            return False
        previous = p
        first = cached.calls
        candidate = operation(previous)
        unchanged = {(a.tobytes(), b.tobytes()) for a, b in zip(previous[:-1], previous[1:])}
        reason = None
        for a, b in zip(candidate[:-1], candidate[1:]):
            key = (a.tobytes(), b.tobytes())
            if key in unchanged:
                continue
            if time.monotonic() >= deadline or (key not in cached.edge_cache and not budget_left()):
                reason = "BUDGET_OR_DEADLINE"
                break
            if not cached.edge(a, b):
                reason = "EDGE_REJECTED"
                break
        passed = reason is None
        if passed:
            p = candidate
        else:
            rollbacks.append(name)
        stages.append(dict(name=name, skipped=False, certified=passed, rollback=not passed,
                           reason=reason, predicate_calls=cached.calls - first,
                           waypoints_before=len(previous), waypoints_candidate=len(candidate),
                           waypoints_after=len(p)))
        return passed

    def partial(q):
        nonlocal attempted_partial
        candidate, attempted_partial = _partial_shortcut(
            q, replace, rng, cfg, budget_left, deadline, accept
        )
        return candidate

    if len(p) >= 3 and cfg.max_predicate_calls > 0:
        stage("collinear_before", lambda q: _checked_collinear(q, replace, budget_left, deadline))
        stage("greedy_before", lambda q: _greedy_shortcut(q, replace, budget_left, deadline))
        if stage("partial_shortcut", partial):
            accepted = attempted_partial
        stage("collinear_after", lambda q: _checked_collinear(q, replace, budget_left, deadline))
        stage("greedy_after", lambda q: _greedy_shortcut(q, replace, budget_left, deadline))

    return p, dict(
        post_s=time.monotonic() - tick,
        post_predicate_calls=cached.calls - first_calls,
        post_budget_exhausted=not budget_left(),
        post_deadline_exhausted=time.monotonic() >= deadline,
        partial_accepted=accepted,
        partial_accepted_before_rollback=attempted_partial,
        weighted_length_before=before,
        weighted_length_after=weighted_length(p, weights),
        waypoints_after=len(p),
        post_rollback_stages=rollbacks,
        post_stages=stages,
    )
