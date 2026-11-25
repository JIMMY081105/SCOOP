"""Frozen lean shortcutting followed by duration-only improvements."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
import hashlib
from math import fsum
import time
from unittest.mock import patch

import numpy as np

from scoop.checking.clearance_lean import lean_clearance_rule
from scoop.core.config import CONFIG
from scoop.optimize.shortcut import PostConfig, weighted_length
from scoop.optimize.shortcut_cached import optimise


def _speed(spec):
    speed = spec["baseline_speed"] * spec["how"].get("speed_scale", 1.0)
    if not speed or speed <= 0:
        raise ValueError("Planning requires a measured matched baseline speed")
    return speed * CONFIG.speed_reserve


def _positions(g, q):
    hand, _ = g.set(q)
    return np.array([hand, g.data.xpos[g.body]])


def _segment_duration(a, b, positions, speed):
    a, b = np.asarray(a), np.asarray(b)
    n = max(1, int(np.ceil(np.max(abs(b - a)) / CONFIG.edge_step_rad)))
    q = np.asarray([a, *np.linspace(a, b, n + 1)[1:]])
    xyz = np.array([positions(v) for v in q])
    hand, body = (np.linalg.norm(np.diff(xyz[:, i], axis=0), axis=1) / speed
                  for i in range(2))
    dt = np.maximum(CONFIG.minimum_segment_s, np.maximum(body, hand))
    dt = np.maximum(
        dt, np.max(np.abs(np.diff(q, axis=0)), axis=1) / CONFIG.joint_speed_rad_s
    )
    return float(np.sum(dt))


def segment_duration(a, b, g, spec):
    """Compute retimed duration for one edge on the same grid as finalize."""
    return _segment_duration(a, b, lambda q: _positions(g, q), _speed(spec))


def path_duration(path, g, spec):
    """Sum the frozen retiming costs for the path's original segments."""
    speed = _speed(spec)

    def positions(q):
        return _positions(g, q)

    return fsum(
        _segment_duration(a, b, positions, speed)
        for a, b in zip(path[:-1], path[1:])
    )


def _duration_improves(new, old):
    return new < old - 1e-6


def _optimise_strict_duration(path, cached, probe, spec, g, budget: PostConfig, rng, deadline):
    """Run the five lean stages and delete certified duration-reducing waypoints.

    The lean optimiser checks edges before accepting a shortcut and certifies
    changed edges again at each stage boundary. Its subdivision proposals also
    pass the duration gate because subdivision can change retiming samples.
    """
    tick, first_calls = time.monotonic(), cached.calls
    clearance = None if probe is None else lean_clearance_rule(probe, cached)
    speed = _speed(spec)

    @lru_cache(maxsize=8192)
    def positions(key):
        return _positions(g, np.frombuffer(key, dtype=float))

    @lru_cache(maxsize=4096)
    def segment(a, b):
        return _segment_duration(
            np.frombuffer(a, dtype=float), np.frombuffer(b, dtype=float),
            lambda q: positions(q.tobytes()), speed,
        )

    def duration(points):
        return fsum(segment(a.tobytes(), b.tobytes()) for a, b in zip(points[:-1], points[1:]))

    def accept(new, old):
        if time.monotonic() >= deadline or not _duration_improves(duration(new), duration(old)):
            return False
        return clearance is None or clearance(new, old)

    def available():
        return (
            time.monotonic() < deadline
            and cached.calls - first_calls < budget.max_predicate_calls
        )

    p, info = optimise(path, cached, rng, budget, deadline, accept)
    removed = 0
    if len(p) >= 3 and budget.max_predicate_calls > 0:
        before, calls = len(p), cached.calls
        index = 1
        while index < len(p) - 1 and available():
            a, middle, b = p[index - 1:index + 2]
            if cached.edge(a, b) and accept([a, b], [a, middle, b]) and time.monotonic() < deadline:
                del p[index]
                removed += 1
            else:
                index += 1
        skipped = index == 1 and not removed
        info["post_stages"].append(dict(
            name="delete_waypoints", skipped=skipped, certified=True, rollback=False,
            reason="BUDGET_OR_DEADLINE" if skipped else None,
            predicate_calls=cached.calls - calls, waypoints_before=before,
            waypoints_candidate=len(p), waypoints_after=len(p),
        ))
    info.update(
        post_s=time.monotonic() - tick,
        post_predicate_calls=cached.calls - first_calls,
        post_budget_exhausted=cached.calls - first_calls >= budget.max_predicate_calls,
        post_deadline_exhausted=time.monotonic() >= deadline,
        weighted_length_after=weighted_length(p, np.asarray(budget.joint_weights, dtype=float)),
        waypoints_after=len(p),
        deleted_waypoints=removed,
        duration_segment_evaluations=segment.cache_info().misses,
        duration_fk_evaluations=positions.cache_info().misses,
    )
    return p, info


class _PredicateBudgetReached(Exception):
    """Opening a new frozen validity check would exceed the postprocessing budget."""


def _path_sha256(path):
    return hashlib.sha256(np.asarray(path, dtype="<f8").tobytes()).hexdigest()


def _edge_keys(path):
    return {(a.tobytes(), b.tobytes()) for a, b in zip(path[:-1], path[1:])}


def _certify_new_edges(path, previous_edges, cached):
    """Carry the input certificates forward and check every changed edge."""
    return all(
        (a.tobytes(), b.tobytes()) in previous_edges or cached.edge(a, b)
        for a, b in zip(path[:-1], path[1:])
    )


def optimise_duration(path, cached, probe, spec, g, budget: PostConfig, rng, deadline):
    """Keep frozen lean, then spend its unused native calls improving duration.

    The input path is already certified by the planner. Both stages retain
    certificates for inherited edges and check every replacement with the
    frozen predicate. If the shared budget ends within an edge, that edge
    cannot be accepted and is left out of the edge cache.
    """
    tick, first_calls = time.monotonic(), cached.calls
    p = [np.asarray(q, dtype=float) for q in path]
    clearance = None if probe is None else lean_clearance_rule(probe, cached)
    strict_rng = deepcopy(rng)
    limit = max(0, budget.max_predicate_calls)
    cap_interruptions = 0
    frozen_valid, frozen_edge = cached.g.valid, cached.edge

    def used():
        return cached.calls - first_calls

    def limited_valid(q):
        if used() >= limit:
            raise _PredicateBudgetReached
        return frozen_valid(q)

    def limited_edge(a, b):
        nonlocal cap_interruptions
        try:
            return frozen_edge(a, b)
        except _PredicateBudgetReached:
            cap_interruptions += 1
            return False

    strict_info = {}
    strict_duration = strict_sha256 = strict_certified = None
    selected = "lean"
    with patch.object(cached.g, "valid", limited_valid), patch.object(cached, "edge", limited_edge):
        lean, lean_info = optimise(p, cached, rng, budget, deadline, clearance)
        lean_certified = _certify_new_edges(lean, _edge_keys(p), cached)
        lean_calls = used()
        remaining = limit - lean_calls
        lean_duration = path_duration(lean, g, spec)
        if not lean_certified:
            best, selected = p, "input"
            strict_status = "LEAN_CERTIFICATE_FAILED"
        elif lean_info["post_deadline_exhausted"] or time.monotonic() >= deadline:
            best = lean
            strict_status = "DEADLINE"
        elif remaining <= 0:
            best = lean
            strict_status = "NO_PREDICATE_BUDGET"
        else:
            best = lean
            strict_cfg = replace(budget, max_predicate_calls=remaining)
            candidate, strict_info = _optimise_strict_duration(
                lean, cached, probe, spec, g, strict_cfg, strict_rng, deadline
            )
            strict_sha256 = _path_sha256(candidate)
            strict_certified = _certify_new_edges(candidate, _edge_keys(lean), cached)
            strict_duration = path_duration(candidate, g, spec)
            if strict_info["post_deadline_exhausted"] or time.monotonic() >= deadline:
                strict_status = "DEADLINE"
            elif not strict_certified:
                strict_status = "CERTIFICATE_FAILED"
            elif strict_duration < lean_duration:
                best, selected = candidate, "duration"
                strict_status = "SELECTED"
            else:
                strict_status = "LEAN_NO_LONGER"

    strict_calls = used() - lean_calls
    if used() > limit:
        raise AssertionError("Postprocessing exceeded its combined native predicate budget")

    selected_info = {"lean": lean_info, "duration": strict_info}.get(selected, {})
    weights = np.asarray(budget.joint_weights, dtype=float)
    return best, dict(
        post_s=time.monotonic() - tick,
        post_predicate_calls=used(),
        post_budget_exhausted=used() >= limit,
        post_deadline_exhausted=(
            lean_info["post_deadline_exhausted"] or strict_info.get("post_deadline_exhausted", False)
            or time.monotonic() >= deadline
        ),
        partial_accepted=selected_info.get("partial_accepted", 0),
        partial_accepted_before_rollback=selected_info.get("partial_accepted_before_rollback", 0),
        weighted_length_before=weighted_length(p, weights),
        weighted_length_after=weighted_length(best, weights),
        waypoints_after=len(best),
        post_rollback_stages=selected_info.get("post_rollback_stages", []),
        post_stages=selected_info.get("post_stages", []),
        deleted_waypoints=selected_info.get("deleted_waypoints", 0),
        duration_segment_evaluations=strict_info.get("duration_segment_evaluations", 0),
        duration_fk_evaluations=strict_info.get("duration_fk_evaluations", 0),
        duration_two_stage=dict(
            selected=selected,
            lean_path_sha256=_path_sha256(lean),
            lean_duration_s=lean_duration,
            lean_certified=lean_certified,
            lean_predicate_calls=lean_calls,
            lean_post_s=lean_info["post_s"],
            lean_partial_accepted=lean_info["partial_accepted"],
            duration_path_sha256=strict_sha256,
            duration_candidate_s=strict_duration,
            duration_certified=strict_certified,
            duration_status=strict_status,
            duration_predicate_budget=remaining,
            duration_predicate_calls=strict_calls,
            duration_post_s=strict_info.get("post_s", 0.0),
            native_predicate_budget=limit,
            budget_interruptions=cap_interruptions,
        ),
    )
