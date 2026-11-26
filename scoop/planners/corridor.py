"""Bounded Lazy A* on the lattice points around a certified RRT path."""

from __future__ import annotations

from dataclasses import asdict
import heapq
from itertools import count
from math import isfinite
import time

import numpy as np
from scipy.spatial import cKDTree

from scoop.checking.cached import CachedChecker
from scoop.core.config import CONFIG
from scoop.optimize.shortcut import densify
from scoop.planners.lattice import LatticeConfig, SearchStats


STEP_RAD = 0.1


class _SearchLimit(Exception):
    """Stop a corridor evaluation without treating an unchecked state as invalid."""


class _BoundedPredicate:
    def __init__(self, checker, max_calls, deadline):
        self.checker = checker
        self.first_calls = checker.calls
        self.max_calls = max_calls
        self.deadline = deadline

    @property
    def calls(self):
        return self.checker.calls - self.first_calls

    def valid(self, q):
        if time.monotonic() >= self.deadline:
            raise _SearchLimit("CORRIDOR_SEARCH_BUDGET")
        if self.calls >= self.max_calls:
            raise _SearchLimit("CORRIDOR_PREDICATE_LIMIT")
        return self.checker.valid(q)


def corridor_samples(path):
    """Sample each seed edge at no more than 0.1 rad in infinity norm."""
    return densify(path, STEP_RAD)


def corridor_search(checker, path, goals, deadline, *, rho=0.3, K_c=20_000):
    """Search within rho of the seed samples with at most K_c native checks.

    Membership applies to nodes (including continuous goals). Edge interiors
    are checked at the frozen native sample points without a corridor test.
    """
    if not isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and nonnegative")
    if type(K_c) is not int or K_c <= 0:
        raise ValueError("K_c must be a positive integer")

    tick = time.monotonic()
    guarded = _BoundedPredicate(checker, K_c, deadline)
    cached = CachedChecker(guarded, CONFIG.edge_step_rad)
    stats = SearchStats()

    def finish(status, reason, candidate=None, cost=None):
        stats.predicate_calls = guarded.calls
        stats.edge_cache_hits = cached.edge_hits
        return dict(
            status=status, reason=reason, path=candidate, cost=cost,
            stats=asdict(stats), search_s=time.monotonic() - tick,
        )

    if rho == 0:
        return finish("PLAN_INFEASIBLE", "CORRIDOR_DISABLED")

    start = np.asarray(path[0], dtype=float)
    limits = np.asarray(checker.limits)
    samples = corridor_samples(path)
    index = cKDTree(samples)
    cfg = LatticeConfig()
    dim = start.size
    lower, upper = limits[:, 0], limits[:, 1]

    def inside(q):
        if np.any(q < lower) or np.any(q > upper):
            return False
        # The tree computes the exact nearest L-infinity distance. Check the
        # inclusive bound ourselves to retain points exactly at rho.
        distance, _ = index.query(q, k=1, p=np.inf)
        return distance <= rho

    goals = [np.asarray(goal, dtype=float) for goal in goals if inside(goal)]
    stats.extra.update(seed_samples=len(samples), eligible_goals=len(goals))
    if not goals:
        return finish("PLAN_INFEASIBLE", "NO_CORRIDOR_GOALS")

    point, point_allowed = {}, {}
    start_key = (0,) * dim
    point[start_key] = start
    for i, goal in enumerate(goals):
        point[("G", i)] = goal

    def grid_point(key):
        if key not in point:
            point[key] = start + STEP_RAD * np.asarray(key, dtype=float)
        return point[key]

    def cost(a, b):
        return float(np.linalg.norm(b - a))

    def heuristic(q):
        return min(cost(q, goal) for goal in goals)

    def successors(key, q):
        adjacent = []
        for axis in range(dim):
            for step in (-1, 1):
                move = list(key)
                move[axis] += step
                adjacent.append(tuple(move))
        for i, goal in enumerate(goals):
            delta = goal - q
            move = np.sign(np.round(delta / STEP_RAD)).astype(int)
            if np.count_nonzero(move) > 1:
                diagonal = tuple(int(a + b) for a, b in zip(key, move))
                if diagonal not in adjacent:
                    adjacent.append(diagonal)
            if np.max(np.abs(delta)) <= cfg.goal_connect_rad:
                adjacent.append(("G", i))
        return adjacent

    order = count()
    queue = [(cfg.epsilon * heuristic(start), next(order), 0.0, start_key, None)]
    closed = {}
    best_g = {}
    invalid_nodes = set()

    try:
        while queue:
            if time.monotonic() >= deadline:
                raise _SearchLimit("CORRIDOR_SEARCH_BUDGET")
            _, _, g_value, key, parent = heapq.heappop(queue)
            if key in closed:
                continue
            q = point[key]
            if parent is not None:
                before = len(cached.edge_cache)
                ok = cached.edge(point[parent], q)
                stats.edges_evaluated += len(cached.edge_cache) - before
                if not ok:
                    if cached.state_cache.get(q.tobytes()) is False:
                        invalid_nodes.add(key)
                        stats.invalid_nodes = len(invalid_nodes)
                    stats.lazy_rejects += 1
                    continue
            closed[key] = parent
            stats.expansions += 1
            if key[0] == "G":
                candidate = []
                while key is not None:
                    candidate.append(point[key].copy())
                    key = closed[key]
                return finish("PLANNED", "CORRIDOR_LAZY_ASTAR", candidate[::-1], g_value)

            for next_key in successors(key, q):
                if next_key in closed:
                    continue
                next_q = grid_point(next_key)
                if next_key not in point_allowed:
                    point_allowed[next_key] = inside(next_q)
                if not point_allowed[next_key]:
                    continue
                next_g = g_value + cost(q, next_q)
                parent_key = next_key, key
                if next_g >= best_g.get(parent_key, float("inf")):
                    continue
                best_g[parent_key] = next_g
                h = 0.0 if next_key[0] == "G" else heuristic(next_q)
                heapq.heappush(queue, (next_g + cfg.epsilon * h, next(order), next_g, next_key, key))
                stats.pushes += 1
            stats.peak_open = max(stats.peak_open, len(queue))
    except _SearchLimit as exc:
        return finish("TIMEOUT", str(exc))
    return finish("PLAN_INFEASIBLE", "CORRIDOR_EXHAUSTED")
