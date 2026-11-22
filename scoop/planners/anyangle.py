"""Lazy any-angle search with an independent queue entry for each parent."""

from dataclasses import dataclass
import heapq
import itertools
import time
from typing import Callable, Sequence

import numpy as np

from scoop.planners.lattice import INF, LatticeConfig, SearchStats, _is_goal, bisection_order


@dataclass
class AnyangleStats(SearchStats):
    anyangle_pushes: int = 0
    anyangle_rejects: int = 0
    los_samples: int = 0


def _edge_ok(valid, state_ok, cache, stats, step, ka, qa, kb, qb, anyangle):
    key = (ka, kb)
    hit = cache.get(key)
    if hit is not None:
        stats.edge_cache_hits += 1
        return hit
    stats.edges_evaluated += 1
    before = stats.predicate_calls
    ok = state_ok(kb, qb) and state_ok(ka, qa)
    if ok:
        n = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / step)))
        if n > 1:
            points = np.linspace(qa, qb, n + 1)
            for i in bisection_order(n):
                stats.predicate_calls += 1
                if not valid(points[i]):
                    ok = False
                    break
    if anyangle:
        stats.los_samples += stats.predicate_calls - before
    cache[key] = ok
    return ok


def anyangle_search(
    valid: Callable[[np.ndarray], bool],
    limits: np.ndarray,
    start: Sequence[float],
    goals: Sequence[Sequence[float]],
    cfg: LatticeConfig,
    deadline: float,
) -> dict:
    """Queue lattice and ancestor edges, confirming each only when popped."""
    tick = time.monotonic()
    start = np.asarray(start, dtype=float)
    goals = [np.asarray(g, dtype=float) for g in goals]
    dim = start.size
    step = np.broadcast_to(np.asarray(cfg.step_rad, dtype=float), (dim,)).astype(float)
    weights = np.asarray(cfg.joint_weights, dtype=float)
    if weights.size != dim:
        raise ValueError("joint_weights must have one entry per joint")
    limits = np.asarray(limits, dtype=float)
    lo, hi = limits[:, 0], limits[:, 1]
    stats = AnyangleStats()

    def finish(status, reason, path=None, cost=None):
        return dict(status=status, reason=reason, path=path, cost=cost,
                    stats=stats.__dict__.copy(), search_s=time.monotonic() - tick)

    if not goals:
        return finish("PLAN_INFEASIBLE", "NO_GOALS")

    def q_of(key):
        if _is_goal(key):
            return goals[key[1]]
        return start + step * np.asarray(key, dtype=float)

    def cost(a, b):
        return float(np.linalg.norm(weights * (b - a)))

    def heuristic(q):
        return min(cost(q, g) for g in goals)

    def in_limits(q):
        return bool(np.all(q >= lo) and np.all(q <= hi))

    state_cache = {}

    def state_ok(key, q):
        hit = state_cache.get(key)
        if hit is None:
            stats.predicate_calls += 1
            hit = in_limits(q) and bool(valid(q))
            state_cache[key] = hit
            if not hit:
                stats.invalid_nodes += 1
        return hit

    axis_moves = []
    for j in range(dim):
        for sign in (-1, 1):
            move = [0] * dim
            move[j] = sign
            axis_moves.append(tuple(move))

    def successors(key, q):
        keys = [tuple(a + b for a, b in zip(key, move)) for move in axis_moves]
        if cfg.diagonal_to_goal:
            for g in goals:
                move = tuple(int(x) for x in np.sign(np.round((g - q) / step)))
                if sum(abs(x) for x in move) > 1:
                    candidate = tuple(a + b for a, b in zip(key, move))
                    if candidate not in keys:
                        keys.append(candidate)
        out = [(k, q_of(k)) for k in keys]
        for i, g in enumerate(goals):
            if np.max(np.abs(g - q)) <= cfg.goal_connect_rad:
                out.append((("G", i), g))
        return out

    start_key = (0,) * dim
    state_cache[start_key] = True
    for i in range(len(goals)):
        state_cache["G", i] = True
    counter = itertools.count()
    queue = [(cfg.epsilon * heuristic(start), 0, next(counter), 0.0, start_key, None)]
    best_g = {}
    closed, g_closed, edge_cache = {}, {}, {}

    def push(key, parent, new_g, h, anyangle):
        entry = (key, parent)
        if new_g >= best_g.get(entry, INF):
            return
        best_g[entry] = new_g
        # Prefer a path with fewer bends when the estimates are exactly equal.
        heapq.heappush(queue, (new_g + cfg.epsilon * h, -int(anyangle),
                               next(counter), new_g, key, parent))
        stats.pushes += 1
        stats.anyangle_pushes += int(anyangle)

    while queue:
        if time.monotonic() >= deadline:
            return finish("TIMEOUT", "LATTICE_SEARCH_BUDGET")
        if stats.expansions >= cfg.max_expansions:
            return finish("TIMEOUT", "LATTICE_EXPANSION_LIMIT")
        _, angle_priority, _, g_value, key, parent = heapq.heappop(queue)
        if key in closed:
            continue
        q = q_of(key)
        is_angle = angle_priority == -1
        if parent is not None and not _edge_ok(
            valid, state_ok, edge_cache, stats, cfg.edge_step_rad, parent, q_of(parent), key, q, is_angle
        ):
            stats.lazy_rejects += 1
            stats.anyangle_rejects += int(is_angle)
            continue
        closed[key], g_closed[key] = parent, g_value
        stats.expansions += 1
        if _is_goal(key):
            path = []
            node = key
            while node is not None:
                path.append(q_of(node).copy())
                node = closed[node]
            return finish("PLANNED", "LATTICE_LAZY_THETA", path[::-1], g_value)

        for next_key, next_q in successors(key, q):
            if next_key in closed or not in_limits(next_q):
                continue
            h = 0.0 if _is_goal(next_key) else heuristic(next_q)
            push(next_key, key, g_closed[key] + cost(q, next_q), h, False)
            if parent is not None:
                push(next_key, parent, g_closed[parent] + cost(q_of(parent), next_q), h, True)
        stats.peak_open = max(stats.peak_open, len(queue))
    return finish("PLAN_INFEASIBLE", "LATTICE_EXHAUSTED")
