"""Joint-space lattice search with seeded random lattice successors."""

import heapq
import itertools
import time
from typing import Callable, Sequence

import numpy as np

from .lattice import INF, LatticeConfig, SearchStats, _is_goal, bisection_order


def jump_search(
    valid: Callable[[np.ndarray], bool],
    limits: np.ndarray,
    start: Sequence[float],
    goals: Sequence[Sequence[float]],
    cfg: LatticeConfig,
    deadline: float,
    *,
    jumps: int,
    r_min: float,
    r_max: float,
    seed: int,
) -> dict:
    """Search from ``start`` to any of ``goals``.

    Returns ``dict(status, reason, path, cost, stats, search_s)``:
    - ``PLANNED`` with ``path`` = list of joint vectors from start to the exact goal;
    - ``TIMEOUT`` when the wall-clock deadline or ``max_expansions`` is hit
      (a budget result, not a proof of infeasibility);
    - ``PLAN_INFEASIBLE`` / ``LATTICE_EXHAUSTED`` when the reachable lattice was
      fully searched. That is infeasible *at this resolution only*.
    ``start`` must already be valid; every goal must already be valid.
    """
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
    stats = SearchStats()
    rng = np.random.default_rng(seed)
    jump_successors = set()
    queued_jumps = set()
    if jumps:
        stats.extra.update(jump_pushes=0, jump_rejects=0)

    def finish(status: str, reason: str, path=None, cost=None) -> dict:
        return dict(
            status=status,
            reason=reason,
            path=path,
            cost=cost,
            stats=stats.__dict__.copy(),
            search_s=time.monotonic() - tick,
        )

    if not goals:
        return finish("PLAN_INFEASIBLE", "NO_GOALS")

    def q_of(key) -> np.ndarray:
        if _is_goal(key):
            return goals[key[1]]
        return start + step * np.asarray(key, dtype=float)

    def cost(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(weights * (b - a)))

    def heuristic(q: np.ndarray) -> float:
        return min(cost(q, g) for g in goals)

    def in_limits(q: np.ndarray) -> bool:
        return bool(np.all(q >= lo) and np.all(q <= hi))

    state_cache: dict = {}

    def state_ok(key, q: np.ndarray) -> bool:
        hit = state_cache.get(key)
        if hit is None:
            stats.predicate_calls += 1
            hit = in_limits(q) and bool(valid(q))
            state_cache[key] = hit
            if not hit:
                stats.invalid_nodes += 1
        return hit

    edge_cache: dict = {}

    def edge_ok(ka, qa: np.ndarray, kb, qb: np.ndarray) -> bool:
        """Directional edge check with the frozen discretisation; endpoints cached."""
        ek = (ka, kb)
        hit = edge_cache.get(ek)
        if hit is not None:
            stats.edge_cache_hits += 1
            return hit
        stats.edges_evaluated += 1
        ok = state_ok(kb, qb) and state_ok(ka, qa)
        if ok:
            n = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / cfg.edge_step_rad)))
            if n > 1:
                points = np.linspace(qa, qb, n + 1)
                for i in bisection_order(n):
                    stats.predicate_calls += 1
                    if not valid(points[i]):
                        ok = False
                        break
        edge_cache[ek] = ok
        return ok

    axis_moves = []
    for j in range(dim):
        for s in (-1, 1):
            move = [0] * dim
            move[j] = s
            axis_moves.append(tuple(move))

    def successors(key, q: np.ndarray) -> list:
        keys = [tuple(a + b for a, b in zip(key, move)) for move in axis_moves]
        if cfg.diagonal_to_goal:
            for g in goals:
                move = tuple(int(x) for x in np.sign(np.round((g - q) / step)))
                if sum(abs(x) for x in move) > 1:
                    candidate = tuple(a + b for a, b in zip(key, move))
                    if candidate not in keys:
                        keys.append(candidate)
        jump_successors.clear()
        for _ in range(jumps):
            u = rng.standard_normal(dim)
            u /= np.max(np.abs(u))
            r = rng.uniform(r_min, r_max)
            delta = np.rint(r * u / step).astype(int)
            if int(np.sum(np.abs(delta))) <= 1:
                continue
            cand = tuple(a + int(b) for a, b in zip(key, delta))
            if cand not in keys:
                keys.append(cand)
                jump_successors.add(cand)
        out = [(k, q_of(k)) for k in keys]
        for i, g in enumerate(goals):
            if np.max(np.abs(g - q)) <= cfg.goal_connect_rad:
                out.append((("G", i), g))
        return out

    start_key = (0,) * dim
    state_cache[start_key] = True  # the caller validated the start state
    for i in range(len(goals)):
        state_cache[("G", i)] = True  # goal_states() validated every goal
    counter = itertools.count()
    open_heap = [(cfg.epsilon * heuristic(start), next(counter), 0.0, start_key, None)]
    best_g = {start_key: 0.0}
    closed: dict = {}

    while open_heap:
        if time.monotonic() >= deadline:
            return finish("TIMEOUT", "LATTICE_SEARCH_BUDGET")
        if stats.expansions >= cfg.max_expansions:
            return finish("TIMEOUT", "LATTICE_EXPANSION_LIMIT")
        _, _, g_value, key, parent = heapq.heappop(open_heap)
        is_jump = (key, parent) in queued_jumps
        if is_jump:
            queued_jumps.remove((key, parent))
        if key in closed:
            continue
        q = q_of(key)
        if cfg.lazy and parent is not None:
            if not edge_ok(parent, q_of(parent), key, q):
                stats.lazy_rejects += 1
                if is_jump:
                    stats.extra["jump_rejects"] += 1
                continue  # other parents' copies of this node may still be queued
        closed[key] = parent
        stats.expansions += 1
        if _is_goal(key):
            path = []
            node = key
            while node is not None:
                path.append(q_of(node).copy())
                node = closed[node]
            return finish("PLANNED", "LATTICE_ASTAR" if not cfg.lazy else "LATTICE_LAZY_ASTAR", path[::-1], g_value)
        for next_key, next_q in successors(key, q):
            if next_key in closed or not in_limits(next_q):
                continue
            new_g = g_value + cost(q, next_q)
            if cfg.lazy:
                # Lazy: no edge check now. Keep every improving copy per parent so a
                # rejected cheapest parent does not hide a valid dearer one.
                if new_g >= best_g.get((next_key, key), INF):
                    continue
                best_g[(next_key, key)] = new_g
            else:
                if new_g >= best_g.get(next_key, INF):
                    continue
                if not edge_ok(key, q, next_key, next_q):
                    if next_key in jump_successors:
                        stats.extra["jump_rejects"] += 1
                    continue
                best_g[next_key] = new_g
            h = 0.0 if _is_goal(next_key) else heuristic(next_q)
            heapq.heappush(open_heap, (new_g + cfg.epsilon * h, next(counter), new_g, next_key, key))
            stats.pushes += 1
            if next_key in jump_successors:
                stats.extra["jump_pushes"] += 1
                if cfg.lazy:
                    queued_jumps.add((next_key, key))
        stats.peak_open = max(stats.peak_open, len(open_heap))
    return finish("PLAN_INFEASIBLE", "LATTICE_EXHAUSTED")
