"""Joint-space lattice search: eager A* and lazy weighted A* on any state predicate.

The search space is the joint lattice anchored at the start configuration,
``q(k) = q_start + step * k`` for integer vectors ``k``. Goal configurations are
continuous (the same IK goals the RRT planner uses); they join the lattice as
special nodes reachable from any lattice node within ``goal_connect_rad``
(infinity norm). Edge validity uses the same discretisation as
``StateChecker.edge`` (``edge_step_rad``, ``np.linspace(a, b, n + 1)``), so a
path accepted here is also accepted by the frozen checker. Callers still certify
the final path with ``StateChecker.edge``.

This module imports nothing from SCOOP so the search can be tested on toy
predicates. ``valid(q)`` must return True for a collision- and constraint-free
state and must itself reject joint-limit violations.
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

INF = float("inf")


@dataclass(frozen=True)
class LatticeConfig:
    """Search settings. Freeze one instance per benchmark before the test sets run."""

    step_rad: float | tuple[float, ...] = 0.10
    epsilon: float = 1.5  # heuristic inflation; 1.0 = optimal on the lattice
    lazy: bool = True  # True: Lazy weighted A*; False: eager A*
    joint_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    goal_connect_rad: float = 0.6  # infinity-norm radius for a straight edge to a goal
    diagonal_to_goal: bool = True  # add the sign-diagonal move toward each goal
    max_expansions: int = 150_000
    edge_step_rad: float = 0.02  # must equal CONFIG.edge_step_rad on real tasks


def bisection_order(n: int) -> list[int]:
    """Interior sample indices 1..n-1, midpoint first, so blocked edges fail early."""
    order: list[int] = []
    queue = deque([(1, n - 1)])
    while queue:
        lo, hi = queue.popleft()
        if lo > hi:
            continue
        mid = (lo + hi) // 2
        order.append(mid)
        queue.append((lo, mid - 1))
        queue.append((mid + 1, hi))
    return order


@dataclass
class SearchStats:
    expansions: int = 0
    pushes: int = 0
    lazy_rejects: int = 0
    edges_evaluated: int = 0
    edge_cache_hits: int = 0
    predicate_calls: int = 0
    invalid_nodes: int = 0
    peak_open: int = 0
    extra: dict = field(default_factory=dict)


def _is_goal(key) -> bool:
    return isinstance(key[0], str)


def lattice_search(
    valid: Callable[[np.ndarray], bool],
    limits: np.ndarray,
    start: Sequence[float],
    goals: Sequence[Sequence[float]],
    cfg: LatticeConfig,
    deadline: float,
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
        if key in closed:
            continue
        q = q_of(key)
        if cfg.lazy and parent is not None:
            if not edge_ok(parent, q_of(parent), key, q):
                stats.lazy_rejects += 1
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
                    continue
                best_g[next_key] = new_g
            h = 0.0 if _is_goal(next_key) else heuristic(next_q)
            heapq.heappush(open_heap, (new_g + cfg.epsilon * h, next(counter), new_g, next_key, key))
            stats.pushes += 1
        stats.peak_open = max(stats.peak_open, len(open_heap))
    return finish("PLAN_INFEASIBLE", "LATTICE_EXHAUSTED")
