"""Deterministic bidirectional lazy weighted A* on offset joint lattices.

The forward lattice is anchored at the start. Each IK goal has an independent
backward lattice. The caller supplies the frozen state predicate and has already
validated the start and goals. This module has no SCOOP dependencies.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache
import heapq
from itertools import count
import time

import numpy as np


@dataclass(slots=True)
class _Node:
    q: np.ndarray
    g: float
    parent: _Node | None
    closed_order: int


class _Bucket:
    """Grow position storage geometrically for vectorized neighbor queries."""

    def __init__(self, dim):
        self.positions = np.empty((8, dim))
        self.nodes = []

    def add(self, node):
        index = len(self.nodes)
        if index == len(self.positions):
            larger = np.empty((2 * index, node.q.size))
            larger[:index] = self.positions
            self.positions = larger
        self.positions[index] = node.q
        self.nodes.append(node)

    def closest(self, q, radius):
        diff = self.positions[:len(self.nodes)] - q
        inside = np.flatnonzero(np.max(np.abs(diff), axis=1) <= radius)
        vectors = diff[inside]
        distances = np.einsum("ij,ij->i", vectors, vectors)
        for _ in range(min(3, len(inside))):
            index = int(np.argmin(distances))
            node = self.nodes[inside[index]]
            yield float(distances[index]), node.closed_order, node
            distances[index] = np.inf


class _SpatialHash:
    """Index occupied radius-sized cells and find the three nearest L∞ matches."""

    def __init__(self, radius, dim):
        self.radius = radius
        self.buckets = {}
        self.by_axis = [defaultdict(list) for _ in range(dim)]

    def add(self, node):
        cell = tuple(np.floor(node.q / self.radius).astype(np.int64))
        bucket = self.buckets.get(cell)
        if bucket is None:
            bucket = self.buckets[cell] = _Bucket(node.q.size)
            for index, value in zip(self.by_axis, cell):
                index[value].append(cell)
        bucket.add(node)

    def closest(self, q):
        if not self.buckets:
            return []
        lo = np.floor(np.nextafter(q - self.radius, -np.inf) / self.radius).astype(np.int64)
        hi = np.floor(np.nextafter(q + self.radius, np.inf) / self.radius).astype(np.int64)
        choices = [
            [index.get(value, ()) for value in range(low, high + 1)]
            for index, low, high in zip(self.by_axis, lo, hi)
        ]
        # Visit cells through the axis with the fewest occupied candidates.
        # This avoids even generating all 3**dim neighboring cells in sparse regions.
        narrowest = min(choices, key=lambda groups: sum(map(len, groups)))
        nearest = []
        for group in narrowest:
            for cell in group:
                if any(value < low or value > high for value, low, high in zip(cell, lo, hi)):
                    continue
                nearest.extend(self.buckets[cell].closest(q, self.radius))
                nearest.sort(key=lambda match: match[:2])
                del nearest[3:]
        return [node for _, _, node in nearest]


@lru_cache(maxsize=128)
def _interior_order(n):
    order = []
    ranges = deque([(1, n - 1)])
    while ranges:
        lo, hi = ranges.popleft()
        if lo <= hi:
            mid = (lo + hi) // 2
            order.append(mid)
            ranges.extend(((lo, mid - 1), (mid + 1, hi)))
    return tuple(order)


class _Edges:
    """Cache directional edges and check the frozen np.linspace samples."""

    def __init__(self, valid, step, roots, stats):
        self.valid = valid
        self.step = step
        self.states = {q.tobytes(): True for q in roots}
        self.edges = {}
        self.stats = stats

    def state_ok(self, q, key):
        hit = self.states.get(key)
        if hit is None:
            self.stats["predicate_calls"] += 1
            hit = self.states[key] = bool(self.valid(q))
            if not hit:
                self.stats["invalid_nodes"] += 1
        return hit

    def check(self, a, b):
        ka, kb = a.tobytes(), b.tobytes()
        hit = self.edges.get((ka, kb))
        if hit is not None:
            self.stats["edge_cache_hits"] += 1
            return hit
        self.stats["edges_evaluated"] += 1
        ok = self.state_ok(b, kb) and self.state_ok(a, ka)
        if ok:
            n = max(1, int(np.ceil(np.max(np.abs(b - a)) / self.step)))
            if n > 1:
                points = np.linspace(a, b, n + 1)
                for i in _interior_order(n):
                    self.stats["predicate_calls"] += 1
                    if not self.valid(points[i]):
                        ok = False
                        break
        self.edges[ka, kb] = ok
        return ok


@dataclass
class _Frontier:
    origins: np.ndarray
    targets: np.ndarray
    index: _SpatialHash
    reverse: bool = False
    heap: list = field(default_factory=list)
    closed: set = field(default_factory=set)

    def heuristic(self, q, weights):
        return np.linalg.norm(weights * (self.targets - q[:, None, :]), axis=2).min(axis=1)


def _chain(node):
    path = []
    while node is not None:
        path.append(node.q.copy())
        node = node.parent
    return path


def bidir_search(valid, limits, start, goals, cfg, deadline):
    """Find the first certified connection between two Lazy A* frontiers."""
    tick = time.monotonic()
    start = np.asarray(start, dtype=float)
    goals = np.asarray(goals, dtype=float)
    dim = start.size
    step = np.broadcast_to(np.asarray(cfg.step_rad, dtype=float), (dim,))
    weights = np.asarray(cfg.joint_weights, dtype=float)
    if weights.size != dim:
        raise ValueError("joint_weights must have one entry per joint")
    lo, hi = np.asarray(limits, dtype=float).T
    radius = cfg.goal_connect_rad
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("goal_connect_rad must be positive and finite")
    details = dict(forward_expansions=0, backward_expansions=0, connection_attempts=0,
                   connection_rejects=0, closed_goal_roots=[])
    stats = dict(expansions=0, pushes=0, lazy_rejects=0, edges_evaluated=0,
                 edge_cache_hits=0, predicate_calls=0, invalid_nodes=0, peak_open=0,
                 extra=details)

    def finish(status, reason, path=None, cost=None):
        return dict(status=status, reason=reason, path=path, cost=cost, stats=stats,
                    search_s=time.monotonic() - tick)

    if len(goals) == 0:
        return finish("PLAN_INFEASIBLE", "NO_GOALS")

    edges = _Edges(valid, cfg.edge_step_rad, [start, *goals], stats)
    forward = _Frontier(start[None, :], goals, _SpatialHash(radius, dim))
    backward = _Frontier(goals, start[None, :], _SpatialHash(radius, dim), reverse=True)
    tie_break = count()
    zero = (0,) * dim
    for frontier in (forward, backward):
        priorities = cfg.epsilon * frontier.heuristic(frontier.origins, weights)
        for origin, priority in enumerate(priorities):
            heapq.heappush(frontier.heap, (priority, next(tie_break), 0.0, origin, zero, None))
    stats["peak_open"] = len(forward.heap) + len(backward.heap)

    axes = np.eye(dim, dtype=int)
    axis_moves = [tuple(direction) for axis in axes for direction in (-axis, axis)]
    frontier, opposite = forward, backward
    while forward.heap or backward.heap:
        if time.monotonic() >= deadline:
            return finish("TIMEOUT", "LATTICE_SEARCH_BUDGET")
        if stats["expansions"] >= cfg.max_expansions:
            return finish("TIMEOUT", "LATTICE_EXPANSION_LIMIT")
        if not frontier.heap:
            frontier, opposite = opposite, frontier
        _, _, g, origin_index, offset, parent = heapq.heappop(frontier.heap)
        key = origin_index, offset
        if key in frontier.closed:
            continue
        origin = frontier.origins[origin_index]
        q = origin if parent is None else origin + step * offset
        if parent is not None:
            # A backward parent is the next waypoint in the returned path.
            a, b = (q, parent.q) if frontier.reverse else (parent.q, q)
            confirmed = edges.check(a, b)
            if time.monotonic() >= deadline:
                return finish("TIMEOUT", "LATTICE_SEARCH_BUDGET")
            if not confirmed:
                stats["lazy_rejects"] += 1
                continue
        node = _Node(q, g, parent, stats["expansions"])
        frontier.closed.add(key)
        frontier.index.add(node)
        stats["expansions"] += 1
        direction = "backward_expansions" if frontier.reverse else "forward_expansions"
        details[direction] += 1
        if frontier.reverse and parent is None:
            details["closed_goal_roots"].append(origin_index)

        for neighbor in opposite.index.closest(q):
            if time.monotonic() >= deadline:
                return finish("TIMEOUT", "LATTICE_SEARCH_BUDGET")
            a, b = (neighbor, node) if frontier.reverse else (node, neighbor)
            details["connection_attempts"] += 1
            confirmed = edges.check(a.q, b.q)
            if time.monotonic() >= deadline:
                return finish("TIMEOUT", "LATTICE_SEARCH_BUDGET")
            if confirmed:
                tail = _chain(b)
                if a.q.tobytes() == b.q.tobytes():
                    tail = tail[1:]
                cost = a.g + float(np.linalg.norm(weights * (b.q - a.q))) + b.g
                return finish("PLANNED", "LATTICE_BIDIR", _chain(a)[::-1] + tail, cost)
            details["connection_rejects"] += 1

        moves = axis_moves
        if cfg.diagonal_to_goal:
            diagonals = np.sign(np.round((frontier.targets - q) / step)).astype(int)
            moves = axis_moves + list(dict.fromkeys(
                tuple(move) for move in diagonals if np.abs(move).sum() > 1
            ))
        candidates = np.asarray(offset) + moves
        positions = origin + step * candidates
        in_limits = np.all((positions >= lo) & (positions <= hi), axis=1)
        positions = positions[in_limits]
        candidates = candidates[in_limits]
        costs = g + np.linalg.norm(weights * (positions - q), axis=1)
        priorities = costs + cfg.epsilon * frontier.heuristic(positions, weights)
        # Each closed parent expands once and each move is distinct. Every
        # eligible (child, parent) therefore keeps a single unchecked copy.
        # Exact forward goals join via their backward roots in the spatial hash.
        for candidate, cost, priority in zip(candidates, costs, priorities):
            next_offset = tuple(candidate)
            if (origin_index, next_offset) not in frontier.closed:
                heapq.heappush(frontier.heap, (priority, next(tie_break), float(cost),
                                              origin_index, next_offset, node))
                stats["pushes"] += 1
        stats["peak_open"] = max(stats["peak_open"], len(forward.heap) + len(backward.heap))
        frontier, opposite = opposite, frontier

    return finish("PLAN_INFEASIBLE", "LATTICE_EXHAUSTED")
