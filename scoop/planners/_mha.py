"""Lazy A* with a shared-workspace auxiliary queue and the frozen lean wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
from pathlib import Path
import time

import numpy as np

from scoop.core.io import read
from scoop.planners._lean import plan_lattice_lean
from scoop.planners.lattice import SearchStats, _is_goal, bisection_order, lattice_search


@dataclass(slots=True)
class _Candidate:
    key: tuple
    parent: tuple | None
    g: float
    pending: bool = True


def mha_search(valid, limits, start, goals, cfg, deadline, *, workspace=None, w2=2.0):
    """Alternate weighted heaps over shared lazy parent candidates and a shared closed set."""
    if workspace is None:
        return lattice_search(valid, limits, start, goals, cfg, deadline)
    if not cfg.lazy:
        raise ValueError("MHA requires lazy edge checks")
    if not math.isfinite(w2) or w2 < 1.0:
        raise ValueError("MHA w2 must be finite and at least one")
    tick = time.monotonic()
    start = np.asarray(start, dtype=float)
    goals = [np.asarray(g, dtype=float) for g in goals]
    dim = start.size
    step = np.broadcast_to(np.asarray(cfg.step_rad, dtype=float), (dim,))
    weights = np.asarray(cfg.joint_weights, dtype=float)
    if weights.size != dim:
        raise ValueError("joint_weights must have one entry per joint")
    lo, hi = np.asarray(limits, dtype=float).T
    stats = SearchStats(extra=dict(anchor_pops=0, auxiliary_pops=0, auxiliary_denied_turns=0,
                                  anchor_expansions=0, auxiliary_expansions=0,
                                  auxiliary_estimates=0, auxiliary_unavailable=0,
                                  heap_compactions=0))

    def finish(status, reason, path=None, cost=None):
        return dict(status=status, reason=reason, path=path, cost=cost,
                    stats=stats.__dict__.copy(), search_s=time.monotonic() - tick)

    if not goals:
        return finish("PLAN_INFEASIBLE", "NO_GOALS")

    def q_of(key):
        return goals[key[1]] if _is_goal(key) else start + step * np.asarray(key, dtype=float)

    def cost(a, b):
        return float(np.linalg.norm(weights * (b - a)))

    def in_limits(q):
        return bool(np.all(q >= lo) and np.all(q <= hi))

    start_key = (0,) * dim
    state_cache = {start_key: True, **{("G", i): True for i in range(len(goals))}}

    def state_ok(key, q):
        if key not in state_cache:
            stats.predicate_calls += 1
            state_cache[key] = in_limits(q) and bool(valid(q))
            if not state_cache[key]:
                stats.invalid_nodes += 1
        return state_cache[key]

    def edge_ok(parent, key, q):
        a = q_of(parent)
        stats.edges_evaluated += 1
        ok = state_ok(key, q) and state_ok(parent, a)
        if ok:
            n = max(1, int(np.ceil(np.max(np.abs(q - a)) / cfg.edge_step_rad)))
            if n > 1:
                points = np.linspace(a, q, n + 1)
                for i in bisection_order(n):
                    stats.predicate_calls += 1
                    if not valid(points[i]):
                        ok = False
                        break
        return ok

    axis_moves = [tuple(sign if i == j else 0 for i in range(dim))
                  for j in range(dim) for sign in (-1, 1)]

    def successors(key, q):
        moves = list(axis_moves)
        if cfg.diagonal_to_goal:
            for g in goals:
                move = tuple(int(x) for x in np.sign(np.round((g - q) / step)))
                if sum(abs(x) for x in move) > 1 and move not in moves:
                    moves.append(move)
        for move in moves:
            next_key = tuple(a + b for a, b in zip(key, move))
            yield next_key, q_of(next_key)
        for i, g in enumerate(goals):
            if np.max(np.abs(g - q)) <= cfg.goal_connect_rad:
                yield ("G", i), g

    counter = itertools.count()
    anchor, auxiliary = [], []
    closed = {}
    estimates = {}

    def push(key, q, g, parent):
        if key not in estimates:
            if _is_goal(key):
                estimates[key] = key, 0.0, 0.0
            else:
                h_ws = float(workspace(q))
                stats.extra["auxiliary_estimates"] += 1
                if not math.isfinite(h_ws):
                    stats.extra["auxiliary_unavailable"] += 1
                estimates[key] = key, min(cost(q, goal) for goal in goals), h_ws
        key, h_joint, h_ws = estimates[key]
        serial = next(counter)
        candidate = _Candidate(key, parent, g)
        heapq.heappush(anchor, (g + cfg.epsilon * h_joint, serial, candidate))
        if math.isfinite(h_ws):
            heapq.heappush(auxiliary, (g + cfg.epsilon * h_ws, serial, candidate))

    def discard_stale(heap):
        while heap and (not heap[0][2].pending or heap[0][2].key in closed):
            heapq.heappop(heap)

    def compact(heap, threshold):
        if len(heap) < threshold:
            return threshold
        heap[:] = [entry for entry in heap if entry[2].pending and entry[2].key not in closed]
        heapq.heapify(heap)
        stats.extra["heap_compactions"] += 1
        return max(16384, 2 * len(heap))

    push(start_key, start, 0.0, None)
    auxiliary_turn = False
    anchor_threshold = auxiliary_threshold = 16384
    while anchor:
        if time.monotonic() >= deadline:
            return finish("TIMEOUT", "LATTICE_SEARCH_BUDGET")
        if stats.expansions >= cfg.max_expansions:
            return finish("TIMEOUT", "LATTICE_EXPANSION_LIMIT")
        discard_stale(anchor)
        if not anchor:
            break
        discard_stale(auxiliary)
        use_auxiliary = auxiliary_turn and auxiliary and auxiliary[0][0] <= w2 * anchor[0][0]
        if auxiliary_turn and not use_auxiliary:
            stats.extra["auxiliary_denied_turns"] += 1
        auxiliary_turn = not auxiliary_turn
        queue_name = "auxiliary" if use_auxiliary else "anchor"
        _, _, candidate = heapq.heappop(auxiliary if use_auxiliary else anchor)
        stats.extra[f"{queue_name}_pops"] += 1
        candidate.pending = False
        key, parent, g_value = candidate.key, candidate.parent, candidate.g
        q = q_of(key)
        if parent is not None and not edge_ok(parent, key, q):
            stats.lazy_rejects += 1
            continue
        closed[key] = parent
        stats.expansions += 1
        stats.extra[f"{queue_name}_expansions"] += 1
        if _is_goal(key):
            path = []
            node = key
            while node is not None:
                path.append(q_of(node).copy())
                node = closed[node]
            return finish("PLANNED", "LATTICE_LAZY_MHA", path[::-1], g_value)

        for next_key, next_q in successors(key, q):
            if next_key not in closed and in_limits(next_q):
                # This parent is closed once and generates each successor once. Its
                # candidate and g are shared by both heaps, so its edge is probed at most once.
                push(next_key, next_q, g_value + cost(q, next_q), key)
                stats.pushes += 1
        stats.peak_open = max(stats.peak_open, len(anchor) + len(auxiliary))
        anchor_threshold = compact(anchor, anchor_threshold)
        auxiliary_threshold = compact(auxiliary, auxiliary_threshold)
    return finish("PLAN_INFEASIBLE", "LATTICE_EXHAUSTED")


def make_mha_search(out, settings=None):
    """Return the standard lean search callback, building the field only for a detour."""
    options = dict((settings or {}).get("mha", {}))
    enabled = options.pop("enabled", True)
    cache_dir = options.pop("cache_dir", None)
    occupancy = options.pop("occupancy", "bounds")
    w2 = float(options.pop("w2", 2.0))
    if options:
        raise ValueError(f"Unknown MHA settings: {', '.join(sorted(options))}")
    if type(enabled) is not bool:
        raise ValueError("MHA enabled must be a boolean")
    if occupancy not in ("bounds", "native"):
        raise ValueError("MHA occupancy must be bounds or native")
    if not math.isfinite(w2) or w2 < 1.0:
        raise ValueError("MHA w2 must be finite and at least one")
    if not enabled:
        return lattice_search

    def search(valid, limits, start, goals, cfg, deadline):
        if time.monotonic() >= deadline or not goals:
            return lattice_search(valid, limits, start, goals, cfg, deadline)
        tick = time.monotonic()
        from scoop.planners.ws_heuristic import WorkspaceBudgetExpired, WorkspaceHeuristic

        spec = read(Path(out) / "spec.json")
        try:
            workspace = WorkspaceHeuristic(spec, start, goals, cfg.joint_weights, cache_dir,
                                           occupancy, deadline)
        except WorkspaceBudgetExpired:
            found = lattice_search(valid, limits, start, goals, cfg, deadline)
            found["stats"]["extra"]["workspace"] = {
                "occupancy_mode": occupancy, "available": False, "fallback": "SETUP_DEADLINE",
                "setup_s": time.monotonic() - tick,
            }
            return found
        diagnostics = workspace.diagnostics
        diagnostics["setup_s"] = time.monotonic() - tick
        found = mha_search(valid, limits, start, goals, cfg, deadline,
                           workspace=workspace if workspace.available else None, w2=w2)
        found["stats"]["extra"]["workspace"] = diagnostics
        return found

    return search


def plan_lazy_astar_mha(out, seed, settings=None):
    """Plan with the workspace auxiliary queue and frozen lean postprocessing."""
    plan_lattice_lean(out, seed, settings, make_mha_search(out, settings), "lazy-astar-mha")
