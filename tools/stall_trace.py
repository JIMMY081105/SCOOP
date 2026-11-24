"""Trace the frozen lattice search without changing search decisions."""

import heapq
import itertools
import time
from typing import Callable, Sequence

import numpy as np

from scoop.planners.lattice import INF, LatticeConfig, SearchStats, _is_goal, bisection_order


def traced_lattice_search(
    valid: Callable[[np.ndarray], bool],
    limits: np.ndarray,
    start: Sequence[float],
    goals: Sequence[Sequence[float]],
    cfg: LatticeConfig,
    deadline: float,
    *,
    trace: dict | None = None,
    on_sample: Callable[[dict], None] | None = None,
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
    dequeues = goal_attempts = goal_rejects = 0
    minimum_h = float("inf")
    closest_goal = None
    key_min = key_max = None
    open_heap = []
    if trace is not None:
        trace.update(samples=[], improvements=[])

    def sample() -> dict:
        return dict(dequeues=dequeues, expansions=stats.expansions,
                    lazy_rejects=stats.lazy_rejects, invalid_nodes=stats.invalid_nodes,
                    open_size=len(open_heap), min_closed_h=minimum_h if closest_goal is not None else None,
                    goal_index=closest_goal, goal_edge_attempts=goal_attempts,
                    goal_edge_rejects=goal_rejects)

    def record_sample():
        row = sample()
        trace["samples"].append(row)
        if on_sample is not None:
            on_sample(row)

    def finish(status: str, reason: str, path=None, cost=None) -> dict:
        if trace is not None:
            if dequeues and dequeues % 1000 == 0 and (
                    not trace["samples"] or trace["samples"][-1]["dequeues"] != dequeues):
                record_sample()
            trace.update(final=sample(),
                         joint_key_ranges=None if key_min is None else [
                             [int(a), int(b)] for a, b in zip(key_min, key_max)])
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
        nonlocal goal_attempts, goal_rejects
        goal_edge = trace is not None and _is_goal(kb)
        if goal_edge:
            goal_attempts += 1
        ek = (ka, kb)
        hit = edge_cache.get(ek)
        if hit is not None:
            stats.edge_cache_hits += 1
            if goal_edge and not hit:
                goal_rejects += 1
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
        if goal_edge and not ok:
            goal_rejects += 1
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
        if trace is not None and dequeues and dequeues % 1000 == 0:
            record_sample()
        if time.monotonic() >= deadline:
            return finish("TIMEOUT", "LATTICE_SEARCH_BUDGET")
        if stats.expansions >= cfg.max_expansions:
            return finish("TIMEOUT", "LATTICE_EXPANSION_LIMIT")
        _, _, g_value, key, parent = heapq.heappop(open_heap)
        if trace is not None:
            dequeues += 1
        if key in closed:
            continue
        q = q_of(key)
        if cfg.lazy and parent is not None:
            if not edge_ok(parent, q_of(parent), key, q):
                stats.lazy_rejects += 1
                continue  # other parents' copies of this node may still be queued
        closed[key] = parent
        stats.expansions += 1
        if trace is not None and not _is_goal(key):
            for index, goal in enumerate(goals):
                h = cost(q, goal)
                if h < minimum_h:
                    minimum_h, closest_goal = h, index
                    trace["improvements"].append([dequeues, h, index])
            key_min = key if key_min is None else tuple(map(min, zip(key_min, key)))
            key_max = key if key_max is None else tuple(map(max, zip(key_max, key)))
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


def _task(spec_path, seed):
    from scoop.checking.state import StateChecker
    from scoop.core.io import read
    from scoop.planners._standard import goal_set_sha256

    checker = StateChecker(read(spec_path))
    if not checker.valid(checker.q0):
        raise ValueError(f"Invalid trace start: {spec_path}")
    goals = checker.goal_states(np.random.default_rng(seed), time.monotonic() + 60)
    if not goals:
        raise ValueError(f"No trace goal: {spec_path}")
    return (checker.valid, checker.limits, checker.q0, goals), goal_set_sha256(goals)


def _search_signature(result):
    from hashlib import sha256

    fields = {key: result[key] for key in ("status", "reason", "cost", "stats")}
    path = result["path"]
    fields["path_sha256"] = None if path is None else sha256(
        np.asarray(path, dtype="<f8").tobytes()).hexdigest()
    return fields


def _trace_task(spec_path, seed, cfg, on_sample):
    arguments, goal_sha = _task(spec_path, seed)
    trace = {}
    found = traced_lattice_search(*arguments, cfg, time.monotonic() + 120, trace=trace, on_sample=on_sample)
    final = trace["final"]
    labels = []
    if final["dequeues"] and final["lazy_rejects"] / final["dequeues"] >= 0.6:
        labels.append("WALL")
    if final["dequeues"] > 1 and trace["improvements"]:
        if trace["improvements"][-1][0] <= final["dequeues"] // 2:
            labels.append("PLATEAU")
    if (final["min_closed_h"] is not None and final["min_closed_h"] < cfg.goal_connect_rad
            and final["goal_edge_attempts"] > 0 and final["goal_edge_rejects"] == final["goal_edge_attempts"]):
        labels.append("GOAL_POCKET")
    return dict(trace, classifications=labels or ["OTHER"], search_s=found["search_s"],
                goal_set_sha256=goal_sha, **_search_signature(found))


def _toy(dim, obstruction):
    start = np.zeros(dim)
    goal = np.zeros(dim)
    goal[0] = 1.2
    limits = np.array([[0.0, 1.2], [0.0, 0.8], *([[0.0, 0.4]] * (dim - 2))])

    def valid(q):
        x, y = q[:2]
        return not any(abs(x - center) < width and abs(y - opening) > 0.105
                       for center, width, opening in obstruction)

    return valid, limits, start, [goal]


def _verify(specs, seed, cfg):
    from dataclasses import replace
    from scoop.planners.lattice import lattice_search

    docs = []
    cases = [
        ("open-2d", False, lambda: _toy(2, ())),
        ("wall-2d", False, lambda: _toy(2, ((0.51, 0.05, 0.4),))),
        ("maze-3d", False, lambda: _toy(3, (
            (0.305, .025, .65), (.615, .025, .2), (.905, .025, .6)))),
    ]
    cases.extend((str(spec), True, lambda spec=spec: _task(spec, seed)[0]) for spec in specs)
    if len(specs) != 2:
        raise ValueError("Trace verification requires two real tasks")
    for name, real, factory in cases:
        args = factory()
        config = cfg if real else replace(cfg, joint_weights=(1.0,) * len(args[2]), goal_connect_rad=.25)
        limit = 60 if real else 10
        reference = _search_signature(lattice_search(*args, config, time.monotonic() + limit))
        actual = _search_signature(traced_lattice_search(*factory(), config, time.monotonic() + limit))
        changed = _search_signature(traced_lattice_search(
            *factory(), replace(config, epsilon=2.9), time.monotonic() + limit))
        docs.append(dict(case=name, real=real, budget_s=limit, reference=reference,
                         trace_disabled=actual, epsilon_2_9=changed,
                         identical=reference == actual and reference["status"] == "PLANNED",
                         negative_differed=reference != changed))
    return dict(cases=docs, passed=all(doc["identical"] for doc in docs)
                and any(doc["negative_differed"] for doc in docs))


def main():
    import argparse
    import json
    from pathlib import Path
    from scoop.core.io import write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trace", type=Path)
    mode.add_argument("--verify", type=Path, nargs=2)
    args = parser.parse_args()
    cfg = LatticeConfig(step_rad=.1, epsilon=3., goal_connect_rad=.6)
    if args.verify:
        result = _verify(args.verify, args.seed, cfg)
    else:
        with args.out.with_suffix(".jsonl").open("x", encoding="utf-8", newline="\n") as series:
            def log_sample(row):
                series.write(json.dumps(row, allow_nan=False) + "\n")
                series.flush()

            result = _trace_task(args.trace, args.seed, cfg, log_sample)
    write(args.out, result)
    if args.verify and not result["passed"]:
        raise SystemExit("The trace equivalence or epsilon sensitivity control failed")


if __name__ == "__main__":
    main()

