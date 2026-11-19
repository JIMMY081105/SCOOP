"""Path optimisation shared by every planner, plus path-quality metrics.

All checks go through the caller's ``edge(a, b)``. On real tasks that is the
frozen ``StateChecker.edge``, so optimisation never weakens a gate. Every step
is deterministic for a given ``rng`` seed and stops when ``budget`` runs out
(budget = predicate calls, read from ``calls()``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class PostConfig:
    """Optimisation settings; freeze one instance before the test sets run."""

    max_predicate_calls: int = 4000  # total state checks allowed for optimisation
    partial_attempts: int = 60  # Geraerts-Overmars partial shortcuts
    partial_window: int = 24  # max waypoints spanned by one partial shortcut
    dense_step_rad: float = 0.10  # waypoint spacing used by partial shortcuts
    joint_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def weighted_length(path: Sequence[np.ndarray], weights: np.ndarray) -> float:
    q = np.asarray(path, dtype=float)
    if len(q) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(weights * np.diff(q, axis=0), axis=1)))


def drop_collinear(path: Sequence[np.ndarray], tol: float = 1e-9) -> list[np.ndarray]:
    """Remove interior waypoints that lie on the straight segment of their neighbours.

    No new edge check is needed: the merged straight edge covers exactly the same
    joint-space segment. Callers certify the result anyway.
    """
    q = [np.asarray(p, dtype=float) for p in path]
    if len(q) < 3:
        return q
    out = [q[0]]
    for i in range(1, len(q) - 1):
        a, b, c = out[-1], q[i], q[i + 1]
        ab, bc = b - a, c - b
        na, nb = np.linalg.norm(ab), np.linalg.norm(bc)
        if na < tol or nb < tol:
            continue
        if np.linalg.norm(ab / na - bc / nb) <= 1e-7:
            continue
        out.append(b)
    out.append(q[-1])
    return out


def densify(path: Sequence[np.ndarray], step: float) -> np.ndarray:
    q = [np.asarray(path[0], dtype=float)]
    for a, b in zip(path[:-1], path[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        q.extend(np.linspace(a, b, n + 1)[1:])
    return np.asarray(q)


def greedy_shortcut(path, edge: Callable, budget_left: Callable[[], bool], deadline: float):
    """From each kept waypoint, jump to the farthest later waypoint with a valid edge."""
    q = [np.asarray(p, dtype=float) for p in path]
    out = [q[0]]
    i = 0
    while i < len(q) - 1:
        j = len(q) - 1
        while j > i + 1:
            if time.monotonic() >= deadline or not budget_left():
                j = i + 1
                break
            if edge(q[i], q[j]):
                break
            j -= 1
        out.append(q[j])
        i = j
    return out


def partial_shortcut(path, edge: Callable, rng: np.random.Generator, cfg: PostConfig,
                     budget_left: Callable[[], bool], deadline: float):
    """Geraerts & Overmars (2007) partial shortcut: straighten one joint over a window.

    This removes single-joint detours (for example a shoulder lift that the
    other joints do not need) that a full straight shortcut cannot remove
    because the full straight edge collides.
    """
    weights = np.asarray(cfg.joint_weights, dtype=float)
    dense = densify(path, cfg.dense_step_rad)
    accepted = 0
    for _ in range(cfg.partial_attempts):
        if time.monotonic() >= deadline or not budget_left() or len(dense) < 3:
            break
        i = int(rng.integers(0, len(dense) - 2))
        j = int(min(len(dense) - 1, i + 2 + rng.integers(0, cfg.partial_window - 1)))
        if j - i < 2:
            continue
        d = int(rng.integers(0, dense.shape[1]))
        window = dense[i : j + 1]
        candidate = window.copy()
        candidate[:, d] = np.linspace(window[0, d], window[-1, d], j - i + 1)
        if weighted_length(candidate, weights) >= weighted_length(window, weights) - 1e-9:
            continue
        if all(edge(a, b) for a, b in zip(candidate[:-1], candidate[1:])):
            dense[i : j + 1] = candidate
            accepted += 1
    return [p for p in dense], accepted


def optimise(path, edge: Callable, calls: Callable[[], int], rng: np.random.Generator,
             cfg: PostConfig, deadline: float) -> tuple[list[np.ndarray], dict]:
    """Collinear merge -> greedy shortcut -> partial shortcuts -> merge -> greedy shortcut."""
    tick, first_calls = time.monotonic(), calls()

    def budget_left() -> bool:
        return calls() - first_calls < cfg.max_predicate_calls

    weights = np.asarray(cfg.joint_weights, dtype=float)
    before = weighted_length(path, weights)
    p = drop_collinear(path)
    p = greedy_shortcut(p, edge, budget_left, deadline)
    p, accepted = partial_shortcut(p, edge, rng, cfg, budget_left, deadline)
    p = drop_collinear(p)
    p = greedy_shortcut(p, edge, budget_left, deadline)
    return p, dict(
        post_s=time.monotonic() - tick,
        post_predicate_calls=calls() - first_calls,
        post_budget_exhausted=not budget_left(),
        partial_accepted=accepted,
        weighted_length_before=before,
        weighted_length_after=weighted_length(p, weights),
        waypoints_after=len(p),
    )


def certify(path, edge: Callable) -> bool:
    """Every consecutive edge must pass the frozen edge check."""
    return all(edge(a, b) for a, b in zip(path[:-1], path[1:]))


def path_metrics(q_dense: np.ndarray, hand_xyz: np.ndarray, extra_body_z: dict,
                 weights: np.ndarray) -> dict:
    """Quality numbers for one dense joint path.

    ``hand_xyz``: hand position per dense waypoint. ``extra_body_z``: name -> z per
    dense waypoint (for example the elbow body). "z excess" = how far the body
    rises above the higher of its start and goal heights; 0 means no extra lift.
    """
    q = np.asarray(q_dense, dtype=float)
    hand = np.asarray(hand_xyz, dtype=float)
    tcp_len = float(np.sum(np.linalg.norm(np.diff(hand, axis=0), axis=1))) if len(hand) > 1 else 0.0
    straight = float(np.linalg.norm(hand[-1] - hand[0]))
    out = dict(
        joint_length_l2=float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1))) if len(q) > 1 else 0.0,
        joint_length_weighted=weighted_length(q, weights),
        joint_travel_per_joint=np.sum(np.abs(np.diff(q, axis=0)), axis=0).tolist() if len(q) > 1 else [0.0] * q.shape[1],
        hand_length_m=tcp_len,
        hand_straight_m=straight,
        hand_detour_ratio=tcp_len / straight if straight > 1e-9 else None,
        hand_z_excess_m=float(max(0.0, hand[:, 2].max() - max(hand[0, 2], hand[-1, 2]))),
    )
    for name, z in extra_body_z.items():
        z = np.asarray(z, dtype=float)
        out[f"{name}_z_excess_m"] = float(max(0.0, z.max() - max(z[0], z[-1])))
    return out
