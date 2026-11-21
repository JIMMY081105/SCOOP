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






















def path_metrics(q_dense: np.ndarray, hand_xyz: np.ndarray, extra_body_z: dict,
                 weights: np.ndarray) -> dict:
    """Quality numbers for one dense joint path.

    ``hand_xyz``: hand position per dense waypoint. ``extra_body_z``: name -> z per
    dense waypoint (for example the elbow body). "z excess" = how far the body
    rises above the higher of its start and goal heights; 0 means no extra lift.
    """
    from scoop.optimize.shortcut import weighted_length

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
