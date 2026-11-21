"""Exact-semantics caching and a clearance probe on top of the frozen StateChecker.

``CachedChecker.edge(a, b)`` evaluates exactly the same sample points as
``StateChecker.edge(a, b)`` (``np.linspace(a, b, n + 1)`` with
``n = ceil(max|b - a| / edge_step_rad)``) and returns the same boolean. It only
changes the order (endpoints, then midpoint-first bisection) and caches states
and edges by their exact float64 bytes, so repeated checks cost nothing.

``ClearanceProbe`` measures how close the robot or the carried object comes to
the environment, capped at ``margin_m``. It uses a private StateChecker whose
robot (geom group 5) and payload geoms get ``geom_margin >= margin_m`` so that
MuJoCo reports near-contacts with their positive distance. The frozen checker
used for validity is never modified. Contacts inside the robot/payload set (self
contacts, grasp contacts) and contacts the frozen rules allow are ignored, as are
environment-environment contacts.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from scoop.core.config import CONFIG
from scoop.planners.lattice import bisection_order


class CachedChecker:
    """Same validity as the frozen StateChecker, with exact-key caches."""

    def __init__(self, checker: Any, edge_step_rad: float = CONFIG.edge_step_rad):
        self.g = checker
        self.step = float(edge_step_rad)
        self.state_cache: dict[bytes, bool] = {}
        self.edge_cache: dict[tuple[bytes, bytes], bool] = {}
        self.state_hits = 0
        self.edge_hits = 0

    @property
    def calls(self) -> int:
        """Predicate evaluations actually run on the frozen checker."""
        return self.g.calls

    def valid(self, q: Sequence[float]) -> bool:
        q = np.asarray(q, dtype=float)
        key = q.tobytes()
        hit = self.state_cache.get(key)
        if hit is None:
            hit = bool(self.g.valid(q))
            self.state_cache[key] = hit
        else:
            self.state_hits += 1
        return hit

    def edge(self, a: Sequence[float], b: Sequence[float]) -> bool:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        key = (a.tobytes(), b.tobytes())
        hit = self.edge_cache.get(key)
        if hit is not None:
            self.edge_hits += 1
            return hit
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / self.step)))
        points = np.linspace(a, b, n + 1)
        order = [0, n] + bisection_order(n)
        ok = all(self.valid(points[i]) for i in order)
        self.edge_cache[key] = ok
        return ok

    def samples(self, a: Sequence[float], b: Sequence[float]) -> np.ndarray:
        """The exact sample points StateChecker.edge(a, b) would check."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / self.step)))
        return np.linspace(a, b, n + 1)




