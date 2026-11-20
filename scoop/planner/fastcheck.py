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

from scoop.config import CONFIG
from scoop.planner.lattice import bisection_order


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


class ClearanceProbe:
    """Distance from robot/payload to the environment, capped at ``margin_m``."""

    def __init__(self, spec: dict, margin_m: float):
        from scoop.planner.joint import StateChecker

        if margin_m <= 0:
            raise ValueError("margin_m must be positive")
        self.margin = float(margin_m)
        self.g = StateChecker(spec)  # private copy; never used for validity
        m = self.g.model
        target_body = m.body(f"k_obj_{spec['object_id']}_cleaned").id
        robot = np.flatnonzero(m.geom_group == 5)
        payload = np.flatnonzero(m.geom_bodyid == target_body)
        self.mine = set(int(i) for i in robot) | set(int(i) for i in payload)
        for gid in self.mine:
            m.geom_margin[gid] = max(float(m.geom_margin[gid]), self.margin)
        self.object_id = spec["object_id"]
        self.cache: dict[bytes, float] = {}
        self.calls = 0

    def clearance(self, q: Sequence[float]) -> float:
        q = np.asarray(q, dtype=float)
        key = q.tobytes()
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        self.calls += 1
        self.g.set(q)
        m, d = self.g.model, self.g.data
        best = self.margin
        for c in d.contact:
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.mine) == (b in self.mine):
                continue  # self/grasp contact, or environment-environment
            ba = m.body(int(m.geom_bodyid[a])).name
            bb = m.body(int(m.geom_bodyid[b])).name
            if self.g.allowed_contact(ba, bb, m.geom(a).name, m.geom(b).name, self.object_id, "carry"):
                continue
            best = min(best, float(c.dist))
        self.cache[key] = best
        return best

    def min_clearance(self, points: Sequence[Sequence[float]]) -> float:
        return min(self.clearance(q) for q in points)


def clearance_rule(probe: ClearanceProbe, cached: CachedChecker):
    """Accept a replacement only if it keeps at least min(margin, old clearance).

    ``new`` and ``old`` are waypoint lists with the same first and last point.
    Both are evaluated on the exact edge sample points, so the rule never asks for
    more clearance than the original path already had near the start or goal
    (where the object may legitimately be close to the table), and never lets an
    optimisation step pull the path closer than ``margin`` to anything else.
    """

    def dense(path):
        pts = [np.asarray(path[0], dtype=float)]
        for a, b in zip(path[:-1], path[1:]):
            pts.extend(cached.samples(a, b)[1:])
        return pts

    def accept(new, old) -> bool:
        need = min(probe.margin, probe.min_clearance(dense(old)))
        return probe.min_clearance(dense(new)) >= need - 1e-12

    return accept
