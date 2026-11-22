"""Clearance checks on the frozen MuJoCo contact and edge sample semantics."""

from time import perf_counter

import numpy as np

from scoop.checking.clearance import ClearanceProbe
from scoop.planners.lattice import bisection_order


class LeanClearanceProbe(ClearanceProbe):
    """Filter contacts in bulk and classify each ordered geom pair once."""

    def __init__(self, spec, margin_m):
        super().__init__(spec, margin_m)
        self.mine_mask = np.zeros(self.g.model.ngeom, dtype=bool)
        self.mine_mask[list(self.mine)] = True
        self.allowed_pairs = {}
        self.seconds = 0.0

    def _forbidden(self, a, b):
        pair = (int(a), int(b))
        allowed = self.allowed_pairs.get(pair)
        if allowed is None:
            a, b = pair
            model = self.g.model
            allowed = bool(self.g.allowed_contact(
                model.body(int(model.geom_bodyid[a])).name,
                model.body(int(model.geom_bodyid[b])).name,
                model.geom(a).name, model.geom(b).name, self.object_id, "carry",
            ))
            self.allowed_pairs[pair] = allowed
        return not allowed

    def clearance(self, q):
        tick = perf_counter()
        try:
            q = np.asarray(q, dtype=float)
            key = q.tobytes()
            hit = self.cache.get(key)
            if hit is not None:
                return hit
            self.calls += 1
            self.g.set(q)
            contacts = self.g.data.contact
            a, b, distance = (np.asarray(getattr(contacts, field)).ravel()
                              for field in ("geom1", "geom2", "dist"))
            # -1 denotes a contact endpoint without a rigid geom.
            cross = ((a >= 0) & self.mine_mask[a]) != ((b >= 0) & self.mine_mask[b])
            blocked = np.fromiter(
                (self._forbidden(i, j) for i, j in zip(a[cross], b[cross])),
                dtype=bool, count=int(np.count_nonzero(cross)),
            )
            distances = distance[cross][blocked]
            best = float(np.fmin.reduce(distances, initial=self.margin))
            if best == 0.0:
                # Python min keeps the first signed zero on ties.
                best = float(distances[np.flatnonzero(distances == 0.0)[0]])
            self.cache[key] = best
            return best
        finally:
            self.seconds += perf_counter() - tick


def lean_clearance_rule(probe, cached):
    """Use the same sample points, checking the replacement endpoints first."""

    def dense(path):
        yield np.asarray(path[0], dtype=float)
        for a, b in zip(path[:-1], path[1:]):
            yield from cached.samples(a, b)[1:]

    def accept(new, old):
        threshold = min(probe.margin, probe.min_clearance(dense(old))) - 1e-12
        if probe.clearance(new[0]) < threshold:
            return False
        for a, b in zip(new[:-1], new[1:]):
            points = cached.samples(a, b)
            last = len(points) - 1
            # The first endpoint was already checked on the preceding edge.
            if probe.clearance(points[last]) < threshold:
                return False
            if any(probe.clearance(points[index]) < threshold for index in bisection_order(last)):
                return False
        return True

    return accept
