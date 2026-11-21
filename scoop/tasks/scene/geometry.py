"""Registered primitive geometry shared by all methods."""

from __future__ import annotations
from typing import Any
from dataclasses import dataclass
import numpy as np


@dataclass
class Primitive:
    name: str
    kind: str
    center: np.ndarray
    rotation: np.ndarray
    extent: np.ndarray
    record: dict

    @classmethod
    def from_record(cls, r: Any) -> Any:
        """From record using the frozen runtime contract."""
        return cls(
            r["obj_name"],
            r["object_type"].lower(),
            np.asarray(r["center"], float),
            np.asarray(r["rotation_matrix"], float),
            np.asarray(r["extent"], float),
            r,
        )

    @property
    def axis(self) -> Any:
        """Axis using the frozen runtime contract."""
        e = self.extent
        pairs = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
        return min(pairs, key=lambda x: abs(e[x[0]] - e[x[1]]))[2]

    @property
    def radius(self) -> Any:
        """Radius using the frozen runtime contract."""
        return float(
            min(self.extent) / 2
            if self.kind == "sphere"
            else min(np.delete(self.extent, self.axis)) / 2
        )

    def vertices(self, margin: Any = 0.0) -> Any:
        """Vertices using the frozen runtime contract."""
        h = self.extent / 2 + margin
        corners = (
            np.array(
                [
                    [-1, -1, -1],
                    [1, -1, -1],
                    [1, 1, -1],
                    [-1, 1, -1],
                    [-1, -1, 1],
                    [1, -1, 1],
                    [1, 1, 1],
                    [-1, 1, 1],
                ]
            )
            * h
        )
        if self.kind == "plane":
            corners = corners[:4].copy()
            corners[:, 2] = 0
        return corners @ self.rotation.T + self.center

    def axis_endpoints(self, margin: Any = 0.0) -> Any:
        """Axis endpoints using the frozen runtime contract."""
        d = self.rotation[:, self.axis] * (self.extent[self.axis] / 2 + margin)
        return (self.center - d, self.center + d)

    def closest_point(self, p: Any) -> Any:
        """Closest point using the frozen runtime contract."""
        p = np.asarray(p, float)
        local = (p - self.center) @ self.rotation
        h = self.extent / 2
        if self.kind == "sphere":
            n = np.linalg.norm(local)
            q = local / n * self.radius if n > 1e-14 else np.array([self.radius, 0, 0])
        elif self.kind == "cylinder":
            axis = self.axis
            radial_ids = [i for i in range(3) if i != axis]
            radial = local[radial_ids]
            radius = np.linalg.norm(radial)
            direction = radial / radius if radius > 1e-14 else np.array([1.0, 0.0])
            q = local.copy()
            q[axis] = np.clip(local[axis], -h[axis], h[axis])
            q[radial_ids] = direction * min(radius, self.radius)
            if abs(local[axis]) <= h[axis] and radius <= self.radius:
                if self.radius - radius < h[axis] - abs(local[axis]):
                    q[radial_ids] = direction * self.radius
                else:
                    q[axis] = h[axis] * (1 if local[axis] >= 0 else -1)
        elif self.kind in ("cube", "plane"):
            q = np.clip(local, -h, h)
            if self.kind == "plane":
                q[2] = 0
            elif np.all(np.abs(local) <= h):
                i = int(np.argmin(h - np.abs(local)))
                q[i] = h[i] * (1 if local[i] >= 0 else -1)
        else:
            raise ValueError(f"Unsupported primitive {self.kind}")
        return q @ self.rotation.T + self.center

    def distance(self, p: Any) -> Any:
        """Signed distance to solid; plane is the finite upstream zero-thickness plane."""
        local = (np.asarray(p) - self.center) @ self.rotation
        h = self.extent / 2
        if self.kind == "sphere":
            return float(np.linalg.norm(local) - self.radius)
        if self.kind == "cylinder":
            d = np.array(
                [
                    np.linalg.norm(np.delete(local, self.axis)) - self.radius,
                    abs(local[self.axis]) - h[self.axis],
                ]
            )
            return float(np.linalg.norm(np.maximum(d, 0)) + min(max(d), 0))
        if self.kind == "plane":
            h = h.copy()
            h[2] = 0
        d = np.abs(local) - h
        return float(np.linalg.norm(np.maximum(d, 0)) + min(max(d), 0))
