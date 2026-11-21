"""Expose the shared metre-space primitives to the unchanged GELATO fields."""

from __future__ import annotations
from typing import Any
from contextlib import contextmanager
import numpy as np
from scoop.experimental.baselines import gelato_original as gelato


class GeometryConstraint:
    """Expose the shared metre-space geometry in GELATO normalized coordinates."""

    def __init__(self, obstacle: Any, normalized_obb: Any, influence: Any) -> Any:
        """Init using the frozen runtime contract."""
        self.obstacle = obstacle
        primitive = getattr(obstacle, "primitive", obstacle)
        self.scale = float(np.mean(primitive.extent / normalized_obb.extent))
        self.shift = primitive.center - normalized_obb.center * self.scale
        self.influence = influence

    def cal_closest_point(self, p: Any) -> Any:
        """Cal closest point using the frozen runtime contract."""
        p = np.asarray(p, float)
        world = p * self.scale + self.shift
        closest = (self.obstacle.closest_point(world) - self.shift) / self.scale
        return closest if np.linalg.norm(p - closest) < self.influence else np.zeros(3)

    def get_dist(self) -> Any:
        """Get dist using the frozen runtime contract."""
        return self.influence

    def set_dist(self, value: Any) -> Any:
        """Set dist using the frozen runtime contract."""
        self.influence = value


@contextmanager
def shared_geometry(obstacles: Any) -> Any:
    """Shared geometry using the frozen runtime contract."""
    by_name = {o.name: o for o in obstacles}
    original = gelato.obb_2_constraint

    def builder(objects: Any, influence: Any) -> Any:
        """Builder using the frozen runtime contract."""
        return {
            name: GeometryConstraint(by_name[name], obb, influence)
            for name, (_, obb) in objects.items()
        }

    gelato.obb_2_constraint = builder
    try:
        yield
    finally:
        gelato.obb_2_constraint = original
