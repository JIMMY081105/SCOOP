"""Frozen outward-force, norm-cap and virtual-leash numerical guards."""

from __future__ import annotations
from typing import Any
import numpy as np


def cap_norm(vector: Any, maximum: Any) -> Any:
    """Cap norm using the frozen runtime contract."""
    value = np.asarray(vector, float)
    length = float(np.linalg.norm(value))
    if not np.isfinite(value).all():
        raise FloatingPointError("nonfinite sphere force before norm cap")
    return value * (maximum / length) if length > maximum else value.copy()


def signed_distance_normal(obstacle: Any, point: Any) -> Any:
    """Native primitive/mesh distance and outward nearest-surface normal.

    For a sphere outside the solid, the center-minus-witness direction points
    out. Inside the solid the direction reverses. At a zero-distance witness
    use a deterministic central difference of the signed-distance function.
    """
    point = np.asarray(point, float)
    distance = float(obstacle.distance(point))
    nearest = np.asarray(obstacle.closest_point(point), float)
    delta = point - nearest if distance >= 0 else nearest - point
    length = float(np.linalg.norm(delta))
    if length < 1e-12 and obstacle.kind == "plane":
        return (distance, np.asarray(obstacle.rotation[:, 2], float).copy())
    if length < 1e-12:
        eps = 1e-06
        delta = np.array(
            [
                obstacle.distance(point + np.eye(3)[i] * eps)
                - obstacle.distance(point - np.eye(3)[i] * eps)
                for i in range(3)
            ]
        )
        length = float(np.linalg.norm(delta))
    if length < 1e-12:
        delta = nearest - point
        length = float(np.linalg.norm(delta))
    if length < 1e-12:
        raise FloatingPointError("undefined penetration outward normal")
    return (distance, delta / length)


def penetration_force(
    obstacle: Any, point: Any, radius: Any, margin: Any, maximum: Any
) -> Any:
    """Penetration force using the frozen runtime contract."""
    distance, normal = signed_distance_normal(obstacle, point)
    signed = distance - radius - margin
    return (normal * maximum if signed <= 0 else None, signed)


def leash_virtual(hand: Any, virtual: Any, maximum: Any) -> Any:
    """Leash virtual using the frozen runtime contract."""
    hand = np.asarray(hand, float)
    return hand + cap_norm(np.asarray(virtual, float) - hand, maximum)
