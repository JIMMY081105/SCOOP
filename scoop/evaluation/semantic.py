"""Evaluate keepout, speed, carrying-height and tilt constraints at every sample."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation


def primitive_samples(primitive: Any) -> Any:
    """Primitive samples using the frozen runtime contract."""
    u = np.array(np.meshgrid(*[np.linspace(-1, 1, 5)] * 3)).T.reshape(-1, 3)
    points = u * primitive.extent / 2
    if primitive.kind == "plane":
        points[:, 2] = 0
    if primitive.kind == "cylinder":
        points = points[
            np.linalg.norm(np.delete(points, primitive.axis, axis=1), axis=1)
            <= primitive.radius + CONFIG.geometric_epsilon
        ]
    elif primitive.kind == "sphere":
        points = points[
            np.linalg.norm(points, axis=1)
            <= primitive.radius + CONFIG.geometric_epsilon
        ]
    return points


def semantic(
    positions: Any,
    quats: Any,
    times: Any,
    primitive: Any,
    offset: Any,
    how: Any,
    regions: Any,
    *,
    baseline_speed: Any = None,
    exempt_destination: Any = None,
) -> Any:
    """Semantic using the frozen runtime contract."""
    positions = np.asarray(positions)
    quats = np.asarray(quats)
    times = np.asarray(times)
    rotations = Rotation.from_quat(quats, scalar_first=True)
    initial = rotations[0]
    points = primitive_samples(primitive) @ primitive.rotation.T @ initial.as_matrix()
    offset = np.asarray(offset)
    carried = (
        positions[:, None, :]
        + rotations.apply(np.broadcast_to(offset, (len(positions), 3)))[:, None, :]
        + np.einsum("nij,kj->nki", rotations.as_matrix(), points)
    )
    intersections = []
    for region in regions:
        if region["other"] == exempt_destination:
            continue
        lo = np.array(region["min_m"])
        hi = np.array(region["max_m"])
        hit = np.all((carried >= lo) & (carried <= hi), axis=2)
        corners = np.array(np.meshgrid(*zip(lo, hi))).T.reshape(-1, 3)
        centered = corners[None, :, :] - positions[:, None, :]
        relative = np.einsum("nji,nkj->nki", rotations.as_matrix(), centered) - offset
        relative_R = initial.as_matrix().T @ primitive.rotation
        local = relative @ relative_R
        h = primitive.extent / 2
        if primitive.kind == "plane":
            h = h.copy()
            h[2] = 0
        corner_hit = np.all(abs(local) <= h + CONFIG.geometric_epsilon, axis=2)
        if primitive.kind == "cylinder":
            corner_hit = (
                np.linalg.norm(np.delete(local, primitive.axis, axis=2), axis=2)
                <= primitive.radius
            ) & (abs(local[:, :, primitive.axis]) <= h[primitive.axis])
        intersections.append(
            dict(
                other=region["other"],
                samples=int(hit.sum() + corner_hit.sum()),
                time_samples=int((hit.any(axis=1) | corner_hit.any(axis=1)).sum()),
            )
        )
    displacement = np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()
    speed = float(displacement / (times[-1] - times[0]))
    zaxes = rotations.as_matrix()[:, :, 2]
    tilt = np.degrees(np.arccos(np.clip(zaxes @ zaxes[0], -1, 1)))
    low = float(carried[:, :, 2].min(axis=1).max() - CONFIG.table_surface_z_m)
    result = dict(
        KEEPOUT=dict(
            passed=all((x["samples"] == 0 for x in intersections)),
            intersections=intersections,
            applicable=bool(regions),
        ),
        SLOW=dict(
            passed=bool(
                speed <= how["speed_scale"] * baseline_speed + CONFIG.geometric_epsilon
            )
            if baseline_speed is not None
            else None,
            average_speed_m_s=speed,
            baseline_speed_m_s=baseline_speed,
            speed_scale=how["speed_scale"],
            applicable=how["speed_scale"] < 1,
        ),
        LOW=dict(
            passed=bool(low <= how["max_carry_height_m"])
            if how.get("max_carry_height_m") is not None
            else None,
            max_bottom_above_table_m=low,
            max_ee_z=float(positions[:, 2].max()),
            threshold_m=how.get("max_carry_height_m"),
            applicable=how.get("max_carry_height_m") is not None,
        ),
        TILT=dict(
            passed=bool(tilt.max() <= how["max_tilt_deg"])
            if how.get("max_tilt_deg") is not None
            else None,
            max_tilt_deg=float(tilt.max()),
            threshold_deg=how.get("max_tilt_deg"),
            applicable=how.get("max_tilt_deg") is not None,
        ),
    )
    return result
