"""S5 direct reference servo; all ball forces enter the joint secondary task."""

from __future__ import annotations
from typing import Any
from dataclasses import replace, asdict
from .tracking import TrackingParams as PreviousParams, track as previous_track

IMPLEMENTATION_VERSION = "frozen-native-reference-v1"
from scoop.core.config import TrackingParams


def track(
    model: Any,
    data: Any,
    q0: Any,
    positions: Any,
    times: Any,
    spheres: Any,
    obstacles: Any,
    params: Any = None,
    orientation: Any = None,
    reference_feedforward: Any = True,
    final_goal: Any = None,
) -> Any:
    """Track using the frozen runtime contract."""
    p = (
        replace(params)
        if isinstance(params, TrackingParams)
        else TrackingParams(**asdict(params or PreviousParams()))
    )
    p.tracking_task_source = "point_route_v2"
    arrays, info = previous_track(
        model,
        data,
        q0,
        positions,
        times,
        spheres,
        obstacles,
        p,
        orientation,
        reference_feedforward=reference_feedforward,
        final_goal=final_goal,
    )
    info.update(
        implementation_version=IMPLEMENTATION_VERSION,
        tracking_implementation_version=IMPLEMENTATION_VERSION,
        eef_policy="both EEF and link balls enter secondary joint force; nullspace projects all balls; sum is matched unprojected control",
        task_policy="reference velocity feedforward + tracking_gain_per_s*(reference-hand); uniform task speed cap; no virtual-point task dynamics",
    )
    return (arrays, info)
