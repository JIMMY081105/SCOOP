"""Convert fingertip targets to measured Panda hand targets."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation
from scoop.core.io import read, sha
from scoop.core.paths import REPO


def tip_to_hand(point: Any, orientation: Any = None, *, floor: Any = True) -> Any:
    """Tip to hand using the frozen runtime contract."""
    c = calibration()
    quat = np.asarray(orientation if orientation is not None else c["down_quat"])
    R = Rotation.from_quat(quat, scalar_first=True).as_matrix()
    tip = np.asarray(point, float).copy()
    hand = tip - c["d_tcp_m"] * R[:, 2]
    minimum = float((np.asarray(c["pad_vertices_hand"]) @ R.T)[:, 2].min() + hand[2])
    floor_z = c["table_z"] + CONFIG.pad_floor_margin_m
    raise_by = (
        max(0.0, floor_z + CONFIG.pad_floor_epsilon_m - minimum) if floor else 0.0
    )
    hand[2] += raise_by
    tip[2] += raise_by
    return (
        hand,
        dict(
            original_tip=np.asarray(point).tolist(),
            adjusted_tip=tip.tolist(),
            hand_target=hand.tolist(),
            d_tcp_m=c["d_tcp_m"],
            orientation=quat.tolist(),
            predicted_pad_min_z=minimum + raise_by,
            floor_z=floor_z,
            raised_m=raise_by,
            reason="finger pad lower bound" if raise_by else None,
        ),
    )


def convert_position(position: Any) -> Any:
    """Convert position using the frozen runtime contract."""
    result = dict(position)
    audit = {}
    for name in (
        "grasp",
        "pregrasp",
        "preplace",
        "position_B",
        "push_start",
        "push_end",
    ):
        if name not in result:
            continue
        hand, info = tip_to_hand(result[name])
        result[name] = hand.tolist()
        audit[name] = info
    result["tcp_geometry"] = dict(
        version="Measured TCP",
        calibration_sha256=sha(REPO / "scoop/resources/tcp.json"),
        points=audit,
    )
    return result


def calibration() -> dict:
    """Load the frozen measured TCP calibration."""
    return read(REPO / "scoop/resources/tcp.json")
