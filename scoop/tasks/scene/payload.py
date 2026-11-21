"""Transport a registered payload primitive with its measured rigid attachment."""

from __future__ import annotations
from typing import Any
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scoop.tasks.scene.geometry import Primitive


def carried_pose(spec: Any) -> Any:
    """Transport registered primitive by actual mesh rigid motion from step start."""
    scene = Path(spec["scene"])
    m = mujoco.MjModel.from_xml_path(str(scene / "scene.xml"))
    d = mujoco.MjData(m)
    baseline = Path(spec.get("object_reference_state", spec["state"]))
    bid = m.body(f"k_obj_{spec['object_id']}_cleaned").id
    with np.load(baseline) as z:
        d.qpos[:] = z["qpos"]
    mujoco.mj_forward(m, d)
    oldp = d.xpos[bid].copy()
    oldq = d.xquat[bid].copy()
    with np.load(spec["state"]) as z:
        d.qpos[:] = z["qpos"]
    mujoco.mj_forward(m, d)
    H = Rotation.from_quat(d.xquat[m.body("hand").id], scalar_first=True)
    R = (
        Rotation.from_quat(d.xquat[bid], scalar_first=True)
        * Rotation.from_quat(oldq, scalar_first=True).inv()
    )
    primitive = Primitive.from_record(spec["carried_record"])
    primitive.center = d.xpos[bid] + R.apply(primitive.center - oldp)
    primitive.rotation = R.as_matrix() @ primitive.rotation
    offset = H.inv().apply(primitive.center - d.xpos[m.body("hand").id])
    return (primitive, offset, H.apply(offset))
