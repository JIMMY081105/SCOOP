"""Read the initialized hand pose and robot joints from a full world state."""

from __future__ import annotations
from typing import Any
import numpy as np
import mujoco
from scoop.execution.scene import robot_indices


def start_pose(scene: Any, state: Any) -> Any:
    """Start pose using the frozen runtime contract."""
    model = mujoco.MjModel.from_xml_path(str(scene / "scene.xml"))
    data = mujoco.MjData(model)
    with np.load(state) as z:
        data.qpos[:] = z["qpos"]
    mujoco.mj_forward(model, data)
    hand = model.body("hand").id
    return (
        data.xpos[hand].copy(),
        data.xquat[hand].copy(),
        data.qpos[robot_indices(model)].copy(),
    )
