"""Original damped pose IK and timestamped Cartesian reference interpolation."""

from __future__ import annotations
from typing import Any
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation, Slerp


def pose_ik(
    model: Any,
    data: Any,
    joint_ids: Any,
    body_id: Any,
    position: Any,
    quat_wxyz: Any,
    *,
    max_steps: Any = 60,
) -> Any:
    """Damped least squares on native world-frame position and orientation Jacobians."""
    joints = [model.joint(i) for i in joint_ids]
    qi = np.array([j.qposadr[0] for j in joints])
    vi = np.array([j.dofadr[0] for j in joints])
    limits = np.array([j.range for j in joints])
    goal = Rotation.from_quat(quat_wxyz, scalar_first=True)
    jp, jr = (np.zeros((3, model.nv)), np.zeros((3, model.nv)))
    for _ in range(max_steps):
        mujoco.mj_forward(model, data)
        current = Rotation.from_quat(data.xquat[body_id], scalar_first=True)
        pe = np.asarray(position) - data.xpos[body_id]
        re = (goal * current.inv()).as_rotvec()
        if np.linalg.norm(pe) < 0.0001 and np.linalg.norm(re) < 0.01:
            break
        mujoco.mj_jacBody(model, data, jp, jr, body_id)
        jac = np.vstack((jp[:, vi], 0.3 * jr[:, vi]))
        error = np.r_[pe, 0.3 * re]
        step = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6), error)
        data.qpos[qi] = np.clip(
            data.qpos[qi] + np.clip(step, -0.08, 0.08),
            limits[:, 0] + 1e-05,
            limits[:, 1] - 1e-05,
        )
    mujoco.mj_forward(model, data)
    current = Rotation.from_quat(data.xquat[body_id], scalar_first=True)
    return (
        data.qpos[qi].copy(),
        float(np.linalg.norm(np.asarray(position) - data.xpos[body_id])),
        float((goal * current.inv()).magnitude()),
    )


def timed_reference(path: Path) -> Any:
    """Timed reference using the frozen runtime contract."""
    with np.load(path) as data:
        positions = np.asarray(data["robot_pos"], float)
        quat = np.asarray(data["robot_quat"], float)
        times = np.asarray(
            data["timestamps"] if "timestamps" in data else data["time_s"], float
        )
    if (
        positions.shape != (len(times), 3)
        or quat.shape != (len(times), 4)
        or len(times) < 2
    ):
        raise ValueError("inconsistent positions/quaternions/timestamps")
    if not all((np.isfinite(a).all() for a in (positions, quat, times))):
        raise ValueError("nonfinite reference")
    if np.any(np.diff(times) <= 0) or times[0] != 0 or times[-1] <= 0:
        raise ValueError("timestamps must start at zero and increase strictly")
    if np.any(np.abs(np.linalg.norm(quat, axis=1) - 1) > 0.001):
        raise ValueError("orientation quaternions must have unit norm")
    rotations = Slerp(times, Rotation.from_quat(quat, scalar_first=True))

    def sample(t: Any) -> Any:
        """Sample using the frozen runtime contract."""
        t = float(np.clip(t, times[0], times[-1]))
        return (
            np.array([np.interp(t, times, positions[:, i]) for i in range(3)]),
            rotations(t).as_quat(scalar_first=True),
        )

    return (sample, times, positions, quat)
