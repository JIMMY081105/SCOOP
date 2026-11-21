"""Initialize a rigid attachment while preserving all object and environment poses."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scoop.execution.reach import Reach
from scoop.core.io import read, write, sha, now
from scoop.core.paths import ROOT


def reach_down(
    reach: Any, target: Any, quat: Any, object_id: Any, current_q: Any
) -> Any:
    """Reach down using the frozen runtime contract."""
    rows = {
        name: reach.one(
            np.asarray(target),
            seed,
            orientation=quat,
            object_id=object_id,
            mode="carry",
            orientation_tolerance=CONFIG.grasp_orientation_tolerance_rad,
        )
        for name, seed in [("home", reach.home), ("current", np.asarray(current_q))]
    }
    return dict(
        passed=any((r["passed"] for r in rows.values())),
        solutions=rows,
        policy="Fixed prescribed down orientation,0.05rad; either home/current seed passes",
    )


def initialize_task(
    task: Any,
    *,
    selected: Any = None,
    folder: Any = None,
    source_state: Any = None,
    scene: Any = None,
) -> Any:
    """Keep the old object's full initial pose; solve the new hand pose around it."""
    folder = Path(folder) if folder is not None else ROOT / "initialized" / task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "state.npz"
    if file.exists():
        return (file, read(folder / "initialization.json"))
    selected = read(task["grasp_file"])["selected"] if selected is None else selected
    reach = Reach(scene)
    m, d = (reach.model, reach.data)
    best = min(
        selected["grasp_reach"]["solutions"].values(),
        key=lambda x: (not x["passed"], x["position_error_m"]),
    )
    d.qpos[:] = reach.initial
    d.qpos[reach.qi] = best["q"]
    mujoco.mj_forward(m, d)
    bid = m.body(f"k_obj_{task['object_id']}_cleaned").id
    hand = reach.hand
    H = Rotation.from_quat(d.xquat[hand], scalar_first=True)
    O = Rotation.from_quat(d.xquat[bid], scalar_first=True)
    grasp_offset = H.inv().apply(d.xpos[bid] - d.xpos[hand])
    grasp_relative = H.inv() * O
    old_file = (
        Path(source_state) if source_state is not None else Path(task["source_state"])
    )
    with np.load(old_file) as z:
        old_q = z["qpos"].copy()
    d.qpos[:] = old_q
    mujoco.mj_forward(m, d)
    old_hand = d.xpos[hand].copy()
    old_H = Rotation.from_quat(d.xquat[hand], scalar_first=True)
    object_p = d.xpos[bid].copy()
    object_R = Rotation.from_quat(d.xquat[bid], scalar_first=True)
    old_offset = old_H.inv().apply(object_p - old_hand)
    object_goal = np.asarray(task["goal"]) + old_H.apply(old_offset)
    desired_R = object_R * grasp_relative.inv()
    target = object_p - desired_R.apply(grasp_offset)
    checks = [
        reach.one(
            target,
            q,
            orientation=desired_R.as_quat(scalar_first=True),
            qpos=old_q,
            object_id=task["object_id"],
            mode="carry",
            orientation_tolerance=CONFIG.grasp_orientation_tolerance_rad,
        )
        for q in (reach.home, np.asarray(best["q"]))
    ]
    solution = min(checks, key=lambda x: (not x["passed"], x["position_error_m"]))
    d.qpos[:] = old_q
    d.qpos[reach.qi] = solution["q"]
    d.qvel[:] = 0
    d.ctrl[:7] = solution["q"]
    d.ctrl[7] = 255
    mujoco.mj_forward(m, d)
    actual_H = Rotation.from_quat(d.xquat[hand], scalar_first=True)
    actual_offset = actual_H.inv().apply(d.xpos[bid] - d.xpos[hand])
    actual_relative = actual_H.inv() * Rotation.from_quat(
        d.xquat[bid], scalar_first=True
    )
    goal = object_goal - actual_H.apply(actual_offset)
    np.savez_compressed(file, qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl)
    result = dict(
        utc=now(),
        source_state=str(old_file),
        source_state_sha256=sha(old_file),
        state_sha256=sha(file),
        selected_grasp=selected,
        initialization_checks=checks,
        actual_start=d.xpos[hand].tolist(),
        fixed_orientation=d.xquat[hand].tolist(),
        goal=goal.tolist(),
        object_start=object_p.tolist(),
        object_goal=object_goal.tolist(),
        object_pose_unchanged=True,
        grasp_attachment=dict(
            offset=grasp_offset.tolist(),
            relative_quat=grasp_relative.as_quat(scalar_first=True).tolist(),
        ),
        actual_initial_attachment=dict(
            offset=actual_offset.tolist(),
            relative_quat=actual_relative.as_quat(scalar_first=True).tolist(),
        ),
        attachment_position_difference_m=float(
            np.linalg.norm(actual_offset - grasp_offset)
        ),
        attachment_orientation_difference_rad=float(
            (actual_relative * grasp_relative.inv()).magnitude()
        ),
        reason="Original object/environment qpos preserved exactly; only robot joints solved for fixed grasp; endpoint body pose preserved",
    )
    write(folder / "initialization.json", result)
    return (file, result)
