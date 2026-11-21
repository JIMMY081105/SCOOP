"""Compile initialized task specs with the registered attachment convention."""

from __future__ import annotations
from typing import Any
from pathlib import Path
import numpy as np
import mujoco
from scoop.core.io import read, write, sha
from scoop.core.paths import ROOT


def initialize_task(task: Any, scene: Any = None) -> Any:
    """Initialize task using the frozen runtime contract."""
    from scoop.execution.reach import Reach

    scene = Path(scene or ROOT / "scene_k2")
    folder = ROOT / "initialized_baseline" / task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "state.npz"
    if path.exists():
        return path
    reach = Reach(scene)
    reach.data.qpos[:] = reach.initial
    mujoco.mj_forward(reach.model, reach.data)
    orientation = (
        reach.data.xquat[reach.hand].copy()
        if task["upright"] or task.get("tcp_geometry")
        else None
    )
    grasp_check = None
    attachment = None
    if task.get("tcp_geometry"):
        from scipy.spatial.transform import Rotation

        grasp_check = reach.check(
            task["grasp"],
            orientation=orientation,
            object_id=task["object_id"],
            mode="carry",
        )
        grasp = min(
            grasp_check["solutions"].values(),
            key=lambda x: (not x["passed"], x["position_error_m"]),
        )
        m, d = (reach.model, reach.data)
        d.qpos[:] = reach.initial
        d.qpos[reach.qi] = grasp["q"]
        mujoco.mj_forward(m, d)
        bid = m.body(f"k_obj_{task['object_id']}_cleaned").id
        H = Rotation.from_quat(d.xquat[reach.hand], scalar_first=True)
        O = Rotation.from_quat(d.xquat[bid], scalar_first=True)
        attachment = dict(
            offset=H.inv().apply(d.xpos[bid] - d.xpos[reach.hand]),
            relative=H.inv() * O,
            grasp_q=grasp["q"],
        )
    check = reach.check(
        task["start"],
        current_q=attachment["grasp_q"] if attachment else None,
        orientation=orientation,
        object_id=task["object_id"],
        mode="carry",
    )
    solution = min(
        check["solutions"].values(),
        key=lambda x: (not x["passed"], x["position_error_m"]),
    )
    m, d = (reach.model, reach.data)
    d.qpos[:] = reach.initial
    d.qpos[reach.qi] = solution["q"]
    d.qvel[:] = 0
    d.ctrl[:7] = solution["q"]
    d.ctrl[7] = 255
    mujoco.mj_forward(m, d)
    if attachment:
        H = Rotation.from_quat(d.xquat[reach.hand], scalar_first=True)
        bid = m.body(f"k_obj_{task['object_id']}_cleaned").id
        joint = int(m.body_jntadr[bid])
        address = int(m.jnt_qposadr[joint])
        vaddress = int(m.jnt_dofadr[joint])
        if m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(
                "Measured attachment initialization needs carried object free joint"
            )
        d.qpos[address : address + 3] = d.xpos[reach.hand] + H.apply(
            attachment["offset"]
        )
        d.qpos[address + 3 : address + 7] = (H * attachment["relative"]).as_quat(
            scalar_first=True
        )
        d.qvel[vaddress : vaddress + 6] = 0
        mujoco.mj_forward(m, d)
    np.savez_compressed(path, qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl)
    write(
        folder / "initialization.json",
        dict(
            check=check,
            declared_start=task["start"],
            actual_start=d.xpos[reach.hand].tolist(),
            start_error_m=float(np.linalg.norm(d.xpos[reach.hand] - task["start"])),
            objects="Measured attachment: carried object moved to pregrasp using relative pose measured at corrected grasp; other K2 objects unchanged"
            if attachment
            else "K2 settled positions unchanged; native hook attaches initial relative transform",
            grasp_check=grasp_check,
            attachment=dict(
                offset_hand=attachment["offset"].tolist(),
                relative_quat=attachment["relative"]
                .as_quat(scalar_first=True)
                .tolist(),
                grasp_q=attachment["grasp_q"],
            )
            if attachment
            else None,
            state_sha256=sha(path),
            source_state_sha256=sha(scene / "settled_state.npz"),
        ),
    )
    return path


def spec_for(
    task: Any,
    method: Any,
    gamma: Any,
    baseline: Any = None,
    executor: Any = "GeoPF-v2",
    scene: Any = None,
    compiled_graph: Any = None,
) -> Any:
    """Spec for using the frozen runtime contract."""
    from scoop.tasks.scene.graph import load
    from scoop.tasks.scene.functions import FunctionsV2
    from scoop.execution.scene import primitive_record

    g = load() if compiled_graph is None else compiled_graph
    f = FunctionsV2(g, tcp=task.get("tcp_geometry", False))
    g = f.g
    sem = g.plan(task["object_id"])
    prompt = f.fn_prompt(task["object_id"])
    state = initialize_task(task, scene=scene if compiled_graph is not None else None)
    init = read(state.parent / "initialization.json")
    return dict(
        task_id=task["id"],
        object_id=task["object_id"],
        state=str(state),
        scene=str(scene or ROOT / "scene_k2"),
        goal=task["goal"],
        declared_start=task["start"],
        initialization=init,
        world=f.fn_world(exclude=task["object_id"])["records"],
        carried_record=primitive_record(g.node(task["object_id"]), g.words),
        object_reference_state=str(
            (
                Path(scene or ROOT / "scene_k2")
                if compiled_graph is not None
                else ROOT / "scene_k2"
            )
            / "settled_state.npz"
        )
        if task.get("tcp_geometry")
        else str(state),
        tcp_geometry=task.get("tcp_geometry", False),
        epoch=task.get("epoch", "registered"),
        force_pose_tracking=task.get("force_pose_tracking", False),
        tracking_margin_m=task.get("tracking_margin_m", 0.0),
        lower_carry=task.get("lower_carry", False),
        construction_feasibility=task.get("construction_feasibility"),
        method=method,
        executor=executor,
        gamma=gamma,
        baseline_speed=baseline,
        semantic_stage=True,
        geopf=True,
        mode="carry",
        how=sem["how"],
        regions=sem["keepout"]["regions"],
        constraints=prompt["records"],
        prompt_text=prompt["text"],
        mock_edges=[
            e
            for e in g.edges()
            if e["from"] == task["object_id"] and e["phase"] == "post-grasp"
        ],
        table_z=read(Path(scene) / "scene_report.json")["table_surface_z"],
        reach_goal=task["reach_goal"],
        reach_start=task["reach_start"],
        graph="offline-compiled" if compiled_graph is None else "offline-compiled",
        version="compliant",
        unit="one task x one method x one graph x one version",
        contact_physics="Kinematic attached object; not grasp or push dynamics",
    )
