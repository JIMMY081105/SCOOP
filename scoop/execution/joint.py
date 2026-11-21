"""Execute the original force-limited Panda controller and save full world states."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
import time
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scoop.execution.reference import timed_reference
from scoop.execution.scene import robot_indices
from scoop.execution.contacts import allowed_contact
from scoop.core.io import write, sha


def execute(
    scene: Any,
    trajectory: Any,
    state: Any,
    output: Any,
    *,
    q_reference: Any,
    object_id: Any = None,
    mode: Any = None,
) -> Any:
    """Execute using the frozen runtime contract."""
    output.mkdir(parents=True, exist_ok=True)
    sample, times, positions, quats = timed_reference(trajectory)
    model = mujoco.MjModel.from_xml_path(str(scene / "scene.xml"))
    data = mujoco.MjData(model)
    with np.load(state) as z:
        data.qpos[:] = z["qpos"]
        data.qvel[:] = z["qvel"] if "qvel" in z else 0
    joints = [model.joint(f"joint{i}").id for i in range(1, 8)]
    qi = robot_indices(model)
    vi = np.array([model.joint(i).dofadr[0] for i in joints])
    hand = model.body("hand").id
    gains = model.actuator_gainprm[:7, 0].copy()
    damping = -model.actuator_biasprm[:7, 2]
    data.ctrl[:7] = data.qpos[qi]
    data.ctrl[7] = 255
    mujoco.mj_forward(model, data)
    if (
        np.any(gains <= 0)
        or not np.array_equal(model.actuator_trnid[:7, 0], joints)
        or (not np.allclose(model.actuator_gear[:7, 0], 1))
    ):
        raise ValueError("expected Panda unit-gear position servos")
    colliders = np.flatnonzero(
        (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    )
    robot = [int(g) for g in colliders if model.geom_group[g] == 5]
    environment = [int(g) for g in colliders if model.geom_group[g] != 5]

    def exception(a: Any, b: Any) -> Any:
        """Exception using the frozen runtime contract."""
        ba, bb = [model.body(int(model.geom_bodyid[g])).name for g in (a, b)]
        return allowed_contact(
            ba, bb, model.geom(a).name, model.geom(b).name, object_id, mode
        )

    pairs = [
        (a, b)
        for a in robot
        for b in environment
        if (
            model.geom_contype[a] & model.geom_conaffinity[b]
            or model.geom_contype[b] & model.geom_conaffinity[a]
        )
        and exception(a, b) is None
    ]
    if not pairs:
        raise ValueError("empty collision measurement coverage")
    attach = None
    if object_id is not None:
        body = model.body(f"k_obj_{object_id}_cleaned").id
        joint = int(model.body_jntadr[body])
        address = int(model.jnt_qposadr[joint])
        vaddress = int(model.jnt_dofadr[joint])
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("kinematic hook requires free joint")
        H = Rotation.from_quat(data.xquat[hand], scalar_first=True)
        O = Rotation.from_quat(data.xquat[body], scalar_first=True)
        attach = dict(
            address=address,
            vaddress=vaddress,
            offset=H.inv().apply(data.xpos[body] - data.xpos[hand]),
            relative=H.inv() * O,
            origin=data.xpos[body].copy(),
            hand_start=data.xpos[hand].copy(),
            quat=data.xquat[body].copy(),
        )

    def hook() -> Any:
        """Hook using the frozen runtime contract."""
        if attach is None:
            return
        a = attach["address"]
        v = attach["vaddress"]
        if mode == "carry":
            H = Rotation.from_quat(data.xquat[hand], scalar_first=True)
            data.qpos[a : a + 3] = data.xpos[hand] + H.apply(attach["offset"])
            data.qpos[a + 3 : a + 7] = (H * attach["relative"]).as_quat(
                scalar_first=True
            )
        else:
            delta = data.xpos[hand] - attach["hand_start"]
            delta[2] = 0
            data.qpos[a : a + 3] = attach["origin"] + delta
            data.qpos[a + 3 : a + 7] = attach["quat"]
        data.qvel[v : v + 6] = 0

    with np.load(q_reference) as z:
        qref = z["q"].copy()
        qt = z["time_s"].copy()
    if (
        qref.shape != (len(qt), 7)
        or not np.isfinite(qref).all()
        or (not np.array_equal(qt, times))
    ):
        raise ValueError("joint reference clocks/shape mismatch")
    last = data.qpos[qi].copy()
    trace = []
    states = []
    contacts = []
    excluded = []
    clearance = []
    start = time.monotonic()
    peak = np.zeros(7)
    clipped = 0
    period = max(1, round(1 / (CONFIG.clearance_hz * model.opt.timestep)))
    for step in range(int(np.ceil(times[-1] / model.opt.timestep))):
        t = min((step + 1) * model.opt.timestep, times[-1])
        target, quat = sample(t)
        desired = np.array([np.interp(t, qt, qref[:, i]) for i in range(7)])
        velocity = (desired - last) / model.opt.timestep
        last = desired.copy()
        requested = desired + (data.qfrc_bias[vi] + damping * velocity) / gains
        limited = np.clip(
            requested, model.actuator_ctrlrange[:7, 0], model.actuator_ctrlrange[:7, 1]
        )
        clipped += int(np.any(limited != requested))
        data.ctrl[:7] = limited
        hook()
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        hook()
        mujoco.mj_forward(model, data)
        peak = np.maximum(peak, np.abs(data.actuator_force[:7]))
        error = float(np.linalg.norm(data.xpos[hand] - target))
        orientation_error = float(
            (
                Rotation.from_quat(quat, scalar_first=True)
                * Rotation.from_quat(data.xquat[hand], scalar_first=True).inv()
            ).magnitude()
        )
        trace.append(
            (
                t,
                *data.xpos[hand],
                *target,
                *data.qpos[qi],
                error,
                orientation_error,
                *data.xquat[hand],
            )
        )
        states.append(data.qpos.copy())
        for c in data.contact:
            a, b = (int(c.geom1), int(c.geom2))
            if a not in robot and b not in robot:
                continue
            reason = exception(a, b)
            row = dict(
                time_s=t,
                geom1=model.geom(a).name,
                geom2=model.geom(b).name,
                geom1_id=a,
                geom2_id=b,
                body1=model.body(int(model.geom_bodyid[a])).name,
                body2=model.body(int(model.geom_bodyid[b])).name,
                distance_m=float(c.dist),
                penetration_m=max(0.0, -float(c.dist)),
                exception=reason,
            )
            (excluded if reason else contacts).append(row)
        if step % period == 0:
            clearance.append(
                (
                    t,
                    float(
                        min(
                            (
                                mujoco.mj_geomDistance(model, data, a, b, 10.0, None)
                                for a, b in pairs
                            )
                        )
                    ),
                )
            )
    tr = np.asarray(trace)
    states = np.array(states)
    np.savez_compressed(
        output / "execution.npz",
        time_s=tr[:, 0],
        robot_pos=tr[:, 1:4],
        target_pos=tr[:, 4:7],
        q=tr[:, 7:14],
        position_error_m=tr[:, 14],
        orientation_error_rad=tr[:, 15],
        robot_quat=tr[:, 16:20],
        clearance=np.array(clearance),
    )
    np.savez_compressed(output / "full_states.npz", time_s=tr[:, 0], qpos=states)
    np.savez_compressed(
        output / "final_state.npz", qpos=data.qpos, qvel=data.qvel, ctrl=data.ctrl
    )
    report = dict(
        position_rms_m=float(np.sqrt(np.mean(tr[:, 14] ** 2))),
        position_max_m=float(tr[:, 14].max()),
        orientation_max_rad=float(tr[:, 15].max()),
        threshold_m=CONFIG.tracking_rms_m,
        contact_samples=len(contacts),
        raw_contact_samples=len(contacts) + len(excluded),
        contacts=contacts,
        excluded_contacts=excluded,
        minimum_arm_environment_clearance_m=min((x[1] for x in clearance)),
        clearance_sampling_hz=CONFIG.clearance_hz,
        collision_pair_count=len(pairs),
        steps=len(tr),
        reference_duration_s=float(times[-1]),
        wall_time_s=time.monotonic() - start,
        clipped_control_steps=clipped,
        peak_actuator_force=peak.tolist(),
        controller="Recorded joint reference + original joint_execute bias/velocity feedforward through native force-limited position servos",
        kinematic_hook=dict(
            mode=mode, object_id=object_id, physics="NOT grasp/push physics"
        ),
        original_executor_source_sha256=sha(__file__),
        wrapper_source_sha256=sha(__file__),
    )
    report["scene_source_sha256"] = sha(scene / "scene.xml")
    report["status"] = (
        "PASS" if report["position_rms_m"] < CONFIG.tracking_rms_m else "FAIL"
    )
    write(output / "summary.json", report)
    return report
