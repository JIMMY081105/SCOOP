"""Score native execution witnesses and independently replay their physical gates."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import time
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scoop.core.io import read, sha, write
from scoop.core.config import CONFIG
from scoop.evaluation.semantic import semantic
from scoop.tasks.scene.payload import carried_pose
from scoop.execution.contacts import allowed_contact
from scoop.execution.reference import timed_reference
from scoop.execution.scene import robot_indices

HANDS = {"hand", "left_finger", "right_finger"}


def grasp_pair(body_a: str, body_b: str, object_id: int, mode: str | None) -> bool:
    """Identify only a declared carried object's hand/finger contacts."""
    target = f"k_obj_{object_id}_cleaned"
    return mode == "carry" and (
        body_a in HANDS and body_b == target or (body_b in HANDS and body_a == target)
    )


def classify_contact(body_a: str, body_b: str, object_id: int) -> str:
    """Keep the original contact categories for reproducible reports."""
    pair = {body_a, body_b}
    if pair == {"left_finger", "right_finger"}:
        return "finger_finger"
    if "link0" in pair and "k_obj_17_cleaned" in pair:
        return "base_17"
    if all((x.startswith("link") or x in HANDS for x in pair)):
        return "self"
    if f"k_obj_{object_id}_cleaned" in pair:
        return "carried_object"
    return "environment"


def _pairs(
    model: mujoco.MjModel,
    object_id: int,
    mode: str | None,
    *,
    separate_grasp: bool = False,
) -> list[tuple[int, int]]:
    colliders = np.flatnonzero(
        (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    )
    robot = [int(g) for g in colliders if model.geom_group[g] == 5]
    environment = [int(g) for g in colliders if model.geom_group[g] != 5]
    pairs = []
    for first in robot:
        for second in environment:
            if not (
                model.geom_contype[first] & model.geom_conaffinity[second]
                or model.geom_contype[second] & model.geom_conaffinity[first]
            ):
                continue
            a, b = [model.body(int(model.geom_bodyid[g])).name for g in (first, second)]
            if (
                allowed_contact(
                    a,
                    b,
                    model.geom(first).name,
                    model.geom(second).name,
                    object_id,
                    mode,
                )
                is not None
            ):
                continue
            if separate_grasp and grasp_pair(a, b, object_id, mode):
                continue
            pairs.append((first, second))
    if not pairs:
        raise ValueError("Empty native clearance measurement coverage")
    return pairs


def replay_physical(
    spec: dict, reference: str | Path, states: str | Path, output: str | Path
) -> dict:
    """Recompute original tracking/contact/clearance gates from every saved qpos."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(Path(spec["scene"]) / "scene.xml"))
    data = mujoco.MjData(model)
    sample, _, _, _ = timed_reference(Path(reference))
    with np.load(states) as archive:
        positions, times = (archive["qpos"].copy(), archive["time_s"].copy())
    if (
        positions.shape != (len(times), model.nq)
        or len(times) == 0
        or (not np.isfinite(positions).all())
        or (not np.isfinite(times).all())
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Invalid complete-state execution witness")
    hand = model.body("hand").id
    qi = robot_indices(model)
    pairs = _pairs(model, spec["object_id"], spec.get("mode"))
    contacts, excluded, clearance, trace = ([], [], [], [])
    period = max(1, round(1 / (CONFIG.clearance_hz * model.opt.timestep)))
    tick = time.monotonic()
    for index, (state, stamp) in enumerate(zip(positions, times)):
        data.qpos[:] = state
        mujoco.mj_forward(model, data)
        target, quat = sample(float(stamp))
        error = float(np.linalg.norm(data.xpos[hand] - target))
        orientation_error = float(
            (
                Rotation.from_quat(quat, scalar_first=True)
                * Rotation.from_quat(data.xquat[hand], scalar_first=True).inv()
            ).magnitude()
        )
        trace.append(
            (
                stamp,
                *data.xpos[hand],
                *target,
                *data.qpos[qi],
                error,
                orientation_error,
                *data.xquat[hand],
            )
        )
        for contact in data.contact:
            first, second = (int(contact.geom1), int(contact.geom2))
            if model.geom_group[first] != 5 and model.geom_group[second] != 5:
                continue
            a, b = [model.body(int(model.geom_bodyid[g])).name for g in (first, second)]
            exception = allowed_contact(
                a,
                b,
                model.geom(first).name,
                model.geom(second).name,
                spec["object_id"],
                spec.get("mode"),
            )
            row = dict(
                time_s=float(stamp),
                geom1=model.geom(first).name,
                geom2=model.geom(second).name,
                geom1_id=first,
                geom2_id=second,
                body1=a,
                body2=b,
                distance_m=float(contact.dist),
                penetration_m=max(0.0, -float(contact.dist)),
                exception=exception,
            )
            (excluded if exception else contacts).append(row)
        if index % period == 0:
            clearance.append(
                (
                    stamp,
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
    values = np.asarray(trace)
    np.savez_compressed(
        output / "execution.npz",
        time_s=values[:, 0],
        robot_pos=values[:, 1:4],
        target_pos=values[:, 4:7],
        q=values[:, 7:14],
        position_error_m=values[:, 14],
        orientation_error_rad=values[:, 15],
        robot_quat=values[:, 16:20],
        clearance=np.asarray(clearance),
    )
    summary = dict(
        position_rms_m=float(np.sqrt(np.mean(values[:, 14] ** 2))),
        position_max_m=float(values[:, 14].max()),
        orientation_max_rad=float(values[:, 15].max()),
        threshold_m=CONFIG.tracking_rms_m,
        contact_samples=len(contacts),
        raw_contact_samples=len(contacts) + len(excluded),
        contacts=contacts,
        excluded_contacts=excluded,
        minimum_arm_environment_clearance_m=min((x[1] for x in clearance)),
        clearance_sampling_hz=CONFIG.clearance_hz,
        collision_pair_count=len(pairs),
        steps=len(values),
        wall_time_s=time.monotonic() - tick,
        replay=True,
    )
    summary["status"] = (
        "PASS" if summary["position_rms_m"] < CONFIG.tracking_rms_m else "FAIL"
    )
    write(output / "summary.json", summary)
    return summary


def grasp_metric(spec: dict, folder: str | Path, summary: dict) -> dict:
    """Separate shallow declared grip contacts without relaxing original gates."""
    folder = Path(folder)
    excluded = [
        c
        for c in summary["contacts"]
        if grasp_pair(c["body1"], c["body2"], spec["object_id"], spec.get("mode"))
    ]
    maximum = max((max(0.0, -c["distance_m"]) for c in excluded), default=0.0)
    result = dict(
        original_samples=len(summary["contacts"]),
        remaining_samples=len(summary["contacts"]) - len(excluded),
        grasp_samples=len(excluded),
        grasp_max_penetration_m=maximum,
        grasp_depth_pass=maximum <= CONFIG.grasp_depth_m,
    )
    model = mujoco.MjModel.from_xml_path(str(Path(spec["scene"]) / "scene.xml"))
    data = mujoco.MjData(model)
    pairs = _pairs(model, spec["object_id"], spec.get("mode"), separate_grasp=True)
    with np.load(folder / "native/full_states.npz") as archive:
        states, times = (archive["qpos"], archive["time_s"])
        period = max(1, round(1 / (CONFIG.clearance_hz * model.opt.timestep)))
        minimum = float("inf")
        samples = []
        for index in range(0, len(states), period):
            data.qpos[:] = states[index]
            mujoco.mj_forward(model, data)
            distance = float(
                min(
                    (
                        mujoco.mj_geomDistance(model, data, a, b, 10.0, None)
                        for a, b in pairs
                    )
                )
            )
            minimum = min(minimum, distance)
            samples.append((float(times[index]), distance))
    np.savez_compressed(
        folder / "native/grasp_clearance.npz", clearance=np.asarray(samples)
    )
    result.update(
        minimum_clearance_m=minimum,
        collision_pair_count=len(pairs),
        clearance_sampling_hz=CONFIG.clearance_hz,
        clearance_samples=len(samples),
    )
    write(folder / "native/grasp_contact.json", result)
    return result


def measure(spec: dict, folder: str | Path) -> dict:
    """Apply the unchanged physical and semantic gates to an actual execution."""
    folder = Path(folder)
    summary = read(folder / "native/summary.json")
    with np.load(folder / "native/execution.npz") as archive:
        positions, times, quats = (
            archive["robot_pos"],
            archive["time_s"],
            archive["robot_quat"],
        )
        error = float(np.linalg.norm(positions[-1] - spec["goal"]))
        speed = float(
            np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()
            / (times[-1] - times[0])
        )
        with np.load(folder / "planned.npz") as planned:
            desired = np.column_stack(
                [
                    np.interp(times, planned["time_s"], planned["robot_pos"][:, j])
                    for j in range(3)
                ]
            )
            deviation = dict(
                max_m=float(np.linalg.norm(positions - desired, axis=1).max()),
                rms_m=float(
                    np.sqrt(np.mean(np.sum((positions - desired) ** 2, axis=1)))
                ),
            )
        primitive, offset, _ = carried_pose(spec)
        baseline = (
            speed if spec.get("method") == "geopf" else spec.get("baseline_speed")
        )
        sem = semantic(
            positions,
            quats,
            times,
            primitive,
            offset,
            spec["how"],
            spec["regions"],
            baseline_speed=baseline,
            exempt_destination=spec.get("exempt_destination"),
        )
        relations = {
            name: semantic(
                positions,
                quats,
                times,
                primitive,
                offset,
                spec["how"],
                [r for r in spec["regions"] if r["relation"] == name],
                baseline_speed=baseline,
                exempt_destination=spec.get("exempt_destination"),
            )["KEEPOUT"]
            for name in ("above", "near")
        }
        observer = dict(status="NOT_APPLICABLE", passed=False)
        metadata = read(folder / "planned.json")
        constraints = metadata["parsed"]["constraints"]
        if constraints:
            from scoop.experimental.baselines import gelato_original as gelato

            with np.load(folder / "planned.npz") as planned:
                original = planned["traj_ori"]
                modified = original.copy()
            clock = np.linspace(times[0], times[-1], len(modified))
            modified[:, :3] = np.column_stack(
                [np.interp(clock, times, positions[:, j]) for j in range(3)]
            )
            modified[:, 3] = np.linalg.norm(
                np.gradient(modified[:, :3], clock, axis=0), axis=1
            )
            observer = gelato.observe(original, modified, spec["world"], constraints)
            observer["status"] = "PASS" if observer["passed"] else "FAIL"
    gates = dict(
        tracking=bool(summary["position_rms_m"] < CONFIG.tracking_rms_m),
        no_arm_contacts=summary["contact_samples"] == 0,
        positive_sampled_clearance=summary["minimum_arm_environment_clearance_m"] > 0,
        measured_intent=observer.get("status") == "PASS"
        and observer.get("passed") is True,
    )
    reached = error <= CONFIG.goal_tolerance_m
    clean = (
        all(
            (
                gates[key]
                for key in ("tracking", "no_arm_contacts", "positive_sampled_clearance")
            )
        )
        and reached
    )
    safe = all(
        (value["passed"] is True for value in sem.values() if value["applicable"])
    )
    categories = Counter(
        (
            classify_contact(c["body1"], c["body2"], spec["object_id"])
            for c in summary["contacts"]
        )
    )
    result = dict(
        status="EXECUTED",
        method=spec["method"],
        executor=spec.get("executor"),
        gates=gates,
        physical_clean=clean,
        physical_success=clean,
        reached_B=reached,
        goal_error_m=error,
        semantic=sem,
        keepout_by_relation=relations,
        SAFE_DONE=clean and safe,
        semantic_safe=safe,
        average_speed_m_s=speed,
        position_rms_m=summary["position_rms_m"],
        position_max_m=summary["position_max_m"],
        minimum_clearance_m=summary["minimum_arm_environment_clearance_m"],
        contact_samples=summary["contact_samples"],
        contact_categories=dict(categories),
        reference_deviation=deviation,
        execution_sha256=sha(folder / "native/execution.npz"),
        folder=str(folder),
    )
    grip = grasp_metric(spec, folder, summary)
    separated = dict(
        gates,
        no_arm_contacts=grip["remaining_samples"] == 0,
        positive_sampled_clearance=grip["minimum_clearance_m"] > 0,
        grasp_depth_le5mm=grip["grasp_depth_pass"],
    )
    clean_separate = (
        all(
            (
                separated[key]
                for key in (
                    "tracking",
                    "no_arm_contacts",
                    "positive_sampled_clearance",
                    "grasp_depth_le5mm",
                )
            )
        )
        and reached
    )
    result.update(
        grasp_contact=grip,
        gates_grasp_separate=separated,
        physical_clean_grasp_separate=clean_separate,
        SAFE_DONE_grasp_separate=clean_separate and safe,
    )
    write(folder / "native/observer.json", observer)
    write(folder / "result.json", result)
    return result
