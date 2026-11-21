"""Reproduce the frozen GeoPF-to-GELATO path and original full-arm tracker."""

from __future__ import annotations
import copy
from pathlib import Path
import mujoco
import numpy as np
from scoop.core.io import read, write
from scoop.experimental.baselines import gelato_original as gelato
from scoop.experimental.baselines.endpoints import repair as pin_endpoints
from scoop.experimental.baselines.geopf.hand_margin import path as hand_path
from scoop.experimental.baselines.geopf.planner import Params
from scoop.experimental.baselines.initial import resample
from scoop.experimental.baselines.shared_geometry import shared_geometry
from scoop.experimental.baselines.speed_repair import repair as repair_speeds
from scoop.core.config import HAND_RADIUS_M, BASELINE_CONFIG
from scoop.core.paths import REPO
from scoop.tasks.scene.geometry import Primitive
from scoop.tasks.scene.payload import carried_pose
from scoop.execution.scene import robot_indices
from scoop.execution.state import start_pose


def initial_path(
    spec: dict, output: str | Path
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Generate the original 161-point hand-margin path without a legacy cache."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scene = Path(spec["scene"])
    start, quat, joints = start_pose(scene, Path(spec["state"]))
    goal = np.asarray(spec["goal"])
    real = [Primitive.from_record(record) for record in copy.deepcopy(spec["world"])]
    primitive, _, _ = carried_pose(spec)
    inflation = float(np.linalg.norm(primitive.extent / 2))
    obstacles = copy.deepcopy(real)
    for obstacle in obstacles:
        if inflation:
            obstacle.extent += 2 * inflation
            obstacle.record = dict(obstacle.record, extent=obstacle.extent.tolist())
    points, info = hand_path(
        scene,
        start,
        goal,
        obstacles,
        r_hand=HAND_RADIUS_M,
        d_taper=BASELINE_CONFIG.taper_distance_m,
        params=Params(time_limit_s=BASELINE_CONFIG.initial_budget_s),
    )
    np.savez_compressed(output / "raw_route.npz", points=points)
    points = resample(points)
    duration = max(
        BASELINE_CONFIG.minimum_duration_s,
        float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        / BASELINE_CONFIG.reference_speed_m_s,
    )
    clock = np.linspace(0, duration, len(points))
    np.savez_compressed(
        output / "initial.npz",
        robot_pos=points,
        robot_quat=np.tile(quat, (len(points), 1)),
        q=np.tile(joints, (len(points), 1)),
        time_s=clock,
        target_positions=points,
    )
    write(
        output / "route_result.json",
        dict(
            path_info=info,
            initial_duration_s=duration,
            inflation_m=inflation,
            policy="measured hand margin",
            legacy_cache_used=False,
        ),
    )
    return (points, duration, quat, joints)


def reshape_path(
    spec: dict,
    output: str | Path,
    constraints: list[dict],
    *,
    initial: str | Path | None = None,
) -> dict:
    """Apply original fields, speed decoding and endpoint pins to a common initial path."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if initial is None:
        points, duration, quat, joints = initial_path(spec, output)
    else:
        with np.load(initial) as archive:
            points = archive["robot_pos"].copy()
            duration = float(archive["time_s"][-1])
            quat = archive["robot_quat"][0].copy()
            joints = archive["q"][0].copy()
    records = copy.deepcopy(spec["world"])
    real = [Primitive.from_record(record) for record in records]
    start, _, _ = start_pose(Path(spec["scene"]), Path(spec["state"]))
    goal = np.asarray(spec["goal"])
    if constraints and np.linalg.norm(goal - start) > 1e-08:
        prepared = gelato.prepare_trajectory(points, duration=duration)
        with shared_geometry(real):
            original, raw = gelato.reshape(prepared, records, constraints)
        repaired, audit = repair_speeds(original.tolist(), raw.tolist(), constraints)
        modified = np.asarray(repaired)
        times = gelato.time_parameterize(modified)
        modified, times, pins = pin_endpoints(
            modified, times, real, start, goal, "endpoints"
        )
    else:
        speed = gelato.compute_initial_speed(points, duration / (len(points) - 1))
        original = np.c_[points, speed, np.full(len(points), 50.0)]
        raw, modified = (original.copy(), original.copy())
        times = np.linspace(0, duration, len(points))
        audit, pins = (dict(enabled=False), dict(triggered=False))
    np.savez_compressed(output / "raw_gelato.npz", traj_ori=original, traj=raw)
    np.savez_compressed(
        output / "planned.npz",
        traj_ori=original,
        traj=modified,
        robot_pos=modified[:, :3],
        robot_quat=np.tile(quat, (len(modified), 1)),
        q=np.tile(joints, (len(modified), 1)),
        timestamps=times,
        time_s=times,
    )
    metadata = dict(
        parsed=dict(constraints=constraints), speed_audit=audit, endpoint_audit=pins
    )
    write(output / "planned.json", metadata)
    return metadata


def track_path(spec: dict, output: str | Path) -> dict:
    """Convert a Cartesian path to the same locked full-arm reference used originally."""
    from scoop.experimental.baselines.geopf.arm import save
    from scoop.experimental.baselines.geopf.reference_tracking import TrackingParams, track
    from scoop.experimental.baselines.geopf.spheres import generate

    output = Path(output)
    model = mujoco.MjModel.from_xml_path(str(Path(spec["scene"]) / "scene.xml"))
    data = mujoco.MjData(model)
    with np.load(spec["state"]) as archive:
        data.qpos[:] = archive["qpos"]
        data.qvel[:] = archive["qvel"] if "qvel" in archive else 0
    mujoco.mj_forward(model, data)
    initial = data.qpos[robot_indices(model)].copy()
    orientation = data.xquat[model.body("hand").id].copy()
    if spec.get("fixed_orientation") is not None:
        orientation = np.asarray(spec["fixed_orientation"])
    spheres, _, manifest = generate(model, data, "medium")
    with np.load(output / "planned.npz") as archive:
        positions, times = (archive["robot_pos"].copy(), archive["time_s"].copy())
    parameters = read(REPO / "scoop/resources/tracking.json")
    parameters.update(
        method="nullspace",
        task="pose"
        if spec.get("mode") == "carry" or spec["how"].get("max_tilt_deg") is not None
        else "position",
    )
    obstacles = [Primitive.from_record(record) for record in spec["world"]]
    arrays, info = track(
        model,
        data,
        initial,
        positions,
        times,
        spheres,
        obstacles,
        TrackingParams(**parameters),
        orientation,
        final_goal=np.asarray(spec["goal"]),
    )
    save(output / "whole_reference.npz", arrays, info)
    write(
        output / "reference_tracking.json",
        dict(parameters=parameters, sphere_manifest=manifest, result=info),
    )
    return info
