"""DEVELOPMENT / POST-HOC: fit GELATO shape softly in orientation and retime with SCOOP."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scoop.core.io import sha, write
from scoop.experimental.baselines import gelato_original as gelato
from scoop.experimental.baselines.shared_geometry import shared_geometry
from scoop.core.config import CONFIG, HYBRID_CONFIG
from scoop.experimental.hybrid.language import gelato_preferences
from scoop.planners.rrt_connect import StateChecker
from scoop.tasks.scene.geometry import Primitive


def load_reference(path: str | Path) -> dict[str, np.ndarray]:
    """Copy numerical inputs without retaining an open archive or mutable view."""
    with np.load(path) as archive:
        return {key: archive[key].copy() for key in archive.files}


def densify(q: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate every edge at the unchanged planner's maximum joint step."""
    joints, clock = [q[0]], [times[0]]
    for a, b, start, end in zip(q[:-1], q[1:], times[:-1], times[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(b - a)) / CONFIG.edge_step_rad)))
        joints.extend(np.linspace(a, b, count + 1)[1:])
        clock.extend(np.linspace(start, end, count + 1)[1:])
    return np.asarray(joints), np.asarray(clock)


def check_reference(
    spec: dict, arrays: dict[str, np.ndarray], *, checker: StateChecker | None = None
) -> tuple[dict, dict[str, np.ndarray]]:
    """Check dense native states, exact endpoints and hard hand/body/joint speed caps."""
    q, times = np.asarray(arrays["q"]), np.asarray(arrays["time_s"])
    if (
        q.ndim != 2
        or q.shape[1] != 7
        or len(q) < 2
        or times.shape != (len(q),)
        or not np.isfinite(q).all()
        or not np.isfinite(times).all()
        or times[0] != 0
        or np.any(np.diff(times) <= 0)
    ):
        return {"passed": False, "reason": "INVALID_JOINTS_OR_CLOCK"}, {}
    state = checker or StateChecker(spec)
    if not np.array_equal(q[0], state.q0) or not state.goal_ok(q[-1]):
        return {"passed": False, "reason": "START_OR_GOAL_CHANGED"}, {}
    q, times = densify(q, times)
    positions, quats, bodies = [], [], []
    for index, value in enumerate(q):
        if not state.valid(value):
            return {
                "passed": False,
                "reason": "HARD_STATE",
                "first_rejected_dense_index": index,
                "checker": state.report(),
            }, {}
        positions.append(state.data.xpos[state.hand].copy())
        quats.append(state.data.xquat[state.hand].copy())
        bodies.append(state.data.xpos[state.body].copy())
    positions, quats, bodies = (
        np.asarray(positions),
        np.asarray(quats),
        np.asarray(bodies),
    )
    durations = np.diff(times)
    joint_speed = float(np.max(np.abs(np.diff(q, axis=0)) / durations[:, None]))
    hand_speed = float(
        np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1) / durations)
    )
    body_speed = float(
        np.max(np.linalg.norm(np.diff(bodies, axis=0), axis=1) / durations)
    )
    cap = float(spec["baseline_speed"] * spec["how"]["speed_scale"])
    passed = (
        joint_speed <= CONFIG.joint_speed_rad_s + CONFIG.geometric_epsilon
        and (spec["how"]["speed_scale"] >= 1 or max(hand_speed, body_speed) <= cap + CONFIG.geometric_epsilon)
    )
    audit = {
        "passed": bool(passed),
        "reason": "PASS" if passed else "HARD_SPEED",
        "dense_points": len(q),
        "max_joint_step_rad": float(np.max(np.abs(np.diff(q, axis=0)))),
        "max_joint_speed_rad_s": joint_speed,
        "joint_speed_cap_rad_s": CONFIG.joint_speed_rad_s,
        "max_hand_speed_m_s": hand_speed,
        "max_body_speed_m_s": body_speed,
        "hand_body_speed_cap_m_s": cap,
        "segment_speed_cap_applicable": spec["how"]["speed_scale"] < 1,
        "checker": state.report(),
    }
    return audit, {
        "q": q,
        "time_s": times,
        "timestamps": times.copy(),
        "robot_pos": positions,
        "target_positions": positions.copy(),
        "robot_quat": quats,
    }


def propose(
    spec: dict,
    base: dict[str, np.ndarray],
    preferences: list[dict],
    output: Path,
    checker: StateChecker,
) -> dict[str, np.ndarray]:
    """Run unchanged original GELATO on soft records, then bounded pose IK."""
    positions, clock, joints = base["robot_pos"], base["time_s"], base["q"]
    names = [record["obj_name"] for record in spec["world"]]
    soft = gelato_preferences(preferences, names)
    write(
        output / "soft_request.json",
        {
            "preferences": preferences,
            "gelato_records": soft,
            "hard_records_passed_to_gelato": [],
            "experimental": True,
        },
    )
    speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) / np.diff(clock)
    trajectory = np.c_[
        positions, np.r_[speed, speed[-1]], np.full(len(positions), 50.0)
    ]
    records = copy.deepcopy(spec["world"])
    with shared_geometry([Primitive.from_record(record) for record in records]):
        original, modified = gelato.reshape(trajectory, records, soft)
    np.savez_compressed(
        output / "soft_gelato.npz", original=original, modified=modified
    )
    proposal_times = gelato.time_parameterize(modified)
    input_times = gelato.time_parameterize(original)
    def average(rows: np.ndarray, times: np.ndarray) -> float:
        return float(np.linalg.norm(np.diff(rows[:, :3], axis=0), axis=1).sum() / (times[-1] - times[0]))
    input_average, proposed_average = average(original, input_times), average(modified, proposal_times)
    ratio = proposed_average / input_average
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("GELATO must provide a finite positive average-speed ratio")
    write(output / "development_speed_request.json", {
        "ratio": ratio, "gelato_input_average_speed_m_s": input_average,
        "gelato_proposed_average_speed_m_s": proposed_average,
        "clock_policy": "Source clocks are audit inputs only; every mixture uses SCOOP retiming"})
    keep = np.r_[True, np.linalg.norm(np.diff(positions, axis=0), axis=1) > 1e-10]
    kept_indices = np.flatnonzero(keep)
    kept_u = np.linspace(0, 1, len(kept_indices))
    proposal_u = np.linspace(0, 1, len(modified))
    seeds = np.column_stack(
        [np.interp(proposal_u, kept_u, joints[keep, k]) for k in range(7)]
    )
    lo = checker.limits[:, 0] + HYBRID_CONFIG.ik_bound_reserve_rad
    hi = checker.limits[:, 1] - HYBRID_CONFIG.ik_bound_reserve_rad
    solved, audits = [], []
    for index, (row, seed) in enumerate(zip(modified, seeds)):
        _, reference_quat = checker.set(seed)
        orientation = Rotation.from_quat(reference_quat, scalar_first=True)
        if index in (0, len(modified) - 1):
            value = joints[0 if index == 0 else -1].copy()
            solved.append(value)
            point, quat = checker.set(value)
            audits.append({"index": index, "endpoint_locked": True,
                           "position_error_m": float(np.linalg.norm(point - row[:3])),
                           "orientation_error_rad": float(np.linalg.norm((orientation.inv() * Rotation.from_quat(quat, scalar_first=True)).as_rotvec())),
                           "evaluations": 0, "position_tolerance_applicable": False})
            continue

        def residual(value: np.ndarray) -> np.ndarray:
            point, quat = checker.set(value)
            error = (
                orientation.inv() * Rotation.from_quat(quat, scalar_first=True)
            ).as_rotvec()
            return np.r_[point - row[:3], HYBRID_CONFIG.ik_rotation_weight_m * error]

        fit = least_squares(
            residual,
            np.clip(seed, lo + 1e-6, hi - 1e-6),
            bounds=(lo, hi),
            max_nfev=HYBRID_CONFIG.ik_max_evaluations,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        point, quat = checker.set(fit.x)
        distance = float(np.linalg.norm(point - row[:3]))
        rotation_error = float(
            np.linalg.norm(
                (
                    orientation.inv() * Rotation.from_quat(quat, scalar_first=True)
                ).as_rotvec()
            )
        )
        audits.append(
            {
                "index": index,
                "endpoint_locked": False,
                "evaluations": fit.nfev,
                "position_error_m": distance,
                "orientation_error_rad": rotation_error,
            }
        )
        audits[-1]["position_passed"] = distance <= CONFIG.ik_position_tolerance_m
        solved.append(fit.x.copy())
    position_passed = all(item.get("position_passed", True) for item in audits)
    write(output / "soft_ik.json", {"passed": position_passed, "orientation_is_soft": True,
                                     "position_tolerance_m": CONFIG.ik_position_tolerance_m, "waypoints": audits})
    if not position_passed:
        raise ValueError("GELATO position IK failed the unchanged position tolerance")
    solved = np.asarray(solved)
    base_u = np.interp(np.arange(len(joints)), kept_indices, kept_u)
    candidate = {
        "q": np.column_stack(
            [np.interp(base_u, proposal_u, solved[:, k]) for k in range(7)]
        ),
        "time_s": np.interp(base_u, proposal_u, proposal_times),
    }
    candidate["q"][0], candidate["q"][-1] = joints[0], joints[-1]
    np.savez_compressed(output / "soft_joint_proposal.npz", **candidate)
    return candidate



def retime_path(q: np.ndarray, state: StateChecker, speed: float) -> dict[str, np.ndarray]:
    """Use the original SCOOP body/hand reserve, segment floor and joint-cap formula."""
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Retiming requires a finite positive target speed")
    poses = [state.set(value) for value in q]
    positions = np.array([point for point, quat in poses])
    quats = np.array([quat for point, quat in poses])
    body_positions = []
    for value in q:
        state.set(value)
        body_positions.append(state.data.xpos[state.body].copy())
    body_positions = np.asarray(body_positions)
    dt = np.maximum(
        CONFIG.minimum_segment_s,
        np.maximum(
            np.linalg.norm(np.diff(body_positions, axis=0), axis=1)
            / (speed * CONFIG.speed_reserve),
            np.linalg.norm(np.diff(positions, axis=0), axis=1)
            / (speed * CONFIG.speed_reserve),
        ),
    )
    dt = np.maximum(
        dt, np.max(np.abs(np.diff(q, axis=0)), axis=1) / CONFIG.joint_speed_rad_s
    )
    times = np.r_[0.0, np.cumsum(dt)]
    return dict(q=q.copy(), robot_pos=positions, robot_quat=quats, time_s=times,
                timestamps=times.copy(), target_positions=positions.copy())


def adapt(spec: dict, base_reference: str | Path, output: str | Path, preferences: list[dict]) -> dict:
    """Develop a checked shape mixture with an entirely SCOOP-generated reference clock."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    base = load_reference(base_reference)
    state = StateChecker(spec)
    base_check, _ = check_reference(spec, base, checker=state)
    metadata = dict(experimental=True, DEVELOPMENT=True, POST_HOC=True, diagnostic="H-D2",
                    registered_conclusions=False, preferences=preferences,
                    base_reference_sha256=sha(base_reference), base_check=base_check,
                    alpha=None, attempts=[], proposal_error=None)
    if not base_check["passed"]:
        metadata.update(status="BASE_PATH_UNSAFE")
        write(output / "hybrid.json", metadata)
        return metadata
    candidate, ratio = None, 1.0
    if preferences:
        try:
            candidate = propose(spec, base, preferences, output, state)
        except Exception as error:
            metadata["proposal_error"] = f"{type(error).__name__}: {error}"
        from scoop.core.io import read
        if (output / "development_speed_request.json").is_file():
            ratio = read(output / "development_speed_request.json")["ratio"]
    configured_base = float(spec["baseline_speed"] * spec["how"].get("speed_scale", 1.0))
    requested = configured_base * ratio
    effective = min(requested, configured_base) if spec["how"]["speed_scale"] < 1 else requested
    metadata.update(gelato_average_speed_ratio=ratio, configured_scoop_base_speed_m_s=configured_base,
                    requested_target_speed_m_s=requested, effective_target_speed_m_s=effective,
                    clock_policy="SCOOP retimer for every alpha; GELATO clocks never selected")
    chosen = None
    for alpha in HYBRID_CONFIG.alphas:
        if alpha > 0 and candidate is None:
            metadata["attempts"].append(dict(alpha=alpha, passed=False, reason="INVALID_SOFT_PROPOSAL"))
            continue
        q = base["q"].copy() if alpha == 0 else (1-alpha)*base["q"] + alpha*candidate["q"]
        q[0], q[-1] = base["q"][0], base["q"][-1]
        q, _ = densify(q, np.arange(len(q), dtype=float))
        retimed = retime_path(q, state, effective)
        audit, dense = check_reference(spec, retimed, checker=state)
        metadata["attempts"].append(dict(alpha=alpha, **audit))
        if audit["passed"]:
            chosen = retimed
            metadata["alpha"] = alpha
            break
    if chosen is None:
        metadata.update(status="NO_SAFE_MIXTURE")
        write(output / "hybrid.json", metadata)
        return metadata
    np.savez_compressed(output / "whole_reference.npz", **chosen)
    speed = np.linalg.norm(np.diff(chosen["robot_pos"], axis=0), axis=1) / np.diff(chosen["time_s"])
    trajectory = np.c_[chosen["robot_pos"], np.r_[speed, 0.0], np.full(len(chosen["q"]), 50.0)]
    np.savez_compressed(output / "planned.npz", **chosen, traj_ori=trajectory, traj=trajectory)
    write(output / "planned.json", dict(parsed=dict(constraints=[]), source="DEVELOPMENT POST-HOC shape and SCOOP clock", soft_preferences=preferences, alpha=metadata["alpha"]))
    metadata.update(status="PLANNED", selected_reference_sha256=sha(output / "whole_reference.npz"))
    write(output / "hybrid.json", metadata)
    write(output / "plan_result.json", dict(plan_status="PLANNED", measurement_only=False,
                                          source_sha256=sha(__file__), planned_sha256=sha(output / "planned.npz")))
    return metadata
