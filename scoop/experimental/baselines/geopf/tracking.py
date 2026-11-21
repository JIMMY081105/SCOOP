"""Reference tracking: slower reference generation and convergence after its clock."""

from __future__ import annotations
from typing import Any
from dataclasses import asdict, replace
import time
import numpy as np
from . import arm as wb

IMPLEMENTATION_VERSION = "frozen-native-reference-v1"
from scoop.core.config import TrackingBaseParams as TrackingParams


def track(
    model: Any,
    data: Any,
    q0: Any,
    positions: Any,
    times: Any,
    spheres: Any,
    obstacles: Any,
    params: Any = None,
    orientation: Any = None,
    reference_feedforward: Any = True,
    final_goal: Any = None,
) -> Any:
    """Track using the frozen runtime contract."""
    p = (
        replace(params)
        if isinstance(params, TrackingParams)
        else TrackingParams(**asdict(params or wb.ArmParams()))
    )
    positions, times = (np.asarray(positions, float), np.asarray(times, float))
    if (
        positions.shape != (len(times), 3)
        or len(times) < 2
        or times[0] != 0
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("invalid reference")
    goal = np.asarray(final_goal if final_goal is not None else positions[-1], float)
    constant = bool(np.max(np.linalg.norm(positions - positions[0], axis=1)) < 1e-14)
    if constant and p.tracking_task_source != "point_route_v2":
        arrays, info = wb.plan(
            model, data, q0, goal, spheres, obstacles, p, orientation
        )
        arrays["fk_robot_pos"] = arrays["robot_pos"].copy()
        arrays["reference_positions"] = positions.copy()
        arrays["reference_times"] = times.copy()
        desired = np.repeat(positions[:1], len(arrays["q"]), axis=0)
        arrays["point_reference_on_clock"] = desired
        errors = np.linalg.norm(arrays["robot_pos"] - desired, axis=1)
        info.update(
            constant_reference=True,
            complete=info["reached"],
            tracking_implementation_version=IMPLEMENTATION_VERSION,
            reference_max_deviation_m=float(errors.max()),
            reference_rms_m=float(np.sqrt(np.mean(errors**2))),
            reference_policy="constant reference uses identical ordinary planning; planned hand is q FK",
        )
        return (arrays, info)
    control = wb.Controller(model, data, q0, spheres, obstacles, p, orientation)
    clock = [0.0]
    states = [control.snapshot()]
    virtual = [control.virtual.copy()]
    dt = p.dt
    end = float(times[-1])
    tick = time.perf_counter()
    status = "MAX_STEPS"
    after_steps = stuck_count = noise_attempts = 0

    def point(t: Any) -> Any:
        """Point using the frozen runtime contract."""
        return np.array([np.interp(t, times, positions[:, j]) for j in range(3)])

    for index in range(p.max_steps):
        previous = clock[-1]
        t = min(previous + dt, end) if previous < end - 1e-10 else previous + dt
        step_dt = t - previous
        control.p.dt = step_dt
        after = previous >= end - 1e-10
        target = goal if after else point(t)
        feedforward = (
            ((point(t) - point(previous)) / step_dt if not after else np.zeros(3))
            if reference_feedforward
            else None
        )
        states.append(control.step(target, feedforward))
        virtual.append(control.virtual.copy())
        clock.append(t)
        if t >= end - 1e-10:
            if not p.settle_after_reference:
                status = "REFERENCE_FINISHED"
                break
            if np.linalg.norm(states[-1][1] - goal) <= 0.01:
                status = "REACHED_AFTER_REFERENCE"
                break
        if after:
            after_steps += 1
            if after_steps % p.stuck_window == 0 and wb.stuck_by_goal_progress(
                [s[1] for s in states[-p.stuck_window - 1 :]], goal, p.stuck_window
            ):
                stuck_count += 1
                if (
                    p.allow_internal_fallbacks
                    and p.allow_noise
                    and (noise_attempts < 5)
                ):
                    noise_attempts += 1
                    control.noise = control.rng.normal(0, 0.05, 7)
                    control.events.append(
                        dict(
                            problem="post_reference_stuck_2000_steps_lt_1mm",
                            choice="seeded_nullspace_noise",
                            attempt=noise_attempts,
                            seed=p.seed,
                            step=index,
                        )
                    )
                else:
                    status = "STUCK_AFTER_REFERENCE"
                    break
        if index % 100 == 0 and time.perf_counter() - tick > p.time_limit_s:
            status = "TIME_LIMIT"
            break
        if index % 1000 == 999:
            print(
                f"Reference tracking step={index + 1} simulated={t:.3f}s reference_end={end:.3f}s goal_error={np.linalg.norm(states[-1][1] - goal):.6f}m elapsed={time.perf_counter() - tick:.2f}s",
                flush=True,
            )
    control.p.dt = dt
    q, pos, quat, distance = map(np.array, zip(*states))
    clock = np.asarray(clock)
    desired = np.column_stack(
        [np.interp(clock, times, positions[:, j]) for j in range(3)]
    )
    drift = np.linalg.norm(pos - desired, axis=1)
    prefix = clock <= end + 1e-09
    initial = [
        dict(
            index=i,
            body=s.body,
            segment=s.segment,
            role=s.role,
            signed_distance_m=float(distance[0, i]),
            force_signed_distance_m=float(distance[0, i] - p.margin),
        )
        for i, s in enumerate(spheres)
    ]
    arrays = dict(
        q=q,
        robot_pos=pos,
        robot_quat=quat,
        target_positions=pos.copy(),
        time_s=clock,
        fk_robot_pos=pos.copy(),
        point_reference_on_clock=desired,
        reference_positions=positions.copy(),
        reference_times=times.copy(),
        sphere_min_distance=distance.astype(np.float32),
        virtual_pos=np.array(virtual),
        sphere_body=np.array([s.body for s in spheres]),
        sphere_segment=np.array([s.segment for s in spheres]),
        sphere_radius=control.radii,
        joint_velocity_scales=np.array(control.velocity_scales, dtype=np.float32),
        task_commands=np.array(control.task_commands, dtype=np.float32),
    )
    info = dict(
        implementation_version=IMPLEMENTATION_VERSION,
        tracking_implementation_version=IMPLEMENTATION_VERSION,
        status=status,
        complete=bool(clock[-1] >= end - 1e-09),
        reached=bool(np.linalg.norm(pos[-1] - goal) <= 0.01),
        goal_error_m=float(np.linalg.norm(pos[-1] - goal)),
        terminal_goal=goal.tolist(),
        steps=len(q) - 1,
        elapsed_s=time.perf_counter() - tick,
        reference_duration_s=end,
        planned_duration_s=float(clock[-1]),
        settle_sim_s=max(0.0, float(clock[-1] - end)),
        stuck_count=stuck_count,
        params=asdict(p),
        path_length_m=float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()),
        fallbacks=control.events,
        joint_limit_hits=control.limit_hits,
        initial_limit_clipped=control.initial_limit_clipped,
        initial_fk_reference_error_m=float(np.linalg.norm(pos[0] - positions[0])),
        reference_max_deviation_m=float(drift.max()),
        reference_rms_m=float(np.sqrt(np.mean(drift[prefix] ** 2))),
        reference_rms_with_settling_m=float(np.sqrt(np.mean(drift**2))),
        reference_policy="robot_pos is planned q FK for unchanged1cm execution gate; input reference and deviation stored separately; explicit reference times retained",
        reference_feedforward=reference_feedforward,
        reference_speed_ratio_scope="used when caller generates a point or lift reference; explicit GELATO timestamps retained",
        initial_sphere_signed_distances=initial,
        initial_penetrating_spheres=[s for s in initial if s["signed_distance_m"] <= 0],
        initial_force_penetrating_spheres=[
            s for s in initial if s["force_signed_distance_m"] <= 0
        ],
        first300_diagnostics=control.diagnostics,
        numerical_guard_counts=dict(
            **control.field.guard_counts,
            acceleration_capped=control.acceleration_capped,
            virtual_leash=control.virtual_leash_count,
        ),
        force_backend_runtime=dict(
            module=control.field.f.__name__,
            details=control.field.f.backend_info()
            if hasattr(control.field.f, "backend_info")
            else None,
        ),
        task_velocity_max_m_s=float(
            np.linalg.norm(arrays["task_commands"][:, :3], axis=1).max()
        ),
        task_angular_velocity_max_rad_s=float(
            np.linalg.norm(arrays["task_commands"][:, 3:], axis=1).max()
        ),
    )
    return (arrays, info)
