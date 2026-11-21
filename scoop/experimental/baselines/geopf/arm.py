"""Whole-arm GeoPF in a private MuJoCo kinematic state.

The virtual hand follows the point integrator. Damped differential kinematics
tracks that point; arm sphere forces enter either its nullspace or the sum.
No post-planning inverse kinematics is applied to the resulting q sequence.
"""

from __future__ import annotations
from typing import Any
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from . import forces
from .spheres import centers_world, open_fingers

IMPLEMENTATION_VERSION = "frozen-native-reference-v1"


def norm_limit(vector: Any, maximum: Any) -> Any:
    """Norm limit using the frozen runtime contract."""
    length = float(np.linalg.norm(vector))
    return vector * (maximum / length) if length > maximum else vector.copy()


def prioritized_joint_velocity(task: Any, secondary: Any, limits: Any) -> Any:
    """Two uniform scales: task first, then only remaining absolute reserve."""
    ratios = np.divide(
        limits, np.abs(task), out=np.full_like(task, np.inf), where=np.abs(task) > 1e-15
    )
    task_scale = float(min(1.0, np.min(ratios)))
    task = task * task_scale
    reserve = np.maximum(limits - np.abs(task), 0.0)
    ratios = np.divide(
        reserve,
        np.abs(secondary),
        out=np.full_like(secondary, np.inf),
        where=np.abs(secondary) > 1e-15,
    )
    secondary_scale = float(min(1.0, np.min(ratios)))
    return (task + secondary * secondary_scale, task_scale, secondary_scale)


def stuck_by_goal_progress(positions: Any, goal: Any, window: Any = 2000) -> Any:
    """Circling or moving away also lacks forward progress toward B."""
    if len(positions) < window + 1:
        return False
    progress = np.linalg.norm(
        np.asarray(positions[-window - 1]) - goal
    ) - np.linalg.norm(np.asarray(positions[-1]) - goal)
    return bool(progress < 0.001)


from scoop.core.config import ArmParams


class ForceField:
    def __init__(self, obstacles: Any, params: Any, radii: Any) -> Any:
        """Init using the frozen runtime contract."""
        self.obstacles, self.params = (obstacles, params)
        self.rng = np.random.default_rng(params.seed)
        self.guard_counts = dict(penetration_outward=0, sphere_force_capped=0)
        if params.fast:
            if params.force_backend == "numpy_exact_ambiguity":
                from . import compatible_forces

                self.f = compatible_forces
            elif params.force_backend == "legacy_compiled":
                from . import compiled_forces

                self.f = compiled_forces
            else:
                raise ValueError("unknown explicit force backend")
        else:
            self.f = forces
        self.prepared = {}
        for radius in sorted(set((float(r) for r in radii))):
            rows = []
            for obs in obstacles:
                margin = radius + params.margin
                vertices = (
                    obs.vertices(margin) if obs.kind in ("cube", "plane") else None
                )
                endpoints = (
                    obs.axis_endpoints(margin) if obs.kind == "cylinder" else None
                )
                if vertices is not None:
                    lo, hi = (vertices.min(axis=0), vertices.max(axis=0))
                    if obs.kind == "plane":
                        lo = lo - margin
                        hi = hi + margin
                else:
                    lo = hi = None
                rows.append((obs, vertices, endpoints, lo, hi))
            self.prepared[radius] = rows

    def force(
        self, p: Any, v: Any, goal: Any, radius: Any, legacy_point: Any = False
    ) -> Any:
        """Force using the frozen runtime contract."""
        total = np.zeros(3)
        f, k = (self.f, self.params.obstacle_gain)
        margin = float(radius) + self.params.margin
        for obs, vertices, endpoints, lo, hi in self.prepared[float(radius)]:
            if (
                lo is not None
                and np.linalg.norm(np.maximum(np.maximum(lo - p, p - hi), 0))
                >= 0.100000001
            ):
                continue
            if self.params.penetration_outward and (not legacy_point) and (k != 0):
                if obs.distance(p) <= margin:
                    from .guards import penetration_force

                    push, _ = penetration_force(
                        obs,
                        p,
                        float(radius),
                        self.params.margin,
                        self.params.force_cap_attr_multiple * self.params.k_attr,
                    )
                    total += push
                    self.guard_counts["penetration_outward"] += 1
                    continue
            if obs.kind == "cube":
                total += f.cubic_force(vertices, p, v, goal, k)
            elif obs.kind == "plane":
                n = obs.rotation[:, 2]
                shifted = (
                    vertices
                    if legacy_point
                    else vertices
                    + n * (margin * (1 if np.dot(p - obs.center, n) >= 0 else -1))
                )
                total += f.plane_force(shifted, p, v, goal, k)
            elif obs.kind == "cylinder":
                total += f.cylinder_force(
                    *endpoints, obs.radius + margin, p, v, goal, k
                )
            elif obs.kind == "sphere":
                total += f.sphere_force(
                    obs.center, obs.radius + margin, p, v, goal, k, self.rng
                )
            elif obs.kind == "mesh":
                delta = p - obs.closest_point(p)
                delta = forces.unit(delta) * max(np.linalg.norm(delta) - margin, 1e-14)
                total += f.perpendicular_force(delta, p, v, goal, k, 0.1)
            elif obs.kind == "line":
                delta = forces.line_dist_obs(*obs.endpoints, p)
                delta = forces.unit(delta) * max(np.linalg.norm(delta) - margin, 1e-14)
                total += f.perpendicular_force(delta, p, v, goal, k, 0.05)
            else:
                raise ValueError(obs.kind)
        if self.params.safety_force_caps and (not legacy_point):
            from .guards import cap_norm

            maximum = self.params.force_cap_attr_multiple * self.params.k_attr
            self.guard_counts["sphere_force_capped"] += int(
                np.linalg.norm(total) > maximum
            )
            total = cap_norm(total, maximum)
        return total

    def distances(self, centers: Any, radii: Any) -> Any:
        """Distances using the frozen runtime contract."""
        result = np.full(len(centers), np.inf)
        for obs in self.obstacles:
            if obs.kind == "mesh":
                distance = np.array([obs.distance(p) for p in centers])
            else:
                local = (centers - obs.center) @ obs.rotation
                h = obs.extent / 2
                if obs.kind == "sphere":
                    distance = np.linalg.norm(local, axis=1) - obs.radius
                elif obs.kind == "cylinder":
                    d = np.column_stack(
                        [
                            np.linalg.norm(np.delete(local, obs.axis, axis=1), axis=1)
                            - obs.radius,
                            np.abs(local[:, obs.axis]) - h[obs.axis],
                        ]
                    )
                    distance = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(
                        np.max(d, axis=1), 0
                    )
                elif obs.kind in ("cube", "plane"):
                    h = h.copy()
                    if obs.kind == "plane":
                        h[2] = 0
                    d = np.abs(local) - h
                    distance = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(
                        np.max(d, axis=1), 0
                    )
                else:
                    distance = np.array([obs.distance(p) for p in centers])
            result = np.minimum(result, distance - radii)
        return result


class Controller:
    def __init__(
        self,
        model: Any,
        data: Any,
        q0: Any,
        spheres: Any,
        obstacles: Any,
        params: Any = None,
        orientation: Any = None,
    ) -> Any:
        """Init using the frozen runtime contract."""
        self.model = model
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = data.qpos
        self.p = params or ArmParams()
        if self.p.method not in ("nullspace", "sum") or self.p.task not in (
            "position",
            "pose",
        ):
            raise ValueError("unknown arm method/task")
        self.ids = [model.joint(f"joint{i}").id for i in range(1, 8)]
        self.qi = np.array([model.jnt_qposadr[i] for i in self.ids])
        self.vi = np.array([model.jnt_dofadr[i] for i in self.ids])
        self.limits = model.jnt_range[self.ids].copy()
        self.lower = self.limits[:, 0] + self.p.joint_margin
        self.upper = self.limits[:, 1] - self.p.joint_margin
        self.q = np.clip(np.asarray(q0, float), self.lower, self.upper)
        self.initial_limit_clipped = bool(np.any(self.q != q0))
        self.data.qpos[self.qi] = self.q
        open_fingers(model, self.data)
        self.body = model.body("hand").id
        self.orientation = np.array(
            orientation if orientation is not None else self.data.xquat[self.body],
            float,
        )
        self.spheres = list(spheres)
        self.bodies = np.array([model.body(s.body).id for s in spheres])
        self.arm = np.array([s.role == "arm" for s in spheres])
        self.eef = ~self.arm
        self.radii = np.array(
            [
                s.radius if s.role == "arm" else s.radius * self.p.eef_radius_scale
                for s in spheres
            ]
        )
        self.point_limit = self.p.point_eef or self.p.eef_radius_scale == 0
        self.field = ForceField(obstacles, self.p, [*self.radii, 0.0])
        self.velocity = np.zeros(3)
        self.qdot = np.zeros(7)
        self.virtual = self.data.xpos[self.body].copy()
        self.previous_error = 1111.0
        self.jp = np.zeros((3, model.nv))
        self.jr = np.zeros((3, model.nv))
        self.arm_force = np.zeros(7)
        self.step_index = 0
        self.damping = self.p.damping
        self.limit_gain = self.p.limit_gain
        self.events = []
        self.velocity_scales = [(1.0, 1.0)]
        self.task_commands = [np.zeros(6)]
        self.diagnostics = []
        self.last_eef_forces = []
        self.last_arm_force_norms = []
        self.acceleration_capped = 0
        self.virtual_leash_count = 0
        self.limit_hits = 0
        self.noise = np.zeros(7)
        self.rng = np.random.default_rng(self.p.seed)
        self.velocity_limits = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])

    def jacobian(self, body: Any, point: Any) -> Any:
        """Jacobian using the frozen runtime contract."""
        mujoco.mj_jac(
            self.model, self.data, self.jp, self.jr, np.asarray(point, float), int(body)
        )
        return (self.jp[:, self.vi].copy(), self.jr[:, self.vi].copy())

    def snapshot(self) -> Any:
        """Snapshot using the frozen runtime contract."""
        centers = centers_world(self.model, self.data, self.spheres)
        return (
            self.q.copy(),
            self.data.xpos[self.body].copy(),
            self.data.xquat[self.body].copy(),
            self.field.distances(centers, self.radii),
        )

    def step(self, goal: Any, reference_velocity: Any = None) -> Any:
        """Step using the frozen runtime contract."""
        p = self.p
        goal = np.asarray(goal, float)
        centers = centers_world(self.model, self.data, self.spheres)
        hand = self.data.xpos[self.body].copy()
        jp, jr = self.jacobian(self.body, hand)
        acceleration = forces.attr_force(goal, self.virtual, p.k_attr)
        acceleration += forces.boundary_force(
            np.zeros(3), 2.0, self.virtual, self.velocity, goal, 0.1, self.field.rng
        )
        self.last_eef_forces = []
        direct_v2 = (
            reference_velocity is not None
            and p.tracking_task_source == "point_route_v2"
        )
        external_route = reference_velocity is not None and p.tracking_task_source in (
            "point_route",
            "point_route_v2",
        )
        if external_route:
            acceleration = np.zeros(3)
        elif self.point_limit:
            force = self.field.force(
                self.virtual, self.velocity, goal, 0.0, legacy_point=True
            )
            self.last_eef_forces.append(force)
            acceleration += force
        else:
            for i in np.flatnonzero(self.eef):
                j, _ = self.jacobian(self.bodies[i], centers[i])
                force = self.field.force(centers[i], j @ self.qdot, goal, self.radii[i])
                self.last_eef_forces.append(force)
                acceleration += force / max(1, int(self.eef.sum()))
        if p.safety_force_caps:
            maximum = p.force_cap_attr_multiple * p.k_attr
            self.acceleration_capped += int(np.linalg.norm(acceleration) > maximum)
            acceleration = norm_limit(acceleration, maximum)
        self.velocity += acceleration * p.dt
        speed = np.linalg.norm(self.velocity)
        if speed > p.v_max:
            self.velocity *= p.v_max / speed
        if self.previous_error < 0.1:
            self.velocity *= 10 * self.previous_error
        next_virtual = (
            self.virtual + 0.5 * acceleration * p.dt**2 + self.velocity * p.dt
        )
        if reference_velocity is not None:
            next_virtual += np.asarray(reference_velocity) * p.dt
        if external_route:
            next_virtual = goal.copy()
        if p.virtual_leash_m > 0:
            self.virtual_leash_count += int(
                np.linalg.norm(next_virtual - hand) > p.virtual_leash_m
            )
            next_virtual = hand + norm_limit(next_virtual - hand, p.virtual_leash_m)
        v = (next_virtual - hand) / p.dt
        if direct_v2:
            v = np.asarray(reference_velocity) + getattr(
                p, "tracking_gain_per_s", 5.0
            ) * (goal - hand)
        v = norm_limit(v, p.v_max_task)
        if p.task == "pose":
            orientation_error = (
                Rotation.from_quat(self.orientation, scalar_first=True)
                * Rotation.from_quat(
                    self.data.xquat[self.body], scalar_first=True
                ).inv()
            ).as_rotvec()
            jac = np.vstack([jp, jr])
            omega = norm_limit(orientation_error / p.dt, p.omega_max_task)
            task_velocity = np.r_[v, omega]
        else:
            jac, task_velocity = (jp, v)
        pinv = jac.T @ np.linalg.solve(
            jac @ jac.T + self.damping**2 * np.eye(len(jac)), np.eye(len(jac))
        )
        null = np.eye(7) - pinv @ jac
        if self.step_index % p.force_stride == 0:
            self.arm_force = np.zeros(7)
            self.last_arm_force_norms = []
            if p.arm_enabled or direct_v2:
                active = (self.arm if p.arm_enabled else np.zeros_like(self.arm)) | (
                    self.eef if direct_v2 else False
                )
                for i in np.flatnonzero(active):
                    j, _ = self.jacobian(self.bodies[i], centers[i])
                    force = self.field.force(
                        centers[i], j @ self.qdot, goal, self.radii[i]
                    )
                    self.last_arm_force_norms.append(float(np.linalg.norm(force)))
                    self.arm_force += j.T @ force
                    if direct_v2 and self.eef[i]:
                        self.last_eef_forces.append(force)
        away = self.limit_gain * (
            1 / np.maximum(self.q - self.lower, 0.01) ** 2
            - 1 / np.maximum(self.upper - self.q, 0.01) ** 2
        )
        away = np.clip(away, -0.2, 0.2)
        secondary = p.alpha * self.arm_force
        task_part = pinv @ task_velocity
        secondary_part = (
            null @ secondary if p.method == "nullspace" else secondary
        ) + null @ (away + self.noise)
        if p.velocity_policy == "priority":
            qdot, task_scale, secondary_scale = prioritized_joint_velocity(
                task_part, secondary_part, self.velocity_limits
            )
        elif p.velocity_policy == "component_clip":
            qdot = np.clip(
                task_part + secondary_part, -self.velocity_limits, self.velocity_limits
            )
            task_scale = secondary_scale = None
        else:
            raise ValueError("unknown joint velocity policy")
        if not np.isfinite(qdot).all() or np.max(np.abs(qdot)) > 1000000.0:
            if p.allow_internal_fallbacks and self.damping < 0.1:
                self.damping = 0.05 if self.damping < 0.05 else 0.1
                self.events.append(
                    dict(
                        problem="nonfinite_or_huge_dls",
                        choice="increase_damping",
                        value=self.damping,
                        step=self.step_index,
                    )
                )
                return self.step(goal, reference_velocity)
            raise FloatingPointError(
                "DLS failed after lambda .05, .1; position required"
                if p.allow_internal_fallbacks
                else "DLS nonfinite/huge; strict mode disallows damping/task fallback"
            )
        proposal = self.q + qdot * p.dt
        clipped = np.clip(proposal, self.lower, self.upper)
        if np.any(clipped != proposal):
            self.limit_hits += 1
            if p.allow_internal_fallbacks and self.limit_gain == p.limit_gain:
                self.limit_gain *= 5
                self.events.append(
                    dict(
                        problem="joint_limit",
                        choice="stronger_limit_gradient",
                        step=self.step_index,
                    )
                )
        self.qdot = (clipped - self.q) / p.dt
        self.q = clipped
        self.data.qpos[self.qi] = self.q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        self.virtual = next_virtual
        if p.virtual_leash_m > 0:
            current_hand = self.data.xpos[self.body]
            self.virtual = current_hand + norm_limit(
                self.virtual - current_hand, p.virtual_leash_m
            )
        self.previous_error = float(np.linalg.norm(goal - self.virtual))
        self.step_index += 1
        self.velocity_scales.append((task_scale, secondary_scale))
        self.task_commands.append(
            np.r_[v, task_velocity[3:] if p.task == "pose" else np.zeros(3)]
        )
        if self.step_index <= 300 and self.step_index % 10 == 0:
            distances = self.field.distances(centers, self.radii)
            self.diagnostics.append(
                dict(
                    step=self.step_index,
                    virtual_goal_distance_m=float(np.linalg.norm(self.virtual - goal)),
                    hand_goal_distance_m=float(
                        np.linalg.norm(self.data.xpos[self.body] - goal)
                    ),
                    eef_force_norms=[
                        float(np.linalg.norm(f)) for f in self.last_eef_forces
                    ],
                    eef_signed_distances_m=distances[self.eef].tolist(),
                    arm_force_norms=self.last_arm_force_norms.copy(),
                    eef_force_signed_distances_m=(
                        distances[self.eef] - p.margin
                    ).tolist(),
                    acceleration_norm=float(np.linalg.norm(acceleration)),
                )
            )
        return self.snapshot()


def plan(
    model: Any,
    data: Any,
    q0: Any,
    goal: Any,
    spheres: Any,
    obstacles: Any,
    params: Any = None,
    orientation: Any = None,
    reference: Any = None,
) -> Any:
    """Return q, FK and diagnostics. A reference is (times, positions)."""
    if reference is not None:
        from .tracking import track

        return track(
            model,
            data,
            q0,
            reference[1],
            reference[0],
            spheres,
            obstacles,
            params,
            orientation,
            final_goal=goal,
        )
    params = params or ArmParams()
    tick = time.perf_counter()
    control = Controller(model, data, q0, spheres, obstacles, params, orientation)
    snapshots = [control.snapshot()]
    initial_spheres = [
        dict(
            index=i,
            body=s.body,
            segment=s.segment,
            role=s.role,
            radius=float(control.radii[i]),
            signed_distance_m=float(snapshots[0][3][i]),
            force_signed_distance_m=float(snapshots[0][3][i] - params.margin),
        )
        for i, s in enumerate(spheres)
    ]
    virtual = [control.virtual.copy()]
    goal = np.asarray(goal, float)
    status = "MAX_STEPS"
    noise_attempts = 0
    stuck_count = 0
    reference_times = reference_positions = None
    if reference is not None:
        reference_times, reference_positions = (np.asarray(a, float) for a in reference)
        if (
            reference_positions.shape != (len(reference_times), 3)
            or np.any(np.diff(reference_times) <= 0)
            or reference_times[0] != 0
        ):
            raise ValueError("invalid moving reference")
        constant = bool(
            np.max(np.linalg.norm(reference_positions - reference_positions[0], axis=1))
            < 1e-14
        )
    else:
        constant = False
    for step in range(params.max_steps):
        t = (step + 1) * params.dt
        target = goal
        feedforward = None
        if reference is not None:
            target = np.array(
                [
                    np.interp(t, reference_times, reference_positions[:, j])
                    for j in range(3)
                ]
            )
            if not constant:
                prev = np.array(
                    [
                        np.interp(
                            max(0, t - params.dt),
                            reference_times,
                            reference_positions[:, j],
                        )
                        for j in range(3)
                    ]
                )
                feedforward = (target - prev) / params.dt
        if np.linalg.norm(target - snapshots[-1][1]) <= 0.01 and (
            reference is None or constant
        ):
            status = "REACHED"
            break
        snapshots.append(control.step(target, feedforward))
        virtual.append(control.virtual.copy())
        if (
            reference is not None
            and (not constant)
            and (t >= reference_times[-1] - 1e-10)
        ):
            status = "REFERENCE_FINISHED"
            break
        if (
            len(snapshots) > params.stuck_window
            and step % params.stuck_window == params.stuck_window - 1
        ):
            if stuck_by_goal_progress(
                [s[1] for s in snapshots[-params.stuck_window - 1 :]],
                goal,
                params.stuck_window,
            ):
                stuck_count += 1
                if (
                    params.allow_internal_fallbacks
                    and params.allow_noise
                    and (noise_attempts < 5)
                ):
                    noise_attempts += 1
                    control.noise = control.rng.normal(0, 0.05, 7)
                    control.events.append(
                        dict(
                            problem="stuck_2000_steps_lt_1mm",
                            choice="seeded_nullspace_noise",
                            attempt=noise_attempts,
                            seed=params.seed,
                            step=step,
                        )
                    )
                else:
                    status = "STUCK"
                    break
        if step % 100 == 0 and time.perf_counter() - tick > params.time_limit_s:
            status = "TIME_LIMIT"
            break
        if step % 1000 == 999:
            print(
                f"arm step={step + 1} elapsed={time.perf_counter() - tick:.2f}s goal_error={np.linalg.norm(snapshots[-1][1] - goal):.6f}m virtual_error={np.linalg.norm(control.virtual - goal):.6f}m limit_hits={control.limit_hits}",
                flush=True,
            )
    q, pos, quat, dist = map(np.array, zip(*snapshots))
    info = dict(
        implementation_version=IMPLEMENTATION_VERSION,
        status=status,
        reached=bool(np.linalg.norm(pos[-1] - goal) <= 0.01),
        goal_error_m=float(np.linalg.norm(pos[-1] - goal)),
        steps=len(q) - 1,
        elapsed_s=time.perf_counter() - tick,
        path_length_m=float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()),
        stuck_count=stuck_count,
        joint_limit_hits=control.limit_hits,
        initial_limit_clipped=control.initial_limit_clipped,
        fallbacks=control.events,
        params=asdict(params),
        density_spheres=len(spheres),
        force_backend_runtime=dict(
            module=control.field.f.__name__,
            details=control.field.f.backend_info()
            if hasattr(control.field.f, "backend_info")
            else None,
        ),
        initial_sphere_signed_distances=initial_spheres,
        initial_penetrating_spheres=[
            s for s in initial_spheres if s["signed_distance_m"] <= 0
        ],
        initial_force_penetrating_spheres=[
            s for s in initial_spheres if s["force_signed_distance_m"] <= 0
        ],
        first300_diagnostics=control.diagnostics,
        numerical_guard_counts=dict(
            **control.field.guard_counts,
            acceleration_capped=control.acceleration_capped,
            virtual_leash=control.virtual_leash_count,
        ),
        S2_guard_policy="sphere forces and total virtual acceleration norm<=10*k_attr; overlap responds along outward nearest-surface normal; virtual point within0.05m of hand by default",
        diagnostic_sampling="sphere force/distance before integration; hand and virtual distance after integration, every10steps through300",
        orientation_max_rad=float(
            np.max(
                (
                    Rotation.from_quat(control.orientation, scalar_first=True)
                    * Rotation.from_quat(quat, scalar_first=True).inv()
                ).magnitude()
            )
        ),
        task_velocity_max_m_s=float(
            np.linalg.norm(np.array(control.task_commands)[:, :3], axis=1).max()
        ),
        task_angular_velocity_max_rad_s=float(
            np.linalg.norm(np.array(control.task_commands)[:, 3:], axis=1).max()
        ),
        velocity_policy="uniform task scaling first, uniform secondary scaling within remaining joint reserve",
        point_limit_policy="eef_radius_scale=0 coalesces both end-effector centers at virtual hand",
        distance_policy="minimum signed primitive/mesh distance minus sphere radius; margin excluded from diagnostics",
    )
    arrays = dict(
        q=q,
        robot_pos=pos,
        robot_quat=quat,
        target_positions=pos.copy(),
        time_s=np.arange(len(q)) * params.dt,
        sphere_min_distance=dist.astype(np.float32),
        virtual_pos=np.array(virtual),
        sphere_body=np.array([s.body for s in spheres]),
        sphere_segment=np.array([s.segment for s in spheres]),
        sphere_radius=control.radii,
    )
    arrays["joint_velocity_scales"] = np.array(
        control.velocity_scales, dtype=np.float32
    )
    arrays["task_commands"] = np.array(control.task_commands, dtype=np.float32)
    return (arrays, info)


def save(path: Any, arrays: Any, info: Any) -> Any:
    """Save using the frozen runtime contract."""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf8")
