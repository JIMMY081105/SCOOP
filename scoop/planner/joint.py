"""Plan native-contact-safe joint paths with RRT-Connect and frozen retiming."""

from __future__ import annotations
from typing import Any
from pathlib import Path
import copy
import time
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scoop._io import read, write, sha, now
from scoop.config import CONFIG


class StateChecker:
    """Native full-contact state predicate, attached payload, free hand rotation."""

    def __init__(self, spec: Any) -> Any:
        """Init using the frozen runtime contract."""
        from scoop.sim.scene import robot_indices
        from scoop.scene.payload import carried_pose
        from scoop.sim.contacts import allowed_contact
        from scoop.eval.semantic import semantic

        self.spec = spec
        self.model = m = mujoco.MjModel.from_xml_path(
            str(Path(spec["scene"]) / "scene.xml")
        )
        self.data = d = mujoco.MjData(m)
        with np.load(spec["state"]) as z:
            self.initial = z["qpos"].copy()
        self.qi = robot_indices(m)
        self.hand = m.body("hand").id
        self.body = m.body(f"k_obj_{spec['object_id']}_cleaned").id
        self.address = int(m.jnt_qposadr[int(m.body_jntadr[self.body])])
        self.q0 = self.initial[self.qi].copy()
        self.limits = np.array([m.joint(f"joint{i}").range for i in range(1, 8)])
        d.qpos[:] = self.initial
        d.ctrl[7] = 255
        mujoco.mj_forward(m, d)
        self.start = d.xpos[self.hand].copy()
        self.H0 = d.xquat[self.hand].copy()
        H = Rotation.from_quat(self.H0, scalar_first=True)
        O = Rotation.from_quat(d.xquat[self.body], scalar_first=True)
        self.attachment = H.inv().apply(d.xpos[self.body] - self.start)
        self.relative = H.inv() * O
        self.object_goal = np.asarray(spec["initialization"]["object_goal"])
        self.goal = np.asarray(spec["goal"])
        self.primitive, self.offset, _ = carried_pose(spec)
        self.how = copy.deepcopy(spec["how"])
        cap = self.how.get("max_carry_height_m")
        if cap is not None:
            self.how["max_carry_height_m"] = cap - CONFIG.height_margin_m
        if self.how.get("max_tilt_deg") is not None:
            self.how["max_tilt_deg"] = CONFIG.planning_tilt_deg
        self.regions = copy.deepcopy(spec["regions"])
        for r in self.regions:
            r["min_m"] = (np.asarray(r["min_m"]) - CONFIG.region_margin_m).tolist()
            r["max_m"] = (np.asarray(r["max_m"]) + CONFIG.region_margin_m).tolist()
        self.allowed_contact = allowed_contact
        self.semantic = semantic
        self.calls = 0
        self.rejects = {}
        self.static_contacts = {}
        self.grasp_max_penetration = 0.0

    def set(self, q: Any) -> Any:
        """Set using the frozen runtime contract."""
        m, d = (self.model, self.data)
        d.qpos[:] = self.initial
        d.qpos[self.qi] = q
        mujoco.mj_forward(m, d)
        H = Rotation.from_quat(d.xquat[self.hand], scalar_first=True)
        a = self.address
        d.qpos[a : a + 3] = d.xpos[self.hand] + H.apply(self.attachment)
        d.qpos[a + 3 : a + 7] = (H * self.relative).as_quat(scalar_first=True)
        mujoco.mj_forward(m, d)
        return (d.xpos[self.hand].copy(), d.xquat[self.hand].copy())

    def reject(self, reason: Any) -> Any:
        """Reject using the frozen runtime contract."""
        self.rejects[reason] = self.rejects.get(reason, 0) + 1
        return False

    def valid(self, q: Any) -> Any:
        """Valid using the frozen runtime contract."""
        self.calls += 1
        q = np.asarray(q)
        m, d = (self.model, self.data)
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            return self.reject("JOINT_LIMIT")
        p, quat = self.set(q)
        sem = self.semantic(
            np.vstack((self.start, p)),
            np.vstack((self.H0, quat)),
            np.array([0.0, 1000000.0]),
            self.primitive,
            self.offset,
            self.how,
            self.regions,
            baseline_speed=1.0,
            exempt_destination=self.spec.get("exempt_destination"),
        )
        failed = [
            k for k, v in sem.items() if v["applicable"] and v["passed"] is not True
        ]
        if failed:
            return self.reject("+".join(failed))
        hands = {"hand", "left_finger", "right_finger"}
        target = f"k_obj_{self.spec['object_id']}_cleaned"
        for c in d.contact:
            a, b = (int(c.geom1), int(c.geom2))
            ba, bb = [m.body(int(m.geom_bodyid[g])).name for g in (a, b)]
            robot = m.geom_group[a] == 5 or m.geom_group[b] == 5
            payload = ba == target or bb == target
            if not robot and (not payload):
                key = "|".join(sorted((m.geom(a).name, m.geom(b).name)))
                self.static_contacts[key] = min(
                    float(c.dist), self.static_contacts.get(key, 0.0)
                )
                continue
            if self.allowed_contact(
                ba, bb, m.geom(a).name, m.geom(b).name, self.spec["object_id"], "carry"
            ):
                continue
            grasp = ba in hands and bb == target or (bb in hands and ba == target)
            if grasp:
                self.grasp_max_penetration = max(
                    self.grasp_max_penetration, max(0.0, -float(c.dist))
                )
                if c.dist >= -CONFIG.grasp_depth_m:
                    continue
                return self.reject("GRASP_DEEPER_THAN_5MM")
            return self.reject("NATIVE_CONTACT")
        return True

    def edge(self, a: Any, b: Any) -> Any:
        """Edge using the frozen runtime contract."""
        n = max(
            1, int(np.ceil(np.max(np.abs(np.asarray(b) - a)) / CONFIG.edge_step_rad))
        )
        return all((self.valid(q) for q in np.linspace(a, b, n + 1)))

    def goal_ok(self, q: Any) -> Any:
        """Goal ok using the frozen runtime contract."""
        p, _ = self.set(q)
        return (
            np.linalg.norm(p - self.goal) <= CONFIG.endpoint_m
            and np.linalg.norm(self.data.xpos[self.body] - self.object_goal)
            <= CONFIG.endpoint_m
        )

    def goal_states(self, rng: Any, deadline: Any) -> Any:
        """Goal states using the frozen runtime contract."""
        from scipy.optimize import least_squares
        from scoop.config import HOME

        lo = self.limits[:, 0] + 1e-05
        hi = self.limits[:, 1] - 1e-05
        seeds = [self.q0, HOME] + [rng.uniform(lo, hi) for _ in range(6)]
        goals = []

        def residual(q: Any) -> Any:
            """Residual using the frozen runtime contract."""
            p, _ = self.set(q)
            return np.r_[p - self.goal, self.data.xpos[self.body] - self.object_goal]

        for seed in seeds:
            if time.monotonic() > deadline:
                break
            r = least_squares(
                residual,
                np.clip(seed, lo + 1e-06, hi - 1e-06),
                bounds=(lo, hi),
                max_nfev=160,
                ftol=1e-09,
                xtol=1e-09,
                gtol=1e-09,
            )
            if (
                self.goal_ok(r.x)
                and self.valid(r.x)
                and all((np.linalg.norm(r.x - g) > 0.01 for g in goals))
            ):
                goals.append(r.x.copy())
        return goals

    def report(self) -> Any:
        """Report using the frozen runtime contract."""
        return dict(
            state_queries=self.calls,
            rejections=self.rejects,
            static_environment_contacts_observed=self.static_contacts,
            grasp_max_penetration_m=self.grasp_max_penetration,
            scope="Every native contact observed; unchanged static environment-environment support contacts recorded, robot/payload contacts strict except original base mounts and shallow grip reported separately; original execution gates unchanged",
        )


def search(spec: Any, seed: Any, deadline: Any) -> Any:
    """Search using the frozen runtime contract."""
    g = StateChecker(spec)
    rng = np.random.default_rng(seed)
    start = g.q0

    def done(status: Any, reason: Any, path: Any = None) -> Any:
        """Done using the frozen runtime contract."""
        return (
            dict(
                utc=now(),
                status=status,
                reason=reason,
                seed=seed,
                measurement_only=False,
                **g.report(),
            ),
            path,
            g,
        )

    if not g.valid(start):
        return done("PLAN_INFEASIBLE", "INITIAL_NATIVE_OR_SEMANTIC_STATE_REJECTED")
    goals = g.goal_states(rng, deadline)
    if not goals:
        return done(
            "TIMEOUT" if time.monotonic() >= deadline else "PLAN_INFEASIBLE",
            "NO_VALID_FREE_ORIENTATION_GOAL",
        )
    for goal in goals:
        if time.monotonic() >= deadline:
            return done("TIMEOUT", "JOINT_SEARCH_BUDGET")
        if g.edge(start, goal):
            return done("PLANNED", "DIRECT_JOINT_EDGE", [start, goal])
    trees = [
        dict(nodes=[start.copy()], parents=[-1], start=True),
        dict(nodes=[q.copy() for q in goals], parents=[-1] * len(goals), start=False),
    ]

    def extend(tree: Any, target: Any) -> Any:
        """Extend using the frozen runtime contract."""
        if time.monotonic() >= deadline:
            return (None, False)
        distances = np.max(np.abs(np.asarray(tree["nodes"]) - target), axis=1)
        near = int(np.argmin(distances))
        a = tree["nodes"][near]
        delta = np.asarray(target) - a
        length = float(np.max(abs(delta)))
        b = a + delta * min(1.0, CONFIG.extension_rad / max(length, 1e-12))
        if not g.edge(a, b):
            return (None, False)
        tree["nodes"].append(b)
        tree["parents"].append(near)
        return (len(tree["nodes"]) - 1, length <= CONFIG.extension_rad)

    def chain(tree: Any, index: Any) -> Any:
        """Chain using the frozen runtime contract."""
        path = []
        while index != -1:
            path.append(tree["nodes"][index])
            index = tree["parents"][index]
        return path[::-1]

    iteration = 0
    while time.monotonic() < deadline:
        a, b = trees if iteration % 2 == 0 else trees[::-1]
        iteration += 1
        target = (
            b["nodes"][int(rng.integers(len(b["nodes"])))]
            if rng.random() < CONFIG.goal_bias
            else rng.uniform(g.limits[:, 0], g.limits[:, 1])
        )
        ia, _ = extend(a, target)
        if ia is None:
            continue
        for _ in range(256):
            ib, reached = extend(b, a["nodes"][ia])
            if ib is None:
                break
            if reached:
                pa, pb = (chain(a, ia), chain(b, ib))
                path = pa + pb[-2::-1] if a["start"] else pb + pa[-2::-1]
                return done("PLANNED", "RRT_CONNECT", path)
    return done("TIMEOUT", "JOINT_SEARCH_BUDGET")


def plan(out: Any, seed: Any) -> Any:
    """Plan using the frozen runtime contract."""
    spec = read(out / "spec.json")
    tick = time.monotonic()
    deadline = tick + CONFIG.budget_s
    r, path, g = search(spec, seed, deadline)
    if path is None:
        write(out / "joint_plan.json", dict(r, elapsed_s=time.monotonic() - tick))
        return
    rng = np.random.default_rng(seed)
    path = [np.asarray(q) for q in path]
    for _ in range(CONFIG.shortcut_attempts):
        if len(path) < 3 or time.monotonic() > deadline:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j > i + 1 and g.edge(path[i], path[j]):
            path = path[: i + 1] + path[j:]
    dense = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        dense.extend(
            np.linspace(
                a,
                b,
                max(1, int(np.ceil(np.max(abs(b - a)) / CONFIG.edge_step_rad))) + 1,
            )[1:]
        )
    q = np.asarray(dense)
    poses = [g.set(v) for v in q]
    positions = np.array([p for p, h in poses])
    quats = np.array([h for p, h in poses])
    body_positions = []
    for v in q:
        g.set(v)
        body_positions.append(g.data.xpos[g.body].copy())
    body_positions = np.asarray(body_positions)
    baseline = spec["baseline_speed"]
    speed = baseline * spec["how"].get("speed_scale", 1.0)
    if not speed or speed <= 0:
        raise ValueError("Planning requires a measured matched baseline speed")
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
    v = np.r_[np.linalg.norm(np.diff(positions, axis=0), axis=1) / dt, 0.0]
    traj = np.c_[positions, v, np.full(len(q), 50.0)]
    arrays = dict(
        robot_pos=positions,
        robot_quat=quats,
        q=q,
        time_s=times,
        timestamps=times,
        target_positions=positions,
    )
    np.savez_compressed(out / "whole_reference.npz", **arrays)
    np.savez_compressed(out / "planned.npz", **arrays, traj_ori=traj, traj=traj)
    write(
        out / "planned.json",
        dict(parsed=dict(constraints=[]), source="SCOOP joint-space planner"),
    )
    r.update(
        elapsed_s=time.monotonic() - tick,
        shortcut_points=len(path),
        reference_points=len(q),
        duration_s=float(times[-1]),
        edge_max_step_rad=float(np.max(np.abs(np.diff(q, axis=0)))),
        time_policy="body/hand segment speed <=.9*speed_scale*measured baseline; max joint speed .35rad/s; original native gates unchanged",
        **g.report(),
    )
    write(out / "joint_plan.json", r)
    write(
        out / "plan_result.json",
        dict(
            plan_status="PLANNED",
            measurement_only=False,
            source_sha256=sha(__file__),
            planned_sha256=sha(out / "planned.npz"),
        ),
    )
