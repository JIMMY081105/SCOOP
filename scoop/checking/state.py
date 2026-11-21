"""Plan native-contact-safe joint paths with RRT-Connect and frozen retiming."""

from __future__ import annotations
from typing import Any
from pathlib import Path
import copy
import time
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scoop.core.io import read, write, sha, now
from scoop.core.config import CONFIG


class StateChecker:
    """Native full-contact state predicate, attached payload, free hand rotation."""

    def __init__(self, spec: Any) -> Any:
        """Init using the frozen runtime contract."""
        from scoop.execution.scene import robot_indices
        from scoop.tasks.scene.payload import carried_pose
        from scoop.execution.contacts import allowed_contact
        from scoop.evaluation.semantic import semantic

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
        from scoop.core.config import HOME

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
