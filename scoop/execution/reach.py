"""Solve native Panda reachability with joint reserve and contact witnesses."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scoop.execution.scene import robot_indices
from scoop.core.paths import ROOT


class Reach:
    def __init__(self, scene: Any = None) -> Any:
        """Init using the frozen runtime contract."""
        self.scene = Path(scene or ROOT / "scene_k2")
        self.model = mujoco.MjModel.from_xml_path(str(self.scene / "scene.xml"))
        self.data = mujoco.MjData(self.model)
        with np.load(self.scene / "settled_state.npz") as z:
            self.initial = z["qpos"].copy()
        self.qi = robot_indices(self.model)
        self.vi = np.array(
            [self.model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
        )
        self.limits = np.array(
            [self.model.joint(f"joint{i}").range for i in range(1, 8)]
        )
        from scoop.core.config import HOME

        self.home = HOME.copy()
        self.hand = self.model.body("hand").id

    def one(
        self,
        target: Any,
        seed: Any,
        *,
        orientation: Any = None,
        qpos: Any = None,
        object_id: Any = None,
        mode: Any = None,
        orientation_tolerance: Any = CONFIG.ik_orientation_tolerance_rad,
    ) -> Any:
        """One using the frozen runtime contract."""
        m, d = (self.model, self.data)
        d.qpos[:] = self.initial if qpos is None else qpos
        reserve = CONFIG.ik_joint_reserve_rad
        lo = self.limits[:, 0] + reserve
        hi = self.limits[:, 1] - reserve
        goalR = (
            Rotation.from_quat(orientation, scalar_first=True)
            if orientation is not None
            else None
        )
        jp, jr = (np.zeros((3, m.nv)), np.zeros((3, m.nv)))

        def residual(q: Any) -> Any:
            """Residual using the frozen runtime contract."""
            d.qpos[self.qi] = q
            mujoco.mj_forward(m, d)
            p = d.xpos[self.hand] - target
            if goalR is None:
                return p
            rot = Rotation.from_quat(d.xquat[self.hand], scalar_first=True)
            return np.r_[p, 0.3 * (rot * goalR.inv()).as_rotvec()]

        def jac(q: Any) -> Any:
            """Jac using the frozen runtime contract."""
            d.qpos[self.qi] = q
            mujoco.mj_forward(m, d)
            mujoco.mj_jacBody(m, d, jp, jr, self.hand)
            return (
                jp[:, self.vi]
                if goalR is None
                else np.vstack((jp[:, self.vi], 0.3 * jr[:, self.vi]))
            )

        result = least_squares(
            residual,
            np.clip(seed, lo + 1e-08, hi - 1e-08),
            jac=jac,
            bounds=(lo, hi),
            max_nfev=180,
            ftol=1e-09,
            xtol=1e-09,
            gtol=1e-09,
        )
        residual(result.x)
        pe = float(np.linalg.norm(d.xpos[self.hand] - target))
        oe = (
            float(
                (
                    Rotation.from_quat(d.xquat[self.hand], scalar_first=True)
                    * goalR.inv()
                ).magnitude()
            )
            if goalR is not None
            else None
        )
        margin = float(
            np.minimum(result.x - self.limits[:, 0], self.limits[:, 1] - result.x).min()
        )
        contacts = []
        exempt = []
        from scoop.execution.contacts import allowed_contact

        hands = {"hand", "left_finger", "right_finger"}
        for c in d.contact:
            a, b = (int(c.geom1), int(c.geom2))
            if m.geom_group[a] != 5 and m.geom_group[b] != 5:
                continue
            ba, bb = [m.body(int(m.geom_bodyid[g])).name for g in (a, b)]
            reason = allowed_contact(
                ba, bb, m.geom(a).name, m.geom(b).name, object_id, mode
            )
            if object_id is not None and (
                ba in hands
                and bb == f"k_obj_{object_id}_cleaned"
                or (bb in hands and ba == f"k_obj_{object_id}_cleaned")
            ):
                reason = "expected_carried_object_hand"
            row = dict(
                body1=ba,
                body2=bb,
                geom1=m.geom(a).name,
                geom2=m.geom(b).name,
                distance_m=float(c.dist),
                exception=reason,
            )
            (exempt if reason else contacts).append(row)
        reasons = []
        if pe > CONFIG.ik_position_tolerance_m:
            reasons.append("POSITION_ERROR")
        if oe is not None and oe > orientation_tolerance:
            reasons.append("ORIENTATION_ERROR")
        if margin < CONFIG.reach_joint_margin_rad:
            reasons.append("JOINT_MARGIN")
        if contacts:
            reasons.append("CONTACT")
        return dict(
            passed=not reasons,
            status="PASS" if not reasons else "REACH_FAIL",
            reasons=reasons,
            target=np.asarray(target).tolist(),
            q=result.x.tolist(),
            position_error_m=pe,
            orientation_error_rad=oe,
            joint_margin_rad=margin,
            contacts=contacts,
            exempt_contacts=exempt,
            nfev=result.nfev,
            actual_position=d.xpos[self.hand].tolist(),
            actual_quat=d.xquat[self.hand].tolist(),
        )

    def check(
        self,
        target: Any,
        *,
        current_q: Any = None,
        orientation: Any = None,
        qpos: Any = None,
        object_id: Any = None,
        mode: Any = None,
    ) -> Any:
        """Check using the frozen runtime contract."""
        current = self.initial[self.qi] if current_q is None else current_q
        rows = {
            label: self.one(
                np.asarray(target),
                q,
                orientation=orientation,
                qpos=qpos,
                object_id=object_id,
                mode=mode,
            )
            for label, q in [("home", self.home), ("current", current)]
        }
        return dict(
            passed=all((r["passed"] for r in rows.values())),
            any_seed_pass=any((r["passed"] for r in rows.values())),
            status="PASS"
            if all((r["passed"] for r in rows.values()))
            else "REACH_FAIL",
            solutions=rows,
            policy="Both prescribed seeds tested; conservative REACH requires both to satisfy position,reserve,contacts and fixed-pose mode when applicable. Diagnostic only; failures still executed.",
        )
