"""Search the original thirty-six native open-hand grasp candidates."""

from __future__ import annotations
from typing import Any
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scoop.core.io import read, write, sha, now
from scoop.execution.reach import Reach
from scoop.execution.initialize import reach_down
from scoop.tasks.scene.tcp import calibration, tip_to_hand

HANDS = {"hand", "left_finger", "right_finger"}


class HandProbe:
    """Rigid placement of the native open-hand colliders; IK checked separately."""

    def __init__(self, scene: Any) -> Any:
        """Init using the frozen runtime contract."""
        self.scene = Path(scene)
        self.model = m = mujoco.MjModel.from_xml_path(str(self.scene / "scene.xml"))
        self.data = d = mujoco.MjData(m)
        with np.load(self.scene / "settled_state.npz") as z:
            d.qpos[:] = z["qpos"]
        d.ctrl[7] = 255
        mujoco.mj_forward(m, d)
        h = m.body("hand").id
        R = d.xmat[h].reshape(3, 3)
        p = d.xpos[h]
        self.geoms = [
            i
            for i in range(m.ngeom)
            if m.body(int(m.geom_bodyid[i])).name in HANDS
            and (m.geom_contype[i] or m.geom_conaffinity[i])
        ]
        self.centers = {i: R.T @ (d.geom_xpos[i] - p) for i in self.geoms}
        self.rotations = {i: R.T @ d.geom_xmat[i].reshape(3, 3) for i in self.geoms}
        self.environment = [
            i
            for i in range(m.ngeom)
            if (m.geom_contype[i] or m.geom_conaffinity[i])
            and (
                m.geom_bodyid[i] == 0
                or m.body(int(m.geom_bodyid[i])).name.startswith("k_obj_")
            )
        ]
        self.pad_vertices = np.asarray(calibration()["pad_vertices_hand"])
        self.table = read(self.scene / "scene_report.json")["table_surface_z"]

    def at(self, object_id: Any, position: Any, quat: Any) -> Any:
        """At using the frozen runtime contract."""
        m, d = (self.model, self.data)
        R = Rotation.from_quat(quat, scalar_first=True).as_matrix()
        p = np.asarray(position)
        for i in self.geoms:
            d.geom_xpos[i] = p + R @ self.centers[i]
            d.geom_xmat[i] = (R @ self.rotations[i]).ravel()
        obj = [
            i
            for i in self.environment
            if m.body(int(m.geom_bodyid[i])).name == f"k_obj_{object_id}_cleaned"
        ]
        env = [i for i in self.environment if i not in obj]
        if not obj or not env:
            raise ValueError("Missing native collision geometry")

        def minimum(other: Any) -> Any:
            """Minimum using the frozen runtime contract."""
            best = (float("inf"), None)
            for a in self.geoms:
                for b in other:
                    distance = float(mujoco.mj_geomDistance(m, d, a, b, 1.0, None))
                    if distance < best[0]:
                        best = (distance, [m.geom(a).name, m.geom(b).name])
            return best

        do, op = minimum(obj)
        de, ep = minimum(env)
        return dict(
            d_obj=do,
            d_env=de,
            object_pair=op,
            environment_pair=ep,
            fingertip_min_z=float((self.pad_vertices @ R.T + p)[:, 2].min()),
            table_plus5mm=self.table + 0.005,
            collision_method="MuJoCo mj_geomDistance on exact open-hand colliders rigidly placed at target; no mesh or primitive edits",
        )


def search_grasp(
    object_id: Any, scene: Any, baseline_position: Any, output: Any
) -> Any:
    """One using the frozen runtime contract."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    file = out / "grasp.json"
    if file.exists():
        return read(file)
    b = baseline_position
    c = calibration()
    R0 = Rotation.from_quat(c["down_quat"], scalar_first=True)
    old_grasp = np.asarray(b["grasp"])
    old_pre = np.asarray(b["pregrasp"])
    tip_grasp = old_grasp + c["d_tcp_m"] * R0.as_matrix()[:, 2]
    tip_pre = old_pre + c["d_tcp_m"] * R0.as_matrix()[:, 2]
    probe = HandProbe(scene)
    reach = Reach(scene)
    reach.data.ctrl[7] = 255
    candidates = []
    for dz in (0.0, 0.005, 0.01):
        for k in range(12):
            yaw = k * 15.0
            q = (Rotation.from_euler("z", yaw, degrees=True) * R0).as_quat(
                scalar_first=True
            )
            shift = np.array([0.0, 0.0, dz])
            grasp, ga = tip_to_hand(tip_grasp + shift, q)
            pre, pa = tip_to_hand(tip_pre + shift, q)
            measured = probe.at(object_id, grasp, q)
            rg = reach_down(reach, grasp, q, object_id, reach.initial[reach.qi])
            best_grasp = min(
                rg["solutions"].values(),
                key=lambda r: (not r["passed"], r["position_error_m"]),
            )
            rp = reach_down(reach, pre, q, object_id, best_grasp["q"])
            eligible = (
                measured["d_obj"] >= 0
                and measured["d_env"] >= 0.005
                and (measured["fingertip_min_z"] >= measured["table_plus5mm"])
                and rg["passed"]
                and rp["passed"]
            )
            row = dict(
                k=k,
                yaw_delta_deg=yaw,
                yaw_change_deg=min(yaw, 180 - yaw),
                depth_offset_m=dz,
                quat=q.tolist(),
                grasp=grasp.tolist(),
                pregrasp=pre.tolist(),
                grasp_tip=ga["adjusted_tip"],
                pregrasp_tip=pa["adjusted_tip"],
                **measured,
                grasp_reach=rg,
                pregrasp_reach=rp,
                eligible=bool(eligible),
            )
            candidates.append(row)
            write(
                out / "candidates_partial.json",
                dict(
                    object_id=object_id,
                    candidates=candidates,
                    expected=36,
                    status="IN_PROGRESS",
                ),
            )
    eligible = [r for r in candidates if r["eligible"]]
    selected = (
        min(
            eligible,
            key=lambda r: (abs(r["depth_offset_m"]), r["yaw_change_deg"], r["k"]),
        )
        if eligible
        else min(
            candidates,
            key=lambda r: (
                -r["d_obj"],
                abs(r["depth_offset_m"]),
                r["yaw_change_deg"],
                r["k"],
            ),
        )
    )
    result = dict(
        utc=now(),
        object_id=object_id,
        status="CLEAN_GRASP" if eligible else "NO_CLEAN_GRASP",
        selected=selected,
        baseline=b,
        old=probe.at(object_id, old_grasp, c["down_quat"]),
        candidates=candidates,
        scene_sha256=sha(Path(scene) / "scene.xml"),
        source_calibration_sha256=sha(Path(__file__).parents[1] / "resources/tcp.json"),
        geometry_policy="Only hand candidate changes; Koyo primitive/mesh/world object poses unchanged",
    )
    write(file, result)
    return result
