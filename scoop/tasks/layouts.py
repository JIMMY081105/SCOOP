"""Sample the frozen full-table rigid layouts with native settlement validation."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scoop.core.io import read, write, sha, now
from scoop.execution.build import copy_scene


def transform(p: Any, q: Any) -> Any:
    """Transform using the frozen runtime contract."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q, scalar_first=True).as_matrix()
    T[:3, 3] = p
    return T


def corners(lo: Any, hi: Any) -> Any:
    """Corners using the frozen runtime contract."""
    return np.array(np.meshgrid(*zip(lo, hi))).T.reshape(-1, 3)


def xy_separated(a: Any, b: Any, margin: Any = CONFIG.layout_gap_m) -> Any:
    """Xy separated using the frozen runtime contract."""
    alo, ahi = a
    blo, bhi = b
    gap = np.maximum(np.maximum(np.asarray(alo) - bhi, np.asarray(blo) - ahi), 0.0)
    return float(np.linalg.norm(gap)) >= margin


def boxes_valid(boxes: Any, bounds: Any, margin: Any = CONFIG.layout_gap_m) -> Any:
    """Boxes valid using the frozen runtime contract."""
    values = list(boxes.values())
    inside = all(
        (
            np.all(np.asarray(lo) >= bounds[:, 0] + margin)
            and np.all(np.asarray(hi) <= bounds[:, 1] - margin)
            for lo, hi in values
        )
    )
    return inside and all(
        (
            xy_separated(a, b, margin)
            for i, a in enumerate(values)
            for b in values[i + 1 :]
        )
    )


def physical_checks(
    before_positions: Any,
    after_positions: Any,
    before_quats: Any,
    after_quats: Any,
    object_contacts: Any,
) -> Any:
    """Physical checks using the frozen runtime contract."""
    displacement = np.linalg.norm(
        np.asarray(after_positions) - before_positions, axis=1
    )
    old = Rotation.from_quat(before_quats, scalar_first=True).as_matrix()[:, :, 2]
    new = Rotation.from_quat(after_quats, scalar_first=True).as_matrix()[:, :, 2]
    tilt = np.degrees(np.arccos(np.clip((old * new).sum(1), -1, 1)))
    penetration = max([max(0.0, -float(c)) for c in object_contacts] + [0.0])
    return dict(
        passed=bool(
            np.all(displacement <= CONFIG.settlement_translation_m)
            and np.all(tilt <= CONFIG.settlement_tilt_deg)
            and (penetration <= CONFIG.settlement_penetration_m)
        ),
        displacement_m=displacement.tolist(),
        tilt_change_deg=tilt.tolist(),
        max_object_penetration_m=penetration,
    )


class Sampler:
    def __init__(self, graph: Any, scene: Any) -> Any:
        """Init using the frozen runtime contract."""
        import mujoco
        from scoop.execution.scene import robot_indices

        self.mj = mujoco
        self.graph = graph
        self.scene = Path(scene)
        self.model = m = mujoco.MjModel.from_xml_path(str(self.scene / "scene.xml"))
        self.data = d = mujoco.MjData(m)
        with np.load(self.scene / "settled_state.npz") as z:
            self.initial = z["qpos"].copy()
            self.ctrl = z["ctrl"].copy() if "ctrl" in z else None
        self.ids = sorted((n["id"] for n in self.graph.data["nodes"]))
        self.qi = robot_indices(m)
        d.qpos[:] = self.initial
        mujoco.mj_forward(m, d)
        self.bodies = {i: m.body(f"k_obj_{i}_cleaned").id for i in self.ids}
        self.address = {
            i: int(m.jnt_qposadr[int(m.body_jntadr[b])]) for i, b in self.bodies.items()
        }
        self.source_poses = {
            i: transform(d.xpos[b], d.xquat[b]) for i, b in self.bodies.items()
        }
        self.exported = {int(e["f_label"]): e for e in self.graph.exported}
        self.graph_poses = {
            i: transform(
                self.exported[i]["mujoco"]["pos"], self.exported[i]["mujoco"]["quat"]
            )
            for i in self.ids
        }
        self.local = {}
        for i, b in self.bodies.items():
            n = self.graph.node(i)
            pts = corners(n["bbox"]["min"], n["bbox"]["max"])
            G = self.graph_poses[i]
            local = [(pts - G[:3, 3]) @ G[:3, :3]]
            for gi in range(m.ngeom):
                if int(m.geom_bodyid[gi]) != b:
                    continue
                mesh = int(m.geom_dataid[gi])
                if int(m.geom_type[gi]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                    adr = int(m.mesh_vertadr[mesh])
                    count = int(m.mesh_vertnum[mesh])
                    V = m.mesh_vert[adr : adr + count]
                    world = V @ d.geom_xmat[gi].reshape(3, 3).T + d.geom_xpos[gi]
                    B = self.source_poses[i]
                    local.append((world - B[:3, 3]) @ B[:3, :3])
            self.local[i] = np.vstack(local)
        gi = m.geom("k_table").id
        center = d.geom_xpos[gi]
        half = m.geom_size[gi]
        self.bounds = np.array(
            [[center[j] - half[j], center[j] + half[j]] for j in (0, 1)]
        )

    def graph_at(self, qpos: Any) -> Any:
        """Graph at using the frozen runtime contract."""
        self.data.qpos[:] = qpos
        self.mj.mj_forward(self.model, self.data)
        g = self.graph
        for i in self.ids:
            b = self.bodies[i]
            new = transform(self.data.xpos[b], self.data.xquat[b])
            g, _ = g.apply_motion(i, new @ np.linalg.inv(self.graph_poses[i]))
        g.data["constraints"] = g.compute(g.data, g.words)
        return g

    def candidate(self, seed: Any, folder: Any, original: Any = False) -> Any:
        """Candidate using the frozen runtime contract."""
        from scoop.core.config import HOME

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        reportfile = folder / "layout.json"
        if reportfile.exists():
            result = read(reportfile)
            if result.get("passed"):
                with np.load(folder / "settled_state.npz") as z:
                    q = z["qpos"].copy()
                return (result, self.graph_at(q))
            return (result, None)
        rng = np.random.default_rng(seed)
        m, d = (self.model, self.data)
        d.qpos[:] = self.initial
        d.qvel[:] = 0
        d.qpos[self.qi] = HOME
        d.ctrl[:7] = HOME
        d.ctrl[7] = 255
        boxes = {}
        placements = {}
        areas = {
            i: float(np.prod(np.ptp(self.local[i][:, :2], axis=0))) for i in self.ids
        }
        for i in sorted(self.ids, key=lambda i: (-areas[i], i)):
            a = self.address[i]
            oldq = self.initial[a + 3 : a + 7]
            yaw = 0.0 if original else float(rng.uniform(-np.pi, np.pi))
            rot = Rotation.from_euler("z", yaw) * Rotation.from_quat(
                oldq, scalar_first=True
            )
            pts = rot.apply(self.local[i])
            lo = pts[:, :2].min(0)
            hi = pts[:, :2].max(0)
            low = self.bounds[:, 0] + CONFIG.layout_gap_m - lo
            high = self.bounds[:, 1] - CONFIG.layout_gap_m - hi
            accepted = False
            if np.all(low <= high):
                for draw in range(1 if original else 200):
                    xy = (
                        self.initial[a : a + 2].copy()
                        if original
                        else rng.uniform(low, high)
                    )
                    box = (lo + xy, hi + xy)
                    if original or (
                        np.all(xy >= low)
                        and np.all(xy <= high)
                        and all((xy_separated(box, b) for b in boxes.values()))
                    ):
                        accepted = True
                        break
            if not accepted:
                r = dict(
                    utc=now(),
                    seed=seed,
                    passed=False,
                    reason="PACKING_NO_SAMPLE",
                    object_id=i,
                    original_layout=original,
                )
                write(reportfile, r)
                return (r, None)
            d.qpos[a : a + 2] = xy
            d.qpos[a + 3 : a + 7] = rot.as_quat(scalar_first=True)
            boxes[i] = box
            placements[i] = dict(
                xy=xy.tolist(),
                yaw_delta_rad=yaw,
                z=float(self.initial[a + 2]),
                quat=d.qpos[a + 3 : a + 7].tolist(),
            )
        self.mj.mj_forward(m, d)
        positions = np.array([d.xpos[self.bodies[i]].copy() for i in self.ids])
        quats = np.array([d.xquat[self.bodies[i]].copy() for i in self.ids])
        for _ in range(round(1.0 / m.opt.timestep)):
            self.mj.mj_step(m, d)
        self.mj.mj_forward(m, d)
        bodyset = set(self.bodies.values())
        cs = [
            float(c.dist)
            for c in d.contact
            if int(m.geom_bodyid[c.geom1]) in bodyset
            and int(m.geom_bodyid[c.geom2]) in bodyset
            and (m.geom_bodyid[c.geom1] != m.geom_bodyid[c.geom2])
        ]
        checks = physical_checks(
            positions,
            np.array([d.xpos[self.bodies[i]].copy() for i in self.ids]),
            quats,
            np.array([d.xquat[self.bodies[i]].copy() for i in self.ids]),
            cs,
        )
        final_boxes = {}
        for i, b in self.bodies.items():
            pts = (
                Rotation.from_quat(d.xquat[b], scalar_first=True).apply(self.local[i])
                + d.xpos[b]
            )
            final_boxes[i] = (pts[:, :2].min(0), pts[:, :2].max(0))
        boundary = boxes_valid(final_boxes, self.bounds)
        r = dict(
            utc=now(),
            seed=seed,
            passed=checks["passed"] and (boundary or original),
            physics=checks,
            table_and_separation_pass=boundary,
            placements=placements,
            original_layout=original,
            table_bounds=self.bounds.tolist(),
            scene_xml_sha256=sha(self.scene / "scene.xml"),
            sampler_source_sha256=sha(__file__),
        )
        if r["passed"]:
            import shutil

            copy_scene(self.scene / "scene.xml", folder / "scene.xml")
            shutil.copyfile(
                self.scene / "scene_report.json", folder / "scene_report.json"
            )
            d.qvel[:] = 0
            np.savez_compressed(
                folder / "settled_state.npz", qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl
            )
            g = self.graph_at(d.qpos.copy())
            write(folder / "graph.json", g.data)
            r["state_sha256"] = sha(folder / "settled_state.npz")
            r["graph_sha256"] = sha(folder / "graph.json")
        else:
            g = None
        write(reportfile, r)
        return (r, g)


ANGLES = tuple([0] + [v for a in range(15, 180, 15) for v in (a, -a)] + [180])


def ring_points(center: Any, r_y: Any, r_o: Any, start_direction: Any) -> Any:
    """Ring points using the frozen runtime contract."""
    center = np.asarray(center, dtype=float)
    d = np.asarray(start_direction, dtype=float)
    d = d / max(float(np.linalg.norm(d)), 1e-09)
    if np.linalg.norm(d) < 0.5:
        d = np.array([1.0, 0.0])
    radius = float(r_y + r_o + 0.05)
    for angle in ANGLES:
        a = np.deg2rad(angle)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        yield (angle, center + radius * (R @ d))


def first_direction(candidates: Any, acceptable: Any) -> Any:
    """First direction using the frozen runtime contract."""
    tested = []
    for angle, point in candidates:
        checks = acceptable(angle, np.asarray(point))
        tested.append(
            dict(theta_deg=angle, point=np.asarray(point).tolist(), checks=checks)
        )
        if all(checks.values()):
            return (angle, np.asarray(point), tested)
    return (None, None, tested)
