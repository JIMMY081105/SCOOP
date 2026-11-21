"""Generate the frozen conservative Panda collision-sphere chains."""

from __future__ import annotations
from typing import Any
from dataclasses import dataclass
import numpy as np
import mujoco


@dataclass(frozen=True)
class Sphere:
    body: str
    center: tuple
    radius: float
    segment: str
    role: str = "arm"


def open_fingers(model: Any, data: Any) -> Any:
    """Open fingers using the frozen runtime contract."""
    for i in range(model.njnt):
        name = model.joint(i).name or ""
        if "finger" in name:
            data.qpos[model.jnt_qposadr[i]] = model.jnt_range[i, 1]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def collider_vertices(model: Any, data: Any) -> Any:
    """Body-local vertices for every enabled moving Panda collider, no visuals."""
    result, manifest = ({}, [])
    arm_names = {f"link{i}" for i in range(1, 8)}
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        name = model.body(body).name
        if name not in arm_names | {"hand", "left_finger", "right_finger"}:
            continue
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        kind = int(model.geom_type[g])
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[g])
            a, n = (int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh]))
            local = model.mesh_vert[a : a + n].astype(float)
        elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            local = (
                np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
                * model.geom_size[g]
            )
        else:
            raise ValueError(f"unhandled moving robot collision geom {g}: {kind}")
        world = local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        points = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        result.setdefault(name, []).append(points)
        manifest.append(
            dict(
                geom_id=g,
                body=name,
                group=int(model.geom_group[g]),
                type=kind,
                vertices=len(points),
            )
        )
    result = {k: np.concatenate(v) for k, v in result.items()}
    expected = arm_names | {"hand", "left_finger", "right_finger"}
    if set(result) != expected:
        raise ValueError(f"collision coverage missing bodies: {expected - set(result)}")
    return (result, manifest)


def centers_world(model: Any, data: Any, spheres: Any) -> Any:
    """Centers world using the frozen runtime contract."""
    return np.array(
        [
            np.asarray(s.center) @ data.xmat[model.body(s.body).id].reshape(3, 3).T
            + data.xpos[model.body(s.body).id]
            for s in spheres
        ]
    )


def generate(model: Any, data: Any, density: Any = "medium") -> Any:
    """Generate using the frozen runtime contract."""
    if density not in ("coarse", "medium", "fine"):
        raise ValueError(density)
    open_fingers(model, data)
    vertices, manifest = collider_vertices(model, data)
    spheres = []
    for i in range(1, 8):
        name = f"link{i}"
        points = vertices[name]
        mean = points.mean(axis=0)
        _, _, axes = np.linalg.svd(points - mean, full_matrices=False)
        axis = axes[0]
        if axis[np.argmax(np.abs(axis))] < 0:
            axis = -axis
        t = (points - mean) @ axis
        radial = float(np.linalg.norm(points - mean - t[:, None] * axis, axis=1).max())
        span = float(np.ptp(t))
        base_radius = max(radial, 0.005)
        n = (
            2
            if density == "coarse"
            else max(
                2,
                int(np.ceil(span / base_radius * (2 if density == "fine" else 1))) + 1,
            )
        )
        centers = mean + np.linspace(t.min(), t.max(), n)[:, None] * axis
        nearest = np.linalg.norm(points[:, None] - centers[None], axis=2).min(axis=1)
        radius = float(nearest.max() + 1e-06)
        radius = max(radius, base_radius)
        for c in centers:
            spheres.append(Sphere(name, tuple(c), radius, name))
    hand = model.body("hand").id
    for name, role in [("hand", "eef_hand"), ("fingers", "eef_fingers")]:
        if name == "hand":
            points = vertices["hand"]
        else:
            parts = []
            for finger in ("left_finger", "right_finger"):
                bid = model.body(finger).id
                world = (
                    vertices[finger] @ data.xmat[bid].reshape(3, 3).T + data.xpos[bid]
                )
                parts.append((world - data.xpos[hand]) @ data.xmat[hand].reshape(3, 3))
            points = np.concatenate(parts)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        radius = float(np.linalg.norm(points - center, axis=1).max() + 1e-06)
        spheres.append(Sphere("hand", tuple(center), radius, name, role))
    return (spheres, vertices, manifest)
