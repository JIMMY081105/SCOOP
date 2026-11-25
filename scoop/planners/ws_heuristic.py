"""An obstacle distance field for the MHA queue. It never certifies a robot edge."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import hashlib
import heapq
import math
import os
import tempfile
import time

import mujoco
from numba import njit
import numpy as np

from scoop.execution.scene import robot_indices


RESOLUTION_M = 0.02
PROBE_RADIUS_M = 0.04
_CACHE_VERSION = 1


class WorkspaceBudgetExpired(Exception):
    """The workspace setup reached the shared planning deadline."""


@njit(cache=True)
def _dijkstra_3d(occupied, seeds, moves, costs):
    nx, ny, nz = occupied.shape
    yz = ny * nz
    blocked = occupied.ravel()
    distance = np.full(blocked.shape, np.inf, dtype=np.float64)
    queue = [(0.0, np.int64(0))]
    queue.pop()
    for index in seeds:
        distance[index] = 0.0
        heapq.heappush(queue, (0.0, index))
    while queue:
        here, index = heapq.heappop(queue)
        if here > distance[index]:
            continue
        x, remainder = index // yz, index % yz
        y, z = remainder // nz, remainder % nz
        for i in range(len(moves)):
            dx, dy, dz = moves[i]
            a, b, c = x + dx, y + dy, z + dz
            if a < 0 or a >= nx or b < 0 or b >= ny or c < 0 or c >= nz:
                continue
            neighbor = a * yz + b * nz + c
            candidate = here + costs[i]
            if not blocked[neighbor] and candidate < distance[neighbor]:
                distance[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return distance.reshape(occupied.shape)


def distance_field(occupied, goal_cells, resolution=RESOLUTION_M):
    """Run multi-source 26-neighbor Dijkstra (8 in 2D), with Euclidean move costs.

    A goal physically reachable by the robot can lie inside the conservative
    sphere-inflated occupancy. Its own cell is a zero-distance terminal and can
    reach adjacent free cells. Other occupied cells are never traversed.
    """
    occupied = np.ascontiguousarray(occupied, dtype=bool)
    if occupied.ndim not in (2, 3) or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("distance_field requires a 2D or 3D grid and a positive resolution")
    shape = occupied.shape
    if not len(goal_cells):
        return np.full(shape, np.inf, dtype=np.float64)
    moves = [move for move in product((-1, 0, 1), repeat=occupied.ndim) if any(move)]
    if occupied.ndim == 2:
        moves = [(*move, 0) for move in moves]
        occupied = occupied[:, :, None].copy(order="C")
    offsets = np.asarray(moves, dtype=np.int64)
    costs = np.linalg.norm(offsets, axis=1) * resolution
    cells = np.asarray(goal_cells, dtype=np.int64)
    indices = np.unique(np.ravel_multi_index(cells.T, shape)).astype(np.int64)
    return _dijkstra_3d(occupied, indices, offsets, costs).reshape(shape)


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise WorkspaceBudgetExpired


def _reach_grid(model, data, hand):
    """Bound Panda hand reach by the lengths of the links after the first joint."""
    base_joint = model.joint("joint1").id
    first_link = int(model.jnt_bodyid[base_joint])
    center = data.xanchor[base_joint].copy()
    radius = float(np.linalg.norm(model.jnt_pos[base_joint]))
    link = hand
    while link != first_link:
        if link == 0:
            raise ValueError("joint1 is not an ancestor of the hand")
        radius += float(np.linalg.norm(model.body_pos[link]))
        first = int(model.body_jntadr[link])
        for joint in range(first, first + int(model.body_jntnum[link])):
            if model.jnt_type[joint] == int(mujoco.mjtJoint.mjJNT_SLIDE):
                radius += float(np.max(np.abs(model.jnt_range[joint])))
            elif model.jnt_type[joint] == int(mujoco.mjtJoint.mjJNT_HINGE):
                radius += 2.0 * float(np.linalg.norm(model.jnt_pos[joint]))
        link = int(model.body_parentid[link])
    # Include grid centers that a reachable hand position can round to.
    radius += math.sqrt(3.0) * RESOLUTION_M / 2.0
    first = np.floor((center - radius) / RESOLUTION_M).astype(int)
    last = np.ceil((center + radius) / RESOLUTION_M).astype(int)
    return center, radius, first * RESOLUTION_M, tuple(int(x) for x in last - first + 1)


def _static_geoms(model, payload):
    """Exclude the moving robot and payload, and keep clutter at its initial pose."""
    colliders = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    if model.npair:
        colliders[model.pair_geom1] = True
        colliders[model.pair_geom2] = True
    moving = np.zeros(model.nbody, dtype=bool)
    moving[payload] = True
    link0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link0")
    if link0 > 0:
        moving[link0] = True
    for body in range(1, model.nbody):
        moving[body] |= moving[model.body_parentid[body]]
    return np.flatnonzero(colliders & (model.geom_group != 5) & ~moving[model.geom_bodyid])


def _native_probe(scene_xml, original_model, original_data, initial, geom_ids):
    """Compile a private scene copy with a non-contacting sphere for signed distances."""
    probe_name = "workspace_heuristic_probe"
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    body = spec.worldbody.add_body(name=probe_name, mocap=True)
    body.add_geom(name=probe_name, type=mujoco.mjtGeom.mjGEOM_SPHERE,
                  size=[PROBE_RADIUS_M, 0.0, 0.0], contype=0, conaffinity=0)
    model = spec.compile()
    data = mujoco.MjData(model)
    probe_id = model.geom(probe_name).id
    original_order = np.flatnonzero(np.arange(model.ngeom) != probe_id)
    if model.nq != original_model.nq or len(original_order) != original_model.ngeom:
        raise ValueError("Adding the workspace sphere changed the scene topology")
    mapped = original_order[geom_ids]
    data.qpos[:] = initial
    mujoco.mj_kinematics(model, data)
    if not (np.array_equal(model.geom_type[mapped], original_model.geom_type[geom_ids])
            and np.allclose(data.geom_xpos[mapped], original_data.geom_xpos[geom_ids], rtol=0.0, atol=1e-12)
            and np.allclose(data.geom_xmat[mapped], original_data.geom_xmat[geom_ids], rtol=0.0, atol=1e-12)):
        raise ValueError("Adding the workspace sphere changed the environment geoms")

    def overlaps(local_index, point):
        # mj_geomDistance uses the supplied world geom poses, with no contact
        # generation or robot state update needed for this probe position.
        data.geom_xpos[probe_id] = point
        return mujoco.mj_geomDistance(model, data, int(mapped[local_index]), probe_id, 1e-6, None) <= 0.0

    return overlaps


def _voxelize(model, data, geom_ids, grid, deadline, native_probe=None):
    center, radius, origin, shape = grid
    x, y, z = np.ogrid[:shape[0], :shape[1], :shape[2]]
    axes = [origin[i] + RESOLUTION_M * index for i, index in enumerate((x, y, z))]
    occupied = sum((axis - center[i]) ** 2 for i, axis in enumerate(axes)) > radius**2
    for ordinal, geom in enumerate(geom_ids):
        _check_deadline(deadline)
        pos = data.geom_xpos[geom]
        rot = data.geom_xmat[geom].reshape(3, 3)
        if model.geom_type[geom] == int(mujoco.mjtGeom.mjGEOM_PLANE):
            signed = sum((axis - pos[i]) * rot[i, 2] for i, axis in enumerate(axes))
            occupied |= signed <= PROBE_RADIUS_M
            continue

        local_center, half = model.geom_aabb[geom].reshape(2, 3)
        midpoint = pos + rot @ local_center
        world_half = np.abs(rot) @ half + PROBE_RADIUS_M
        low = np.maximum(np.floor((midpoint - world_half - origin) / RESOLUTION_M).astype(int), 0)
        high = np.minimum(np.ceil((midpoint + world_half - origin) / RESOLUTION_M).astype(int) + 1,
                          shape)
        if np.any(high <= low):
            continue
        window = tuple(slice(a, b) for a, b in zip(low, high))
        cells = np.argwhere(~occupied[window]) + low
        points = origin + RESOLUTION_M * cells
        # Center-to-OBB distance. For native queries this is a broad phase
        # enclosing all sphere collisions, including around rotated meshes.
        excess = np.maximum(np.abs((points - midpoint) @ rot) - half, 0.0)
        near = np.einsum("ij,ij->i", excess, excess) <= PROBE_RADIUS_M**2 + 1e-12
        if native_probe is not None:
            candidates = np.flatnonzero(near)
            for i, index in enumerate(candidates):
                if i % 1024 == 0:
                    _check_deadline(deadline)
                near[index] = native_probe(ordinal, points[index])
        occupied[tuple(cells[near].T)] = True
    return occupied


def _binding(model, data, geom_ids, grid, mode):
    center, radius, origin, shape = grid
    digest = hashlib.sha256(f"{_CACHE_VERSION}|{RESOLUTION_M}|{PROBE_RADIUS_M}|"
                            f"{mujoco.__version__}|{mode}".encode())
    for values in (center, [radius], origin, shape, geom_ids, model.geom_type[geom_ids],
                   model.geom_aabb[geom_ids], data.geom_xpos[geom_ids], data.geom_xmat[geom_ids]):
        digest.update(np.asarray(values, dtype="<f8").tobytes())
    if mode == "native":
        # Identical XML can reference externally replaced mesh vertex data.
        digest.update(np.asarray(model.mesh_vert, dtype="<f4").tobytes())
    return digest.hexdigest()


def _cached_array(path, shape, dtype, build):
    if path is None:
        return build(), False
    if path.is_file():
        array = np.load(path, allow_pickle=False)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"Invalid workspace cache array: {path}")
        return array, True
    array = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + "-", suffix=".tmp",
                                     delete=False) as handle:
        np.save(handle, array, allow_pickle=False)
        temp_path = handle.name
    os.replace(temp_path, path)
    return array, False


class WorkspaceHeuristic:
    """Evaluate s·D(hand(q)) on a private model with kinematics-only FK."""

    def __init__(self, spec, start, goals, weights, cache_dir, mode, deadline):
        scene_xml = Path(spec["scene"]) / "scene.xml"
        scene_hash = hashlib.sha256(scene_xml.read_bytes()).hexdigest()
        cache = None if cache_dir is None else Path(cache_dir) / scene_hash
        _check_deadline(deadline)
        # Open the identical scene and starting state used by StateChecker, but
        # leave contact and goal checking to the wrapper's one frozen checker.
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        with np.load(spec["state"]) as state:
            initial = state["qpos"].copy()
        self.data.qpos[:] = initial
        mujoco.mj_kinematics(self.model, self.data)
        self.qi, self.hand = robot_indices(self.model), self.model.body("hand").id
        grid = _reach_grid(self.model, self.data, self.hand)
        self.origin, self.shape = grid[2:]
        payload = self.model.body(f"k_obj_{spec['object_id']}_cleaned").id
        geom_ids = _static_geoms(self.model, payload)
        binding = _binding(self.model, self.data, geom_ids, grid, mode)
        raw_goal_cells = [self._cell(self._position(goal)) for goal in goals]
        goal_cells = sorted({cell for cell in raw_goal_cells if cell is not None})
        start_cell = self._cell(self._position(start))

        # Restore all positions to the initial pose before voxelizing clutter.
        self.data.qpos[:] = initial
        mujoco.mj_kinematics(self.model, self.data)

        def voxelize():
            native = None
            if mode == "native":
                native = _native_probe(scene_xml, self.model, self.data, initial, geom_ids)
            return _voxelize(self.model, self.data, geom_ids, grid, deadline, native)

        tick = time.monotonic()
        occupancy_path = None if cache is None else cache / f"occupancy-{binding}.npy"
        occupied, occupancy_hit = _cached_array(occupancy_path, self.shape, np.dtype(bool), voxelize)
        voxel_seconds = time.monotonic() - tick
        _check_deadline(deadline)

        seed_hash = hashlib.sha256(np.asarray(goal_cells, dtype="<i8").tobytes()).hexdigest()
        field_path = None if cache is None else cache / f"distance-{binding}-{seed_hash}.npy"
        tick = time.monotonic()
        self.field, field_hit = _cached_array(field_path, self.shape, np.dtype("float64"),
                                              lambda: distance_field(occupied, goal_cells))
        dijkstra_seconds = time.monotonic() - tick
        _check_deadline(deadline)
        start_distance = math.inf if start_cell is None else float(self.field[start_cell])
        weights = np.asarray(weights, dtype=float)
        h_joint = min(float(np.linalg.norm(weights * (goal - start))) for goal in goals)
        self.available = math.isfinite(start_distance) and start_distance > 0 and h_joint > 0
        self.scale = float(h_joint / start_distance) if self.available else None
        self.diagnostics = dict(
            occupancy_mode=mode, scene_xml_sha256=scene_hash, occupancy_binding_sha256=binding,
            goal_cells_sha256=seed_hash, occupied_cells=int(np.count_nonzero(occupied)),
            grid_shape=list(self.shape), resolution_m=RESOLUTION_M, probe_radius_m=PROBE_RADIUS_M,
            static_geom_count=len(geom_ids), goal_cell_count=len(goal_cells),
            goal_cells_outside=sum(cell is None for cell in raw_goal_cells),
            occupied_goal_cells=sum(bool(occupied[cell]) for cell in goal_cells),
            occupancy_cache_hit=occupancy_hit, distance_cache_hit=field_hit, voxel_seconds=voxel_seconds,
            dijkstra_seconds=dijkstra_seconds, available=self.available, scale=self.scale,
            start_distance_m=float(start_distance) if math.isfinite(start_distance) else None,
            fallback=None if self.available else "NO_FINITE_POSITIVE_START_DISTANCE",
        )

    def _position(self, q):
        self.data.qpos[self.qi] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.hand]

    def _cell(self, xyz):
        cell = tuple(int(x) for x in np.rint((xyz - self.origin) / RESOLUTION_M))
        return cell if all(0 <= index < size for index, size in zip(cell, self.shape)) else None

    def __call__(self, q):
        cell = self._cell(self._position(q))
        if self.scale is None or cell is None:
            return math.inf
        return self.scale * self.field[cell]
