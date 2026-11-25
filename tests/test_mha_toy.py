"""MHA toys with a measurable distance field and an interior-edge negative control."""

import math
import time

import mujoco
import numpy as np
import pytest

from scoop.planners import _mha
from scoop.planners.lattice import LatticeConfig, lattice_search
from scoop.planners.ws_heuristic import (
    RESOLUTION_M, WorkspaceHeuristic, _native_probe, _voxelize, distance_field,
)


def test_2d_euclidean_distance_through_a_known_gap():
    occupied = np.zeros((5, 5), dtype=bool)
    occupied[2, :4] = True
    distances = distance_field(occupied, [(4, 0)], resolution=1.0)
    assert distances[4, 0] == 0
    assert distances[0, 0] == pytest.approx(4 + 4 * math.sqrt(2))
    assert np.all(np.isinf(distances[2, :4]))
    occupied[2, 4] = True
    sealed = distance_field(occupied, [(4, 0)], resolution=1.0)
    assert np.isinf(sealed[0, 0])


def test_3d_distance_chooses_nearest_goal_and_uses_body_diagonals():
    occupied = np.zeros((5, 5, 5), dtype=bool)
    distances = distance_field(occupied, [(0, 0, 0), (4, 4, 4)])
    assert distances[1, 1, 1] == pytest.approx(RESOLUTION_M * math.sqrt(3))
    assert distances[2, 2, 2] == pytest.approx(2 * RESOLUTION_M * math.sqrt(3))
    assert distances[4, 3, 4] == pytest.approx(RESOLUTION_M)


def test_occupied_goal_is_a_terminal_but_does_not_open_the_rest_of_the_wall():
    occupied = np.zeros((5, 5), dtype=bool)
    occupied[2, :] = True
    distances = distance_field(occupied, [(2, 2)], resolution=1.0)
    assert distances[2, 2] == 0
    assert distances[1, 2] == distances[3, 2] == 1
    assert np.isinf(distances[2, 1])


def test_native_sphere_distinguishes_cylinder_from_its_bounding_box(tmp_path):
    scene = tmp_path / "scene.xml"
    scene.write_text("""<mujoco>
      <worldbody>
        <geom name="ground" type="plane" size="1 1 0.1" pos="0 0 -0.08"/>
        <geom name="obstacle" type="cylinder" size="0.10 0.10"/>
      </worldbody>
    </mujoco>""", encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    ids = np.asarray([model.geom("ground").id, model.geom("obstacle").id])
    grid = np.zeros(3), 1.0, np.full(3, -0.3), (31, 31, 31)
    probe = _native_probe(scene, model, data, data.qpos.copy(), ids)
    bounds = _voxelize(model, data, ids, grid, math.inf)
    native = _voxelize(model, data, ids, grid, math.inf, probe)
    assert bounds[15, 15, 15] and native[15, 15, 15]
    assert bounds[21, 21, 15] and not native[21, 21, 15]
    assert bounds[26, 26, 12] and native[26, 26, 12]  # ground near z=-0.06
    assert not bounds[26, 26, 15] and not native[26, 26, 15]
    assert np.all(~native | bounds)


def test_workspace_aligns_at_start_and_binds_cache_to_static_pose_and_goal(tmp_path):
    joints = "".join(f'<body pos="0.08 0 0"><joint name="joint{i}" axis="0 0 1"/>'
                     '<geom type="sphere" size="0.01"/>' for i in range(1, 8))
    xml = ('<mujoco><worldbody><body name="link0">' + joints
           + '<body name="hand" pos="0.08 0 0"/>' + '</body>' * 8
           + '<body name="k_obj_1_cleaned" pos="0.5 0 0"><freejoint/>'
           '<geom type="sphere" size="0.12"/></body>'
           '<body name="clutter" pos="0 0.3 0"><freejoint name="clutter_joint"/>'
           '<geom type="sphere" size="0.04"/></body>'
           '</worldbody></mujoco>')
    scene = tmp_path / "scene.xml"
    scene.write_text(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(scene))
    state_path = tmp_path / "state.npz"
    np.savez(state_path, qpos=model.qpos0)
    spec = dict(scene=str(tmp_path), state=str(state_path), object_id=1)
    start = np.zeros(7)
    goal = start.copy()
    goal[0] = -0.75
    weights = np.ones(7)
    cache = tmp_path / "cache"

    def build(target, specification=spec):
        return WorkspaceHeuristic(specification, start, [target], weights, cache, "bounds", math.inf)

    first, same = build(goal), build(goal)
    assert first.available and same.available
    assert first(start) == pytest.approx(np.linalg.norm(goal - start))
    assert first(goal) == 0
    assert first.diagnostics["static_geom_count"] == 1
    assert not first.diagnostics["distance_cache_hit"] and same.diagnostics["distance_cache_hit"]

    second_goal = goal.copy()
    second_goal[0] = -0.5
    changed_goal = build(second_goal)
    assert changed_goal.diagnostics["occupancy_cache_hit"]
    assert not changed_goal.diagnostics["distance_cache_hit"]

    moved = model.qpos0.copy()
    moved[model.joint("clutter_joint").qposadr[0] + 1] += 0.2
    moved_path = tmp_path / "moved.npz"
    np.savez(moved_path, qpos=moved)
    changed_scene_pose = build(goal, spec | {"state": str(moved_path)})
    assert not changed_scene_pose.diagnostics["occupancy_cache_hit"]
    assert changed_scene_pose.diagnostics["scene_xml_sha256"] == first.diagnostics["scene_xml_sha256"]
    assert changed_scene_pose.diagnostics["occupancy_binding_sha256"] != first.diagnostics["occupancy_binding_sha256"]


def _config(**options):
    defaults = dict(step_rad=0.25, joint_weights=(1.0, 1.0), goal_connect_rad=0.25,
                    epsilon=1.5, edge_step_rad=0.02, max_expansions=100)
    return LatticeConfig(**(defaults | options))


def _wall(q, end=1.0):
    return not (0.32 <= q[0] <= 0.43 and q[1] <= end)


def _certified(valid, path, step=0.02):
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        if not all(valid(q) for q in np.linspace(a, b, n + 1)):
            return False
    return True


def _run(valid, workspace, cfg=None):
    return _mha.mha_search(valid, [(0, 1), (0, 1)], (0, 0), [(1, 0)],
                           cfg or _config(), time.monotonic() + 10, workspace=workspace)


def test_mha_finds_deterministic_detour_and_expands_from_both_queues():
    def workspace(q):
        return np.linalg.norm(q - [1, 0])

    def valid(q):
        return _wall(q, 0.5)

    first, second = _run(valid, workspace), _run(valid, workspace)
    assert first["status"] == second["status"] == "PLANNED"
    assert np.asarray(first["path"], dtype="<f8").tobytes() == np.asarray(second["path"], dtype="<f8").tobytes()
    assert first["stats"] == second["stats"]
    assert first["stats"]["extra"]["anchor_expansions"] > 0
    assert first["stats"]["extra"]["auxiliary_expansions"] > 0
    assert np.array_equal(first["path"][0], [0, 0])
    assert np.array_equal(first["path"][-1], [1, 0])
    assert _certified(valid, first["path"])


def test_auxiliary_minimum_above_w2_times_anchor_is_rejected():
    result = _run(lambda q: True, lambda q: 1000.0, _config(max_expansions=3))
    assert result["status"] == "TIMEOUT"
    extra = result["stats"]["extra"]
    assert extra["auxiliary_denied_turns"] > 0
    assert extra["auxiliary_pops"] == 0


def test_disabling_auxiliary_returns_frozen_search():
    assert _mha.make_mha_search(None, {"mha": {"enabled": False}}) is lattice_search
    args = (lambda q: _wall(q, 0.5), [(0, 1), (0, 1)], (0, 0), [(1, 0)], _config(), time.monotonic() + 10)
    found = _mha.mha_search(*args)
    frozen = lattice_search(*args)
    assert found["status"] == frozen["status"] == "PLANNED"
    assert np.asarray(found["path"], dtype="<f8").tobytes() == np.asarray(frozen["path"], dtype="<f8").tobytes()
    assert found["cost"] == frozen["cost"] and found["stats"] == frozen["stats"]


def test_negative_control_missing_interior_checks_crosses_sealed_wall(monkeypatch):
    workspace = lambda q: np.linalg.norm(q - [1, 0])
    checked = _run(_wall, workspace)
    assert checked["status"] == "PLAN_INFEASIBLE" and checked["reason"] == "LATTICE_EXHAUSTED"
    monkeypatch.setattr(_mha, "bisection_order", lambda n: [])
    mutant = _run(_wall, workspace)
    assert mutant["status"] == "PLANNED"
    assert all(_wall(q) for q in mutant["path"])
    assert not _certified(_wall, mutant["path"])
