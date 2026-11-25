"""Tests for reaching, joining and certifying offset search frontiers."""

from dataclasses import replace
import time

import numpy as np
import pytest

from scoop.planners.bidir_lattice import _Edges, _Node, _SpatialHash, bidir_search
from scoop.planners.lattice import LatticeConfig, lattice_search


def _pocket(*, wide=False):
    # The only entrance faces up, close to the goal and away from the start.
    right, top, aperture, goal = (
        (1.925, 0.48, (1.47, 1.86), (1.73, 0.29)) if wide
        else (1.47, 0.88, (1.09, 1.40), (1.22, 0.79))
    )
    limits = np.array([[-0.2, 2.2], [-0.7, top + 0.4]])
    start = np.array([0.0, 0.0])
    goals = np.array([goal])
    obstacles = (
        ((0.96, -0.48), (1.04, top)),
        ((0.96, -0.48), (right + 0.04, -0.39)),
        ((right - 0.04, -0.48), (right + 0.04, top)),
        ((0.96, top - 0.08), (aperture[0], top)),
        ((aperture[1], top - 0.08), (right + 0.04, top)),
    )
    config = LatticeConfig(step_rad=0.10, epsilon=1.0, joint_weights=(1.0, 1.0),
                           goal_connect_rad=0.45)
    return _box_predicate(obstacles), limits, start, goals, config


def _box_predicate(boxes):
    return lambda q: not any(np.all((lo <= q) & (q <= hi)) for lo, hi in boxes)


def _wall():
    # All lattice endpoints outside the wall are valid. Checking only
    # endpoints of a crossing does not detect the thin wall.
    limits = np.array([[0.0, 1.0], [-0.1, 0.1]])
    start = np.array([0.0, 0.0])
    goals = np.array([[1.0, 0.0]])
    config = LatticeConfig(step_rad=0.1, joint_weights=(1.0, 1.0), goal_connect_rad=0.25)
    return _box_predicate([((0.45, -1.0), (0.55, 1.0))]), limits, start, goals, config


def _frozen_samples(a, b, step):
    n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
    return np.linspace(a, b, n + 1)


def _certified(args, path):
    valid, limits, _, _, cfg = args
    return all(
        np.all((q >= limits[:, 0]) & (q <= limits[:, 1])) and valid(q)
        for a, b in zip(path, path[1:])
        for q in _frozen_samples(a, b, cfg.edge_step_rad)
    )


def test_pocket_is_found_with_fewer_total_expansions():
    args = _pocket()
    baseline = lattice_search(*args, time.monotonic() + 10)
    result = bidir_search(*args, time.monotonic() + 10)
    assert baseline["status"] == result["status"] == "PLANNED"
    assert result["stats"]["expansions"] < baseline["stats"]["expansions"]
    assert _certified(args, result["path"])
    assert np.array_equal(result["path"][0], args[2])
    assert np.array_equal(result["path"][-1], args[3][0])
    path = result["path"]
    assert result["cost"] == pytest.approx(sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:])))
    extra = result["stats"]["extra"]
    assert extra["connection_rejects"] > 0
    assert 0 <= extra["forward_expansions"] - extra["backward_expansions"] <= 1


def test_both_planners_certify_the_wider_pocket():
    args = _pocket(wide=True)
    for search in (lattice_search, bidir_search):
        result = search(*args, time.monotonic() + 10)
        assert result["status"] == "PLANNED"
        assert _certified(args, result["path"])


def test_closed_wall_exhausts_both_frontiers():
    result = bidir_search(*_wall(), time.monotonic() + 10)
    assert (result["status"], result["reason"]) == ("PLAN_INFEASIBLE", "LATTICE_EXHAUSTED")
    assert result["path"] is None
    assert result["stats"]["extra"]["forward_expansions"] > 1
    assert result["stats"]["extra"]["backward_expansions"] > 1


def test_negative_control_bypassing_edges_returns_an_uncertified_path(monkeypatch):
    args = _wall()
    monkeypatch.setattr(_Edges, "check", lambda self, a, b: True)
    result = bidir_search(*args, time.monotonic() + 10)
    assert result["status"] == "PLANNED"
    assert all(args[0](q) for q in result["path"])
    assert not _certified(args, result["path"])


def test_path_cost_and_search_statistics_are_deterministic():
    args = _pocket()
    first = bidir_search(*args, time.monotonic() + 10)
    second = bidir_search(*args, time.monotonic() + 10)
    assert first["status"] == second["status"] == "PLANNED"
    for key in ("status", "reason", "cost", "stats"):
        assert first[key] == second[key]
    assert np.asarray(first["path"]).tobytes() == np.asarray(second["path"]).tobytes()


def test_uses_reachable_exact_goal_from_its_own_lattice():
    valid, _, start, _, config = _wall()
    limits = np.array([[0.0, 1.0], [-0.1, 1.0]])
    # The joint heuristic favors the closer goal across the wall initially.
    goals = np.array([[0.65, 0.0], [0.36, 0.73]])
    args = valid, limits, start, goals, config
    result = bidir_search(*args, time.monotonic() + 10)
    assert result["status"] == "PLANNED"
    assert result["stats"]["extra"]["closed_goal_roots"] == [0, 1]
    assert np.array_equal(result["path"][-1], goals[1])
    assert _certified(args, result["path"])


def test_deadline_and_combined_expansion_limit():
    *problem, config = _pocket()
    expired = bidir_search(*problem, config, time.monotonic() - 1)
    assert expired["status"] == "TIMEOUT"
    assert expired["reason"] == "LATTICE_SEARCH_BUDGET"
    assert expired["stats"]["expansions"] == 0
    capped = bidir_search(*problem, replace(config, max_expansions=2), time.monotonic() + 10)
    assert capped["status"] == "TIMEOUT"
    assert capped["reason"] == "LATTICE_EXPANSION_LIMIT"
    assert capped["stats"]["expansions"] == 2
    assert capped["stats"]["extra"]["forward_expansions"] == 1
    assert capped["stats"]["extra"]["backward_expansions"] == 1


def test_every_returned_edge_was_checked_in_traversal_direction(monkeypatch):
    args = (lambda q: True, [[0.0, 1.2]], [0.0], [[1.03]],
            LatticeConfig(step_rad=0.1, joint_weights=(1.0,), goal_connect_rad=0.19))
    checked = set()
    original = _Edges.check

    def record(self, a, b):
        checked.add((a.tobytes(), b.tobytes()))
        return original(self, a, b)

    monkeypatch.setattr(_Edges, "check", record)
    result = bidir_search(*args, time.monotonic() + 10)
    assert result["status"] == "PLANNED"
    assert result["stats"]["extra"]["backward_expansions"] > 1
    path = result["path"]
    assert {(a.tobytes(), b.tobytes()) for a, b in zip(path, path[1:])} <= checked


def test_neighbor_hash_matches_brute_force_and_breaks_ties_by_close_order():
    q = np.array([0.1, -0.2, 0.0])
    points = ([0.6, -0.2, 0.0], [-0.4, -0.2, 0.0], [0.1, -0.2, -0.5],
              [0.1, -0.21, 0.0], [0.61, -0.2, 0.0], [0.59, 0.29, 0.49],
              [0.6, 0.7, 0.0])
    nodes = [_Node(np.asarray(p), 0.0, None, i) for i, p in enumerate(points)]
    index = _SpatialHash(0.5, dim=3)
    for node in nodes:
        index.add(node)
    reference = sorted(
        (node for node in nodes if np.max(np.abs(node.q - q)) <= 0.5),
        key=lambda node: (np.linalg.norm(node.q - q), node.closed_order),
    )[:3]
    assert len(reference) == 3
    assert [node.closed_order for node in index.closest(q)] == [node.closed_order for node in reference]
