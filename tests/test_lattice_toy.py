"""Toy checks for the lattice search and path optimisation (no MuJoCo, can fail)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from scoop.planner.lattice import LatticeConfig, lattice_search
from scoop.planner.postprocess import PostConfig, certify, optimise, drop_collinear


class Boxes:
    """Point predicate: valid outside every axis-aligned box and inside the limits."""

    def __init__(self, limits, boxes):
        self.limits = np.asarray(limits, dtype=float)
        self.boxes = [(np.asarray(a, float), np.asarray(b, float)) for a, b in boxes]
        self.calls = 0

    def valid(self, q):
        self.calls += 1
        q = np.asarray(q, dtype=float)
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            return False
        return not any(np.all(q >= a) and np.all(q <= b) for a, b in self.boxes)

    def edge(self, a, b, step=0.02):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        return all(self.valid(q) for q in np.linspace(a, b, n + 1))


def cfg2(**kw):
    base = dict(step_rad=0.1, epsilon=1.0, joint_weights=(1.0, 1.0), goal_connect_rad=0.15)
    base.update(kw)
    return LatticeConfig(**base)


WALL_WITH_GAP = [((0.45, -1.0), (0.55, 0.62)), ((0.45, 0.78), (0.55, 2.0))]
FULL_WALL = [((0.45, -1.0), (0.55, 2.0))]
LIMITS2 = [(-1.0, 2.0), (-1.0, 2.0)]


def run(world, start, goal, cfg):
    return lattice_search(world.valid, world.limits, start, [goal], cfg, time.monotonic() + 30)


def test_free_space_lazy_and_eager_reach_the_exact_goal_with_equal_optimal_cost():
    w = Boxes(LIMITS2, [])
    a = run(w, (0, 0), (0.93, 0.41), cfg2(lazy=True))
    b = run(Boxes(LIMITS2, []), (0, 0), (0.93, 0.41), cfg2(lazy=False))
    assert a["status"] == b["status"] == "PLANNED"
    assert np.allclose(a["path"][-1], (0.93, 0.41)) and np.allclose(a["path"][0], (0, 0))
    assert a["cost"] == pytest.approx(b["cost"], rel=1e-9)


def test_gap_is_found_and_every_edge_certifies():
    for lazy in (True, False):
        w = Boxes(LIMITS2, WALL_WITH_GAP)
        r = run(w, (0, 0), (1.0, 0.0), cfg2(lazy=lazy, epsilon=1.5))
        assert r["status"] == "PLANNED", r
        assert certify(r["path"], w.edge)
        crossing = [p for p in r["path"] if 0.45 <= p[0] <= 0.55]
        assert all(0.62 < p[1] < 0.78 for p in crossing)


def test_lazy_checks_fewer_states_than_eager_in_clutter():
    lazy, eager = Boxes(LIMITS2, WALL_WITH_GAP), Boxes(LIMITS2, WALL_WITH_GAP)
    run(lazy, (0, 0), (1.0, 0.0), cfg2(lazy=True, epsilon=1.5))
    run(eager, (0, 0), (1.0, 0.0), cfg2(lazy=False, epsilon=1.5))
    assert lazy.calls < eager.calls


def test_negative_control_blocked_world_is_not_planned():
    w = Boxes(LIMITS2, FULL_WALL)
    r = run(w, (0, 0), (1.0, 0.0), cfg2(lazy=True, epsilon=1.5))
    assert r["status"] == "PLAN_INFEASIBLE" and r["reason"] == "LATTICE_EXHAUSTED"


def test_negative_control_certify_rejects_a_path_through_the_wall():
    w = Boxes(LIMITS2, FULL_WALL)
    assert not certify([np.array((0.0, 0.0)), np.array((1.0, 0.0))], w.edge)


def test_seven_joints_free_space_is_deterministic():
    limits = [(-2.8, 2.8)] * 7
    goal = np.array([0.7, -0.4, 0.3, -1.1, 0.2, 0.9, -0.5])
    cfg = LatticeConfig(step_rad=0.1, epsilon=1.5, goal_connect_rad=0.3)
    r1 = run(Boxes(limits, []), np.zeros(7), goal, cfg)
    r2 = run(Boxes(limits, []), np.zeros(7), goal, cfg)
    assert r1["status"] == "PLANNED"
    assert len(r1["path"]) == len(r2["path"])
    assert all(np.array_equal(a, b) for a, b in zip(r1["path"], r2["path"]))


def test_optimise_shortens_a_staircase_and_keeps_validity():
    w = Boxes(LIMITS2, WALL_WITH_GAP)
    r = run(w, (0, 0), (1.0, 0.0), cfg2(lazy=True, epsilon=1.5))
    weights = np.ones(2)
    path, info = optimise(r["path"], w.edge, lambda: w.calls, np.random.default_rng(0),
                          PostConfig(joint_weights=(1.0, 1.0)), time.monotonic() + 30)
    assert certify(path, w.edge)
    assert info["weighted_length_after"] <= info["weighted_length_before"] + 1e-12
    assert len(path) <= len(drop_collinear(r["path"]))
    assert np.allclose(path[0], (0, 0)) and np.allclose(path[-1], (1.0, 0.0))


def test_optimise_removes_a_needless_single_joint_detour():
    w = Boxes(LIMITS2, [])
    detour = [np.array(p) for p in ((0, 0), (0.3, 0.5), (0.6, 0.5), (1.0, 0.0))]
    path, info = optimise(detour, w.edge, lambda: w.calls, np.random.default_rng(0),
                          PostConfig(joint_weights=(1.0, 1.0)), time.monotonic() + 30)
    assert max(p[1] for p in path) < 1e-9  # straight line once nothing blocks it
