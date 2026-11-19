"""Reject an unchecked near-collinear merge through a thin forbidden region."""
import time

import numpy as np
import scoop.planner.postprocess as postprocess

from scoop.planner.postprocess import PostConfig, certify, optimise
from test_lattice_toy import Boxes, LIMITS2


def test_near_collinear_merge_preserves_a_certified_detour():
    world = Boxes(LIMITS2, [((0.45, -1e-9), (0.55, 1e-9))])
    path = [np.array(q, dtype=float) for q in ((0, 0), (0.5, 2e-8), (1, 0))]
    assert certify(path, world.edge)
    # The endpoints' straight edge is blocked; the small bend is necessary.
    assert not world.edge(path[0], path[-1])
    result, _ = optimise(path, world.edge, lambda: world.calls,
                         np.random.default_rng(1), PostConfig(joint_weights=(1., 1.)),
                         time.monotonic()+30)
    assert certify(result, world.edge)
    np.testing.assert_array_equal(result[0], path[0])
    np.testing.assert_array_equal(result[-1], path[-1])


def test_straight_path_needs_no_optimizer_predicate_calls():
    def forbidden_edge(a, b):
        raise AssertionError("A minimum straight path needs no optimization queries")
    path = [np.array((0., 0.)), np.array((1., .3))]
    result, info = optimise(path, forbidden_edge, lambda: 0, np.random.default_rng(1),
                            PostConfig(joint_weights=(1., 1.)), time.monotonic()+30)
    np.testing.assert_array_equal(result, path)
    assert info["post_predicate_calls"] == 0


def test_zero_predicate_budget_preserves_all_raw_waypoints():
    path = np.array(((0., 0.), (.25, 0.), (.5, 0.), (1., 1.)))
    def forbidden_edge(a, b):
        raise AssertionError("P0 must not run optimizer checks")
    result, info = optimise(path, forbidden_edge, lambda: 0, np.random.default_rng(1),
                            PostConfig(max_predicate_calls=0, joint_weights=(1., 1.)), time.monotonic()+30)
    np.testing.assert_array_equal(result, path)
    assert info["post_predicate_calls"] == 0 and info["post_budget_exhausted"]


def test_reference_edge_detects_extra_frozen_midpoint_checks():
    from scoop.config import CONFIG
    from scoop.planner.joint import StateChecker
    from scoop.planner.registry import _reference_edge

    a, b = np.array((0.,)), np.array((.4,))
    n = int(np.ceil(np.max(np.abs(b-a))/CONFIG.edge_step_rad))
    points = np.linspace(a, b, n+1)
    overshoot = np.flatnonzero(np.abs(np.diff(points[:, 0])) > CONFIG.edge_step_rad)
    assert len(overshoot) > 0
    i = int(overshoot[0])
    center = float((points[i, 0]+points[i+1, 0])/2)

    class FrozenSampler:
        edge = StateChecker.edge
        calls = 0
        def valid(self, q):
            self.calls += 1
            return abs(float(q[0])-center) > 1e-9

    checker = FrozenSampler()
    assert checker.edge(a, b)
    assert not certify(points, checker.edge)
    assert not _reference_edge(checker, a, b)
    from tools.compare_planners import check_reference_points
    certificate = check_reference_points(checker, points)
    assert certificate["passed"] is True
    assert certificate["strict_midpoint_ok"] is False
    assert certificate["strict_midpoint_failures"] > 0
    assert certificate["strict_midpoints_are_gate"] is False
    changed = points.copy()
    changed[0, 0] = center
    rejected = check_reference_points(checker, changed)
    assert rejected["passed"] is False and rejected["invalid_point_count"] > 0
    assert rejected["point_predicate_calls"] == len(changed)


def test_invalid_partial_stage_rolls_back_and_charges_checks(monkeypatch):
    world = Boxes(LIMITS2, [((.45, -1.), (.55, .62)), ((.45, .78), (.55, 2.))])
    path = [np.array(q) for q in ((0., 0.), (.4, .7), (.6, .7), (1., 0.))]
    assert certify(path, world.edge)
    def invalid_partial(path, edge, rng, cfg, budget_left, deadline):
        return [path[0], path[-1]], 1
    monkeypatch.setattr(postprocess, "partial_shortcut", invalid_partial)
    before = world.calls
    result, info = optimise(path, world.edge, lambda: world.calls,
                            np.random.default_rng(1), PostConfig(joint_weights=(1., 1.)), time.monotonic()+30)
    after = world.calls
    assert info["post_predicate_calls"] == after-before
    assert "partial_shortcut" in info["post_rollback_stages"]
    assert info["partial_accepted"] == 0 and info["partial_accepted_before_rollback"] == 1
    assert certify(result, world.edge)
