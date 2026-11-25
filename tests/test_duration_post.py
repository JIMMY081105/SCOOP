"""Duration, certification and negative controls for duration shortcutting."""

from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np
import pytest

from scoop.checking.cached import CachedChecker
from scoop.checking.clearance_lean import lean_clearance_rule
from scoop.core.config import CONFIG
from scoop.optimize import duration_post, shortcut_cached
from scoop.optimize.shortcut import PostConfig, certify
from scoop.optimize.timing import finalize


SPEC = {"baseline_speed": 0.2, "how": {"speed_scale": 0.5}}
BUDGET = PostConfig(joint_weights=(1.0, 1.0), partial_attempts=20)


class ToyGeometry:
    def __init__(self, hand=None, body=None, valid=None):
        self.hand_position = hand or (lambda q: np.zeros(3))
        self.body_position = body or (lambda q: np.zeros(3))
        self.valid_state = valid or (lambda q: True)
        self.calls = 0
        self.body = 0
        self.data = SimpleNamespace(xpos=np.zeros((1, 3)))

    def set(self, q):
        self.data.xpos[self.body] = self.body_position(q)
        return np.asarray(self.hand_position(q)), np.array([1.0, 0.0, 0.0, 0.0])

    def valid(self, q):
        self.calls += 1
        return self.valid_state(q)

    def report(self):
        return {"state_queries": self.calls}


class ToyProbe:
    margin = 0.002

    def clearance(self, q):
        return 0.001 if 0.4 <= q[0] <= 0.6 and q[1] < 0.15 else self.margin

    def min_clearance(self, path):
        return min(map(self.clearance, path))


def _run(path, geometry, probe=None, budget=BUDGET, deadline=None):
    cached = CachedChecker(geometry)
    return duration_post._optimise_strict_duration(
        path, cached, probe, SPEC, geometry, budget,
        np.random.default_rng(1), time.monotonic() + 30 if deadline is None else deadline,
    )


@pytest.mark.parametrize(
    ("distance", "hand_factor", "body_factor", "expected"),
    [
        (0.0, 0, 0, CONFIG.minimum_segment_s),
        (0.04, 0, 0, 0.04 / CONFIG.joint_speed_rad_s),
        (0.04, 2, 1, 0.04 * 2 / (0.1 * CONFIG.speed_reserve)),
        (0.04, 1, 3, 0.04 * 3 / (0.1 * CONFIG.speed_reserve)),
    ],
)
def test_segment_duration_motion_limits(distance, hand_factor, body_factor, expected):
    geometry = ToyGeometry(
        hand=lambda q: [hand_factor * q[0], 0, 0],
        body=lambda q: [0, body_factor * q[0], 0],
    )
    actual = duration_post.segment_duration([0, 0], [distance, 0], geometry, SPEC)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_path_duration_matches_finalize_and_detects_joint_speed_change(tmp_path, monkeypatch):
    geometry = ToyGeometry(
        hand=lambda q: [0.003 * np.sin(q[0]), q[1] ** 2, 0],
        body=lambda q: [0.002 * q[0], q[1] ** 2, q[0] * q[1]],
    )
    path = np.array([(0.0, 0.0), (0.21, 0.0), (0.27, 0.41), (0.27, 0.41), (0.68, 0.28)])
    report = {}
    finalize(tmp_path, SPEC, geometry, path, report, time.monotonic(), __file__, "toy")
    calculated = duration_post.path_duration(path, geometry, SPEC)
    assert calculated == pytest.approx(report["duration_s"], abs=1e-9, rel=0)
    monkeypatch.setattr(duration_post, "CONFIG", replace(CONFIG, joint_speed_rad_s=0.36))
    wrong = duration_post.path_duration(path, geometry, SPEC)
    assert abs(wrong - report["duration_s"]) > 1e-9


def test_duration_rejects_a_shorter_joint_path_that_takes_longer(monkeypatch):
    geometry = ToyGeometry(hand=lambda q: [0, 0, 8 * q[0] * (1 - q[0]) * (1 - q[1])])
    path = np.array([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)])
    cached = CachedChecker(geometry)
    lean, _ = shortcut_cached.optimise(path, cached, np.random.default_rng(1), BUDGET,
                                       time.monotonic() + 30)
    np.testing.assert_array_equal(lean, path[[0, -1]])

    result, info = _run(path, geometry)
    repeat, _ = _run(path, geometry)
    np.testing.assert_array_equal(result, path)
    np.testing.assert_array_equal(repeat, result)
    assert not info["post_budget_exhausted"] and not info["post_deadline_exhausted"]
    original_duration = duration_post.path_duration(path, geometry, SPEC)
    actual_duration = duration_post.path_duration(result, geometry, SPEC)
    lean_duration = duration_post.path_duration(lean, geometry, SPEC)
    assert actual_duration <= original_duration
    assert actual_duration < lean_duration

    monkeypatch.setattr(duration_post, "_duration_improves", lambda new, old: new > old + 1e-6)
    inverted, _ = _run(path, geometry)
    np.testing.assert_array_equal(inverted, path[[0, -1]])
    assert duration_post.path_duration(inverted, geometry, SPEC) > original_duration


@pytest.mark.parametrize("restriction", ["none", "collision", "clearance"])
def test_delete_waypoints_preserves_edge_and_lean_clearance_certificates(monkeypatch, restriction):
    path = np.array([(0.0, 0.0), (0.5, 0.8), (1.0, 0.0)])
    geometry = ToyGeometry(valid=lambda q: restriction != "collision"
                           or not (0.4 <= q[0] <= 0.6 and q[1] < 0.15))
    cached = CachedChecker(geometry)
    probe = ToyProbe() if restriction == "clearance" else None
    assert certify(path, cached.edge)
    direct = path[[0, -1]]
    assert duration_post.path_duration(direct, geometry, SPEC) < duration_post.path_duration(path, geometry, SPEC)
    assert cached.edge(*direct) == (restriction != "collision")
    if probe is not None:
        assert not lean_clearance_rule(probe, cached)(direct, path)

    def unchanged(path, cached, rng, budget, deadline, accept):
        # Isolate the sixth stage, since the earlier greedy stage can remove this waypoint.
        return list(path), {"post_stages": []}

    monkeypatch.setattr(duration_post, "optimise", unchanged)
    result, info = _run(path, geometry, probe)
    delete = info["post_stages"][-1]
    assert delete["name"] == "delete_waypoints"
    assert delete["certified"]
    assert certify(result, cached.edge)
    if restriction == "none":
        np.testing.assert_array_equal(result, direct)
        assert info["deleted_waypoints"] == 1
    else:
        np.testing.assert_array_equal(result, path)
        assert info["deleted_waypoints"] == 0


def test_duration_optimizer_rolls_back_uncertified_partial_stage(monkeypatch):
    path = np.array([(0.0, 0.0), (0.4, 0.7), (0.6, 0.7), (1.0, 0.0)])
    geometry = ToyGeometry(valid=lambda q: abs(q[0] - 0.5) > 0.05 or 0.62 <= q[1] <= 0.78)
    cached = CachedChecker(geometry)
    assert certify(path, cached.edge)
    assert not cached.edge(path[0], path[-1])

    def invalid_partial(path, replace, rng, cfg, budget_left, deadline, accept):
        return [path[0], path[-1]], 1

    monkeypatch.setattr(shortcut_cached, "_partial_shortcut", invalid_partial)
    result, info = _run(path, geometry)
    assert certify(result, cached.edge)
    assert "partial_shortcut" in info["post_rollback_stages"]
    assert info["partial_accepted"] == 0
    assert info["partial_accepted_before_rollback"] == 1


@pytest.mark.parametrize("exit_rule", ["direct", "budget", "deadline"])
def test_duration_optimizer_leaves_path_unmodified_when_unavailable(exit_rule):
    path = np.array([(0.0, 0.0), (0.5, 0.8), (1.0, 0.0)])
    if exit_rule == "direct":
        path = path[[0, -1]]
    budget = replace(BUDGET, max_predicate_calls=0) if exit_rule == "budget" else BUDGET
    deadline = time.monotonic() - 1 if exit_rule == "deadline" else None
    geometry = ToyGeometry(valid=lambda q: pytest.fail("Skipped stages must not query validity"))
    result, info = _run(path, geometry, budget=budget, deadline=deadline)
    np.testing.assert_array_equal(result, path)
    assert info["post_predicate_calls"] == geometry.calls == 0
    assert info["deleted_waypoints"] == 0
    assert info["post_budget_exhausted"] == (exit_rule == "budget")
    assert info["post_deadline_exhausted"] == (exit_rule == "deadline")

def test_partial_shortcut_straightens_one_joint_without_colliding():
    path = np.array([(0.0, 0.0, 0.0), (0.5, 0.8, 1.6), (1.0, 0.0, 0.0)])
    geometry = ToyGeometry(valid=lambda q: abs(q[0] - 0.5) > 0.1 or q[1] >= 0.35)
    cached = CachedChecker(geometry)
    assert certify(path, cached.edge)
    assert not cached.edge(path[0], path[-1])

    class ScriptedRng:
        def __init__(self):
            self.draws = iter([0, 0, 2])

        def integers(self, low, high):
            draw = next(self.draws)
            assert low <= draw < high
            return draw

    budget = replace(BUDGET, joint_weights=(1.0, 1.0, 1.0), partial_attempts=1, dense_step_rad=2.0)
    result, info = duration_post._optimise_strict_duration(
        path, cached, None, SPEC, geometry, budget, ScriptedRng(), time.monotonic() + 30
    )
    expected = path.copy()
    expected[1, 2] = 0.0
    np.testing.assert_array_equal(result, expected)
    assert certify(result, cached.edge)
    assert info["partial_accepted"] == 1
    assert info["weighted_length_after"] < info["weighted_length_before"]
    assert duration_post.path_duration(result, geometry, SPEC) < duration_post.path_duration(path, geometry, SPEC)


def _run_two_stage(path, cached, budget=BUDGET):
    return duration_post.optimise_duration(
        path, cached, None, SPEC, cached.g, budget, np.random.default_rng(1), time.monotonic() + 30,
    )


def test_two_stage_on_equal_duration_keeps_the_exact_frozen_lean_path():
    path = np.array([(0.0, 0.0), (0.5, 0.8), (1.0, 0.0)])
    frozen, frozen_info = shortcut_cached.optimise(
        path, CachedChecker(ToyGeometry()), np.random.default_rng(1), BUDGET, time.monotonic() + 30,
    )
    result, info = _run_two_stage(path, CachedChecker(ToyGeometry()))
    np.testing.assert_array_equal(result, frozen)
    stages = info["duration_two_stage"]
    assert stages["lean_path_sha256"] == duration_post._path_sha256(frozen)
    assert stages["lean_predicate_calls"] == frozen_info["post_predicate_calls"]
    assert stages["duration_predicate_calls"] == 0
    assert stages["duration_candidate_s"] == stages["lean_duration_s"]
    assert stages["selected"] == "lean"


def test_two_stage_starts_strict_from_lean_with_remaining_predicate_budget(monkeypatch):
    path = np.array([(0.0, 0.0), (0.25, 0.55), (0.5, 0.8), (1.0, 0.0)])
    lean = path[[0, 2, 3]]
    cached = CachedChecker(ToyGeometry())
    expected_cfg = replace(BUDGET, max_predicate_calls=100)
    frozen = shortcut_cached.optimise
    seen = []

    def prefix_or_strict(points, cached, rng, cfg, deadline, accept):
        seen.append((np.asarray(points).copy(), cfg.max_predicate_calls))
        if len(seen) == 1:
            cached.valid(points[0])
            return frozen(lean, cached, rng, replace(cfg, max_predicate_calls=0), deadline, accept)
        return frozen(points, cached, rng, cfg, deadline, accept)

    monkeypatch.setattr(duration_post, "optimise", prefix_or_strict)
    result, info = _run_two_stage(path, cached, expected_cfg)
    stages = info["duration_two_stage"]
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0][0], path)
    np.testing.assert_array_equal(seen[1][0], lean)
    assert seen[1][1] == expected_cfg.max_predicate_calls - stages["lean_predicate_calls"]
    assert stages["selected"] == "duration"
    assert stages["duration_candidate_s"] < stages["lean_duration_s"]
    assert info["post_predicate_calls"] <= expected_cfg.max_predicate_calls
    assert info["post_predicate_calls"] == stages["lean_predicate_calls"] + stages["duration_predicate_calls"]
    np.testing.assert_array_equal(result, path[[0, -1]])
    assert certify(result, cached.edge)


def test_two_stage_hard_cap_stops_inside_an_edge_without_caching_a_false_result():
    path = np.array([(0.0, 0.0), (0.5, 0.8), (1.0, 0.0)])
    cfg = replace(BUDGET, max_predicate_calls=3)
    uncapped, uncapped_info = shortcut_cached.optimise(
        path, CachedChecker(ToyGeometry()), np.random.default_rng(1), cfg, time.monotonic() + 30,
    )
    assert uncapped_info["post_predicate_calls"] > cfg.max_predicate_calls
    np.testing.assert_array_equal(uncapped, path[[0, -1]])

    cached = CachedChecker(ToyGeometry())
    result, info = _run_two_stage(path, cached, cfg)
    stages = info["duration_two_stage"]
    np.testing.assert_array_equal(result, path)
    assert cached.calls == info["post_predicate_calls"] == cfg.max_predicate_calls
    assert stages["budget_interruptions"] >= 1
    assert stages["duration_status"] == "NO_PREDICATE_BUDGET"
    key = (path[0].tobytes(), path[-1].tobytes())
    assert key not in cached.edge_cache
    assert cached.edge(path[0], path[-1])


def test_two_stage_rejects_a_duration_candidate_that_fails_frozen_certification(monkeypatch):
    path = np.array([(0.0, 0.0), (0.5, 0.8), (1.0, 0.0)])

    def checker():
        geometry = ToyGeometry(valid=lambda q: abs(q[0] - 0.5) > 0.1 or q[1] >= 0.35)
        cached = CachedChecker(geometry)
        assert certify(path, cached.edge)
        return cached

    lean, _ = shortcut_cached.optimise(path, checker(), np.random.default_rng(1), BUDGET,
                                      time.monotonic() + 30)

    def invalid(points, *rest):
        return [points[0], points[-1]], {"post_deadline_exhausted": False}

    monkeypatch.setattr(duration_post, "_optimise_strict_duration", invalid)
    result, info = _run_two_stage(path, checker())
    np.testing.assert_array_equal(result, lean)
    stages = info["duration_two_stage"]
    assert stages["lean_certified"]
    assert stages["duration_certified"] is False
    assert stages["duration_status"] == "CERTIFICATE_FAILED"
    assert stages["selected"] == "lean"


@pytest.mark.parametrize("stage_name", ["optimise", "_optimise_strict_duration"])
def test_two_stage_reports_a_deadline_in_either_branch(monkeypatch, stage_name):
    stage = getattr(duration_post, stage_name)
    path = np.array([(0.0, 0.0), (0.5, 0.8), (1.0, 0.0)])

    def ended(*args):
        result, info = stage(*args)
        return result, {**info, "post_deadline_exhausted": True}

    monkeypatch.setattr(duration_post, stage_name, ended)
    _, info = _run_two_stage(path, CachedChecker(ToyGeometry()))
    stages = info["duration_two_stage"]
    assert info["post_deadline_exhausted"]
    assert stages["selected"] == "lean"
    assert stages["duration_status"] == "DEADLINE"
