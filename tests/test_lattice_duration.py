"""Integration controls for the Lazy A* duration planner wrapper."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scoop.checking.state import StateChecker
from scoop.core.io import read, write
from scoop.planners import _lattice_duration as duration
from scoop.planners import _lean
from scoop.planners import rrt_connect
from scoop.planners.bidir_lattice import bidir_search
from scoop.planners.jumps import jump_search
from scoop.planners.lattice import lattice_search


SEED = 20261110


class ToyChecker:
    edge = StateChecker.edge
    goal_rng_draws = []

    def __init__(self, spec):
        self.spec = spec
        self.calls = 0
        self.q0 = np.zeros(7)
        self.limits = np.array([[-0.1, 0.6], [-0.3, 0.3], *([[0.0, 0.0]] * 5)])
        self.body = 0
        self.data = SimpleNamespace(xpos=np.zeros((1, 3)))

    def goal_states(self, rng, deadline):
        self.goal_rng_draws.append(rng.random())
        return [np.array([0.4, 0, 0, 0, 0, 0, 0])]

    def valid(self, q):
        self.calls += 1
        in_wall = 0.15 <= q[0] <= 0.25 and abs(q[1]) < 0.08
        return not (self.spec["wall"] and in_wall)

    def set(self, q):
        self.data.xpos[0] = q[:3]
        return q[:3].copy(), np.array([1.0, 0.0, 0.0, 0.0])

    def report(self):
        return dict(state_queries=self.calls)


@pytest.fixture
def checker(monkeypatch):
    pytest.importorskip("scoop.optimize.duration_post", exc_type=ModuleNotFoundError)
    monkeypatch.setattr(ToyChecker, "goal_rng_draws", [])
    monkeypatch.setattr(_lean, "StateChecker", ToyChecker)
    monkeypatch.setattr(duration, "StateChecker", ToyChecker)
    monkeypatch.setattr(rrt_connect, "StateChecker", ToyChecker)
    return ToyChecker


@pytest.mark.parametrize("wall", [False, True], ids=["direct", "detour"])
def test_duration_preserves_lean_search_before_postprocessing(checker, wall, tmp_path):
    baseline = tmp_path / "lean"
    changed = tmp_path / "duration"
    spec = dict(wall=wall, baseline_speed=0.1, how={})
    settings = {"post": {"partial_attempts": 0}, "budget_s": 10.0}
    duration_settings = deepcopy(settings)
    duration_settings["post"]["objective"] = "duration"
    for directory in (baseline, changed):
        directory.mkdir()
        write(directory / "spec.json", spec)

    _lean.plan_lazy_astar_lean(baseline, SEED, settings)
    duration.plan_lazy_astar_duration(changed, SEED, duration_settings)

    assert duration_settings == {**settings, "post": {**settings["post"], "objective": "duration"}}
    old = read(baseline / "joint_plan.json")
    new = read(changed / "joint_plan.json")
    assert old["status"] == new["status"] == "PLANNED"
    for key in ("reason", "goal_count", "goal_set_sha256", "goal_generation_called",
                "search_predicate_calls", "raw_waypoints", "raw_path_sha256", "lattice_config",
                "prefilled_states", "post_config"):
        assert new[key] == old[key], key
    assert checker.goal_rng_draws == [np.random.default_rng(SEED).random()] * 2
    assert new["post_objective"] == "duration"
    assert new["duration_search"] == "lattice"
    assert (baseline / "raw_search_path.npy").read_bytes() == (changed / "raw_search_path.npy").read_bytes()
    if not wall:
        assert new["reason"] == "DIRECT_JOINT_EDGE"
        assert (baseline / "planned.npz").read_bytes() == (changed / "planned.npz").read_bytes()
    else:
        assert new["prefilled_states"] > 0
        assert new["duration_segment_evaluations"] > 0


def test_duration_preserves_handoff_budget_and_goal_reporting(checker, tmp_path):
    baseline = tmp_path / "lean"
    changed = tmp_path / "duration"
    spec = dict(wall=True, baseline_speed=0.1, how={})
    settings = {"handoff_calls": 1, "post": {"max_predicate_calls": 0}, "budget_s": 10.0}
    for directory in (baseline, changed):
        directory.mkdir()
        write(directory / "spec.json", spec)

    _lean.plan_lazy_astar_lean(baseline, SEED, settings)
    duration.plan_lazy_astar_duration(changed, SEED, settings)

    old = read(baseline / "joint_plan.json")
    new = read(changed / "joint_plan.json")
    assert old["handoff"] is new["handoff"] is True
    assert new["goal_set_sha256"] == new["handoff_goal_set_sha256"] == old["goal_set_sha256"]
    assert new["status"] == old["status"] == "PLANNED"
    for key in ("handoff_pre_calls", "handoff_rrt_calls", "search_predicate_calls",
                "frozen_shortcut_predicate_calls", "raw_path_sha256", "state_queries"):
        assert new[key] == old[key], key
    assert (baseline / "planned.npz").read_bytes() == (changed / "planned.npz").read_bytes()


def test_duration_rejects_uncertified_path(checker, monkeypatch, tmp_path):
    write(tmp_path / "spec.json", dict(wall=True, baseline_speed=0.1, how={}))

    def unchecked_search(valid, limits, start, goals, cfg, deadline):
        return dict(status="PLANNED", reason="UNCHECKED_TEST_PATH",
                    stats={}, cost=None, path=[start, goals[0]])

    monkeypatch.setattr(duration, "lattice_search", unchecked_search)
    duration.plan_lazy_astar_duration(tmp_path, SEED, {"post": {"max_predicate_calls": 0}})
    report = read(tmp_path / "joint_plan.json")
    assert report["status"] == "PLAN_INVALID"
    assert report["reason"] == "POSTPROCESS_CERTIFICATION_FAILED"
    assert not (tmp_path / "planned.npz").exists()


def test_search_selection_and_post_configuration_are_explicit(tmp_path):
    assert duration._search_variant(tmp_path, SEED, {}) == ("lattice", lattice_search)
    assert duration._search_variant(tmp_path, SEED, {"duration": {"search": "bidir"}}) == ("bidir", bidir_search)
    assert duration._search_variant(tmp_path, SEED, {"duration": {"search": "mha"}, "mha": {"enabled": False}}) == (
        "mha", lattice_search
    )
    variant, jumps = duration._search_variant(
        tmp_path, SEED, {"duration": {"search": "jumps"}, "jumps": {"jumps": 5, "r_min": 0.4, "r_max": 0.8}}
    )
    assert variant == "jumps"
    assert jumps.func is jump_search and jumps.keywords == {"jumps": 5, "r_min": 0.4, "r_max": 0.8, "seed": SEED}
    with pytest.raises(ValueError, match=r"duration\.search"):
        duration.plan_lazy_astar_duration(tmp_path, SEED, {"duration": {"search": "bogus"}})
    with pytest.raises(ValueError, match=r"post\.objective"):
        duration.plan_lazy_astar_duration(tmp_path, SEED, {"post": {"objective": "other"}})
