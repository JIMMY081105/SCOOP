"""Paired RRT parity, bounded corridor and multistart controls on a wall."""

import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scoop.core.config import CONFIG
from scoop.planners import _hybrid, _rrt_plus, rrt_biased, rrt_connect
from scoop.planners.corridor import corridor_samples, corridor_search


def q(x, y):
    return np.array([x, y, 0.0, 0.0, 0.0, 0.0, 0.0])


class WallChecker:
    def __init__(self, spec):
        self.spec = spec
        self.q0 = q(-0.8, 0.0)
        self.limits = np.asarray([[-1.0, 1.0], [-1.0, 1.0]] + [[0.0, 0.0]] * 5)
        self.calls = 0
        self.goal_calls = 0
        self.body = 0
        self.data = SimpleNamespace(xpos=np.zeros((1, 3)))

    def set(self, state):
        hand = np.asarray([*state[:2], 0.0])
        self.data.xpos[0] = hand
        return hand, np.array([1.0, 0.0, 0.0, 0.0])

    def valid(self, state):
        self.calls += 1
        if np.any(state < self.limits[:, 0]) or np.any(state > self.limits[:, 1]):
            return False
        if abs(state[0]) < 0.08:
            return not self.spec.get("sealed") and state[1] > 0.28
        return True

    def edge(self, a, b):
        steps = max(1, int(np.ceil(np.max(np.abs(b - a)) / CONFIG.edge_step_rad)))
        return all(self.valid(state) for state in np.linspace(a, b, steps + 1))

    def goal_states(self, rng, deadline):
        self.goal_calls += 1
        rng.uniform(-1.0, 1.0, size=(6, 7))
        return [q(0.8, 0.0)]

    def report(self):
        return {"state_queries": self.calls}


class FlatProbe:
    def __init__(self, spec, margin):
        self.margin = margin
        self.calls = 0
        self.seconds = 0.0

    def clearance(self, state):
        self.calls += 1
        return self.margin

    def min_clearance(self, states):
        return min(self.clearance(state) for state in states)


@pytest.fixture
def toy(monkeypatch):
    for module in (_rrt_plus, rrt_biased, rrt_connect):
        monkeypatch.setattr(module, "StateChecker", WallChecker)
    monkeypatch.setattr(_rrt_plus, "LeanClearanceProbe", FlatProbe)
    return {"baseline_speed": 0.05, "how": {}}


def assert_safe(checker, path):
    assert path is not None
    assert np.array_equal(path[0], checker.q0)
    assert np.array_equal(path[-1], q(0.8, 0.0))
    assert all(checker.edge(a, b) for a, b in zip(path[:-1], path[1:]))


def test_zero_box_matches_frozen_search_and_nonzero_changes_a_detour(toy):
    changed = []
    for seed in range(6):
        frozen, reference, checker = rrt_connect.search(toy, seed, time.monotonic() + 5)
        zero, unchanged, zero_checker = rrt_biased.search(
            toy, seed, time.monotonic() + 5, p_box=0,
        )
        biased, alternate, biased_checker = rrt_biased.search(
            toy, seed, time.monotonic() + 5, p_box=0.5,
        )
        assert frozen["reason"] == zero["reason"] == biased["reason"] == "RRT_CONNECT"
        ref_bytes = np.asarray(reference, dtype="<f8").tobytes()
        assert ref_bytes == np.asarray(unchanged, dtype="<f8").tobytes()
        assert checker.calls == zero_checker.calls
        assert checker.goal_calls == zero_checker.goal_calls == biased_checker.goal_calls == 1
        assert_safe(biased_checker, alternate)
        changed.append(ref_bytes != np.asarray(alternate, dtype="<f8").tobytes())
    assert any(changed)


def test_precomputed_goal_reuse_keeps_the_first_tree_stream(toy):
    seed = 25
    _, expected, _ = rrt_biased.search(toy, seed, time.monotonic() + 5)
    checker = WallChecker(toy)
    assert checker.valid(checker.q0)
    rng = np.random.default_rng(seed)
    goals = checker.goal_states(rng, time.monotonic() + 5)
    _, actual, returned_checker = rrt_biased.search(
        toy, seed, time.monotonic() + 5,
        goals=goals, rng=rng, checker=checker, start_checked=True,
    )
    assert checker is returned_checker
    assert checker.goal_calls == 1
    assert np.asarray(expected).tobytes() == np.asarray(actual).tobytes()


def test_corridor_certifies_edges_and_enforces_membership_and_native_cap(toy):
    seed = [q(-0.8, 0), q(-0.2, 0.45), q(0.2, 0.45), q(0.8, 0)]
    goal = [seed[-1]]
    checker = WallChecker(toy)
    outcome = corridor_search(checker, seed, goal, time.monotonic() + 5, rho=0.2)
    assert outcome["status"] == "PLANNED"
    assert outcome["stats"]["predicate_calls"] == checker.calls
    assert not checker.edge(seed[0], seed[-1])
    assert_safe(checker, outcome["path"])
    samples = corridor_samples(seed)
    assert all(np.min(np.max(np.abs(samples - node), axis=1)) <= 0.2
               for node in outcome["path"])
    checker = WallChecker(toy)
    limited = corridor_search(checker, seed, goal, time.monotonic() + 5, K_c=1)
    assert limited["reason"] == "CORRIDOR_PREDICATE_LIMIT"
    assert limited["stats"]["predicate_calls"] == checker.calls == 1
    sealed = corridor_search(WallChecker({**toy, "sealed": True}), seed, goal,
                             time.monotonic() + 5)
    assert sealed["path"] is None


def run_planner(tmp_path, label, spec, plan, seed, **settings):
    out = tmp_path / label
    out.mkdir()
    (out / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    plan(out, seed, {"post": {"partial_attempts": 20, "objective": "duration"}, **settings})
    report = json.loads((out / "joint_plan.json").read_text(encoding="utf-8"))
    assert report["status"] == "PLANNED"
    return report, (out / "planned.npz").read_bytes()


def test_corridor_zero_radius_and_forced_failure_use_only_seed(toy, tmp_path):
    seed = 11
    settings = {"post": {"partial_attempts": 20, "objective": "duration"}}
    disabled, zero_bytes = run_planner(
        tmp_path, "zero", toy, _hybrid.plan_rrt_corridor, seed, rho=0.0,
    )
    failed, failed_bytes = run_planner(
        tmp_path, "cap", toy, _hybrid.plan_rrt_corridor, seed, K_c=1,
    )
    assert disabled["corridor_reason"] == "CORRIDOR_DISABLED"
    assert disabled["corridor_predicate_calls"] == 0
    assert failed["corridor_reason"] == "CORRIDOR_PREDICATE_LIMIT"
    assert failed["corridor_predicate_calls"] == 1
    assert disabled["goal_set_sha256"] == failed["goal_set_sha256"]
    assert disabled["corridor_selected"] == failed["corridor_selected"] == "seed"
    assert zero_bytes == failed_bytes

    baseline, raw, checker = rrt_connect.search(toy, seed, time.monotonic() + 5)
    post, margin, _, objective = _rrt_plus.post_settings(settings, "duration")
    path, _ = _rrt_plus.postprocess(raw, checker, toy, post, margin, objective,
                                    seed, time.monotonic() + 5, random_shortcut=False)
    independent = tmp_path / "independent_seed"
    independent.mkdir()
    _rrt_plus.finalize(independent, toy, checker, path, baseline, time.monotonic(),
                       Path(rrt_connect.__file__), "Seed control")
    assert (independent / "planned.npz").read_bytes() == zero_bytes


def test_multistart_first_matches_single_and_repeats_with_seed_control(toy, tmp_path):
    once, once_bytes = run_planner(tmp_path, "single", toy, _rrt_plus.plan_rrt_biased, 38, p_box=0.5)
    first, first_bytes = run_planner(
        tmp_path, "first", toy, _rrt_plus.plan_rrt_multistart, 38, p_box=0.5, max_starts=1,
    )
    assert once["goal_set_sha256"] == first["goal_set_sha256"]
    assert once["raw_path_sha256"] == first["raw_path_sha256"]
    assert once_bytes == first_bytes
    repeat_a, repeat_a_bytes = run_planner(
        tmp_path, "multi_a", toy, _rrt_plus.plan_rrt_multistart, 38,
    )
    repeat_b, repeat_b_bytes = run_planner(
        tmp_path, "multi_b", toy, _rrt_plus.plan_rrt_multistart, 38,
    )
    assert repeat_a["selected_start"] == repeat_b["selected_start"]
    assert len(repeat_a["trials"]) == len(repeat_b["trials"]) == 4
    assert repeat_a_bytes == repeat_b_bytes

    _, changed_bytes = run_planner(tmp_path, "seed_change", toy, _rrt_plus.plan_rrt_multistart, 39)
    assert changed_bytes != repeat_a_bytes


def test_box_sampling_uses_an_independent_random_stream(monkeypatch):
    events = []
    box_seeds = []

    class ScriptedRng:
        def __init__(self, stream, rolls):
            self.stream = stream
            self.rolls = iter(rolls)
            self.uniform_bounds = []

        def random(self):
            events.append((self.stream, "random"))
            return next(self.rolls)

        def integers(self, high):
            events.append((self.stream, "integers"))
            assert high == 1
            return 0

        def uniform(self, low, high):
            events.append((self.stream, "uniform"))
            self.uniform_bounds.append((low.copy(), high.copy()))
            return (low + high) / 2

    # Both primary goal-bias rolls miss. The independent box coin accepts the
    # first uniform proposal and rejects the second. The extra primary values
    # let a shared-coin mutation finish and fail the stream assertion below.
    primary = ScriptedRng("tree", [0.75] * 4)
    box = ScriptedRng("box", [0.25, 0.75])

    def box_generator(seed):
        box_seeds.append(seed)
        return box

    checker = WallChecker({})
    edge_attempts = []

    def reject_edge(a, b):
        edge_attempts.append((a, b))
        return False

    # Reject the direct edge and exactly two extensions, then stop without
    # depending on wall-clock speed or on how quickly the two trees connect.
    monkeypatch.setattr(checker, "edge", reject_edge)
    monkeypatch.setattr(rrt_biased, "time", SimpleNamespace(
        monotonic=lambda: 0.0 if len(edge_attempts) < 3 else 1.0,
    ))
    monkeypatch.setattr(rrt_biased.np.random, "default_rng", box_generator)
    result, path, _ = rrt_biased.search(
        {}, 17, 1.0, p_box=0.5, m=0.3,
        goals=[q(0.8, 0.0)], rng=primary, checker=checker, start_checked=True,
    )

    assert result["status"] == "TIMEOUT" and path is None
    assert len(edge_attempts) == 3
    assert box_seeds == [[17, 7919]]
    assert events == [
        ("tree", "random"),  # Frozen goal-bias roll.
        ("box", "random"), ("box", "integers"), ("box", "uniform"),
        ("tree", "random"),  # Frozen goal-bias roll.
        ("box", "random"), ("tree", "uniform"),
    ]
    (box_low, box_high), = box.uniform_bounds
    (full_low, full_high), = primary.uniform_bounds
    np.testing.assert_array_equal(box_low, q(-1.0, -0.3))
    np.testing.assert_array_equal(box_high, q(1.0, 0.3))
    np.testing.assert_array_equal(full_low, checker.limits[:, 0])
    np.testing.assert_array_equal(full_high, checker.limits[:, 1])
