"""Cache parity, optimiser equivalence and native clearance controls."""

from __future__ import annotations

import time

import mujoco
import numpy as np
import pytest

from conftest import FIXTURES, assert_arrays, load_spec
from scoop._io import write
from scoop.config import CONFIG
from scoop.planner import joint, postprocess2, registry
from scoop.planner.fastcheck import CachedChecker, ClearanceProbe, clearance_rule
from scoop.planner.postprocess import PostConfig, certify, optimise
from scoop.sim.contacts import allowed_contact
from test_lattice_toy import Boxes, LIMITS2


FIXTURE_IDS = ["I01", "I04", "I09"]


@pytest.mark.parametrize("ident", FIXTURE_IDS)
def test_cached_edges_equal_frozen_edges_on_300_pairs(ident):
    spec = load_spec(FIXTURES / "regression" / ident)
    frozen = joint.StateChecker(spec)
    cached = CachedChecker(joint.StateChecker(spec))
    rng = np.random.default_rng(20261120)
    pairs = [
        frozen.q0 + rng.uniform(-radius, radius, size=(75, 2, 7))
        for radius in (0.001, 0.025)
    ]
    pairs.append(rng.uniform(frozen.limits[:, 0], frozen.limits[:, 1], size=(150, 2, 7)))
    frozen_results, cached_results = [], []
    for a, b in np.concatenate(pairs):
        frozen_results.append(frozen.edge(a, b))
        cached_results.append(cached.edge(a, b))
    assert len(frozen_results) == 300
    assert any(frozen_results) and not all(frozen_results)
    assert cached_results == frozen_results
    before = cached.calls
    for (a, b), expected in zip(np.concatenate(pairs), frozen_results):
        assert cached.edge(a, b) is expected
    assert cached.calls == before and cached.edge_hits >= 300


def test_edge_parity_detects_one_extra_sample_on_thin_obstacle():
    start, goal = np.array([0.0]), np.array([2 * CONFIG.edge_step_rad])
    extra_sample = goal[0] / 3

    class ThinObstacle:
        edge = joint.StateChecker.edge

        def __init__(self):
            self.calls = 0

        def valid(self, q):
            self.calls += 1
            return abs(q[0] - extra_sample) > 1e-9

    correct = CachedChecker(ThinObstacle())
    finer = CachedChecker(ThinObstacle(), np.nextafter(CONFIG.edge_step_rad, 0.0))
    assert len(finer.samples(start, goal)) == len(correct.samples(start, goal)) + 1
    expected = ThinObstacle().edge(start, goal)
    assert expected and correct.edge(start, goal) == expected
    assert finer.edge(start, goal) != expected


@pytest.mark.parametrize("ident", FIXTURE_IDS)
def test_no_clearance_optimiser_matches_legacy_on_lazy_raw_path(ident, tmp_path, monkeypatch):
    spec = load_spec(FIXTURES / "regression" / ident)
    captured = {}

    class RawPathCaptured(Exception):
        pass

    def capture(path, edge, calls, rng, cfg, deadline):
        captured["path"] = [q.copy() for q in path]
        raise RawPathCaptured

    write(tmp_path / "spec.json", spec)
    monkeypatch.setattr(registry, "optimise", capture)
    with pytest.raises(RawPathCaptured):
        registry.PLANNERS["lazy-astar"](
            tmp_path, spec["seed"], {"lattice": {"step_rad": 0.1, "epsilon": 3.0}}
        )
    raw = captured["path"]
    frozen = joint.StateChecker(spec)
    cached = CachedChecker(joint.StateChecker(spec))
    cfg = PostConfig(max_predicate_calls=100_000)
    old, old_info = optimise(raw, frozen.edge, lambda: frozen.calls,
                             np.random.default_rng([spec["seed"], 1]), cfg,
                             time.monotonic() + CONFIG.budget_s)
    new, new_info = postprocess2.optimise(raw, cached, np.random.default_rng([spec["seed"], 1]),
                                         cfg, time.monotonic() + CONFIG.budget_s)
    assert not old_info["post_budget_exhausted"]
    assert not new_info["post_budget_exhausted"] and not new_info["post_deadline_exhausted"]
    assert_arrays({"q": np.asarray(new)}, {"q": np.asarray(old)})
    assert new_info["post_predicate_calls"] <= old_info["post_predicate_calls"]


def test_partial_shortcut_output_detects_a_changed_seed():
    path = np.array([(0., 0.), (.3, .8), (.7, .8), (1., 0.)])
    obstacle = [((.35, -.5), (.65, .55))]
    cfg = PostConfig(joint_weights=(1., 1.), max_predicate_calls=100_000, partial_attempts=1)

    def run(seed):
        world = Boxes(LIMITS2, obstacle)
        assert certify(path, world.edge)
        old, old_info = optimise(path, world.edge, lambda: world.calls, np.random.default_rng(seed),
                                 cfg, time.monotonic() + 30)
        cached = CachedChecker(Boxes(LIMITS2, obstacle))
        result, info = postprocess2.optimise(
            path, cached, np.random.default_rng(seed), cfg, time.monotonic() + 30
        )
        assert not old_info["post_budget_exhausted"]
        assert not info["post_budget_exhausted"] and not info["post_deadline_exhausted"]
        assert info["partial_accepted"] == old_info["partial_accepted"] == 1
        assert info["post_predicate_calls"] < old_info["post_predicate_calls"]
        assert certify(result, world.edge)
        result = np.asarray(result)
        assert_arrays({"q": result}, {"q": np.asarray(old)})
        assert result.tobytes() != path.tobytes()
        return result

    first = run(1)
    assert_arrays({"q": first}, {"q": run(1)})
    different = run(16)
    with pytest.raises(AssertionError):
        assert_arrays({"q": first}, {"q": different})


def test_optimiser_does_not_keep_a_stage_with_an_invalid_new_edge(monkeypatch):
    world = Boxes(LIMITS2, [((.45, -1.), (.55, .62)), ((.45, .78), (.55, 2.))])
    path = [np.array(q) for q in ((0., 0.), (.4, .7), (.6, .7), (1., 0.))]
    assert certify(path, world.edge)
    assert not world.edge(path[0], path[-1])

    def invalid_partial(path, replace, rng, cfg, budget_left, deadline, accept):
        return [path[0], path[-1]], 1

    monkeypatch.setattr(postprocess2, "_partial_shortcut", invalid_partial)
    cfg = PostConfig(joint_weights=(1., 1.))
    cached = CachedChecker(world)
    result, info = postprocess2.optimise(path, cached, np.random.default_rng(1), cfg,
                                        time.monotonic() + 30)
    assert certify(result, world.edge)
    assert "partial_shortcut" in info["post_rollback_stages"]
    assert info["partial_accepted"] == 0
    assert info["partial_accepted_before_rollback"] == 1


def test_fixture_start_clearance_reaches_5_mm_without_modifying_frozen_model():
    spec = load_spec(FIXTURES / "regression/I01")
    frozen = joint.StateChecker(spec)
    before = frozen.model.geom_margin.copy()
    assert frozen.valid(frozen.q0)
    probe = ClearanceProbe(spec, 0.005)
    assert probe.g.model is not frozen.model
    assert probe.clearance(frozen.q0) == probe.margin
    np.testing.assert_array_equal(frozen.model.geom_margin, before)


@pytest.fixture
def toy_probe(monkeypatch):
    class ToyChecker:
        allowed_contact = staticmethod(allowed_contact)

        def __init__(self, spec):
            self.model = mujoco.MjModel.from_xml_string("""
                <mujoco>
                  <worldbody>
                    <geom name="obstacle" type="box" size=".01 .01 .01" pos=".023 0 0"/>
                    <body name="hand">
                      <joint name="x" type="slide" axis="1 0 0"/>
                      <joint name="y" type="slide" axis="0 1 0"/>
                      <geom name="robot" group="5" type="box" size=".01 .01 .01"/>
                    </body>
                    <body name="k_obj_toy_cleaned" pos=".5 0 0">
                      <geom name="payload" type="box" size=".01 .01 .01"/>
                    </body>
                  </worldbody>
                </mujoco>
            """)
            self.data = mujoco.MjData(self.model)
            self.calls = 0

        def set(self, q):
            self.data.qpos[:] = q
            mujoco.mj_forward(self.model, self.data)

        def valid(self, q):
            self.calls += 1
            self.set(q)
            return not self.data.ncon

    monkeypatch.setattr(joint, "StateChecker", ToyChecker)
    spec = {"object_id": "toy"}
    return ClearanceProbe(spec, 0.005), CachedChecker(ToyChecker(spec))


def test_probe_reports_native_box_gap_at_3_mm(toy_probe):
    probe, cached = toy_probe
    far, near = (-.005, 0.), (0., 0.)
    assert cached.valid(far) and cached.valid(near)
    assert probe.clearance(far) == probe.margin
    assert probe.clearance(near) < probe.clearance(far)
    assert probe.clearance(near) == pytest.approx(.003, abs=.0001)


def test_clearance_rule_rejects_a_closer_shortcut_and_accepts_a_safer_one(toy_probe):
    probe, cached = toy_probe
    original = np.array([(0., -.04), (-.005, -.04), (-.005, .04), (0., .04)])
    shortcut = original[[0, -1]]
    assert certify(original, cached.edge) and certify(shortcut, cached.edge)
    accept = clearance_rule(probe, cached)
    assert not accept(shortcut, original)
    assert accept(original, shortcut)
    assert accept(original, original)
    cfg = PostConfig(joint_weights=(1., 1.))
    cost_only, _ = postprocess2.optimise(original, cached, np.random.default_rng(2), cfg,
                                        time.monotonic() + 30)
    guarded, _ = postprocess2.optimise(original, cached, np.random.default_rng(2), cfg,
                                      time.monotonic() + 30, accept)
    assert_arrays({"q": np.asarray(cost_only)}, {"q": shortcut})
    assert len(guarded) > 2 and accept(guarded, original)
