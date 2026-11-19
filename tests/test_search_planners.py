"""Independent real-fixture parity, contact corruption and determinism controls."""
from pathlib import Path
import hashlib
import time

import numpy as np
import pytest

from conftest import FIXTURES, assert_arrays, load_spec
from scoop._io import read, write
from scoop.config import CONFIG
from scoop.planner import joint
from scoop.planner.postprocess import certify
from scoop.planner.registry import PLANNERS, goal_set_sha256
from scoop.planner.timing import finalize


@pytest.mark.parametrize("ident", ["I01", "I04", "I09"])
def test_finalize_matches_joint_plan(ident, tmp_path, fresh_scoop_runs):
    spec = load_spec(FIXTURES / "regression" / ident)
    seed = spec["seed"]
    tick = time.monotonic()
    deadline = tick + CONFIG.budget_s
    result, path, checker = joint.search(spec, seed, deadline)
    assert result["status"] == "PLANNED"
    rng = np.random.default_rng(seed)
    path = [np.asarray(q) for q in path]
    for _ in range(CONFIG.shortcut_attempts):
        if len(path) < 3 or time.monotonic() > deadline:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j > i + 1 and checker.edge(path[i], path[j]):
            path = path[:i+1] + path[j:]
    finalize(tmp_path, spec, checker, path, result, tick, Path(joint.__file__), "parity check")
    with np.load(tmp_path / "whole_reference.npz") as z:
        actual = {key: z[key].copy() for key in z.files}
    with np.load(fresh_scoop_runs[ident]["folder"] / "whole_reference.npz") as z:
        expected = {key: z[key].copy() for key in z.files}
    assert_arrays(actual, expected)
    changed = {key: value.copy() for key, value in actual.items()}
    changed["q"].flat[0] += 1e-12
    with pytest.raises(AssertionError):
        assert_arrays(changed, expected)


@pytest.fixture(scope="module")
def registered_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("registered-planners")
    spec = load_spec(FIXTURES / "regression/I01")
    runs = {}
    for name, repeat in (("rrt", 0), ("rrt-opt", 0), ("astar", 0), ("lazy-astar", 0), ("astar", 1), ("lazy-astar", 1)):
        out = root / f"{name}-{repeat}"
        write(out / "spec.json", spec)
        PLANNERS[name](out, spec["seed"], {})
        assert read(out / "joint_plan.json")["status"] == "PLANNED"
        runs[(name, repeat)] = out
    return spec, runs


def test_lattice_plans_real_fixture(registered_runs):
    spec, runs = registered_runs
    for name in ("astar", "lazy-astar", "rrt-opt"):
        checker = joint.StateChecker(spec)
        with np.load(runs[(name, 0)] / "whole_reference.npz") as z:
            q = z["q"].copy()
        assert certify(q, checker.edge)
    rng = np.random.default_rng(724)
    collision = None
    for candidate in rng.uniform(checker.limits[:, 0], checker.limits[:, 1], size=(1000, 7)):
        before = dict(checker.rejects)
        valid = checker.valid(candidate)
        native = any(checker.rejects.get(key, 0) > before.get(key, 0)
                     for key in ("NATIVE_CONTACT", "GRASP_DEEPER_THAN_5MM"))
        if not valid and native:
            collision = candidate
            break
    assert collision is not None, "The negative control requires a real native-contact collision"
    corrupted = np.insert(q, len(q)//2, collision, axis=0)
    assert not certify(corrupted, checker.edge)


@pytest.mark.parametrize("name", ["astar", "lazy-astar"])
def test_lattice_deterministic(name, registered_runs):
    _, runs = registered_runs
    hashes = [hashlib.sha256((runs[(name, repeat)] / "planned.npz").read_bytes()).hexdigest() for repeat in (0, 1)]
    assert hashes[0] == hashes[1]


def test_same_goal_set(registered_runs):
    _, runs = registered_runs
    rows = [read(runs[(name, 0)] / "joint_plan.json") for name in ("rrt", "rrt-opt", "astar", "lazy-astar")]
    assert len({row["goal_set_sha256"] for row in rows}) == 1
    assert rows[0]["goal_count"] > 0 and all(row["goal_generation_called"] for row in rows)
    assert len({row["goal_count"] for row in rows}) == 1
    # The recorder itself must reject a changed numeric goal through its hash.
    assert goal_set_sha256([np.zeros(7)]) != goal_set_sha256([np.full(7, 1e-12)])


def test_registered_rrt_keeps_frozen_arrays(registered_runs, fresh_scoop_runs):
    _, runs = registered_runs
    with np.load(runs[("rrt", 0)] / "planned.npz") as z:
        actual = {key: z[key].copy() for key in z.files}
    with np.load(fresh_scoop_runs["I01"]["folder"] / "planned.npz") as z:
        expected = {key: z[key].copy() for key in z.files}
    assert_arrays(actual, expected)
