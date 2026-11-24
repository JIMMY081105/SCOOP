"""Verify deterministic jump search and parity when jumps are disabled."""

import time

import numpy as np
import pytest

from scoop.planners.jumps import jump_search
from scoop.planners.lattice import LatticeConfig, lattice_search


def maze(dim):
    start, goal = np.zeros(dim), np.zeros(dim)
    goal[0] = 1.2
    limits = np.asarray([[0.0, 1.2], [0.0, 0.8], *([[0.0, 0.4]] * (dim - 2))])
    cfg = LatticeConfig(step_rad=0.1, joint_weights=(1.0,) * dim,
                        epsilon=3.0, goal_connect_rad=0.25)

    def valid(q):
        x, y = q[:2]
        for center, opening in ((0.305, 0.65), (0.615, 0.2), (0.905, 0.6)):
            if abs(x - center) < 0.025 and abs(y - opening) > 0.105:
                return False
        return True

    return valid, limits, start, [goal], cfg


def compare(result):
    keys = ("status", "reason", "cost", "stats")
    return tuple(result[key] for key in keys), None if result["path"] is None else np.asarray(result["path"]).tobytes()


def run(args, jumps, seed):
    return jump_search(*args, time.monotonic() + 5, jumps=jumps, r_min=0.3, r_max=0.7, seed=seed)


@pytest.mark.parametrize("dim", [2, 3])
def test_zero_jumps_matches_frozen_lattice_search(dim):
    args = maze(dim)
    expected = lattice_search(*args, time.monotonic() + 5)
    actual = run(args, jumps=0, seed=1)
    assert expected["status"] == "PLANNED"
    assert compare(actual) == compare(expected)


@pytest.mark.parametrize("dim", [2, 3])
def test_same_seed_repeats_and_new_seed_changes_the_path(dim):
    args = maze(dim)
    first = run(args, jumps=4, seed=1)
    second = run(args, jumps=4, seed=1)
    assert first["status"] == second["status"] == "PLANNED"
    assert compare(first) == compare(second)
    alternatives = [run(args, jumps=4, seed=seed) for seed in (2, 3, 4, 7)]
    assert all(other["status"] == "PLANNED" for other in alternatives)
    assert any(compare(first)[1] != compare(other)[1] for other in alternatives)
    assert first["stats"]["extra"]["jump_pushes"] > 0
    assert first["stats"]["extra"]["jump_rejects"] > 0
    for result in (first, *alternatives):
        for a, b in zip(result["path"][:-1], result["path"][1:]):
            n = max(1, int(np.ceil(np.max(np.abs(b - a)) / args[-1].edge_step_rad)))
            assert all(args[0](q) for q in np.linspace(a, b, n + 1))

