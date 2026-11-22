"""Deterministic 2D and 3D checks of lazy line-of-sight validation."""

import math

import numpy as np
import pytest

from scoop.planners import anyangle
from scoop.planners.lattice import LatticeConfig, lattice_search


def problem(dim):
    limits = np.array([[0.0, 1.4], [0.0, 1.2], [0.0, 1.0]])[:dim]
    start = np.array([0.05, 0.09, 0.10])[:dim]
    goal = np.array([1.25, 0.13, 0.14])[:dim]
    cfg = LatticeConfig(step_rad=0.1, epsilon=1.0, joint_weights=(1.0,) * dim,
                        goal_connect_rad=0.45)
    return limits, start, [goal], cfg, math.inf


def gap(q):
    in_gap = 0.59 <= q[1] <= 0.89 and (len(q) == 2 or 0.42 <= q[2] <= 0.78)
    return not 0.50 <= q[0] <= 0.62 or in_gap


def assert_sampled(path, valid):
    assert path is not None
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, math.ceil(np.max(np.abs(b - a)) / 0.02))
        assert all(valid(q) for q in np.linspace(a, b, n + 1)), (a, b)


@pytest.mark.parametrize("dim", [2, 3])
def test_open_space_shortens_to_the_straight_edge(dim):
    params = problem(dim)
    result = anyangle.anyangle_search(lambda q: True, *params)
    assert result["status"] == "PLANNED"
    assert len(result["path"]) == 2
    assert result["cost"] == np.linalg.norm(params[2][0] - params[1])
    assert result["stats"]["anyangle_pushes"] > 0


@pytest.mark.parametrize("dim", [2, 3])
def test_wall_gap_is_certified_and_improves_over_lattice(dim):
    params = problem(dim)
    angle = anyangle.anyangle_search(gap, *params)
    lattice = lattice_search(gap, *params)
    assert angle["status"] == lattice["status"] == "PLANNED"
    assert_sampled(angle["path"], gap)
    assert len(angle["path"]) < len(lattice["path"])
    assert angle["cost"] <= lattice["cost"]
    assert angle["stats"]["anyangle_rejects"] > 0
    assert angle["stats"]["los_samples"] > 0
    repeated = anyangle.anyangle_search(gap, *params)
    for field in ("status", "reason", "cost", "stats"):
        assert repeated[field] == angle[field]
    assert np.asarray(repeated["path"]).tobytes() == np.asarray(angle["path"]).tobytes()


@pytest.mark.parametrize("dim", [2, 3])
def test_closed_wall_exhausts_the_lattice(dim):
    result = anyangle.anyangle_search(lambda q: not 0.50 <= q[0] <= 0.62, *problem(dim))
    assert (result["status"], result["reason"], result["path"]) == (
        "PLAN_INFEASIBLE", "LATTICE_EXHAUSTED", None,
    )


@pytest.mark.parametrize("dim", [2, 3])
def test_missing_pop_edge_check_fails_the_wall_gap_certificate(dim, monkeypatch):
    monkeypatch.setattr(anyangle, "_edge_ok", lambda *args: True)
    broken = anyangle.anyangle_search(gap, *problem(dim))
    assert broken["status"] == "PLANNED"
    with pytest.raises(AssertionError):
        assert_sampled(broken["path"], gap)
