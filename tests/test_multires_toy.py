"""Exercise stage fallback and frozen edge sampling on analytic scenes."""

from functools import partial
import time
from unittest.mock import patch

import numpy as np
import pytest

from scoop.planners.lattice import LatticeConfig, lattice_search
from scoop.planners.multires import multires_search


def scene(dim, *, blocked):
    start = np.zeros(dim)
    goal = np.zeros(dim)
    goal[0] = 0.9
    limits = np.asarray([[0.0, 0.9], [0.0, 0.6], *([[0.0, 0.3]] * (dim - 2))])
    cfg = LatticeConfig(step_rad=0.1, joint_weights=(1.0,) * dim,
                        diagonal_to_goal=False, goal_connect_rad=0.15)

    def valid(q):
        x, y = q[:2]
        return not (blocked and 0.36 <= x <= 0.54 and not 0.325 <= y <= 0.475)

    return valid, limits, start, [goal], cfg


def certify(path, valid, edge_step=0.02):
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / edge_step)))
        assert all(valid(q) for q in np.linspace(a, b, n + 1)), "path crosses the wall"


@pytest.mark.parametrize("dim", [2, 3])
def test_open_scene_needs_only_the_coarse_stage(dim):
    args = scene(dim, blocked=False)
    result = multires_search(*args, time.monotonic() + 5,
                             stages=[(0.3, 20000), (0.1, None)])
    assert result["status"] == "PLANNED"
    stages = result["stats"]["extra"]["stages"]
    assert [stage["step_rad"] for stage in stages] == [0.3]
    assert result["stats"]["extra"]["successful_step_rad"] == 0.3
    certify(result["path"], args[0])


@pytest.mark.parametrize("dim", [2, 3])
def test_fine_stage_finds_narrow_wall_opening(dim):
    args = scene(dim, blocked=True)
    result = multires_search(*args, time.monotonic() + 5,
                             stages=[(0.3, 20000), (0.1, None)])
    assert result["status"] == "PLANNED"
    certify(result["path"], args[0])
    assert [stage["status"] for stage in result["stats"]["extra"]["stages"]] == [
        "PLAN_INFEASIBLE", "PLANNED"]
    assert result["stats"]["extra"]["successful_step_rad"] == 0.1


def test_call_budget_blocks_extra_call_and_continues():
    args = scene(2, blocked=True)
    calls = 0

    def valid(q):
        nonlocal calls
        calls += 1
        return args[0](q)

    result = multires_search(valid, *args[1:], time.monotonic() + 5,
                             stages=[(0.3, 1), (0.1, None)])
    stages = result["stats"]["extra"]["stages"]
    assert [stage["status"] for stage in stages] == ["STAGE_BUDGET", "PLANNED"]
    assert stages[0]["calls"] == 1
    assert sum(stage["calls"] for stage in stages) == calls
    certify(result["path"], valid)


def test_expired_deadline_runs_no_stage():
    args = scene(2, blocked=False)

    def must_not_run(*_args):
        pytest.fail("Expired search dispatched a stage")

    result = multires_search(*args, time.monotonic() - 1, stages=[(0.1, None)],
                             base_search=must_not_run)
    assert result["status"] == "TIMEOUT"
    assert result["path"] is None
    assert result["stats"]["extra"]["stages"] == []


def test_wall_opening_control_detects_skipped_edge_checks():
    args = scene(2, blocked=True)

    def endpoint_only(*search_args):
        with patch("scoop.planners.lattice.bisection_order", return_value=[]):
            return lattice_search(*search_args)

    search = partial(multires_search, stages=[(0.3, 20000), (0.1, None)])
    positive = search(*args, time.monotonic() + 5)
    certify(positive["path"], args[0])
    negative = search(*args, time.monotonic() + 5, base_search=endpoint_only)
    assert negative["status"] == "PLANNED"
    assert negative["stats"]["extra"]["successful_step_rad"] == 0.3
    with pytest.raises(AssertionError, match="path crosses the wall"):
        certify(negative["path"], args[0])

