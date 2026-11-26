"""Deterministic multistart cap and deadline-fallback controls."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from scoop.planners import _rrt_plus


def q(value):
    return np.array([float(value), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


class CounterChecker:
    def __init__(self, spec):
        self.calls = 0
        self.q0 = q(0)

    def valid(self, state):
        self.calls += 1
        return True

    def goal_states(self, rng, deadline):
        rng.random()
        for _ in range(5):
            self.valid(self.q0)
        return [q(1)]

    def edge(self, a, b):
        return self.valid(a) and self.valid(b)

    def report(self):
        return {"state_queries": self.calls}


@dataclass
class Trial:
    search_calls: int
    post_calls: int
    duration: float
    search_wait: float = 0.0
    post_wait: float = 0.0


def execute(monkeypatch, tmp_path, trials, settings=None):
    out = tmp_path
    clock = SimpleNamespace(tick=0.0)
    clock.monotonic = lambda: clock.tick
    calls = {"attempted": [], "posted": []}

    def search(spec, seed, deadline, *, checker, **options):
        k = 0 if isinstance(seed, int) else seed[1]
        calls["attempted"].append(k)
        trial = trials[k]
        for _ in range(trial.search_calls):
            checker.valid(checker.q0)
        clock.tick += trial.search_wait
        return {"status": "PLANNED", "reason": "RRT_CONNECT"}, [q(0), q(10 + k), q(1)], checker

    def postprocess(path, checker, spec, post, clearance, objective, seed, deadline, *, random_shortcut):
        k = 0 if isinstance(seed, int) else seed[1]
        calls["posted"].append(k)
        trial = trials[k]
        for _ in range(trial.post_calls):
            checker.valid(checker.q0)
        clock.tick += trial.post_wait
        metrics = dict.fromkeys(("cache_state_hits", "cache_edge_hits", "clearance_probe_calls",
                                 "probe_s", "valid_s"), 0)
        metrics["post_deadline_exhausted"] = clock.monotonic() >= deadline
        return [path[0], q(100 + k), path[-1]], metrics

    def duration(path, checker, spec):
        return trials[int(path[1][0]) - 100].duration

    def publish(out, spec, checker, raw, path, report, tick, source):
        calls.update(report, state_queries=checker.calls, raw=raw, path=path)
        if path is not None:
            np.savez_compressed(out / "planned.npz", q=path)

    monkeypatch.setattr(_rrt_plus, "time", clock)
    monkeypatch.setattr(_rrt_plus, "StateChecker", CounterChecker)
    monkeypatch.setattr(_rrt_plus.rrt_biased, "search", search)
    monkeypatch.setattr(_rrt_plus, "postprocess", postprocess)
    monkeypatch.setattr(_rrt_plus, "path_duration", duration)
    monkeypatch.setattr(_rrt_plus, "publish", publish)
    (out / "spec.json").write_text("{}", encoding="utf-8")
    _rrt_plus.plan_rrt_multistart(out, 7, settings)
    return calls


def test_total_calls_include_initial_ik_search_post_and_are_capped_during_search(monkeypatch, tmp_path):
    report = execute(monkeypatch, tmp_path, [Trial(10, 4, 4.0), Trial(4000, 0, 1.0)])
    assert report["initial_goal_predicate_calls"] == 6
    assert report["first_solution_checks"] == 20
    assert report["extra_check_limit"] == 3020
    assert report["extra_checks_used"] == 3020
    assert report["total_check_limit"] == report["state_queries"] == 3040
    assert report["search_predicate_calls"] + report["post_predicate_calls"] == 3040
    assert report["attempted"] == [0, 1] and report["posted"] == [0]
    assert report["eligible_starts"] == [0] and report["selected_start"] == 0
    assert report["discarded_trials"] == [
        {"k": 1, "phase": "search", "reason": "EXTRA_CHECK_CAP", "checker_calls": 3040},
    ]


@pytest.mark.parametrize("extra_needed, expected", [(0, 1), (1, 0)])
def test_exactly_at_cap_can_win_but_truncated_faster_post_is_discarded(
    monkeypatch, tmp_path, extra_needed, expected,
):
    report = execute(monkeypatch, tmp_path, [Trial(10, 4, 4.0), Trial(2, 3018 + extra_needed, 1.0)])
    assert report["state_queries"] == 3040
    assert report["extra_checks_used"] == 3020
    assert report["attempted_starts"] == 2
    assert report["selected_start"] == expected
    if extra_needed:
        assert report["stop_reason"] == "EXTRA_CHECK_CAP_DURING_POST"
        assert report["discarded_trials"][0]["phase"] == "post"
        assert report["eligible_starts"] == [0]
    else:
        assert report["stop_reason"] == "EXTRA_CHECK_CAP"
        assert report["discarded_trials"] == []
        assert report["eligible_starts"] == [0, 1]


def test_multiplier_branch_and_four_start_cap(monkeypatch, tmp_path):
    report = execute(monkeypatch, tmp_path, [
        Trial(3020, 4, 4.0), Trial(1, 1, 2.0), Trial(1, 1, 2.0), Trial(1, 1, 3.0),
    ])
    assert report["first_solution_checks"] == 3030
    assert report["extra_check_limit"] == 6060
    assert report["extra_checks_used"] == 6
    assert report["attempted_starts"] == 4
    assert report["eligible_starts"] == [0, 1, 2, 3] and report["selected_start"] == 1
    assert report["stop_rule"] == "checker_calls"
    assert report["extra_check_multiplier"] == 2 and report["extra_check_margin"] == 3000


def test_first_post_deadline_discards_repaired_route_and_certifies_raw_only(monkeypatch, tmp_path):
    report = execute(monkeypatch, tmp_path, [Trial(10, 4, 4.0, post_wait=576)])
    assert report["stop_reason"] == "GLOBAL_DEADLINE_DURING_POST"
    assert report["eligible_starts"] == [] and "selected_start" not in report
    assert report["first_raw_fallback"] == {
        "attempted": True, "certified": True, "checker_calls": 4,
        "reason": "DEADLINE_TRUNCATED_FIRST_POST",
    }
    assert report["first_solution_checks"] is None
    assert report["extra_checks_used"] == 0
    assert report["path"][1].tolist() == q(10).tolist()
    assert report["deadline_truncated_trials"][0]["k"] == 0


def test_first_search_deadline_has_no_raw_fallback(monkeypatch, tmp_path):
    report = execute(monkeypatch, tmp_path, [Trial(10, 4, 4.0, search_wait=576)])
    assert report["status"] == "TIMEOUT"
    assert report["stop_reason"] == "GLOBAL_DEADLINE_DURING_SEARCH"
    assert report["first_raw_fallback"] is None
    assert report["path"] is None and report["raw"] is None
    assert report["posted"] == []


def test_optional_post_deadline_preserves_completed_first(monkeypatch, tmp_path):
    report = execute(monkeypatch, tmp_path, [Trial(10, 4, 4.0), Trial(1, 1, 1.0, post_wait=576)])
    assert report["selected_start"] == 0 and report["eligible_starts"] == [0]
    assert report["stop_reason"] == "GLOBAL_DEADLINE_DURING_POST"
    assert report["deadline_truncated_trials"] == [
        {"k": 1, "phase": "post", "reason": "GLOBAL_DEADLINE", "checker_calls": 22},
    ]
    assert report["first_raw_fallback"] is None


def test_same_path_bytes_despite_different_wall_times_below_backstop(monkeypatch, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first = execute(monkeypatch, a, [
        Trial(10, 4, 4.0), Trial(2990, 8, 2.0), Trial(40, 1, 1.0),
    ])
    second = execute(monkeypatch, b, [
        Trial(10, 4, 4.0, search_wait=3.0, post_wait=4.0),
        Trial(2990, 8, 2.0, search_wait=1.0, post_wait=8.0),
        Trial(40, 1, 1.0),
    ])
    assert (a / "planned.npz").read_bytes() == (b / "planned.npz").read_bytes()
    assert first["eligible_starts"] == second["eligible_starts"] == [0, 1]
    assert first["selected_start"] == second["selected_start"] == 1
    assert first["extra_checks_used"] == second["extra_checks_used"] == 3020
