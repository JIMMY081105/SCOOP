"""RRT variants using the frozen state checker and retimer."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from scoop.checking.cached import CachedChecker
from scoop.checking.clearance_lean import LeanClearanceProbe, lean_clearance_rule
from scoop.checking.state import StateChecker
from scoop.core.config import CONFIG
from scoop.core.io import read, write
from scoop.optimize.duration_post import optimise_duration, path_duration
from scoop.optimize.shortcut import certify
from scoop.optimize.shortcut_cached import optimise
from scoop.optimize.timing import finalize
from scoop.planners import rrt_biased, rrt_connect
from scoop.planners._cached import _settings
from scoop.planners._lean import _summary
from scoop.planners._standard import _fail, goal_set_sha256


def post_settings(settings, default_objective):
    post = dict(settings.get("post", {}))
    objective = post.pop("objective", default_objective)
    if objective not in ("lean", "duration"):
        raise ValueError("post.objective must be lean or duration")
    post, clearance, budget = _settings({"clearance_m": 0.002, **settings, "post": post})
    if objective == "duration" and clearance != 0.002:
        raise ValueError("duration postprocessing requires the 2 mm lean clearance rule")
    return post, clearance, budget, objective


@contextmanager
def observe_goal_values():
    """Capture the frozen search's one IK call without changing its RNG stream."""
    original = StateChecker.goal_states
    observed = {}

    def record(checker, rng, deadline):
        goals = original(checker, rng, deadline)
        observed["goals"] = goals
        return goals

    with patch.object(StateChecker, "goal_states", record):
        yield observed


def update_goals(report, goals=None):
    report.update(
        goal_generation_called=goals is not None,
        goal_count=0 if goals is None else len(goals),
        goal_set_sha256=goal_set_sha256([] if goals is None else goals),
    )


def postprocess(path, checker, spec, post, clearance, objective, seed, deadline, *, random_shortcut):
    """Apply the same lean random proposals, then the requested certified optimiser."""
    tick, first_calls = time.monotonic(), checker.calls
    cached = CachedChecker(checker)
    probe = None if clearance is None or len(path) < 3 else LeanClearanceProbe(spec, clearance)
    accept = None if probe is None else lean_clearance_rule(probe, cached)
    valid = checker.valid
    valid_s = 0.0

    def timed_valid(q):
        nonlocal valid_s
        start = time.perf_counter()
        try:
            return valid(q)
        finally:
            valid_s += time.perf_counter() - start

    info = {}
    with patch.object(checker, "valid", timed_valid):
        if random_shortcut:
            rng = np.random.default_rng(seed)
            path = [np.asarray(q) for q in path]
            shortcut_tick, shortcut_calls = time.monotonic(), checker.calls
            for _ in range(CONFIG.shortcut_attempts):
                if len(path) < 3 or time.monotonic() > deadline:
                    break
                i, j = sorted(rng.choice(len(path), 2, replace=False))
                if j > i + 1 and cached.edge(path[i], path[j]):
                    if accept is None or accept([path[i], path[j]], path[i:j + 1]):
                        path = path[:i + 1] + path[j:]
            info.update(frozen_shortcut_s=time.monotonic() - shortcut_tick,
                        frozen_shortcut_predicate_calls=checker.calls - shortcut_calls)

        rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 1])
        if objective == "duration":
            path, opt_info = optimise_duration(path, cached, probe, spec, checker, post, rng, deadline)
        else:
            path, opt_info = optimise(path, cached, rng, post, deadline, accept)
        certified = certify(path, cached.edge)

    info.update(opt_info)
    info.update(
        post_optimise_s=opt_info["post_s"],
        post_s=time.monotonic() - tick, post_predicate_calls=checker.calls - first_calls,
        cache_state_hits=cached.state_hits, cache_edge_hits=cached.edge_hits,
        clearance_probe_calls=0 if probe is None else probe.calls,
        probe_s=0.0 if probe is None else probe.seconds, valid_s=valid_s,
    )
    return (path if certified else None), info


def publish(out, spec, checker, raw, path, report, tick, source):
    """Save both pre-densification paths and publish using the frozen writer."""
    if raw is not None:
        raw = np.asarray(raw, dtype="<f8")
        report.update(raw_waypoints=len(raw), raw_path_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
        np.save(out / "raw_search_path.npy", raw, allow_pickle=False)
    if path is None:
        if report.get("status") == "PLANNED":
            report.update(status="PLAN_INVALID", reason="POSTPROCESS_CERTIFICATION_FAILED")
        report.update(checker.report())
        _fail(out, report, tick)
        return

    np.save(out / "postprocessed_path.npy", np.asarray(path, dtype="<f8"), allow_pickle=False)
    finalize(out, spec, checker, path, report, tick, source, f"SCOOP {report['planner']} planner")
    report["retime_and_write_s"] = max(0.0, report["elapsed_s"] - report["search_s"] - report["post_s"])
    write(out / "joint_plan.json", report)


def _plan_once(out, seed, settings, *, biased):
    settings = settings or {}
    name = "rrt-biased" if biased else "rrt-duration"
    post, clearance, budget, objective = post_settings(settings, "lean" if biased else "duration")
    if not biased and objective != "duration":
        raise ValueError("rrt-duration requires post.objective=duration")
    p_box = float(settings.get("p_box", 0.5))
    margin = float(settings.get("m", 0.3))
    spec = read(out / "spec.json")
    tick = time.monotonic()
    deadline = tick + budget
    with observe_goal_values() as observed:
        if biased:
            result, raw, checker = rrt_biased.search(spec, seed, deadline, p_box=p_box, m=margin)
        else:
            result, raw, checker = rrt_connect.search(spec, seed, deadline)
    report = _summary(name, seed, budget, post, clearance)
    report.update(result, post_config={**asdict(post), "objective": objective},
                  search_s=time.monotonic() - tick, search_predicate_calls=checker.calls,
                  raw_waypoints=0, post_s=0.0, post_predicate_calls=0)
    if biased:
        report.update(p_box=p_box, m=margin)
    update_goals(report, observed.get("goals"))
    path = None
    if raw is not None:
        path, info = postprocess(raw, checker, spec, post, clearance, objective,
                                 seed, deadline, random_shortcut=True)
        report.update(info)
    publish(out, spec, checker, raw, path, report, tick, Path(__file__))


def plan_rrt_duration(out, seed, settings=None):
    """Frozen RRT search and lean random proposals, with duration postprocessing."""
    _plan_once(out, seed, settings, biased=False)


def plan_rrt_biased(out, seed, settings=None):
    """Endpoint-box RRT search, using lean or duration postprocessing."""
    _plan_once(out, seed, settings, biased=True)


MULTISTART_STOP_RULE = "checker_calls"
MULTISTART_EXTRA_CHECK_MULTIPLIER = 2
MULTISTART_EXTRA_CHECK_MARGIN = 3000


class _TrialCutoff(Exception):
    """A trial would exceed its wall-clock backstop or native check limit."""


@contextmanager
def _bound_trial_checks(checker, deadline, call_limit):
    native_valid = checker.valid

    def bounded_valid(q):
        if time.monotonic() >= deadline:
            raise _TrialCutoff("GLOBAL_DEADLINE")
        if call_limit is not None and checker.calls >= call_limit:
            raise _TrialCutoff("EXTRA_CHECK_CAP")
        return native_valid(q)

    with patch.object(checker, "valid", bounded_valid):
        yield


def _trial_cutoff(report, trial, phase, reason, checker):
    cutoff = dict(k=trial["k"], phase=phase, reason=reason, checker_calls=checker.calls)
    trial["cutoff"] = cutoff
    report["discarded_trials"].append(cutoff)
    if reason == "GLOBAL_DEADLINE":
        report["deadline_truncated_trials"].append(cutoff)
    return f"{reason}_DURING_{phase.upper()}"


def plan_rrt_multistart(out, seed, settings=None):
    """Postprocess at most four trees within a deterministic native-check budget."""
    settings = settings or {}
    post, clearance, budget, objective = post_settings(settings, "duration")
    if objective != "duration":
        raise ValueError("rrt-multistart requires post.objective=duration")
    max_starts = settings.get("max_starts", 4)
    if type(max_starts) is not int or not 1 <= max_starts <= 4:
        raise ValueError("max_starts must be an integer between one and four")
    stop_rule = settings.get("stop_rule", MULTISTART_STOP_RULE)
    multiplier = settings.get("extra_check_multiplier", MULTISTART_EXTRA_CHECK_MULTIPLIER)
    margin_checks = settings.get("extra_check_margin", MULTISTART_EXTRA_CHECK_MARGIN)
    if (
        stop_rule != MULTISTART_STOP_RULE
        or type(multiplier) is not int or multiplier != MULTISTART_EXTRA_CHECK_MULTIPLIER
        or type(margin_checks) is not int or margin_checks != MULTISTART_EXTRA_CHECK_MARGIN
    ):
        raise ValueError("rrt-multistart requires checker_calls, multiplier 2, and margin 3000")

    p_box = float(settings.get("p_box", 0.0))
    margin = float(settings.get("m", 0.3))
    spec = read(out / "spec.json")
    tick = time.monotonic()
    deadline = tick + budget
    checker = StateChecker(spec)
    report = _summary("rrt-multistart", seed, budget, post, clearance)
    report.update(
        post_config={**asdict(post), "objective": objective}, p_box=p_box, m=margin,
        max_starts=max_starts, stop_rule=stop_rule, extra_check_multiplier=multiplier,
        extra_check_margin=margin_checks, raw_waypoints=0, post_s=0.0, post_predicate_calls=0,
        first_solution_checks=None, extra_check_limit=None, extra_checks_used=0, total_check_limit=None,
        attempted_starts=0, eligible_starts=[], discarded_trials=[], deadline_truncated_trials=[],
        first_raw_fallback=None, trials=[],
    )
    ik_rng = np.random.default_rng(seed)
    goals = checker.goal_states(ik_rng, deadline) if checker.valid(checker.q0) else None
    update_goals(report, goals)
    report.update(search_s=time.monotonic() - tick, search_predicate_calls=checker.calls,
                  initial_goal_predicate_calls=checker.calls)
    if not goals:
        if goals is None:
            status, reason = "PLAN_INFEASIBLE", "INITIAL_NATIVE_OR_SEMANTIC_STATE_REJECTED"
        else:
            status = "TIMEOUT" if time.monotonic() >= deadline else "PLAN_INFEASIBLE"
            reason = "NO_VALID_FREE_ORIENTATION_GOAL"
        stop = "GLOBAL_DEADLINE_DURING_IK" if status == "TIMEOUT" else "NO_USABLE_IK_GOALS"
        report.update(status=status, reason=reason, stop_reason=stop)
        publish(out, spec, checker, None, None, report, tick, Path(__file__))
        return

    selection = None
    first_raw = first_fallback = None
    call_limit = None
    stop_reason = "MAX_STARTS"
    post_totals = dict.fromkeys(("cache_state_hits", "cache_edge_hits",
                                "clearance_probe_calls", "probe_s", "valid_s"), 0)
    for k in range(max_starts):
        if time.monotonic() >= deadline:
            stop_reason = "GLOBAL_DEADLINE_BEFORE_NEXT_START"
            if k == 0:
                report.update(status="TIMEOUT", reason="JOINT_SEARCH_BUDGET")
            break
        if call_limit is not None and checker.calls >= call_limit:
            stop_reason = "EXTRA_CHECK_CAP"
            break

        tree_seed = [seed, k]
        tree_rng = np.random.default_rng(tree_seed)
        if k == 0:
            # Match the frozen tree after its one shared IK call.
            tree_rng.bit_generator.state = ik_rng.bit_generator.state
        before, first_calls = time.monotonic(), checker.calls
        search_cutoff = None
        try:
            with _bound_trial_checks(checker, deadline, call_limit):
                result, raw, _ = rrt_biased.search(
                    spec, seed if k == 0 else tree_seed, deadline, p_box=p_box, m=margin,
                    goals=goals, rng=tree_rng, checker=checker, start_checked=True,
                )
        except _TrialCutoff as exc:
            search_cutoff = str(exc)
            result, raw = dict(status="TIMEOUT", reason="JOINT_SEARCH_BUDGET"), None
        if search_cutoff is None and time.monotonic() >= deadline:
            search_cutoff = "GLOBAL_DEADLINE"
        search_s = time.monotonic() - before
        search_calls = checker.calls - first_calls
        report["search_s"] += search_s
        report["search_predicate_calls"] += search_calls
        trial = dict(
            k=k, tree_seed=tree_seed, status=result["status"], reason=result["reason"],
            search_s=search_s, search_predicate_calls=search_calls,
            checker_calls_before=first_calls, checker_calls_after=checker.calls,
            eligible_for_selection=False, cutoff=None,
        )
        report["trials"].append(trial)
        if k == 0:
            report.update(status=result["status"], reason=result["reason"])
        if search_cutoff:
            stop_reason = _trial_cutoff(report, trial, "search", search_cutoff, checker)
            if k == 0:
                report.update(status="TIMEOUT", reason="JOINT_SEARCH_BUDGET")
            break
        if k == 0:
            first_raw = raw
        if raw is None:
            if k == 0:
                stop_reason = "NO_FIRST_PATH"
                break
            continue

        started_post, before_post = time.monotonic(), checker.calls
        post_cutoff = None
        info = None
        try:
            with _bound_trial_checks(checker, deadline, call_limit):
                path, info = postprocess(
                    raw, checker, spec, post, clearance, objective, seed if k == 0 else tree_seed,
                    deadline, random_shortcut=True,
                )
        except _TrialCutoff as exc:
            post_cutoff = str(exc)
            path = None

        if info is not None:
            for metric in post_totals:
                post_totals[metric] += info[metric]
            if info.get("post_deadline_exhausted") is True or time.monotonic() >= deadline:
                post_cutoff = "GLOBAL_DEADLINE"
        trial.update(
            post_s=time.monotonic() - started_post, post_predicate_calls=checker.calls - before_post,
            checker_calls_after=checker.calls, certified=path is not None,
            duration_s=None, post_completed=post_cutoff is None,
        )
        if post_cutoff:
            stop_reason = _trial_cutoff(report, trial, "post", post_cutoff, checker)
            if k == 0 and post_cutoff == "GLOBAL_DEADLINE":
                # The timed optimisation is discarded. Verify the original RRT
                # route independently without re-entering search or optimisation.
                before_fallback = checker.calls
                certified = certify(raw, checker.edge)
                first_fallback = raw if certified else None
                report["first_raw_fallback"] = dict(
                    attempted=True, certified=certified, checker_calls=checker.calls - before_fallback,
                    reason="DEADLINE_TRUNCATED_FIRST_POST",
                )
            report["post_s"] += time.monotonic() - started_post
            report["post_predicate_calls"] += checker.calls - before_post
            break

        duration = None if path is None else path_duration(path, checker, spec)
        trial.update(post_s=time.monotonic() - started_post, duration_s=duration)
        report["post_s"] += trial["post_s"]
        report["post_predicate_calls"] += trial["post_predicate_calls"]
        if path is None:
            if k == 0:
                stop_reason = "FIRST_POST_CERTIFICATION_FAILED"
                break
            continue
        if k and time.monotonic() >= deadline:
            stop_reason = _trial_cutoff(report, trial, "scoring", "GLOBAL_DEADLINE", checker)
            break

        trial["eligible_for_selection"] = True
        report["eligible_starts"].append(k)
        if selection is None or duration < selection[0]:
            selection = duration, k, raw, path, info
        if k == 0:
            first = checker.calls
            extra_limit = max(multiplier * first, first + margin_checks)
            call_limit = first + extra_limit
            report.update(
                first_solution_s=time.monotonic() - tick, first_solution_checks=first,
                extra_check_limit=extra_limit, total_check_limit=call_limit,
            )
        elif checker.calls == call_limit:
            stop_reason = "EXTRA_CHECK_CAP"
            break

    if selection is None:
        raw, path = first_raw, first_fallback
    else:
        duration, chosen, raw, path, info = selection
        post_total, post_calls = report["post_s"], report["post_predicate_calls"]
        report.update(info, selected_start=chosen, selected_duration_s=duration)
        report.update(post_s=post_total, post_predicate_calls=post_calls)
    first_checks = report["first_solution_checks"]
    report.update(
        post_totals, attempted_starts=len(report["trials"]), stop_reason=stop_reason,
        extra_checks_used=0 if first_checks is None else checker.calls - first_checks,
    )
    publish(out, spec, checker, raw, path, report, tick, Path(__file__))
