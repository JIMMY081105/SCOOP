"""Refine a frozen RRT route with a bounded Lazy A* corridor search."""

from dataclasses import asdict
from pathlib import Path
import time

import numpy as np

from scoop.core.io import read
from scoop.optimize.duration_post import path_duration
from scoop.planners import rrt_connect
from scoop.planners._lean import _summary
from scoop.planners._rrt_plus import observe_goal_values, post_settings, postprocess, publish, update_goals
from scoop.planners.corridor import corridor_search


def plan_rrt_corridor(out, seed, settings=None):
    """Compare the duration of the certified seed and corridor alternatives."""
    settings = settings or {}
    post, clearance, budget, objective = post_settings(settings, "duration")
    if objective != "duration":
        raise ValueError("rrt-corridor requires post.objective=duration")
    rho = float(settings.get("rho", 0.3))
    limit = settings.get("K_c", 20_000)
    spec = read(out / "spec.json")
    tick = time.monotonic()
    deadline = tick + budget
    with observe_goal_values() as observed:
        result, seed_path, checker = rrt_connect.search(spec, seed, deadline)
    goals = observed.get("goals")
    report = _summary("rrt-corridor", seed, budget, post, clearance)
    report.update(
        result, post_config={**asdict(post), "objective": objective},
        rho=rho, K_c=limit, raw_waypoints=0, post_s=0.0, post_predicate_calls=0,
        seed_search_s=time.monotonic() - tick, seed_search_predicate_calls=checker.calls,
        corridor_status="NOT_RUN", corridor_search_s=0.0, corridor_predicate_calls=0,
    )
    update_goals(report, goals)

    if seed_path is None:
        report.update(search_s=time.monotonic() - tick, search_predicate_calls=checker.calls)
        publish(out, spec, checker, None, None, report, tick, Path(__file__))
        return

    expected = settings.get("goal_set_sha256")
    if expected is not None and report["goal_set_sha256"] != expected:
        raise ValueError("The frozen corridor seed did not reproduce the expected ordered IK goals")
    if not goals or not any(np.array_equal(seed_path[-1], goal) for goal in goals):
        raise ValueError("The frozen corridor seed does not end at an observed IK goal")

    found = corridor_search(checker, seed_path, goals, deadline, rho=rho, K_c=limit)
    report.update(
        corridor_status=found["status"], corridor_reason=found["reason"],
        corridor_search_s=found["search_s"], corridor_predicate_calls=found["stats"]["predicate_calls"],
        corridor_stats=found["stats"], corridor_cost=found["cost"],
        search_s=time.monotonic() - tick, search_predicate_calls=checker.calls,
    )

    native_path = found["path"]
    if native_path is not None:
        np.save(out / "corridor_raw_path.npy", np.asarray(native_path, dtype="<f8"), allow_pickle=False)
    post_tick, first_calls = time.monotonic(), checker.calls
    seed_post, seed_info = postprocess(seed_path, checker, spec, post, clearance, objective,
                                       seed, deadline, random_shortcut=False)
    seed_duration = None if seed_post is None else path_duration(seed_post, checker, spec)
    chosen, chosen_info = seed_post, seed_info
    chosen_name = "seed" if seed_post is not None else None
    corridor_duration = None
    measurements = ("cache_state_hits", "cache_edge_hits", "clearance_probe_calls", "probe_s", "valid_s")
    post_totals = {metric: seed_info[metric] for metric in measurements}
    if native_path is not None:
        candidate, candidate_info = postprocess(native_path, checker, spec, post, clearance,
                                                objective, seed, deadline, random_shortcut=False)
        for metric in measurements:
            post_totals[metric] += candidate_info[metric]
        if candidate is not None:
            corridor_duration = path_duration(candidate, checker, spec)
            if seed_duration is None or corridor_duration < seed_duration:
                chosen, chosen_info = candidate, candidate_info
                chosen_name = "corridor"

    report.update(
        chosen_info, corridor_selected=chosen_name, seed_duration_s=seed_duration,
        corridor_duration_s=corridor_duration, post_s=time.monotonic() - post_tick,
        post_predicate_calls=checker.calls - first_calls,
    )
    report.update(post_totals)
    publish(out, spec, checker, seed_path, chosen, report, tick, Path(__file__))
