"""Measure the frozen planner stages by observing their existing calls."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter
from types import CodeType
from unittest.mock import patch

import numpy as np

from scoop.checking.clearance import ClearanceProbe
from scoop.checking.state import StateChecker
from scoop.core.io import read, write
from scoop.planners import _cached


METHODS = {"rrt-opt2": _cached.plan_rrt_opt2, "lazy-astar2": _cached.plan_lazy_astar2}


def samples():
    return {"seconds": 0.0, "calls": 0}


class Profile:
    def __init__(self):
        self.period = "search"
        self.in_goals = False
        self.measurements = defaultdict(samples)
        self.stages = {}
        self.stage = None
        self.probe_misses = 0

    def add(self, key, seconds):
        row = self.measurements[key]
        row["seconds"] += seconds
        row["calls"] += 1

    def wrap(self, fn, key):
        def observed(*args, **kwargs):
            tick = perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.add(key, perf_counter() - tick)
        return observed

    def init(self, fn):
        def observed(*args, **kwargs):
            return self.wrap(fn, f"checker_init_{self.period}")(*args, **kwargs)
        return observed

    def goal(self, fn):
        def observed(*args, **kwargs):
            self.in_goals = True
            try:
                return self.wrap(fn, "goal_states")(*args, **kwargs)
            finally:
                self.in_goals = False
        return observed

    def valid(self, fn):
        def observed(*args, **kwargs):
            tick = perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed = perf_counter() - tick
                self.add(f"valid_{self.period}", elapsed)
                if self.in_goals:
                    self.add("valid_inside_goal_states", elapsed)
                if self.stage is not None:
                    self.stage["valid_s"] += elapsed
                    self.stage["valid_calls"] += 1
        return observed

    def clearance(self, fn):
        def observed(probe, q):
            before, tick = probe.calls, perf_counter()
            try:
                return fn(probe, q)
            finally:
                elapsed = perf_counter() - tick
                self.add("clearance", elapsed)
                self.probe_misses += probe.calls - before
                if self.stage is not None:
                    self.stage["probe_s"] += elapsed
                    self.stage["probe_calls"] += 1
        return observed

    def post_context(self, fn):
        def observed(*args, **kwargs):
            self.period = "post"
            return fn(*args, **kwargs)
        return observed

    @contextmanager
    def observe_stages(self):
        # Local events measure each exact stage, including its certification.
        fn = _cached.optimise
        code = next(code for code in fn.__code__.co_consts
                    if isinstance(code, CodeType) and code.co_name == "stage")
        monitoring = sys.monitoring
        tool = next(index for index in range(6) if monitoring.get_tool(index) is None)
        monitoring.use_tool_id(tool, "planner stage profile")
        events = monitoring.events

        def entered(_code, _offset):
            name = sys._getframe(1).f_locals["name"]
            self.stage = dict(tick=perf_counter(), valid_s=0.0, probe_s=0.0,
                              valid_calls=0, probe_calls=0, calls=1)
            self.stages[name] = self.stage

        def exited(_code, _offset, value):
            stage, self.stage = self.stage, None
            stage["seconds"] = perf_counter() - stage.pop("tick")
            stage["other_s"] = max(0.0, stage["seconds"] - stage["valid_s"] - stage["probe_s"])
            stage["accepted"] = value is True

        monitoring.register_callback(tool, events.PY_START, entered)
        monitoring.register_callback(tool, events.PY_RETURN, exited)
        monitoring.set_local_events(tool, code, events.PY_START | events.PY_RETURN)
        try:
            yield
        finally:
            monitoring.set_local_events(tool, code, 0)
            for event in (events.PY_START, events.PY_RETURN):
                monitoring.register_callback(tool, event, None)
            monitoring.free_tool_id(tool)

    def finish(self, elapsed, plan):
        lookup = self.measurements
        init_search = lookup["checker_init_search"]["seconds"]
        init_post = lookup["checker_init_post"]["seconds"]
        goals = lookup["goal_states"]["seconds"]
        valid_search = lookup["valid_search"]["seconds"]
        valid_post = lookup["valid_post"]["seconds"]
        valid_in_goals = lookup["valid_inside_goal_states"]["seconds"]
        probe = lookup["clearance"]["seconds"]
        finalize = lookup["finalize"]["seconds"]
        active_search = max(0.0, (plan.get("search_s") or elapsed)
                            - init_search - goals - valid_search + valid_in_goals)
        other = max(0.0, elapsed - (init_search + init_post + goals - valid_in_goals
                                  + active_search + valid_search + valid_post + probe + finalize))
        count = lookup["valid_search"]["calls"] + lookup["valid_post"]["calls"]
        return dict(
            elapsed_s=elapsed, measurements=dict(lookup), post_stages=self.stages,
            search_without_checker_goal_or_valid_s=active_search, other_s=other,
            goal_states_exclusive_s=goals - valid_in_goals, probe_misses=self.probe_misses,
            valid_mean_s=None if not count else (valid_search + valid_post) / count,
            probe_mean_s=None if not lookup["clearance"]["calls"] else probe / lookup["clearance"]["calls"],
        )


def profile_planner(out, planner, seed, settings, candidate_path=None, *, observe_stages=True):
    """Run the original code with reversible observations in an isolated worker."""
    observer = Profile()
    with ExitStack() as stack:
        stack.enter_context(patch.object(StateChecker, "__init__", observer.init(StateChecker.__init__)))
        stack.enter_context(patch.object(StateChecker, "valid", observer.valid(StateChecker.valid)))
        stack.enter_context(patch.object(StateChecker, "goal_states", observer.goal(StateChecker.goal_states)))
        stack.enter_context(patch.object(ClearanceProbe, "clearance", observer.clearance(ClearanceProbe.clearance)))
        stack.enter_context(patch.object(_cached, "_context", observer.post_context(_cached._context)))
        stack.enter_context(patch.object(_cached, "finalize", observer.wrap(_cached.finalize, "finalize")))
        if observe_stages:
            stack.enter_context(observer.observe_stages())
        if candidate_path is not None:
            record = stack.enter_context(gzip.open(candidate_path, "wt", encoding="utf-8"))
            original = _cached.clearance_rule

            def collect(probe, cached):
                accept = original(probe, cached)

                def sampled(new, old):
                    decision = accept(new, old)
                    print(json.dumps(dict(new=np.asarray(new).tolist(), old=np.asarray(old).tolist(),
                                          accepted=decision), separators=(",", ":")), file=record)
                    return decision
                return sampled
            stack.enter_context(patch.object(_cached, "clearance_rule", collect))
        begin = perf_counter()
        METHODS[planner](out, seed, settings)
        elapsed = perf_counter() - begin
    return observer.finish(elapsed, read(out / "joint_plan.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Existing run directory with a compiled spec.json")
    parser.add_argument("--planner", required=True, choices=METHODS)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    profile = profile_planner(args.out, args.planner, args.seed, read(args.settings))
    write(args.out / "profile.json", profile)


if __name__ == "__main__":
    main()
