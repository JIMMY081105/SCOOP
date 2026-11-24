"""Run a sequence of joint lattices with one deadline and per-stage call limits."""

from dataclasses import replace
import time

from .lattice import LatticeConfig, SearchStats, lattice_search


class _StageBudget(Exception):
    """The next predicate call would exceed the current stage's allowance."""


def multires_search(valid, limits, start, goals, cfg: LatticeConfig, deadline, *,
                    stages, base_search=lattice_search):
    """Return the first path found by any stage, with aggregate search statistics."""
    tick = time.monotonic()
    stage_log = []
    totals = SearchStats()
    for step, stage_calls in stages:
        if time.monotonic() >= deadline:
            break
        stage_started = time.monotonic()
        used = 0

        def counted(q):
            nonlocal used
            if stage_calls is not None and used >= stage_calls:
                raise _StageBudget
            used += 1
            return valid(q)

        try:
            result = base_search(counted, limits, start, goals, replace(cfg, step_rad=step), deadline)
        except _StageBudget:
            totals.predicate_calls += used
            stage_log.append(dict(step_rad=step, status="STAGE_BUDGET", calls=used,
                                  s=time.monotonic() - stage_started))
            continue

        stats = result["stats"]
        stage_log.append(dict(step_rad=step, status=result["status"], reason=result["reason"],
                              calls=used, expansions=stats["expansions"],
                              s=time.monotonic() - stage_started))
        for field in ("expansions", "pushes", "lazy_rejects", "edges_evaluated", "edge_cache_hits",
                      "predicate_calls", "invalid_nodes"):
            setattr(totals, field, getattr(totals, field) + stats[field])
        totals.peak_open = max(totals.peak_open, stats["peak_open"])
        if result["status"] == "PLANNED":
            totals.extra = {**stats["extra"], "stages": stage_log, "successful_step_rad": step}
            return dict(result, reason=f"{result['reason']}@{step}", stats=vars(totals),
                        search_s=time.monotonic() - tick)
        if result["reason"] == "LATTICE_SEARCH_BUDGET":
            break

    totals.extra = {"stages": stage_log, "successful_step_rad": None}
    timed_out = time.monotonic() >= deadline
    return dict(status="TIMEOUT" if timed_out else "PLAN_INFEASIBLE",
                reason="LATTICE_SEARCH_BUDGET" if timed_out else "MULTIRES_EXHAUSTED",
                path=None, cost=None, stats=vars(totals), search_s=time.monotonic() - tick)

