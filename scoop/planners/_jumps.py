"""Expose randomized lattice successors through the shared planner pipeline."""

from functools import partial
from math import isfinite

from ._lean import plan_lattice_lean
from .jumps import jump_search


def plan_lazy_astar_jumps(out, seed, settings=None):
    settings = settings or {}
    options = settings.get("jumps", {})
    jumps = options.get("jumps", 4)
    r_min = options.get("r_min", 0.3)
    r_max = options.get("r_max", 1.0)
    if type(jumps) is not int or jumps < 0:
        raise ValueError("jumps.jumps must be a nonnegative integer")
    if not all(type(r) in (int, float) and isfinite(r) for r in (r_min, r_max)):
        raise ValueError("Jump radii must be finite numbers")
    if not 0 < r_min <= r_max:
        raise ValueError("Jump radii must satisfy 0 < r_min <= r_max")
    search = partial(jump_search, jumps=jumps, r_min=r_min, r_max=r_max, seed=seed)
    plan_lattice_lean(out, seed, settings, search, "lazy-astar-jumps")

