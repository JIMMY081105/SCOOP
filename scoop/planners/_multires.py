"""Expose multiresolution A* and Theta* through the shared planner pipeline."""

from functools import partial
from math import isfinite

from ._lean import plan_lattice_lean
from .anyangle import anyangle_search
from .lattice import LatticeConfig, lattice_search
from .multires import multires_search


def plan_multires(out, seed, settings=None, *, base=None):
    settings = settings or {}
    options = settings.get("multires", {})
    base_name = options.get("base", base or "lattice")
    if base_name not in ("lattice", "anyangle") or (base is not None and base_name != base):
        raise ValueError("multires.base must match the planner's base search")
    lattice = LatticeConfig(**settings.get("lattice", {}))
    stages = options.get("stages", [(lattice.step_rad, None)])
    if not isinstance(stages, (tuple, list)) or not stages:
        raise ValueError("multires.stages must be a nonempty sequence of [step, calls] pairs")
    for index, stage in enumerate(stages):
        if not isinstance(stage, (tuple, list)) or len(stage) != 2:
            raise ValueError("Each multires stage must be a [step, calls] pair")
        step, calls = stage
        if type(step) not in (int, float) or not isfinite(step) or step <= 0:
            raise ValueError("Stage steps must be finite positive numbers")
        if index == len(stages) - 1:
            if calls is not None or step != lattice.step_rad:
                raise ValueError("The final stage must use the lattice step and no call cap")
        elif type(calls) is not int or calls <= 0:
            raise ValueError("Each nonfinal stage needs a positive integer call cap")
    search = partial(multires_search, stages=stages,
                     base_search=lattice_search if base_name == "lattice" else anyangle_search)
    name = "lazy-astar-multires" if base_name == "lattice" else "anyangle-multires"
    plan_lattice_lean(out, seed, settings, search, name)


plan_lazy_astar_multires = partial(plan_multires, base="lattice")
plan_anyangle_multires = partial(plan_multires, base="anyangle")

