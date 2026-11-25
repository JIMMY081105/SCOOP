"""Run bidirectional lattice search through the shared lean planner pipeline."""

from ._lean import plan_lattice_lean
from .bidir_lattice import bidir_search


def plan_lazy_astar_bidir(out, seed, settings=None):
    plan_lattice_lean(out, seed, settings, bidir_search, "lazy-astar-bidir")
