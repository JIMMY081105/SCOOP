"""Expose lazy any-angle search through the shared lean planner pipeline."""

from scoop.planners._lean import plan_lattice_lean
from scoop.planners.anyangle import anyangle_search


def plan_anyangle(out, seed, settings=None):
    plan_lattice_lean(out, seed, settings, anyangle_search, "anyangle")
