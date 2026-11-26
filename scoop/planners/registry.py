"""Register the motion planners and preserve the historical names."""

from scoop.planners import _cached, _standard
from scoop.planners._anyangle import plan_anyangle
from scoop.planners._cached import plan_lazy_astar2 as plan_lazy_astar_cached
from scoop.planners._cached import plan_rrt_opt2 as plan_rrt_opt_cached
from scoop.planners._lean import plan_lazy_astar_lean, plan_rrt_opt_lean
from scoop.planners._standard import goal_set_sha256, plan_lattice, plan_rrt, plan_rrt_opt


PLANNERS = {
    "rrt": plan_rrt,
    "rrt-opt": plan_rrt_opt,
    "astar": lambda out, seed, settings=None: plan_lattice(
        out, seed, {**(settings or {}), "lattice": {**(settings or {}).get("lattice", {}), "lazy": False}}),
    "lazy-astar": lambda out, seed, settings=None: plan_lattice(
        out, seed, {**(settings or {}), "lattice": {**(settings or {}).get("lattice", {}), "lazy": True}}),
    "rrt-opt-cached": plan_rrt_opt_cached,
    "lazy-astar-cached": plan_lazy_astar_cached,
}
PLANNERS["rrt-opt2"] = PLANNERS["rrt-opt-cached"]
PLANNERS["lazy-astar2"] = PLANNERS["lazy-astar-cached"]

# Keep the membership and function identities of both old tables.
ORIGINAL_PLANNERS = {name: PLANNERS[name] for name in ("rrt", "rrt-opt", "astar", "lazy-astar")}
LEGACY_PLANNERS = {**ORIGINAL_PLANNERS, "rrt-opt2": PLANNERS["rrt-opt2"], "lazy-astar2": PLANNERS["lazy-astar2"]}
_standard.PLANNERS = _cached.ORIGINAL_PLANNERS = ORIGINAL_PLANNERS
_cached.PLANNERS = LEGACY_PLANNERS

PLANNERS["lazy-astar-lean"] = plan_lazy_astar_lean
PLANNERS["rrt-opt-lean"] = plan_rrt_opt_lean
PLANNERS["anyangle"] = plan_anyangle

from scoop.planners._jumps import plan_lazy_astar_jumps
from scoop.planners._multires import plan_anyangle_multires, plan_lazy_astar_multires

PLANNERS["lazy-astar-multires"] = plan_lazy_astar_multires
PLANNERS["lazy-astar-jumps"] = plan_lazy_astar_jumps
PLANNERS["anyangle-multires"] = plan_anyangle_multires

from scoop.planners._bidir import plan_lazy_astar_bidir
from scoop.planners._mha import plan_lazy_astar_mha

PLANNERS["lazy-astar-bidir"] = plan_lazy_astar_bidir
PLANNERS["lazy-astar-mha"] = plan_lazy_astar_mha

from scoop.planners._lattice_duration import plan_lazy_astar_duration

PLANNERS["lazy-astar-duration"] = plan_lazy_astar_duration

from scoop.planners._hybrid import plan_rrt_corridor
from scoop.planners._rrt_plus import plan_rrt_biased, plan_rrt_duration, plan_rrt_multistart

PLANNERS["rrt-duration"] = plan_rrt_duration
PLANNERS["rrt-biased"] = plan_rrt_biased
PLANNERS["rrt-multistart"] = plan_rrt_multistart
PLANNERS["rrt-corridor"] = plan_rrt_corridor
