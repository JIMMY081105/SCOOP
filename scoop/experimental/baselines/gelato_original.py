"""Run original GELATO geometry fields with replaceable language parsing."""

from __future__ import annotations
from typing import Any
from collections import Counter
from copy import deepcopy
import json
import sys
import numpy as np
from jsonschema import Draft202012Validator
from scoop.language.factory import make_client
from scoop.core.paths import REPO
from scoop.core.config import (
    GELATO_LOCALITY as LOCALITY,
    GELATO_WAYPOINTS as WAYPOINTS,
    GELATO_DIMENSIONS as DIM,
)

sys.path.insert(0, str(REPO / "third_party/gelato/zero_shot"))
from src.json_obb import MockOrientedBoundingBox, normalize_obj_dict, obb_2_constraint
from src.real_world_tool import norm_traj_and_objs, rescale, compute_initial_speed

STRATEGIES = ("parallel", "sequential", "priority", "importance")


def normalize_scene(records: Any) -> Any:
    """Copy, lowercase shape types and disambiguate every duplicate name."""
    out = [deepcopy(record) for record in records]
    counts = Counter((str(r["obj_name"]).strip() for r in out))
    used, serial = (set(), Counter())
    for r in out:
        name = str(r["obj_name"]).strip()
        serial[name] += 1
        if counts[name] > 1:
            name = f"{name} {serial[name]}"
        base, i = (name, 1)
        while name in used:
            i += 1
            name = f"{base} {i}"
        r["obj_name"], r["object_type"] = (name, str(r["object_type"]).lower())
        used.add(name)
        if r["object_type"] not in {"cube", "cylinder", "plane", "sphere", "cone"}:
            raise ValueError(f"Unsupported shape: {r['object_type']}")
        if (
            not name
            or np.asarray(r["center"]).shape != (3,)
            or np.asarray(r["extent"]).shape != (3,)
        ):
            raise ValueError("Invalid scene geometry")
        if np.any(np.asarray(r["extent"]) <= 0):
            raise ValueError("Object extents must be positive")
        rotation = np.asarray(r["rotation_matrix"], dtype=float)
        if (
            rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or (not np.isfinite(np.r_[r["center"], r["extent"]]).all())
            or (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-05))
            or (not np.isclose(np.linalg.det(rotation), 1, atol=1e-05))
        ):
            raise ValueError(
                "Scene geometry must be finite with a proper rotation matrix"
            )
    return out


def constraint_schema(names: Any, multi_agent: Any = False) -> Any:
    """Constraint schema using the frozen runtime contract."""
    item = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "func": {
                "type": "string",
                "enum": ["repel", "cartesian_grad", "speed", "force"],
            },
            "s": {"type": "integer", "enum": [-1, 1]},
            "w": {"type": "integer", "enum": [1, 2, 3, 4, 5, 6]},
            "obj_name": {
                "anyOf": [{"type": "string", "enum": list(names)}, {"type": "null"}]
            },
            "dir": {
                "type": "array",
                "items": {"type": "integer", "enum": [-1, 0, 1]},
                "minItems": 3,
                "maxItems": 3,
            },
        },
        "required": ["func", "s", "w", "obj_name", "dir"],
    }
    props = {"constraints": {"type": "array", "items": item, "minItems": 1}}
    if multi_agent:
        props.update(
            importance_list={
                "type": "array",
                "items": {"type": "number", "minimum": 0.5, "maximum": 2},
            },
            priority_order={
                "type": "array",
                "items": {"type": "integer", "minimum": 0},
            },
        )
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def validate_constraints(result: Any, names: Any, multi_agent: Any = False) -> Any:
    """Validate constraints using the frozen runtime contract."""
    Draft202012Validator(constraint_schema(names, multi_agent)).validate(result)
    for c in result["constraints"]:
        if c["func"] == "cartesian_grad":
            if (
                sum((abs(v) for v in c["dir"])) != 1
                or c["obj_name"] is not None
                or c["s"] != 1
            ):
                raise ValueError(
                    "Cartesian constraint needs one signed axis, null object and s=1"
                )
        elif c["dir"] != [0, 0, 0]:
            raise ValueError("Non-Cartesian constraint needs zero direction")
        elif c["func"] == "repel" and c["obj_name"] is None:
            raise ValueError("Distance constraint requires a scene object")
    n = len(result["constraints"])
    if multi_agent:
        if len(result["importance_list"]) != n or sorted(
            result["priority_order"]
        ) != list(range(n)):
            raise ValueError("Importance length or priority permutation is invalid")
        if any(
            (
                c["obj_name"] is None and result["importance_list"][i] != 1
                for i, c in enumerate(result["constraints"])
            )
        ):
            raise ValueError("Global constraints must have importance 1")
    return result


def parser_prompt(command: Any, names: Any, multi_agent: Any = False) -> Any:
    """Parser prompt using the frozen runtime contract."""
    return (
        "Stateless constraint parsing v1.3. Translate the robot instruction to JSON constraints. Do not use tools or inspect files. Use only the supplied object names (case sensitive). Split all independent actions in original order. repel: s=1 farther/away, s=-1 closer. speed: s=1 faster, s=-1 slower. force: s=1 stiffer/more force, s=-1 softer/less force. cartesian_grad: dir axes are [forward, right, up], negatives are back/left/down; exactly one axis +/-1, s=1, obj_name=null. For other functions dir=[0,0,0]. Object-local actions name the full object; global speed/force use obj_name=null. Intensity w: 'a little'/'a bit'=1, no degree adverb=2, 'much'/'a lot'=3, 'very much'=4, 'extremely'=5, 'super much'=6. "
        + (
            "Additionally assign importance_list per original constraint in [0.5,2], global constraints=1. Prioritize fragile/expensive objects. priority_order is a permutation of zero-based original indices, most important first. "
            if multi_agent
            else ""
        )
        + "Instruction: "
        + json.dumps(command)
        + "\nObject names: "
        + json.dumps(list(names))
    )


def parse_instruction(
    command: Any, names: Any, client: Any = None, multi_agent: Any = False
) -> Any:
    """Parse instruction using the frozen runtime contract."""
    client = client or make_client()
    result = client.complete_json(
        parser_prompt(command, names, multi_agent),
        constraint_schema(names, multi_agent),
        tag="constraint_parse",
    )
    return validate_constraints(result, names, multi_agent)


def prepare_trajectory(traj: Any, duration: Any = 12.0) -> Any:
    """Remove pauses before resampling; return 40 continuous, finite waypoints."""
    traj = np.asarray(traj, dtype=float)
    if (
        traj.ndim != 2
        or traj.shape[1] not in (3, 5)
        or len(traj) < 2
        or (not np.isfinite(traj).all())
    ):
        raise ValueError("Expected finite (N,3) or (N,5) trajectory")
    keep = np.r_[True, np.linalg.norm(np.diff(traj[:, :3], axis=0), axis=1) > 1e-10]
    traj = traj[keep]
    if len(traj) < 2:
        raise ValueError("Trajectory contains no motion")
    u = np.linspace(0, 1, len(traj))
    out = np.column_stack(
        [
            np.interp(np.linspace(0, 1, WAYPOINTS), u, traj[:, i])
            for i in range(traj.shape[1])
        ]
    )
    if out.shape[1] == 3:
        out = np.c_[
            out,
            compute_initial_speed(out, duration / (WAYPOINTS - 1)),
            np.full(WAYPOINTS, 50.0),
        ]
    if np.any(np.linalg.norm(np.diff(out[:, :3], axis=0), axis=1) <= 1e-10):
        raise ValueError("Resampled trajectory still has repeated positions")
    return out


def _objects(scene: Any) -> Any:
    """Objects using the frozen runtime contract."""
    return {
        r["obj_name"]: [
            r["object_type"],
            MockOrientedBoundingBox(r["center"], r["rotation_matrix"], r["extent"]),
        ]
        for r in scene
    }


def _costs(constraints: Any, objects: Any, importance: Any, no_geo: Any = False) -> Any:
    """Costs using the frozen runtime contract."""
    from src.geo_artificial_field import build_map_cost
    from src.artificial_field import build_map_cost_nogeo

    dictionaries = []
    for c in constraints:
        d = {"func": c["func"], "w": c["w"]}
        d.update(dir=c["dir"]) if c["func"] == "cartesian_grad" else d.update(s=c["s"])
        if c["obj_name"] is not None:
            d["obj_name"] = c["obj_name"]
        dictionaries.append(d)
    if no_geo:
        costs = build_map_cost_nogeo(
            dictionaries, {k: v[1].center for k, v in objects.items()}
        )
        costs = [lambda p, a, f=f, w=w: w * f(p, a) for f, w in zip(costs, importance)]
    else:
        costs = build_map_cost(dictionaries, objects, importance_list=importance)
    for i, c in enumerate(constraints):
        if c["obj_name"] is None and c["func"] in {"speed", "force"}:
            f, sign = (costs[i], -c["s"])
            costs[i] = lambda p, a, f=f, sign=sign: sign * f(p, a)
    return costs


def _one_pass(
    traj: Any,
    constraints: Any,
    objects: Any,
    importance: Any,
    no_geo: Any,
    influence: Any = LOCALITY,
) -> Any:
    """One pass using the frozen runtime contract."""
    from src.geo_artificial_field import apply_force

    if not constraints:
        return traj.copy()
    result = apply_force(
        traj,
        _costs(constraints, objects, importance, no_geo),
        locality_factor=influence,
        dim=DIM,
        num_itr=50,
        ffff=20,
    )[0][0]
    if not np.isfinite(result).all():
        raise FloatingPointError("GELATO produced nonfinite waypoints")
    return result


def reshape(
    traj: Any,
    scene: Any,
    constraints: Any,
    strategy: Any = "parallel",
    importance: Any = None,
    priority: Any = None,
    no_geo: Any = False,
    influence: Any = LOCALITY,
) -> Any:
    """Run selected fields; mixed position+speed is split into two passes."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy}")
    original = prepare_trajectory(traj)
    scene = normalize_scene(scene)
    objects = _objects(scene)
    centers = np.array([np.r_[v[1].center, 0, 0] for v in objects.values()]).reshape(
        -1, 5
    )
    normalized, _, factors = norm_traj_and_objs(original, centers, dim=DIM)
    if factors[0] <= 1e-12:
        raise ValueError("Degenerate spatial scale")
    geometry = normalize_obj_dict(factors, objects)
    cons = obb_2_constraint(geometry, LOCALITY)
    for constraint in cons.values():
        constraint.set_dist(influence)
    if set(cons) != set(objects):
        raise ValueError("Every scene object must create a GELATO constraint")
    field_objects = geometry if no_geo else cons
    weights = list(importance or [1.0] * len(constraints))
    order = list(priority or range(len(constraints)))
    if len(weights) != len(constraints) or sorted(order) != list(
        range(len(constraints))
    ):
        raise ValueError("Invalid importance/order")
    result = normalized.copy()
    if strategy in {"sequential", "priority"}:
        for i in order if strategy == "priority" else range(len(constraints)):
            result = _one_pass(
                result, [constraints[i]], field_objects, [1.0], no_geo, influence
            )
    else:
        groups = [
            [i for i, c in enumerate(constraints) if c["func"] != "speed"],
            [i for i, c in enumerate(constraints) if c["func"] == "speed"],
        ]
        for indices in groups:
            result = _one_pass(
                result,
                [constraints[i] for i in indices],
                field_objects,
                [weights[i] if strategy == "importance" else 1.0 for i in indices],
                no_geo,
                influence,
            )
    world = rescale(result, factors, dim=DIM)
    if not np.isfinite(world).all():
        raise FloatingPointError("Nonfinite inverse-normalized output")
    return (original, world)


def observe(
    original: Any, modified: Any, scene: Any, constraints: Any, tolerance: Any = 1e-08
) -> Any:
    """Strict directional checks, with five nearest ORIGINAL point indices.

    This is an intent check, not a collision, dynamics or robot-feasibility test.
    The source paper does not specify numeric margins; this tolerance rejects
    unchanged paths and is reported explicitly in all evaluations.
    """
    geometry = {r["obj_name"]: r for r in normalize_scene(scene)}
    reports = []
    for c in constraints:
        name, kind = (c["obj_name"], c["func"])
        idx = np.arange(1, len(original))
        if name is not None:
            d0 = surface_distance(geometry[name], original[:, :3])
            d1 = surface_distance(geometry[name], modified[:, :3])
            idx = np.argsort(d0)[:5]
        if kind == "repel":
            before, after = (float(d0[idx].mean()), float(d1[idx].mean()))
            delta = c["s"] * (after - before)
        elif kind == "cartesian_grad":
            before = 0.0
            after = float(
                np.mean((modified[idx, :3] - original[idx, :3]) @ np.array(c["dir"]))
            )
            delta = after
        else:
            col = 3 if kind == "speed" else 4
            before, after = (
                float(original[idx, col].mean()),
                float(modified[idx, col].mean()),
            )
            delta = c["s"] * (after - before)
        reports.append(
            dict(
                constraint=c,
                before=before,
                after=after,
                signed_change=float(delta),
                indices=idx.tolist(),
                passed=bool(np.isfinite(delta) and delta > tolerance),
            )
        )
    return dict(
        passed=bool(reports) and all((r["passed"] for r in reports)),
        checks=reports,
        tolerance=tolerance,
        metric="directional_intent_only",
    )


def surface_distance(record: Any, positions: Any) -> Any:
    """Independent nearest-surface distance, without upstream influence gating.

    Cube constraint cal_closest_point averages the face vectors within its
    influence range; setting that range very large does NOT yield a nearest
    surface point. The Observer must not reuse that approximation. These exact
    primitive distances also apply to points inside solids (distance to boundary).
    Physical penetration is a separate metric in the execution stage.
    """
    p = (np.asarray(positions) - np.asarray(record["center"])) @ np.asarray(
        record["rotation_matrix"]
    )
    extent = np.asarray(record["extent"], dtype=float)
    kind = record["object_type"]
    if kind == "cube":
        q = np.abs(p) - extent / 2
        signed = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(
            np.max(q, axis=1), 0
        )
        return np.abs(signed)
    if kind == "sphere":
        return np.abs(np.linalg.norm(p, axis=1) - np.min(extent) / 2)
    if kind == "plane":
        return np.linalg.norm(
            np.c_[np.maximum(np.abs(p[:, :2]) - extent[:2] / 2, 0), p[:, 2]], axis=1
        )
    pair = int(
        np.argmin(
            [
                abs(extent[0] - extent[1]),
                abs(extent[0] - extent[2]),
                abs(extent[1] - extent[2]),
            ]
        )
    )
    axis = [2, 1, 0][pair]
    cross = [i for i in range(3) if i != axis]
    radius, half_height = (np.min(extent[cross]) / 2, extent[axis] / 2)
    rho = np.linalg.norm(p[:, cross], axis=1)
    z = p[:, axis]
    if kind == "cylinder":
        q = np.c_[rho - radius, np.abs(z) - half_height]
        return np.abs(
            np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.max(q, axis=1), 0)
        )
    if kind != "cone":
        raise ValueError(f"No independent surface distance for {kind}")
    if np.asarray(record["rotation_matrix"])[2, axis] <= 0:
        z = -z
    q = np.c_[rho, z]
    base, apex = (np.array([radius, -half_height]), np.array([0.0, half_height]))
    side = apex - base
    along = np.clip((q - base) @ side / np.dot(side, side), 0, 1)
    side_distance = np.linalg.norm(q - (base + along[:, None] * side), axis=1)
    cap_distance = np.linalg.norm(
        q - np.c_[np.clip(rho, 0, radius), np.full(len(q), -half_height)], axis=1
    )
    return np.minimum(side_distance, cap_distance)


def time_parameterize(traj: Any) -> Any:
    """Preserve adapted geometry, encode speed as segment durations for execution."""
    if np.any(traj[:, 3] <= 0) or not np.isfinite(traj).all():
        raise ValueError("Execution needs finite positive speeds; no silent clamping")
    ds = np.linalg.norm(np.diff(traj[:, :3], axis=0), axis=1)
    dt = 2 * ds / (traj[:-1, 3] + traj[1:, 3])
    return np.r_[0.0, np.cumsum(dt)]
