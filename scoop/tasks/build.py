"""Build the original graph-constrained tasks using the ordered next-to ring."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
from pathlib import Path
import copy
import hashlib
import json
import numpy as np
from scoop.core.io import now
from scoop.tasks import layouts as layout
from scoop.tasks.layouts import ANGLES
from scoop.tasks.fixed_grasp import fixed_grasp


def position_class(theta: Any) -> Any:
    """Position class using the frozen runtime contract."""
    from scoop.tasks.scene.functions import FunctionsV2 as Frozen

    class RingPosition(Frozen):
        def fn_place(
            self, object_id: Any, target_id: Any, relation: Any = "top"
        ) -> Any:
            """Fn place using the frozen runtime contract."""
            if theta == 0 or relation not in ("next to", "next_to"):
                return super().fn_place(object_id, target_id, relation)
            from scoop.tasks.scene.base_functions import Functions
            from scoop.execution.scene import primitive_record
            from scoop.tasks.scene.geometry import Primitive
            from scoop.tasks.scene.tcp import convert_position
            from scoop.tasks.scene.height import lower_position

            raw = Functions.fn_place(self, object_id, target_id, relation)
            dest = Primitive.from_record(
                primitive_record(self.g.node(target_id), self.g.words)
            )
            delta = np.asarray(raw["position_B"][:2]) - np.asarray(dest.center[:2])
            a = np.deg2rad(theta)
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            xy = np.asarray(dest.center[:2]) + R @ delta
            for name in ("position_B", "preplace"):
                raw[name][:2] = xy.tolist()
            if self.tcp:
                raw = convert_position(raw)
                raw["position_convention"] = (
                    "Measured TCP: legacy formulas define fingertip pad center P_tip; hand targets use measured axial TCP and pad table-floor bound"
                )
                if self.lower_carry:
                    raw = lower_position(
                        raw,
                        primitive_record(self.g.node(object_id), self.g.words),
                        self.fn_how(object_id),
                    )
            return raw

    return RingPosition


def _build_at_angle(
    instruction_id: Any,
    canonical: Any,
    graph: Any,
    scene: Any,
    source: Any = "REFERENCE",
    validate: Any = True,
    theta: Any = 0,
) -> Any:
    """Build at angle using the frozen runtime contract."""
    from scoop.language.extract import insert_constraints, normalize

    FunctionsV2 = position_class(theta)
    from scoop.tasks.base import spec_for
    from scoop.execution.initialize import initialize_task
    from scoop.execution.reach import Reach
    from scoop.tasks.scene.height import classify_spec
    from scoop.tasks.scene.payload import carried_pose
    from scoop.evaluation.semantic import semantic
    from scoop.execution.state import start_pose

    graph, c = insert_constraints(graph, canonical, source)
    if c["status"] != "EXECUTE":
        return (dict(status="REFUSED", canonical=c), None)
    f = FunctionsV2(graph, tcp=True, lower_carry=True)
    obj = c["carried"]
    dest = c["destination"]
    relation = "top" if dest["relation"] == "on" else dest["relation"]
    conflicts = f.fn_check(obj, dest["target"], relation)["conflicts"]
    position = f.fn_place(obj, dest["target"], relation)
    token = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]
    task = dict(
        id=f"task_{instruction_id}_{token}",
        instruction_id=instruction_id,
        object_id=obj,
        target_id=dest["target"],
        relation=relation,
        grasp=position["grasp"],
        start=position["pregrasp"],
        goal=position["preplace"],
        upright=c["TILT"],
        tcp_geometry=True,
        lower_carry=True,
        keepout_ids=[r["target"] for r in c["regions"]],
        epoch="registered-language-task",
        force_pose_tracking=True,
        reach_start={},
        reach_goal={},
    )
    spec = spec_for(task, "geopf", 0.1, scene=Path(scene), compiled_graph=graph)
    reach = Reach(Path(scene))
    selected = fixed_grasp(obj, graph, reach)
    state, init = initialize_task(
        task, selected=selected, source_state=spec["state"], scene=Path(scene)
    )
    spec.update(
        state=str(state),
        initialization=init,
        declared_start=init["actual_start"],
        goal=init["goal"],
        fixed_orientation=init["fixed_orientation"],
        semantic_stage=True,
        method="scoop",
        executor="joint",
        baseline_speed=None,
        ptext=False,
        force_pose_tracking=True,
        exempt_destination=dest["target"] if dest["relation"] == "on" else None,
    )
    task.update(start=init["actual_start"], goal=init["goal"])
    with_state = np.load(state)
    qpos = with_state["qpos"].copy()
    with_state.close()
    start = reach.check(
        task["start"],
        current_q=qpos[reach.qi],
        orientation=init["fixed_orientation"],
        qpos=qpos,
        object_id=obj,
        mode="carry",
    )
    goal = reach.check(
        task["goal"],
        current_q=qpos[reach.qi],
        orientation=init["fixed_orientation"],
        qpos=qpos,
        object_id=obj,
        mode="carry",
    )
    spec.update(reach_start=start, reach_goal=goal)
    task.update(reach_start=start, reach_goal=goal)
    geometry = classify_spec(spec)
    primitive, offset, _ = carried_pose(spec)
    actual, quat, _ = start_pose(Path(scene), state)
    line = np.linspace(actual, np.asarray(spec["goal"]), 201)
    quats = np.tile(quat, (len(line), 1))
    clock = np.linspace(0, 1, len(line))
    active = [
        dict(
            relation=r["relation"],
            target=r["other"],
            active=semantic(
                line,
                quats,
                clock,
                primitive,
                offset,
                spec["how"],
                [r],
                baseline_speed=1.0,
            )["KEEPOUT"]["passed"]
            is False,
        )
        for r in spec["regions"]
    ]
    goal_primitive = copy.deepcopy(primitive)
    goal_primitive.center += np.asarray(spec["goal"]) - actual
    xy = goal_primitive.vertices()[:, :2]
    model = reach.model
    table = model.geom("k_table").id
    center = model.geom_pos[table]
    half = model.geom_size[table]
    goal_inside = bool(
        np.all(xy.min(0) >= center[:2] - half[:2])
        and np.all(xy.max(0) <= center[:2] + half[:2])
    )
    overlaps = []
    for n in graph.data["nodes"]:
        if n["id"] == obj:
            continue
        lo = np.asarray(n["bbox"]["min"])
        hi = np.asarray(n["bbox"]["max"])
        V = goal_primitive.vertices()
        if np.all(V.max(0) > lo) and np.all(V.min(0) < hi):
            overlaps.append(n["id"])
    blocked = [
        e for e in graph.edges("blocking") if e["to"] == obj and "grasp" in e["label"]
    ]
    checks = dict(
        no_block_grasp=not blocked,
        no_conflict=not conflicts,
        reach_start=start["passed"],
        reach_goal=goal["passed"],
        endpoint_geometry=geometry["feasible"],
        all_regions_active=all((a["active"] for a in active)),
        goal_inside_table=goal_inside,
        goal_no_object_overlap=not overlaps,
    )
    spec.pop("mock_edges", None)
    spec["how"] = dict(spec["how"], notes=[])
    for r in spec["regions"]:
        r.pop("why", None)
    spec["graph"] = "offline-compiled"
    spec["canonical"] = normalize(c)
    spec["construction_feasibility"] = geometry
    record = dict(
        utc=now(),
        status="FEASIBLE" if all(checks.values()) else "REJECTED_LAYOUT",
        task=task,
        canonical=c,
        checks=checks,
        active_regions=active,
        blocking_edges=blocked,
        conflicts=conflicts,
        goal_overlaps=overlaps,
        graph=graph.data,
        position=position,
        source=source,
    )
    record["table_bounds"] = [
        [float(center[j] - half[j]), float(center[j] + half[j])] for j in (0, 1)
    ]
    return (record, spec)


def endpoint_checks(record: Any, spec: Any, graph: Any) -> Any:
    """Endpoint checks using the frozen runtime contract."""
    from scoop.tasks.scene.payload import carried_pose
    from scoop.evaluation.semantic import semantic

    obj = spec["object_id"]
    node = graph.node(obj)
    init = spec["initialization"]
    delta = np.asarray(init["object_goal"])[:2] - np.asarray(init["object_start"])[:2]
    lo = np.asarray(node["bbox"]["min"])[:2] + delta
    hi = np.asarray(node["bbox"]["max"])[:2] + delta
    bounds = np.asarray(record["table_bounds"])
    inside = bool(
        np.all(lo >= bounds[:, 0] + CONFIG.layout_gap_m)
        and np.all(hi <= bounds[:, 1] - CONFIG.layout_gap_m)
    )
    others = [n for n in graph.data["nodes"] if n["id"] != obj]
    separated = all(
        (
            layout.xy_separated(
                (lo, hi),
                (np.asarray(n["bbox"]["min"])[:2], np.asarray(n["bbox"]["max"])[:2]),
                CONFIG.layout_gap_m,
            )
            for n in others
        )
    )
    primitive, offset, _ = carried_pose(spec)
    quat = spec["initialization"]["fixed_orientation"]
    q = np.tile(quat, (2, 1))
    p = np.tile(spec["goal"], (2, 1))
    gate = semantic(
        p,
        q,
        np.array([0.0, 0.01]),
        primitive,
        offset,
        spec["how"],
        spec["regions"],
        baseline_speed=1.0,
    )["KEEPOUT"]
    return dict(
        table_margin_2cm=inside,
        other_XY_gap_2cm=separated,
        reference_goal_REACH=bool(spec["reach_goal"]["passed"]),
        reference_goal_outside_regions=bool(gate["passed"]),
    )


def build_task(
    instruction_id: Any,
    canonical: Any,
    graph: Any,
    scene: Any,
    source: Any = "REFERENCE",
    validate: Any = True,
) -> Any:
    """Build task using the frozen runtime contract."""
    if canonical["status"] != "EXECUTE":
        return (dict(status="REFUSED", canonical=canonical), None)
    next_to = canonical["destination"]["relation"] in ("next to", "next_to")
    if not next_to:
        record, spec = _build_at_angle(
            instruction_id, canonical, graph, scene, source, validate, 0
        )
        record["next_to_ring"] = dict(applicable=False, theta_deg=None, attempts=[])
        return (record, spec)
    attempts = []
    last = None
    for angle in ANGLES:
        suffix = (
            ""
            if angle == 0
            else "_theta_" + ("p" if angle > 0 else "m") + str(abs(angle))
        )
        record, spec = _build_at_angle(
            instruction_id + suffix, canonical, graph, scene, source, validate, angle
        )
        if spec is None:
            return (record, spec)
        checks = endpoint_checks(record, spec, graph)
        attempts.append(dict(theta_deg=angle, checks=checks, goal=spec["goal"]))
        last = (record, spec)
        if all(checks.values()):
            record["checks"].update(checks)
            record["status"] = (
                "FEASIBLE" if all(record["checks"].values()) else "REJECTED_LAYOUT"
            )
            record["next_to_ring"] = dict(
                applicable=True,
                theta_deg=angle,
                attempts=attempts,
                selection="First goal passing ring endpoint checks, before checking straight-line region activity; no method outcomes",
            )
            return (record, spec)
    record, spec = last
    record["checks"]["next_to_has_direction"] = False
    record["status"] = "REJECTED_LAYOUT"
    record["next_to_ring"] = dict(
        applicable=True,
        theta_deg=None,
        attempts=attempts,
        reason="All24 directions failed goal conditions",
    )
    return (record, None)
