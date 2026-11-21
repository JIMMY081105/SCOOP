"""Compile carrying-height targets and geometric endpoint feasibility."""

from __future__ import annotations
from typing import Any
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from scoop.core.io import sha
from pathlib import Path
from scoop.core.config import CONFIG


def lower_position(position: Any, record: Any, how: Any) -> Any:
    """Inputs/outputs are measured-TCP hand targets, with legacy defaults outside."""
    if how.get("max_carry_height_m") is None:
        return position
    from scoop.tasks.scene.geometry import Primitive
    from scoop.tasks.scene.tcp import calibration, tip_to_hand

    result = copy.deepcopy(position)
    primitive = Primitive.from_record(record)
    original_bottom = float(primitive.vertices()[:, 2].min())
    grasp = np.asarray(result["grasp"])
    end = np.asarray(result["position_B"])
    table = CONFIG.table_surface_z_m
    desired = table + how["max_carry_height_m"] - CONFIG.bottom_height_margin_m
    c = calibration()
    H = Rotation.from_quat(c["down_quat"], scalar_first=True).as_matrix()
    records = []
    for name, base in (("pregrasp", grasp), ("preplace", end)):
        base_bottom = original_bottom + float(base[2] - grasp[2])
        bottom = max(desired, base_bottom + CONFIG.bottom_height_margin_m)
        p = np.asarray(result[name], float).copy()
        previous = float(p[2])
        p[2] = grasp[2] + bottom - original_bottom
        tip = p + c["d_tcp_m"] * H[:, 2]
        p, audit = tip_to_hand(tip)
        result[name] = p.tolist()
        result.setdefault("tcp_geometry", {}).setdefault("points", {})[name] = audit
        records.append(
            dict(
                point=name,
                previous_hand_z=previous,
                hand_z=float(p[2]),
                desired_bottom_z=desired,
                base_bottom_z=base_bottom,
                selected_bottom_z=bottom,
                pad_floor_raise_m=audit["raised_m"],
            )
        )
    result["lower_endpoint_geometry"] = dict(
        policy="max(table+cap-.02, corresponding grasp/place bottom+.02)",
        source_primitive_bottom_z=original_bottom,
        table_z=table,
        points=records,
    )
    return result


def classify(
    primitive: Any,
    offset: Any,
    orientation: Any,
    start: Any,
    goal: Any,
    how: Any,
    regions: Any,
) -> Any:
    """Exactly call existing measured semantic definitions, without trajectory data."""
    from scoop.evaluation.semantic import semantic

    ends = {}
    for name, p in (("start", start), ("goal", goal)):
        rows = semantic(
            np.tile(p, (2, 1)),
            np.tile(orientation, (2, 1)),
            np.array([0.0, 1.0]),
            primitive,
            offset,
            how,
            regions,
            baseline_speed=1.0,
        )
        ends[name] = {k: rows[k] for k in ("KEEPOUT", "LOW")}
    checks = {}
    for name in ("KEEPOUT", "LOW"):
        applicable = ends["start"][name]["applicable"]
        bad = [
            endpoint
            for endpoint in ("start", "goal")
            if applicable and ends[endpoint][name]["passed"] is not True
        ]
        checks[name] = dict(
            applicable=applicable,
            feasible=not bad,
            violating_endpoints=bad,
            status="INFEASIBLE_BY_CONSTRUCTION"
            if bad
            else "FEASIBLE"
            if applicable
            else "NOT_APPLICABLE",
        )
    feasible = all((row["feasible"] for row in checks.values()))
    return dict(
        status="FEASIBLE" if feasible else "INFEASIBLE_BY_CONSTRUCTION",
        feasible=feasible,
        checks=checks,
        endpoints=ends,
        checker_source_sha256=sha(Path(__file__).parents[2] / "evaluation/semantic.py"),
        scope="Endpoints only, existing sampled primitive semantic checker, fixed initial orientation; no method outcome or continuous-path feasibility claim.",
    )


def classify_spec(spec: Any) -> Any:
    """Classify spec using the frozen runtime contract."""
    from scoop.tasks.scene.payload import carried_pose
    from scoop.execution.state import start_pose

    primitive, offset, _ = carried_pose(spec)
    start, quat, _ = start_pose(Path(spec["scene"]), Path(spec["state"]))
    result = classify(
        primitive, offset, quat, start, spec["goal"], spec["how"], spec["regions"]
    )
    result.update(
        initial_state_sha256=sha(spec["state"]),
        start=np.asarray(start).tolist(),
        goal=spec["goal"],
        geometry_source="Actual method-independent initialized state; goal at same initial hand orientation",
    )
    return result
