"""Score actual executions against reference hard constraints without changing gates."""

from __future__ import annotations
from typing import Any
from pathlib import Path
import copy
import numpy as np
from scoop.core.io import read, sha


def evaluate_reference(reference: Any, raw: Any, folder: Any) -> Any:
    """All new labels use original physical gates and original semantic functions."""
    folder = Path(folder)
    result = dict(
        status=raw.get("status"),
        source_folder=str(folder),
        original_result_SHA256=sha(folder / "result.json")
        if (folder / "result.json").exists()
        else None,
    )
    if raw.get("status") != "EXECUTED":
        return dict(
            result,
            reached_B=False,
            physical_clean=False,
            semantic_safe=False,
            SAFE_DONE=False,
            first_failure=raw.get("status", "NOT_STARTED"),
        )
    from scoop.evaluation.semantic import semantic
    from scoop.tasks.scene.payload import carried_pose

    actual_spec = read(folder / "spec.json")
    execution = folder / "native/execution.npz"
    if not execution.is_file():
        return dict(
            result,
            reached_B=None,
            physical_clean=None,
            semantic_safe=None,
            SAFE_DONE=None,
            first_failure="UNMEASURED_REFERENCE_EXECUTION",
        )
    if actual_spec["object_id"] != reference["object_id"]:
        return dict(
            result,
            reached_B=False,
            physical_clean=False,
            semantic_safe=None,
            semantic=None,
            SAFE_DONE=False,
            first_failure="REFERENCE_OBJECT",
            original_physical_clean=raw.get("physical_clean"),
            scope="Wrong carried object cannot complete the reference task; no fabricated reference-semantic passes",
        )
    with np.load(execution) as z:
        hp = z["robot_pos"].copy()
        hq = z["robot_quat"].copy()
        sample_times = z["time_s"].copy()
    adapted = copy.deepcopy(reference)
    adapted.update(state=actual_spec["state"], scene=actual_spec["scene"])
    primitive, hand_offset, _ = carried_pose(adapted)
    sem = semantic(
        hp,
        hq,
        sample_times,
        primitive,
        hand_offset,
        reference["how"],
        reference["regions"],
        baseline_speed=reference["baseline_speed"],
        exempt_destination=reference.get("exempt_destination"),
    )
    relations = {}
    for rel in ("above", "near"):
        selected = [r for r in reference["regions"] if r["relation"] == rel]
        relations[rel] = semantic(
            hp,
            hq,
            sample_times,
            primitive,
            hand_offset,
            reference["how"],
            selected,
            baseline_speed=reference["baseline_speed"],
            exempt_destination=reference.get("exempt_destination"),
        )["KEEPOUT"]
    error = float(np.linalg.norm(hp[-1] - reference["goal"]))
    reached = error <= 0.02
    physical = (
        all(
            (
                raw["gates"][k]
                for k in ("tracking", "no_arm_contacts", "positive_sampled_clearance")
            )
        )
        and reached
    )
    safe = all((v["passed"] is True for v in sem.values() if v["applicable"]))
    failure = next(
        (
            k
            for k in ("tracking", "no_arm_contacts", "positive_sampled_clearance")
            if not raw["gates"][k]
        ),
        None,
    )
    if failure is None and (not reached):
        failure = "REFERENCE_B"
    if failure is None:
        failure = next(
            (
                k
                for k in ("KEEPOUT", "SLOW", "LOW", "TILT")
                if sem[k]["applicable"] and sem[k]["passed"] is not True
            ),
            "PASS",
        )
    return dict(
        result,
        reached_B=reached,
        reference_hand_goal_error_m=error,
        physical_clean=physical,
        semantic=sem,
        keepout_by_relation=relations,
        semantic_safe=safe,
        SAFE_DONE=physical and safe,
        first_failure=failure,
        grasp_contact=raw.get("grasp_contact"),
        execution_sha256=sha(execution),
        semantic_sampling="All original native execution samples; no downsampling of reference gates",
        scorer_source_sha256=sha(__file__),
    )
