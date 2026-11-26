"""Measure posture and length on the saved, densified joint reference.

All measurements are analysis-only. They never change planning or execution
scores. Body coordinates come from the same MuJoCo model and frozen kinematics
as the plan. The start and end of each individual path define its envelope.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scoop.checking.state import StateChecker
from scoop.core.io import read, sha, write
from scoop.optimize.metrics import path_metrics
from scoop.tasks.spec import load_spec


DEFINITIONS = {
    "link4_z_excess_m": "Peak link4 world Z above the higher endpoint, floored at zero.",
    "joint_excursion_per_joint_rad": (
        "Maximum angular distance outside each joint's closed start-to-end interval."
    ),
    "max_joint_excursion_rad": "Largest excursion among the seven joints.",
    "joint7_travel_rad": "Sum of absolute joint7 increments along the dense reference.",
    "hand_detour_ratio": (
        "Sum of hand displacement lengths divided by endpoint distance. "
        "Undefined when endpoint distance is at most 1e-9 m."
    ),
    "last20_downward_ratio": (
        "Fraction of the final 20% of cumulative hand arc length on segments "
        "with negative world Z displacement. A segment crossing the 80% boundary "
        "contributes only its portion inside the tail. Undefined for a stationary hand."
    ),
    "elbow_above_shoulder_frame_ratio": (
        "Fraction of the saved dense reference frames with link4 world Z strictly "
        "greater than link2 world Z. Each frame, including endpoints, has equal weight."
    ),
}


@dataclass(frozen=True)
class SavedPlan:
    q: np.ndarray
    hand: np.ndarray
    time_s: np.ndarray

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1])


def load_plan(path: Path) -> SavedPlan:
    """Read the frozen reference arrays and reject malformed paths."""
    with np.load(path, allow_pickle=False) as archive:
        plan = SavedPlan(archive["q"], archive["robot_pos"], archive["time_s"])
    q, hand, times = plan.q, plan.hand, plan.time_s
    if q.ndim != 2 or not len(q) or q.shape[1] != 7:
        raise ValueError(f"Expected at least one seven-joint state: {path}")
    if hand.shape != (len(q), 3) or times.shape != (len(q),):
        raise ValueError(f"Hand or timestamp shape differs from joint path: {path}")
    if not all(np.isfinite(array).all() for array in (q, hand, times)):
        raise ValueError(f"Nonfinite trajectory data: {path}")
    if times[0] != 0.0 or np.any(np.diff(times) <= 0.0):
        raise ValueError(f"Expected a zero origin and strictly increasing timestamps: {path}")
    return plan


def measure_samples(
    q: np.ndarray, hand: np.ndarray, elbow_z: np.ndarray, shoulder_z: np.ndarray,
) -> dict:
    """Measure already-aligned dense reference samples."""
    if q.ndim != 2 or not len(q) or q.shape[1] != 7:
        raise ValueError("Expected a nonempty seven-joint reference path")
    if hand.shape != (len(q), 3) or elbow_z.shape != (len(q),) or shoulder_z.shape != (len(q),):
        raise ValueError("Joint, hand, elbow and shoulder samples must align")
    if not all(np.isfinite(array).all() for array in (q, hand, elbow_z, shoulder_z)):
        raise ValueError("Posture samples must be finite")

    lower, upper = np.minimum(q[0], q[-1]), np.maximum(q[0], q[-1])
    excursion = np.maximum(lower - q, q - upper).max(axis=0)
    metrics = path_metrics(q, hand, {"link4": elbow_z}, np.ones(7))
    increments = np.diff(hand, axis=0)
    lengths = np.linalg.norm(increments, axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    total = cumulative[-1]
    downward = None
    if total > 0.0:
        tail_start = 0.8 * total
        overlap = np.maximum(0.0, cumulative[1:] - np.maximum(tail_start, cumulative[:-1]))
        downward = float(overlap[increments[:, 2] < 0.0].sum() / (total - tail_start))
    return {
        "link4_z_excess_m": metrics["link4_z_excess_m"],
        "joint_excursion_per_joint_rad": excursion.tolist(),
        "max_joint_excursion_rad": float(excursion.max()),
        "joint7_travel_rad": metrics["joint_travel_per_joint"][6],
        "joint_length_l2": metrics["joint_length_l2"],
        "hand_length_m": metrics["hand_length_m"],
        "hand_straight_m": metrics["hand_straight_m"],
        "hand_detour_ratio": metrics["hand_detour_ratio"],
        "last20_downward_ratio": downward,
        "elbow_above_shoulder_frame_ratio": float(np.mean(elbow_z > shoulder_z)),
    }


def measure_plan(spec: dict | Path | str, planned: Path, *, checker: StateChecker | None = None) -> dict:
    """Measure one plan with frozen FK and verify it against saved hand positions.

    If a checker is supplied, the caller must own it and provide the same spec
    it was constructed with. Its current pose becomes the final reference pose.
    """
    if isinstance(spec, (str, Path)):
        spec = load_spec(spec)
    if checker is None:
        checker = StateChecker(spec)
    elif checker.spec != spec:
        raise ValueError("The provided checker was constructed with a different task spec")

    plan = load_plan(planned)
    elbow_id = checker.model.body("link4").id
    shoulder_id = checker.model.body("link2").id
    elbow_z, shoulder_z = np.empty(len(plan.q)), np.empty(len(plan.q))
    hand = np.empty_like(plan.hand, dtype=float)
    for i, joints in enumerate(plan.q):
        hand[i], _ = checker.set(joints)
        elbow_z[i] = checker.data.xpos[elbow_id, 2]
        shoulder_z[i] = checker.data.xpos[shoulder_id, 2]
    if not np.allclose(hand, plan.hand, rtol=0.0, atol=1e-9):
        delta = float(np.max(np.abs(hand - plan.hand)))
        raise ValueError(f"Saved hand positions do not match task FK (max error {delta:.3g} m): {planned}")
    return dict(
        measure_samples(plan.q, hand, elbow_z, shoulder_z),
        duration_s=plan.duration_s,
        posture_frames=len(plan.q),
    )


def bound_plan(row: dict) -> tuple[dict, Path]:
    """Resolve a PLANNED result row and verify its task and plan provenance."""
    if row["status"] != "PLANNED":
        raise ValueError("Posture analysis requires a PLANNED reference")
    run = Path(row["output"]).resolve()
    spec_path = Path(row.get("spec_path") or read(run / "request.json")["spec_path"])
    spec = load_spec(spec_path)
    planned = run / "planned.npz"
    for key, path in (
        ("spec_sha256", spec_path), ("scene_xml_sha256", Path(spec["scene"]) / "scene.xml"),
        ("state_sha256", Path(spec["state"])), ("planned_sha256", planned),
    ):
        if sha(path) != row[key]:
            raise ValueError(f"Result row {key} does not match {path}")
    plan_result = read(run / "plan_result.json")
    if plan_result["plan_status"] != "PLANNED" or plan_result["planned_sha256"] != row["planned_sha256"]:
        raise ValueError(f"Plan result disagrees with result row: {run}")
    return spec, planned


def read_rows(path: Path) -> list[dict]:
    data = read(path)
    rows = data["rows"] if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty result row list: {path}")
    return rows


def measure_rows(rows: list[dict]) -> list[dict]:
    """Add posture fields to every PLANNED row without modifying scoring."""
    output = []
    for row in rows:
        if row["status"] == "PLANNED":
            spec, path = bound_plan(row)
            output.append(dict(row, **measure_plan(spec, path)))
        else:
            output.append(dict(row))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--planned", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rows is not None:
        if args.spec is not None or args.planned is not None:
            parser.error("--rows cannot be combined with a single plan")
        write(args.output, {
            "rows": measure_rows(read_rows(args.rows)),
            "source_rows": str(args.rows.resolve()),
            "source_rows_sha256": sha(args.rows),
            "definitions": DEFINITIONS,
        })
        return
    if args.spec is None or args.planned is None:
        parser.error("Pass --rows or both --spec and --planned")
    spec = load_spec(args.spec)
    write(args.output, {
        "planned": str(args.planned.resolve()),
        "planned_sha256": sha(args.planned),
        "spec": str(args.spec.resolve()),
        "spec_sha256": sha(args.spec),
        "scene_xml_sha256": sha(Path(spec["scene"]) / "scene.xml"),
        "state_sha256": sha(spec["state"]),
        "metrics": measure_plan(spec, args.planned),
        "definitions": DEFINITIONS,
    })


if __name__ == "__main__":
    main()