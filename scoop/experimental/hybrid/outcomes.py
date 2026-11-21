"""Measure soft preferences from actual native executions against their SCOOP base."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scoop.core.io import read
from scoop.core.config import HYBRID_CONFIG


def compare_executions(
    base_folder: str | Path, method_folder: str | Path, preference: dict
) -> dict:
    """Report fixed speed and robot-base left metrics without changing hard gates."""
    base_folder, method_folder = Path(base_folder), Path(method_folder)
    baseline = read(base_folder / "result.json")
    result_path = method_folder / "result.json"
    result = read(result_path) if result_path.is_file() else {}
    report = {
        "SAFE_DONE": result.get("SAFE_DONE") is True,
        "SAFE_DONE_plus_payload": result.get("SAFE_DONE_plus_payload") is True,
        "preference_met": False,
        "preference": preference,
        "baseline_average_speed_m_s": baseline.get("average_speed_m_s"),
        "average_speed_m_s": result.get("average_speed_m_s"),
    }
    if preference["kind"] == "speed":
        before, after = (
            report["baseline_average_speed_m_s"],
            report["average_speed_m_s"],
        )
        if before is not None and before > 0 and after is not None:
            report.update(
                speed_ratio=after / before,
                preference_met=bool(
                    after >= HYBRID_CONFIG.preference_speed_ratio * before
                ),
                threshold_ratio=HYBRID_CONFIG.preference_speed_ratio,
            )
    elif (
        preference["kind"] == "direction"
        and preference.get("target") == "right"
        and preference["sign"] == -1
    ):
        paths = [
            base_folder / "native/execution.npz",
            method_folder / "native/execution.npz",
        ]
        if all(path.is_file() for path in paths):
            lateral = []
            progress = np.linspace(0, 1, HYBRID_CONFIG.preference_progress_samples)
            for path in paths:
                with np.load(path) as archive:
                    times, positions = archive["time_s"], archive["robot_pos"]
                    if times[-1] <= times[0] or np.any(np.diff(times) <= 0):
                        raise ValueError(
                            "Actual execution clock must be strictly increasing"
                        )
                    lateral.append(
                        np.interp(
                            progress,
                            (times - times[0]) / (times[-1] - times[0]),
                            positions[:, 1],
                        )
                    )
            displacement = float(np.mean(lateral[0] - lateral[1]))
            report.update(
                mean_left_displacement_m=displacement,
                threshold_m=HYBRID_CONFIG.preference_lateral_m,
                preference_met=bool(displacement >= HYBRID_CONFIG.preference_lateral_m),
                coordinate_convention="left=-y in robot-base frame",
                actual_execution_progress_samples=HYBRID_CONFIG.preference_progress_samples,
            )
    return report
