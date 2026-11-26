"""Toy controls for the posture definitions and video selection."""

from pathlib import Path

import numpy as np
import pytest

from tools.posture_metrics import SavedPlan, load_plan, measure_plan, measure_samples
from tools.posture_video import holdout_jobs, interpolate


def test_pose_envelope_and_arc_length_tail():
    q = np.zeros((3, 7))
    q[1, [1, 2, 6]] = [-0.2, 0.8, 0.7]
    q[-1, [1, 2, 6]] = [0.1, 0.3, -0.1]
    # Lengths 9 then 1, with only the final metre descending.
    hand = np.array([[0.0, 0.0, 1.0], [9.0, 0.0, 1.0], [9.0, 0.0, 0.0]])
    elbow_z = np.array([0.2, 0.7, 0.3])
    shoulder_z = np.array([0.25, 0.4, 0.3])
    measured = measure_samples(q, hand, elbow_z, shoulder_z)

    assert measured["link4_z_excess_m"] == pytest.approx(0.4)
    assert measured["joint_excursion_per_joint_rad"] == pytest.approx([0, 0.2, 0.5, 0, 0, 0, 0.7])
    assert measured["max_joint_excursion_rad"] == pytest.approx(0.7)
    assert measured["joint7_travel_rad"] == pytest.approx(1.5)
    assert measured["hand_detour_ratio"] == pytest.approx(10.0 / np.sqrt(82.0))
    assert measured["last20_downward_ratio"] == pytest.approx(0.5)
    assert measured["elbow_above_shoulder_frame_ratio"] == pytest.approx(1 / 3)


def test_descending_segment_crossing_tail_boundary_counts_only_overlap():
    hand = np.array([[0, 0, 9], [0, 0, 0], [1, 0, 0]], dtype=float)
    measured = measure_samples(np.zeros((3, 7)), hand, np.zeros(3), np.zeros(3))
    assert measured["last20_downward_ratio"] == pytest.approx(0.5)


def test_stationary_hand_ratios_undefined():
    measured = measure_samples(np.zeros((1, 7)), np.zeros((1, 3)), np.zeros(1), np.zeros(1))
    assert measured["hand_detour_ratio"] is None
    assert measured["last20_downward_ratio"] is None
    assert measured["elbow_above_shoulder_frame_ratio"] == 0


def test_saved_ref_timestamp_and_interpolation(tmp_path):
    q = np.arange(21, dtype=float).reshape(3, 7)
    hand = np.zeros((3, 3))
    path = tmp_path / "ref.npz"
    np.savez(path, q=q, robot_pos=hand, time_s=[0, 2, 6])
    plan = load_plan(path)
    assert plan.duration_s == 6.0
    np.testing.assert_array_equal(interpolate(plan, 4.0), (q[1] + q[2]) / 2)
    np.testing.assert_array_equal(interpolate(plan, 8.0), q[-1])

    bad = tmp_path / "nonmonotonic.npz"
    np.savez(bad, q=q, robot_pos=hand, time_s=[0, 2, 2])
    with pytest.raises(ValueError, match="strictly increasing"):
        load_plan(bad)


def test_frozen_fk_rejects_saved_hand_mutation(tmp_path):
    fixture = Path(__file__).parent / "fixtures/regression/I01"
    saved = load_plan(fixture / "expected_plan.npz")
    spec = fixture / "spec.json"
    measured = measure_plan(spec, fixture / "expected_plan.npz")
    assert measured["duration_s"] == saved.duration_s
    assert measured["posture_frames"] == len(saved.q)

    hand = saved.hand.copy()
    hand[0, 0] += 0.001
    mutated = tmp_path / "bad_hand.npz"
    np.savez(mutated, q=saved.q, robot_pos=hand, time_s=saved.time_s)
    with pytest.raises(ValueError, match="do not match task FK"):
        measure_plan(spec, mutated)


def test_holdout_rank_selects_five_comparable_pairs_and_resolves_ties():
    rows = []
    for i in range(8):
        rows.append(dict(task_id=f"task{i}", config_id="RRT", status="PLANNED",
                         link4_z_excess_m=0.0, max_joint_excursion_rad=0.0))
        rows.append(dict(task_id=f"task{i}", config_id="RC",
                         status="TIMEOUT" if i == 7 else "PLANNED",
                         link4_z_excess_m=0.02 * i, max_joint_excursion_rad=1.5 if i == 2 else 0.0))
    jobs = holdout_jobs(rows[::-1], "RC")
    assert [job["task_id"] for job in jobs] == ["task6", "task5", "task4", "task2", "task3"]
    with pytest.raises(ValueError, match="More than one primary"):
        holdout_jobs(rows + [rows[0]], "RC")