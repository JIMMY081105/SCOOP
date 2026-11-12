"""Reject soft-field leaks, unsafe mixtures and reversed executed preferences."""

from __future__ import annotations

import hashlib
from pathlib import Path

from jsonschema import ValidationError
import numpy as np
import pytest

from conftest import FIXTURES, assert_arrays, load_spec
from scoop._io import read, write
from scoop.hybrid import language, pipeline
from scoop.hybrid.outcomes import compare_executions
from scoop.language.client import CachedClient, request_key
from scoop.language.extract import TEMPLATE
from scoop.language.service import task_schema
from scoop.scene.graph import load

FASTER = {"kind": "speed", "sign": 1, "magnitude": "a_bit"}
LEFT = {"kind": "direction", "sign": -1, "magnitude": "a_bit", "target": "right"}


def test_hybrid_schema_preserves_every_original_hard_field() -> None:
    graph = load(FIXTURES / "example_graph")
    original = task_schema(graph)
    extended = language.hybrid_schema(graph, ["green_can_30"])
    del extended["properties"]["preferences"]
    extended["required"].remove("preferences")
    assert extended == original == task_schema(graph)
    assert (
        hashlib.sha256(TEMPLATE.encode()).hexdigest()
        == "79d35b07981bdb90f1203eb7811dd6e131f5888e6c12a117b8c1f0bcd9f4b00b"
    )


def test_hybrid_cached_answer_compiles_the_identical_hard_task() -> None:
    graph = load(FIXTURES / "example_graph")
    frozen = read(FIXTURES / "language/I01.json")
    names = ["green_can_30"]
    instruction = frozen["instruction"] + " A bit faster."
    answer = dict(frozen["cached_answer"], preferences=[FASTER])
    key = request_key(
        language.hybrid_prompt(instruction, graph, names),
        language.hybrid_schema(graph, names),
    )
    result = language.extract_hybrid_instruction(
        instruction, graph, names, client=CachedClient({key: answer})
    )
    assert result["compiled"] == frozen["lm_compiled"]
    assert result["preferences"] == [FASTER]
    assert "preferences" not in result["answer"]
    assert "preferences" not in frozen["cached_answer"]


def test_soft_only_mapping_uses_original_left_axis_and_weights() -> None:
    actual = language.gelato_preferences([FASTER, LEFT], ["obstacle"])
    assert actual == [
        {"func": "speed", "s": 1, "w": 1, "obj_name": None, "dir": [0, 0, 0]},
        {"func": "cartesian_grad", "s": 1, "w": 1, "obj_name": None, "dir": [0, -1, 0]},
    ]
    assert (
        language.gelato_preferences(
            [
                {
                    "kind": "distance",
                    "sign": -1,
                    "magnitude": "much",
                    "target": "obstacle",
                }
            ],
            ["obstacle"],
        )[0]["w"]
        == 3
    )


@pytest.mark.parametrize(
    "record",
    [
        dict(FASTER, SLOW=False),
        dict(FASTER, sign=0),
        {"kind": "direction", "sign": -1, "magnitude": "a_bit"},
        {"kind": "distance", "sign": 1, "magnitude": "a_bit", "target": "missing"},
        dict(FASTER, target="right"),
    ],
)
def test_hybrid_malformed_or_hard_preference_is_rejected(record: dict) -> None:
    with pytest.raises((ValidationError, ValueError)):
        language.validate_preferences([record], ["obstacle"])


def test_dense_checker_rejects_an_interior_violation_with_safe_endpoints() -> None:
    class Checker:
        q0 = np.zeros(7)

        def goal_ok(self, q: np.ndarray) -> bool:
            return q[0] == 0.04

        def valid(self, q: np.ndarray) -> bool:
            return q[0] != 0.02

        def report(self) -> dict:
            return {"interior_rejected": True}

    # The first valid point needs geometry, so reject at the first interior
    # point while supplying its genuine zero start pose through the test double.
    checker = Checker()
    checker.hand, checker.body = 0, 1
    checker.data = type(
        "Data", (), {"xpos": np.zeros((2, 3)), "xquat": np.tile([1, 0, 0, 0], (2, 1))}
    )()
    values = {
        "q": np.array([np.zeros(7), [0.04, 0, 0, 0, 0, 0, 0]]),
        "time_s": np.array([0.0, 1.0]),
    }
    audit, _ = pipeline.check_reference({}, values, checker=checker)
    assert audit["reason"] == "HARD_STATE" and audit["first_rejected_dense_index"] == 1


def test_real_checker_rejects_changed_speed_and_nonfinite_joint() -> None:
    source = FIXTURES / "regression/I01"
    spec = load_spec(source)
    values = pipeline.load_reference(source / "expected_plan.npz")
    original, _ = pipeline.check_reference(spec, values)
    assert original["passed"] is True
    changed = {key: value.copy() for key, value in values.items()}
    changed["time_s"] *= 0.01
    assert pipeline.check_reference(spec, changed)[0]["reason"] == "HARD_SPEED"
    changed["q"][1, 0] = np.nan
    assert (
        pipeline.check_reference(spec, changed)[0]["reason"]
        == "INVALID_JOINTS_OR_CLOCK"
    )


def test_invalid_proposal_falls_back_bitwise_without_claiming_preference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = FIXTURES / "regression/I01"
    original = pipeline.load_reference(source / "expected_plan.npz")

    def invalid(*args, **kwargs):
        raise FloatingPointError("Injected bad GELATO number")

    monkeypatch.setattr(pipeline, "propose", invalid)
    metadata = pipeline.adapt(
        load_spec(source), source / "expected_plan.npz", tmp_path, [FASTER]
    )
    assert metadata["status"] == "PLANNED" and metadata["alpha"] == 0.0
    assert len(metadata["attempts"]) == 5
    assert all(not item["passed"] for item in metadata["attempts"][:-1])
    assert_arrays(pipeline.load_reference(tmp_path / "whole_reference.npz"), original)
    assert "Injected bad GELATO number" in metadata["proposal_error"]


def test_actual_gelato_boundary_receives_only_soft_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = FIXTURES / "regression/I01"
    spec = load_spec(source)
    assert spec["constraints"]
    calls = []

    def capture(trajectory, scene, constraints):
        calls.append(constraints)
        raise RuntimeError("Soft boundary probe; skip numerical deformation")

    monkeypatch.setattr(pipeline.gelato, "reshape", capture)
    metadata = pipeline.adapt(spec, source / "expected_plan.npz", tmp_path, [FASTER])
    assert calls == [
        [{"func": "speed", "s": 1, "w": 1, "obj_name": None, "dir": [0, 0, 0]}]
    ]
    assert read(tmp_path / "soft_request.json")["hard_records_passed_to_gelato"] == []
    assert (
        metadata["alpha"] == 0.0 and "Soft boundary probe" in metadata["proposal_error"]
    )


def test_no_preferences_preserve_the_base_without_calling_gelato(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = FIXTURES / "regression/I01"

    def unexpected(*args, **kwargs):
        pytest.fail("No preference must not call the deformation stage")

    monkeypatch.setattr(pipeline, "propose", unexpected)
    metadata = pipeline.adapt(
        load_spec(source), source / "expected_plan.npz", tmp_path, []
    )
    assert metadata["alpha"] == 0.0 and metadata["proposal_error"] is None
    assert metadata["proposal_skipped"] == "NO_SOFT_PREFERENCES"
    assert_arrays(
        pipeline.load_reference(tmp_path / "whole_reference.npz"),
        pipeline.load_reference(source / "expected_plan.npz"),
    )


def test_largest_safe_alpha_is_selected_before_smaller_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = FIXTURES / "regression/I01"
    original = pipeline.load_reference(source / "expected_plan.npz")
    monkeypatch.setattr(
        pipeline,
        "propose",
        lambda *args: {"q": original["q"].copy(), "time_s": original["time_s"].copy()},
    )
    metadata = pipeline.adapt(
        load_spec(source), source / "expected_plan.npz", tmp_path, [FASTER]
    )
    assert metadata["alpha"] == 1.0 and len(metadata["attempts"]) == 1
    assert metadata["attempts"][0]["max_joint_step_rad"] <= 0.02 + 1e-12


def test_execution_preference_metrics_detect_direction_and_speed_boundary(
    tmp_path: Path,
) -> None:
    base, method = tmp_path / "base", tmp_path / "method"
    for folder in (base, method):
        (folder / "native").mkdir(parents=True)
        write(folder / "result.json", {"SAFE_DONE": True, "average_speed_m_s": 0.1})
    times = np.array([0.0, 1.0])
    np.savez_compressed(
        base / "native/execution.npz", time_s=times, robot_pos=np.zeros((2, 3))
    )
    left_positions = np.array([[0, -0.02, 0], [0, -0.02, 0]])
    np.savez_compressed(
        method / "native/execution.npz", time_s=times, robot_pos=left_positions
    )
    assert compare_executions(base, method, LEFT)["preference_met"] is True
    np.savez_compressed(
        method / "native/execution.npz", time_s=times, robot_pos=-left_positions
    )
    assert compare_executions(base, method, LEFT)["preference_met"] is False
    write(method / "result.json", {"SAFE_DONE": True, "average_speed_m_s": 0.1099999})
    assert compare_executions(base, method, FASTER)["preference_met"] is False
    write(method / "result.json", {"SAFE_DONE": True, "average_speed_m_s": 0.111})
    assert compare_executions(base, method, FASTER)["preference_met"] is True
