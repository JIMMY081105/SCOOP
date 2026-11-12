"""R1 and R2 verify fresh planning/execution and independent full-state rescoring."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest

from scoop._io import read, write
from scoop.eval.execution import measure, replay_physical
from conftest import FIXTURES, assert_arrays, join_states, load_spec

ARRAY_KEYS = (
    "q",
    "time_s",
    "robot_pos",
    "robot_quat",
    "timestamps",
    "target_positions",
)


@pytest.mark.parametrize("ident", ["I01", "I04", "I09"])
def test_r1_fresh_plan_is_bitwise_and_execution_agrees(
    ident: str, fresh_scoop_runs: dict
) -> None:
    row = fresh_scoop_runs[ident]
    with (
        np.load(row["folder"] / "whole_reference.npz") as actual,
        np.load(FIXTURES / "regression" / ident / "expected_plan.npz") as expected,
    ):
        assert_arrays(
            {key: actual[key] for key in ARRAY_KEYS},
            {key: expected[key] for key in ARRAY_KEYS},
        )
    assert (
        row["result"]["SAFE_DONE"]
        is read(FIXTURES / "regression" / ident / "expected_result.json")["SAFE_DONE"]
    )


def test_r1_changed_joint_number_is_rejected(fresh_scoop_runs: dict) -> None:
    with np.load(fresh_scoop_runs["I01"]["folder"] / "whole_reference.npz") as archive:
        expected = {key: archive[key].copy() for key in ARRAY_KEYS}
    changed = {key: value.copy() for key, value in expected.items()}
    changed["q"].flat[0] += 1e-12
    with pytest.raises(AssertionError):
        assert_arrays(changed, expected)


@pytest.mark.parametrize("ident", ["I01", "I04", "I09"])
def test_r2_rescore_complete_states_matches_every_original_gate(
    ident: str, tmp_path: Path
) -> None:
    source, output = FIXTURES / "regression" / ident, tmp_path / ident
    spec = load_spec(source)
    write(output / "spec.json", spec)
    join_states(source, output / "native/full_states.npz")
    shutil.copyfile(source / "expected_plan.npz", output / "planned.npz")
    write(output / "planned.json", {"parsed": {"constraints": []}})
    replay_physical(
        spec,
        source / "expected_plan.npz",
        output / "native/full_states.npz",
        output / "native",
    )
    actual, expected = measure(spec, output), read(source / "expected_result.json")
    assert {key: actual[key] for key in expected} == expected


def test_r2_changed_saved_state_is_rejected(tmp_path: Path) -> None:
    source, output = FIXTURES / "regression/I01", tmp_path / "mutated-state"
    spec = load_spec(source)
    write(output / "spec.json", spec)
    path = output / "native/full_states.npz"
    join_states(source, path)
    with np.load(path) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    arrays["qpos"][0, 0] += 0.05
    np.savez_compressed(path, **arrays)
    shutil.copyfile(source / "expected_plan.npz", output / "planned.npz")
    write(output / "planned.json", {"parsed": {"constraints": []}})
    replay_physical(spec, source / "expected_plan.npz", path, output / "native")
    actual, expected = measure(spec, output), read(source / "expected_result.json")
    with pytest.raises(AssertionError):
        assert {key: actual[key] for key in expected} == expected
