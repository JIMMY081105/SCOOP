"""R4 and R5 compare genuine GELATO changes and regenerated GeoPF initial paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scoop.baselines.pipeline import initial_path, reshape_path, track_path
from conftest import FIXTURES, assert_arrays, load_spec


@pytest.mark.parametrize("method", ["gelato_native", "gelato_rule"])
def test_r4_original_gelato_matches_frozen_waypoints(
    method: str, tmp_path: Path
) -> None:
    source, output = FIXTURES / "baselines" / method, tmp_path / method
    spec = load_spec(source)
    reshape_path(
        spec, output, spec["constraints"], initial=source / "expected_initial.npz"
    )
    for leaf in ("raw_gelato.npz", "planned.npz"):
        with (
            np.load(output / leaf) as actual,
            np.load(source / ("expected_" + leaf)) as expected,
        ):
            assert_arrays(
                {key: actual[key] for key in expected.files},
                {key: expected[key] for key in expected.files},
                tolerance=1e-12,
            )
    track_path(spec, output)
    with (
        np.load(output / "whole_reference.npz") as actual,
        np.load(source / "expected_whole_reference.npz") as expected,
    ):
        assert_arrays(
            {key: actual[key] for key in expected.files},
            {key: expected[key] for key in expected.files},
            tolerance=1e-12,
        )


def test_r4_changed_gelato_waypoint_is_rejected() -> None:
    with np.load(
        FIXTURES / "baselines/gelato_native/expected_raw_gelato.npz"
    ) as archive:
        expected = {key: archive[key].copy() for key in archive.files}
    changed = {key: value.copy() for key, value in expected.items()}
    changed["traj"][0, 0] += 1e-8
    with pytest.raises(AssertionError):
        assert_arrays(changed, expected, tolerance=1e-12)


def test_r5_geopf_initial_path_is_regenerated_bitwise(tmp_path: Path) -> None:
    source = FIXTURES / "baselines/geopf"
    initial_path(load_spec(source), tmp_path)
    with (
        np.load(tmp_path / "initial.npz") as actual,
        np.load(source / "expected_initial.npz") as expected,
    ):
        assert_arrays(
            {key: actual[key] for key in expected.files},
            {key: expected[key] for key in expected.files},
        )


def test_r5_changed_initial_position_is_rejected() -> None:
    with np.load(FIXTURES / "baselines/geopf/expected_initial.npz") as archive:
        expected = {key: archive[key].copy() for key in archive.files}
    changed = {key: value.copy() for key, value in expected.items()}
    changed["robot_pos"][0, 0] += 1e-12
    with pytest.raises(AssertionError):
        assert_arrays(changed, expected)
