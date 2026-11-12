"""Portable frozen-fixture setup with no dependency on historical research paths."""

from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np
import pytest

from scoop._io import read, write
from scoop.paths import REPO
from resource_gate import admit

FIXTURES = Path(__file__).parent / "fixtures"


def load_spec(directory: Path) -> dict:
    """Resolve only the fixture's three portable input paths."""
    spec = read(directory / "spec.json")
    for key in ("scene", "state", "object_reference_state"):
        spec[key] = str(directory / spec[key])
    return spec


def join_states(directory: Path, output: Path) -> None:
    """Reconstruct every lossless full-state chunk in its original sample order."""
    manifest = read(directory / "full_states.json")
    arrays = {key: [] for key in manifest["keys"]}
    for chunk in manifest["chunks"]:
        with np.load(directory / chunk["file"]) as archive:
            for key in arrays:
                arrays[key].append(archive[key].copy())
    values = {key: np.concatenate(parts, axis=0) for key, parts in arrays.items()}
    assert len(values["time_s"]) == manifest["frames"]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **values)


def assert_arrays(actual: dict, expected: dict, *, tolerance: float = 0.0) -> None:
    """Reject changed shapes, dtypes or numbers, including a changed signed zero."""
    assert actual.keys() == expected.keys()
    for key in expected:
        first, second = np.asarray(actual[key]), np.asarray(expected[key])
        assert first.shape == second.shape, key
        assert first.dtype == second.dtype, key
        if tolerance and first.dtype.kind in "fc":
            assert np.isfinite(first).all() and np.isfinite(second).all(), key
            np.testing.assert_allclose(
                first, second, rtol=0, atol=tolerance, err_msg=key
            )
        else:
            assert first.tobytes(order="C") == second.tobytes(order="C"), key


@pytest.fixture(scope="session", autouse=True)
def verify_assets() -> None:
    """Require prepared checksum-bound assets before scientific regression tests."""
    manifest = read(REPO / "scoop/resources/assets.json")
    missing = []
    for item in manifest["assets"]:
        path = REPO / "data/assets" / item["path"]
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
        ):
            missing.append(item["path"])
    if missing:
        pytest.fail(
            "Prepare scene meshes first: python -m scoop.assets; missing "
            + str(missing[:3])
        )


@pytest.fixture(autouse=True)
def resource_admission() -> None:
    """Apply the optional local admission policy before every serial test unit."""
    admit()


@pytest.fixture(scope="session")
def fresh_scoop_runs(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Plan and execute three frozen tasks afresh with the registered seed."""
    from scoop.planner.joint import plan
    from scoop.sim.joint import execute
    from scoop.eval.execution import measure

    root = tmp_path_factory.mktemp("fresh-scoop")
    rows = {}
    for ident in ("I01", "I04", "I09"):
        admit()
        source, output = FIXTURES / "regression" / ident, root / ident
        output.mkdir()
        spec = load_spec(source)
        write(output / "spec.json", spec)
        plan(output, spec["seed"])
        assert read(output / "joint_plan.json")["status"] == "PLANNED"
        execute(
            Path(spec["scene"]),
            output / "whole_reference.npz",
            Path(spec["state"]),
            output / "native",
            q_reference=output / "whole_reference.npz",
            object_id=spec["object_id"],
            mode=spec["mode"],
        )
        result = measure(spec, output)
        rows[ident] = dict(folder=output, spec=spec, result=result)
    return rows
