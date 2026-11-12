"""R6 preconditions and R7 release scans include corruption and dependency controls."""

from __future__ import annotations

from pathlib import Path

import pytest

from scoop.paths import REPO
from scoop.release_scan import scan
from scoop.scene.graph import load


def test_r6_scene_uses_only_pinned_local_submodule() -> None:
    graph = load()
    assert graph.upstream.resolve() == (REPO / "third_party/opensplat3d").resolve()
    assert graph.backend.startswith("Pinned offline")
    assert graph.data["nodes"]


def test_r6_missing_scene_does_not_fall_back_to_historical_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "missing-scene")


def test_r7_publishable_files_have_zero_findings() -> None:
    report = scan(REPO)
    assert report["passed"], report


def test_r7_secret_path_and_large_file_controls(tmp_path: Path) -> None:
    secret, host, large = (
        tmp_path / "secret.txt",
        tmp_path / "host.txt",
        tmp_path / "large.bin",
    )
    secret.write_text("gh" + "p_" + "x" * 32, "utf-8")
    host.write_text(chr(68) + ":" + chr(92) + "private", "utf-8")
    with large.open("wb") as stream:
        stream.truncate(5_000_001)
    report = scan(tmp_path, files=[secret, host, large])
    assert report["passed"] is False
    assert report["secret_count"] >= 1
    assert report["host_path_count"] == 1
    assert len(report["large_files"]) == 1


def test_r7_decimal_megabyte_boundary(tmp_path: Path) -> None:
    boundary = tmp_path / "boundary.npz"
    with boundary.open("wb") as stream:
        stream.truncate(5_000_000)
    assert scan(tmp_path, files=[boundary])["passed"] is True
    with boundary.open("ab") as stream:
        stream.write(b"0")
    report = scan(tmp_path, files=[boundary])
    assert report["passed"] is False
    assert report["large_files"] == [{"file": boundary.name, "bytes": 5_000_001}]
