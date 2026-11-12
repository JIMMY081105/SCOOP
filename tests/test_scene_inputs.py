"""Bind graph exports to the requested scene even when mesh storage is separate."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from scoop._io import read
from scoop.cli import main
from scoop.language.client import CodexClient
from conftest import FIXTURES


def graph_copy(tmp_path: Path) -> Path:
    """Place complete scene metadata in a caller-owned input directory."""
    graph = tmp_path / "new_graph"
    graph.mkdir()
    for name in ("scene_graph.json", "words.json", "exported_objects.json"):
        shutil.copyfile(FIXTURES / "example_graph" / name, graph / name)
    return graph


def test_separate_mesh_directory_preserves_graph_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = graph_copy(tmp_path)
    meshes = tmp_path / "separate_assets/meshes"
    meshes.mkdir(parents=True)
    output = tmp_path / "refused_run"

    def forbid_live_call(*args: object, **kwargs: object) -> None:
        raise AssertionError("A rule-only input check must not call a language model")

    monkeypatch.setattr(CodexClient, "complete_json", forbid_live_call)
    code = main(
        [
            "run",
            "--scene",
            str(graph),
            "--mesh-scene",
            str(meshes),
            "--instruction",
            "hello",
            "--parser",
            "rule",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    result = read(output / "result.json")
    assert result["native_executed"] is False
    assert result["SAFE_DONE"] is False
    assert read(output / "extraction.json")["compiled"]["status"] != "EXECUTE"


def test_missing_explicit_exports_never_falls_back_to_another_scene(
    tmp_path: Path,
) -> None:
    graph = graph_copy(tmp_path)
    with pytest.raises(FileNotFoundError, match="exported_objects"):
        main(
            [
                "run",
                "--scene",
                str(graph),
                "--exports",
                str(tmp_path / "missing.json"),
                "--instruction",
                "hello",
                "--parser",
                "rule",
                "--output",
                str(tmp_path / "run"),
            ]
        )
