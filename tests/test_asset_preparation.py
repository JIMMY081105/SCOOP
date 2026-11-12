"""Exercise first-use concurrent assets and reject real manifest path escapes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from scoop import assets


def fixture_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Provide local checksum-bound sources without making network requests."""
    source = tmp_path / "source.bin"
    source.write_bytes(b"portable asset witness\n")
    entries = [
        {
            "path": f"group_{number % 4}/mesh_{number:03d}.obj",
            "submodule_path": source.name,
            "bytes": source.stat().st_size,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        for number in range(32)
    ]
    monkeypatch.setattr(assets, "REPO", tmp_path)
    monkeypatch.setattr(assets, "read", lambda _: {"assets": entries})
    return entries


def test_first_use_assets_prepare_every_missing_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = fixture_manifest(tmp_path, monkeypatch)
    for trial in range(4):
        output = tmp_path / f"new_checkout_{trial}" / "data/assets"
        actual = assets.prepare_assets(output, offline=True)
        assert actual == output.resolve()
        for item in entries:
            path = actual / item["path"]
            assert path.is_file()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]


@pytest.mark.parametrize("relative", ["../outside.obj", "../../outside.obj", "."])
def test_asset_manifest_escape_is_rejected_before_any_copy(
    relative: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = fixture_manifest(tmp_path, monkeypatch)
    entries.append(dict(entries[0], path=relative))
    output = tmp_path / "new_checkout/assets"
    with pytest.raises(ValueError, match="escapes"):
        assets.prepare_assets(output, offline=True)
    assert not list(output.rglob("*.obj"))
    assert not (output.parent / "outside.obj").exists()


def test_duplicate_asset_destination_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = fixture_manifest(tmp_path, monkeypatch)
    entries.append(dict(entries[0]))
    with pytest.raises(ValueError, match="Duplicate"):
        assets.prepare_assets(tmp_path / "new_checkout/assets", offline=True)
