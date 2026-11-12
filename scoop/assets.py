"""Prepare checksum-verified scene meshes from pinned public and submodule sources."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import urllib.request

from scoop._io import read
from scoop.paths import REPO


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def prepare_assets(output: str | Path | None = None, *, offline: bool = False) -> Path:
    """Populate a data directory; reject missing, modified or path-escaping assets."""
    directory = Path(output or REPO / "data/assets")
    directory.mkdir(parents=True, exist_ok=True)
    directory = directory.resolve()
    manifest = read(REPO / "scoop/resources/assets.json")

    def obtain(item: dict) -> str:
        """Fetch or reuse exactly one checksum-bound asset."""
        path = (directory / item["path"]).resolve()
        if not path.is_relative_to(directory) or path == directory:
            raise ValueError(
                f"Asset path escapes the requested directory: {item['path']}"
            )
        if (
            path.is_file()
            and path.stat().st_size == item["bytes"]
            and _digest(path) == item["sha256"]
        ):
            return item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".download")
        if "submodule_path" in item:
            source = REPO / item["submodule_path"]
            if not source.is_file():
                raise FileNotFoundError(
                    "Initialize the pinned opensplat3d submodule before preparing assets"
                )
            shutil.copyfile(source, temporary)
        else:
            if offline:
                raise FileNotFoundError(
                    f"Missing verified offline asset: {item['path']}"
                )
            with (
                urllib.request.urlopen(item["url"], timeout=60) as response,
                temporary.open("wb") as stream,
            ):
                total = 0
                while block := response.read(1024 * 1024):
                    total += len(block)
                    if total > item["bytes"]:
                        raise ValueError(
                            f"Downloaded asset exceeds its recorded size: {item['path']}"
                        )
                    stream.write(block)
        if (
            temporary.stat().st_size != item["bytes"]
            or _digest(temporary) != item["sha256"]
        ):
            raise ValueError(f"Asset checksum mismatch: {item['path']}")
        os.replace(temporary, path)
        return item["path"]

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(obtain, manifest["assets"]))
    return directory


def main() -> None:
    """Prepare the asset directory used by examples and regression tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(prepare_assets(args.output, offline=args.offline))


if __name__ == "__main__":
    main()
