"""Resolve repository assets and writable data through arguments or environment."""

from __future__ import annotations
import os
from pathlib import Path

REPO = Path(os.environ.get("SCOOP_REPOSITORY", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("SCOOP_DATA", REPO / "data"))
KOYO = REPO / "third_party" / "opensplat3d"
GRAPH = KOYO / "scene_graph" / "20260403004749-fb9c4b5e"
