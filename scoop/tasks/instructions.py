"""Load the 30 registered placement instructions and canonical reference answers."""

from __future__ import annotations
from scoop._io import read
from scoop.paths import REPO


def instructions() -> list[dict]:
    """Read the fixed instruction set without consulting result files."""
    return read(REPO / "scoop/resources/instructions.json")
