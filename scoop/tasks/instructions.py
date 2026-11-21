"""Load the 30 registered placement instructions and canonical reference answers."""

from __future__ import annotations
from scoop.core.io import read
from scoop.core.paths import REPO


def instructions() -> list[dict]:
    """Read the fixed instruction set without consulting result files."""
    return read(REPO / "scoop/resources/instructions.json")
