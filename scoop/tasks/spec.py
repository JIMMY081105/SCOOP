"""Portable initialized task specifications used by every planner and scorer."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from scoop.core.io import read


class TaskSpec(TypedDict, total=False):
    """Numerical task inputs; paths are resolved relative to the spec document."""

    task_id: str
    object_id: int
    scene: str
    state: str
    object_reference_state: str
    goal: list[float]
    world: list[dict]
    carried_record: dict
    initialization: dict
    regions: list[dict]
    how: dict
    constraints: list[dict]
    baseline_speed: float | None
    mode: str
    method: str


def load_spec(path: str | Path) -> TaskSpec:
    """Load an initialized spec without reading historical output directories."""
    path = Path(path).resolve()
    spec = read(path)
    for key in ("scene", "state", "object_reference_state"):
        if key not in spec:
            raise ValueError("Task spec is missing " + key)
        value = Path(spec[key])
        spec[key] = str(value if value.is_absolute() else path.parent / value)
    for key in (
        "object_id",
        "goal",
        "how",
        "regions",
        "world",
        "carried_record",
        "initialization",
    ):
        if key not in spec:
            raise ValueError("Task spec is missing " + key)
    return spec
