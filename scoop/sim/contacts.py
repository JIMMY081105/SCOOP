"""Preserve the original base-mount and declared push contact exceptions."""

from __future__ import annotations
from typing import Any


def allowed_contact(
    body_a: Any,
    body_b: Any,
    geom_a: Any,
    geom_b: Any,
    object_id: Any = None,
    mode: Any = None,
) -> Any:
    """Allowed contact using the frozen runtime contract."""
    if (
        body_a == "link0"
        and geom_b in ("k_table", "k_floor")
        or (body_b == "link0" and geom_a in ("k_table", "k_floor"))
    ):
        return "base_mount"
    hands = {"hand", "left_finger", "right_finger"}
    target = f"k_obj_{object_id}_cleaned"
    if mode == "push" and (
        body_a in hands and body_b == target or (body_b in hands and body_a == target)
    ):
        return "expected_push"
    return None
