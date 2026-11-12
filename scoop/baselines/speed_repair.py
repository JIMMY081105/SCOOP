"""Apply the frozen decoder for nonpositive GELATO speeds."""

from __future__ import annotations
from typing import Any
import math

POLICY = "single-slower-relative-pace-v1"


def repair(original: Any, raw: Any, constraints: Any) -> Any:
    """Repair using the frozen runtime contract."""
    if len(original) != len(raw) or len(raw) < 2:
        raise ValueError("inconsistent trajectory")
    if any(
        (
            len(row) != 5 or not all((math.isfinite(x) for x in row))
            for row in [*original, *raw]
        )
    ):
        raise ValueError("nonfinite or non-five-dimensional trajectory is not repaired")
    triggered = any((row[3] <= 0 for row in raw))
    audit = {
        "policy": POLICY,
        "triggered": triggered,
        "raw_vmin": min((row[3] for row in raw)),
        "raw_vmax": max((row[3] for row in raw)),
        "raw_nonpositive_count": sum((row[3] <= 0 for row in raw)),
        "original_vmin": min((row[3] for row in original)),
        "formula": "d=(v0-vraw)/v0; d>0: vnew=v0/(1+d); d<=0: vnew=vraw",
        "not_a_clamp": True,
        "apply_force_and_parameters_unchanged": True,
    }
    if not triggered:
        audit.update(repaired_vmin=audit["raw_vmin"], changed_speed_samples=0)
        return (raw, audit)
    if (
        len(constraints) != 1
        or constraints[0]["func"] != "speed"
        or constraints[0]["s"] != -1
        or (constraints[0]["w"] != 2)
        or (not isinstance(constraints[0]["obj_name"], str))
    ):
        raise ValueError(
            "nonpositive output outside preregistered single local slower path"
        )
    if any((row[3] <= 0 for row in original)):
        raise ValueError("original reference speed must already be positive")
    out = [list(row) for row in raw]
    changed = 0
    for reference, candidate in zip(original, out):
        v0, vraw = (reference[3], candidate[3])
        d = (v0 - vraw) / v0
        if d > 0:
            candidate[3] = v0 / (1 + d)
            changed += candidate[3] != vraw
        if not math.isfinite(candidate[3]) or candidate[3] <= 0:
            raise ValueError("positive pace decoder failed; no fallback/clamp")
    audit.update(
        repaired_vmin=min((row[3] for row in out)),
        repaired_vmax=max((row[3] for row in out)),
        changed_speed_samples=changed,
        position_and_stiffness_unchanged=all(
            (a[:3] + a[4:] == b[:3] + b[4:] for a, b in zip(out, raw))
        ),
    )
    return (out, audit)
