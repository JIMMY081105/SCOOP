"""Independent geometric checks for a task space transport reply.

This module imports no SCOOP service or pipeline checker. It derives the agreed
height ceiling from the request and treats target keep-out boxes as conflicts.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import urllib.request


class PathViolation(AssertionError):
    """The independently checked reply violates its request."""

    def __init__(self, violations: list[dict]):
        self.violations = violations
        super().__init__(json.dumps(violations, ensure_ascii=False))


def _vector(value, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must have three coordinates")
    if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in value):
        raise ValueError(f"{name} must contain finite numbers")
    return tuple(float(v) for v in value)


def _inside(point, lower, upper) -> bool:
    return all(lo < x < hi for x, lo, hi in zip(point, lower, upper))


def _segment_enters(a, b, lower, upper) -> bool:
    """Partition a segment at all box planes and examine every open interval.

    Unlike a sampling-only test, this catches boxes thinner than the sample step.
    Contact with a boundary is allowed by the TransportProblem contract.
    """
    cuts = {0.0, 1.0}
    for x, y, lo, hi in zip(a, b, lower, upper):
        if x != y:
            cuts.update(t for t in ((lo - x) / (y - x), (hi - x) / (y - x)) if 0 < t < 1)
    ordered = sorted(cuts)
    probes = ordered + [(x + y) / 2 for x, y in zip(ordered[:-1], ordered[1:])]
    return any(_inside(tuple(x + (y - x) * t for x, y in zip(a, b)), lower, upper) for t in probes)


def verify_path(request: dict, reply: dict, *, carry_ceiling: float | None = None,
                target_policy: str | None = None, assumed_clearance: float = 0.015,
                assumed_keep_out_margin: float = 0.0, spacing: float = 0.001) -> dict:
    """Check endpoints, all segments and dense samples, raising PathViolation on failure.

    The independent height calculation is ``floor - object_bottom_clearance_m +
    max_carry_height_m``. Missing request metadata uses the explicitly documented
    zero-change service assumptions. ``carry_ceiling`` can check an additional known
    expected value. Target columns remain forbidden at every height, including the goal.
    """
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be finite and positive")
    if reply.get("success") is not True:
        raise PathViolation([{"constraint": "success", "status": reply.get("status")}])
    raw = reply.get("points")
    if not isinstance(raw, list) or len(raw) < 2:
        raise PathViolation([{"constraint": "shape", "reason": "at least two points required"}])
    points = [_vector(p, "reply point") for p in raw]
    start, goal = _vector(request["start"], "start"), _vector(request["goal"], "goal")
    violations = []
    if points[0] != start or points[-1] != goal:
        violations.append({"constraint": "endpoints", "reason": "endpoints are not exactly those requested"})
    floor, ceiling = float(request.get("floor", 0.0)), float(request.get("max_height", 0.6))
    constraints = request.get("constraints", {})
    metadata = request.get("scoop", {})
    clearance = float(metadata.get("object_bottom_clearance_m", assumed_clearance))
    xy_margin = float(metadata.get("keep_out_xy_margin_m", assumed_keep_out_margin))
    if not math.isfinite(clearance) or clearance < 0 or not math.isfinite(xy_margin) or xy_margin < 0:
        raise ValueError("clearance and keep-out margin must be finite and nonnegative")
    if constraints.get("max_carry_height_m") is not None:
        derived = floor - clearance + float(constraints["max_carry_height_m"])
        if carry_ceiling is not None and carry_ceiling != derived:
            raise ValueError("explicit carry_ceiling differs from independently derived request ceiling")
        carry_ceiling = derived
    else:
        carry_ceiling = None
    regions = []
    for index, obstacle in enumerate(request.get("obstacles", [])):
        center, half = _vector(obstacle["center"], "center"), _vector(obstacle["half"], "half")
        if any(h < 0 for h in half):
            raise ValueError("negative obstacle size")
        regions.append(("obstacles", index, tuple(x - h for x, h in zip(center, half)), tuple(x + h for x, h in zip(center, half))))
    for index, keep_out in enumerate(constraints.get("keep_out", [])):
        if target_policy not in (None, "forbid"):
            raise ValueError("target keep-out boxes cannot be exempted")
        box = keep_out["box"]
        lower, upper = _vector(box[0], "keep_out lower"), _vector(box[1], "keep_out upper")
        if any(x > y for x, y in zip(lower, upper)):
            raise ValueError("reversed keep-out box")
        regions.append(("keep_out", index, tuple(x - xy_margin for x in lower[:2]), tuple(x + xy_margin for x in upper[:2])))
    sampled = 0
    minimum = {"floor": math.inf, "max_height": math.inf, "max_carry_height_m": None}
    if carry_ceiling is not None:
        minimum["max_carry_height_m"] = math.inf
    for segment, (a, b) in enumerate(zip(points[:-1], points[1:])):
        for name, index, lower, upper in regions:
            if _segment_enters(a[:len(lower)], b[:len(lower)], lower, upper):
                violations.append({"constraint": name, "region": index, "segment": segment, "test": "analytic"})
        steps = max(1, math.ceil(math.dist(a, b) / spacing))
        for n in range(steps + 1):
            p = tuple(x + (y - x) * n / steps for x, y in zip(a, b))
            sampled += 1
            margins = {"floor": p[2] - floor, "max_height": ceiling - p[2]}
            if carry_ceiling is not None:
                margins["max_carry_height_m"] = carry_ceiling - p[2]
            for name, margin in margins.items():
                minimum[name] = min(minimum[name], margin)
                if margin < 0:
                    violations.append({"constraint": name, "segment": segment, "excess_m": -margin, "test": "dense"})
            for name, index, lower, upper in regions:
                if _inside(p[:len(lower)], lower, upper):
                    violations.append({"constraint": name, "region": index, "segment": segment, "test": "dense"})
    if violations:
        raise PathViolation(violations[:40])
    return {"passed": True, "points": len(points), "segments": len(points) - 1, "dense_samples": sampled,
            "spacing_m": spacing, "minimum_margin_m": minimum, "independent": True,
            "height_ceiling_m": carry_ceiling, "object_bottom_clearance_m": clearance,
            "keep_out_xy_margin_m": xy_margin, "target_boxes_forbidden": True}


def verify_refusal(reply: dict, expected_status: str, *, constraint: str) -> dict:
    """Require a genuine refusal with a reason and a quantitative violated constraint."""
    if reply.get("success") is not False or reply.get("status") != expected_status or reply.get("points") != []:
        raise PathViolation([{"constraint": "refusal", "expected": expected_status}])
    info = reply.get("info", {})
    if not isinstance(info.get("reason"), str) or not info["reason"].strip():
        raise PathViolation([{"constraint": "refusal_reason"}])
    matching = [v for v in info.get("violations", []) if v.get("constraint") == constraint and v.get("excess_m", 0) > 0]
    if not matching:
        raise PathViolation([{"constraint": "refusal_detail", "expected": constraint}])
    return {"passed": True, "status": expected_status, "constraint": constraint}


def fixtures(*, carry_height: float = 0.2, carry_ceiling: float | None = None) -> dict[str, dict]:
    """Return small integration witnesses, without creating an evaluation task set."""
    base = {"start": [-0.2, 0.0, 0.12], "goal": [0.2, 0.0, 0.12],
            "nominal": {"planner": "integration_witness", "points": [[-0.2, 0.0, 0.12], [0.2, 0.0, 0.12]]},
            "obstacles": [], "floor": 0.05, "table_height": 0.0, "max_height": 0.5, "constraints": {},
            "scoop": {"object_bottom_clearance_m": 0.015, "keep_out_xy_margin_m": 0.0}}
    derived = base["floor"] - base["scoop"]["object_bottom_clearance_m"] + carry_height
    if carry_ceiling is not None and carry_ceiling != derived:
        raise ValueError("fixture carry_ceiling does not match the agreed conversion")
    carry_ceiling = derived
    obstacle = copy.deepcopy(base)
    obstacle["obstacles"] = [{"center": [0.0, 0.0, 0.12], "half": [0.04, 0.04, 0.025], "label": "witness box"}]
    keep_out = copy.deepcopy(base)
    keep_out["constraints"] = {"keep_out": [{"box": [[-0.04, -0.04, 0.0], [0.04, 0.04, 0.02]], "is_target": False}]}
    height = copy.deepcopy(base)
    height["constraints"] = {"max_carry_height_m": carry_height}
    height["nominal"]["points"].insert(1, [0.0, 0.0, carry_ceiling + 0.05])
    height_goal = copy.deepcopy(height)
    height_goal["goal"][2] = carry_ceiling + 0.05
    height_goal["nominal"]["points"][-1] = height_goal["goal"].copy()
    keep_out_goal = copy.deepcopy(keep_out)
    keep_out_goal["goal"] = [0.0, 0.0, 0.12]
    keep_out_goal["nominal"]["points"][-1] = keep_out_goal["goal"].copy()
    return {"obstacles": obstacle, "keep_out": keep_out, "height": height, "height_goal": height_goal, "keep_out_goal": keep_out_goal}


def run_http_checks(url: str, *, carry_height: float, carry_ceiling: float | None = None) -> dict:
    """Run K2/K3 integration witnesses against an already running service."""
    rows, samples = {}, fixtures(carry_height=carry_height, carry_ceiling=carry_ceiling)
    for name, body in samples.items():
        req = urllib.request.Request(url.rstrip("/") + "/v1/modify", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10.0) as response:
            reply = json.loads(response.read())
        if name == "height_goal":
            result = verify_refusal(reply, "refused_goal_violates_height", constraint="max_carry_height_m")
        elif name == "keep_out_goal":
            result = verify_refusal(reply, "refused_goal_in_keep_out", constraint="keep_out")
        else:
            result = verify_path(body, reply, carry_ceiling=carry_ceiling)
        rows[name] = {"request": body, "reply": reply, "verification": result}
    return {"passed": True, "cases": rows, "real_model_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--carry-height", type=float, required=True, help="request constraint value under the agreed contract")
    parser.add_argument("--carry-ceiling", type=float, help="optional known ceiling; must match the independent derivation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_http_checks(args.url, carry_height=args.carry_height, carry_ceiling=args.carry_ceiling)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), "utf-8")
    print(json.dumps({"passed": True, "cases": list(report["cases"])}))


if __name__ == "__main__":
    main()
