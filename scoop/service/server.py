"""Check and replan carry TCP polylines with a Gelato-compatible JSON interface.

The service checks geometry in the request's world frame. It does not simulate
the arm or claim that the executing robot follows a straight TCP segment.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import heapq
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import time
from typing import Any


MAX_BODY_BYTES = 2_000_000
MAX_POINTS = 20_000
MAX_BOXES = 256


class BadRequest(ValueError):
    """A malformed or semantically unsupported request."""


class PlanningTimeout(Exception):
    """The request exhausted its wall-clock budget."""


def number(value: Any, name: str) -> float:
    """Read a finite JSON number, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequest(f"{name} must be a finite number.")
    try:
        result = float(value)
    except OverflowError as error:
        raise BadRequest(f"{name} must be a finite number.") from error
    if not math.isfinite(result):
        raise BadRequest(f"{name} must be a finite number.")
    return result


def point(value: Any, name: str) -> tuple[float, float, float]:
    """Read one Cartesian three-vector."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise BadRequest(f"{name} must contain three numbers.")
    return tuple(number(v, f"{name}[{k}]") for k, v in enumerate(value))


def distance(a, b) -> float:
    result = math.dist(a, b)
    if not math.isfinite(result):
        raise BadRequest("Coordinates are too large for finite path arithmetic.")
    return result


@dataclass(frozen=True)
class Region:
    """An axis-aligned forbidden interior; keep-out regions use only x and y."""

    lo: tuple[float, ...]
    hi: tuple[float, ...]
    name: str
    constraint: str
    is_target: bool = False
    text: str = ""

    def margin(self, p) -> float:
        """Signed Euclidean clearance (negative within the forbidden interior)."""
        outside = [max(low - x, x - high, 0.0) for x, low, high in zip(p, self.lo, self.hi)]
        if any(outside):
            return math.hypot(*outside)
        return -min(min(x - low, high - x) for x, low, high in zip(p, self.lo, self.hi))

    def penetration(self, a, b) -> float:
        """Detect any strict-interior segment intersection by the slab method.

        Dense sampling alone could miss a thin obstacle. The positive result is
        the largest interior clearance at the middle of the intersecting slab.
        Tangency to a boundary is permitted by TransportProblem's contract.
        """
        enter, leave = 0.0, 1.0
        for x, y, low, high in zip(a, b, self.lo, self.hi):
            delta = y - x
            if delta == 0.0:
                if x <= low or x >= high:
                    return 0.0
                continue
            first, second = (low - x) / delta, (high - x) / delta
            enter, leave = max(enter, min(first, second)), min(leave, max(first, second))
            if leave <= enter:
                return 0.0
        if leave <= enter:
            return 0.0
        t = (enter + leave) / 2
        middle = tuple(x + t * (y - x) for x, y in zip(a, b))
        return max(0.0, -self.margin(middle))


def _list(value: Any, name: str, maximum: int) -> list:
    if not isinstance(value, list) or len(value) > maximum:
        raise BadRequest(f"{name} must be a list with at most {maximum} entries.")
    return value


def _height_limit(constraints: dict, floor: float, table: float, clearance: float,
                  source: str) -> tuple[float | None, dict]:
    """Convert bottom-above-table carry height into the request's TCP frame.

    PickPlaceSkill.problem defines floor = table_height + hang + clearance.
    Therefore a bottom-above-table cap H gives TCP z <= floor - clearance + H.
    """
    height = constraints.get("max_carry_height_m")
    if height is None:
        return None, {}
    height = number(height, "constraints.max_carry_height_m")
    if height < 0:
        raise BadRequest("constraints.max_carry_height_m cannot be negative.")
    ceiling = floor - clearance + height
    if not math.isfinite(ceiling):
        raise BadRequest("The converted carry-height ceiling must remain finite.")
    return ceiling, dict(formula="tcp_ceiling_m = floor_m - object_bottom_clearance_m + max_carry_height_m",
                         floor_m=floor, table_height_m=table, object_bottom_clearance_m=clearance,
                         max_carry_height_m=height, tcp_ceiling_m=ceiling, clearance_source=source)


def parse(body: Any, *, assumed_clearance: float = 0.015, keep_out_xy_margin_m: float = 0.0) -> dict:
    """Validate the portable subset of GelatoRequest used by this service."""
    if not isinstance(body, dict):
        raise BadRequest("The request must be a JSON object.")
    start, goal = point(body.get("start"), "start"), point(body.get("goal"), "goal")
    floor = number(body.get("floor", 0.0), "floor")
    upper = number(body.get("max_height", 0.6), "max_height")
    table = number(body.get("table_height", 0.0), "table_height")
    if floor > upper:
        raise BadRequest("floor cannot exceed max_height.")
    constraints = body.get("constraints", {})
    if not isinstance(constraints, dict):
        raise BadRequest("constraints must be an object.")
    for name in ("speed_scale", "max_tilt_deg"):
        if constraints.get(name) is not None:
            value = number(constraints[name], f"constraints.{name}")
            if value < 0 or (name == "speed_scale" and value == 0):
                raise BadRequest(f"constraints.{name} must be positive or nonnegative as appropriate.")
    metadata = body.get("scoop", {})
    if not isinstance(metadata, dict):
        raise BadRequest("scoop metadata must be an object.")
    # Default matches PickPlaceSkill.__init__.clearance in skills/pick_place.py.
    clearance = number(metadata.get("object_bottom_clearance_m", assumed_clearance), "scoop.object_bottom_clearance_m")
    xy_margin = number(metadata.get("keep_out_xy_margin_m", keep_out_xy_margin_m), "scoop.keep_out_xy_margin_m")
    if clearance < 0 or xy_margin < 0:
        raise BadRequest("Clearance and keep-out XY margin cannot be negative.")
    source = "request.scoop.object_bottom_clearance_m" if "object_bottom_clearance_m" in metadata else "service.assumed_clearance"
    carry_upper, conversion = _height_limit(constraints, floor, table, clearance, source)
    assumptions = ["All start, goal, obstacle and keep-out coordinates share the robot-base world frame in metres."]
    if carry_upper is not None and source == "service.assumed_clearance":
        assumptions.append(f"No scoop.object_bottom_clearance_m was supplied; I assume the skill's bottom clearance is {clearance:g} m from --assumed-clearance.")
    regions = []
    for index, box in enumerate(_list(body.get("obstacles", []), "obstacles", MAX_BOXES)):
        if not isinstance(box, dict):
            raise BadRequest("Each obstacle must be an object.")
        center, half = point(box.get("center"), "obstacle.center"), point(box.get("half"), "obstacle.half")
        if any(v < 0 for v in half):
            raise BadRequest("Obstacle half sizes cannot be negative.")
        low, high = tuple(x - v for x, v in zip(center, half)), tuple(x + v for x, v in zip(center, half))
        if not all(math.isfinite(v) for v in (*low, *high)):
            raise BadRequest("Obstacle bounds must remain finite.")
        regions.append(Region(low, high, str(box.get("label") or index), "obstacles"))
    for index, item in enumerate(_list(constraints.get("keep_out", []), "constraints.keep_out", MAX_BOXES)):
        if not isinstance(item, dict):
            raise BadRequest("Each keep_out entry must be an object.")
        target = item.get("is_target", False)
        if not isinstance(target, bool):
            raise BadRequest("keep_out.is_target must be a boolean.")
        box = item.get("box")
        if not isinstance(box, list) or len(box) != 2:
            raise BadRequest("keep_out.box must contain its lower and upper corners.")
        low, high = point(box[0], "keep_out.box[0]"), point(box[1], "keep_out.box[1]")
        if any(a > b for a, b in zip(low, high)):
            raise BadRequest("keep_out lower corners cannot exceed upper corners.")
        lower_xy = tuple(v - xy_margin for v in low[:2])
        upper_xy = tuple(v + xy_margin for v in high[:2])
        if not all(math.isfinite(v) for v in (*lower_xy, *upper_xy)):
            raise BadRequest("Keep-out bounds must remain finite after applying the margin.")
        regions.append(Region(lower_xy, upper_xy, str(item.get("label") or index), "keep_out", target, str(item.get("text") or "")))
    nominal = body.get("nominal")
    if not isinstance(nominal, dict):
        raise BadRequest("nominal must be an object containing points.")
    raw_points = _list(nominal.get("points"), "nominal.points", MAX_POINTS)
    if len(raw_points) < 2:
        raise BadRequest("nominal.points must contain at least two points.")
    nominal_points = [point(p, f"nominal.points[{k}]") for k, p in enumerate(raw_points)]
    if start != nominal_points[0] or goal != nominal_points[-1]:
        raise BadRequest("The nominal path must start at start and finish at goal.")
    return dict(start=start, goal=goal, floor=floor, max_height=upper, table_height=table,
                carry_upper=carry_upper, conversion=conversion, constraints=constraints,
                regions=regions, nominal=nominal_points, nominal_raw=raw_points,
                assumptions=assumptions, keep_out_xy_margin_m=xy_margin)


class Checker:
    """The single constraint checker used for nominal paths and candidate edges."""

    def __init__(self, problem: dict, deadline: float, spacing: float):
        self.problem, self.deadline, self.spacing = problem, deadline, spacing
        self.checked = {key: {"points": 0, "segments": 0, "minimum_margin_m": None}
                        for key in ("obstacles", "floor", "max_height", "max_carry_height_m", "keep_out")}

    def tick(self) -> None:
        if time.perf_counter() >= self.deadline:
            raise PlanningTimeout()

    def record(self, key: str, margin: float | None, *, segment: bool = False) -> None:
        row = self.checked[key]
        row["segments" if segment else "points"] += 1
        if margin is not None:
            old = row["minimum_margin_m"]
            row["minimum_margin_m"] = margin if old is None else min(old, margin)

    def point(self, p) -> list[dict]:
        self.tick()
        violations = []
        checks = [("floor", p[2] - self.problem["floor"]),
                  ("max_height", self.problem["max_height"] - p[2])]
        if self.problem["carry_upper"] is not None:
            checks.append(("max_carry_height_m", self.problem["carry_upper"] - p[2]))
        for key, margin in checks:
            self.record(key, margin)
            if margin < 0.0:
                violations.append(dict(constraint=key, excess_m=-margin, point=list(p)))
        for region in self.problem["regions"]:
            margin = region.margin(p)
            self.record(region.constraint, margin)
            if margin < 0.0:
                violation = dict(constraint=region.constraint, region=region.name, excess_m=-margin, point=list(p))
                if region.constraint == "keep_out":
                    violation.update(is_target=region.is_target, label=region.name, text=region.text)
                violations.append(violation)
        return violations

    def edge(self, a, b) -> list[dict]:
        self.tick()
        violations = []
        # Exact segment tests supplement, rather than replace, the dense samples.
        for region in self.problem["regions"]:
            self.tick()
            penetration = region.penetration(a, b)
            self.record(region.constraint, -penetration if penetration else None, segment=True)
            if penetration > 0.0:
                violations.append(dict(constraint=region.constraint, region=region.name,
                                       excess_m=penetration, segment=[list(a), list(b)]))
        n = max(1, int(math.ceil(distance(a, b) / self.spacing)))
        if n > 200_000:
            raise BadRequest("A path segment is too long for the sampling limit.")
        for k in range(n + 1):
            p = tuple(x + (y - x) * k / n for x, y in zip(a, b))
            violations.extend(self.point(p))
            if len(violations) >= 32:
                break
        return violations[:32]

    def path(self, points) -> list[dict]:
        violations = []
        for a, b in zip(points[:-1], points[1:]):
            violations.extend(self.edge(a, b))
            if len(violations) >= 32:
                break
        return violations[:32]


def _route(problem: dict, checker: Checker) -> list | None:
    """Search a finite rectilinear grid at request geometry's critical planes.

    The grid is a search heuristic, not a completeness claim. Every proposed
    edge and the final polyline pass through the same Checker.
    """
    start, goal = problem["start"], problem["goal"]
    if not checker.edge(start, goal):
        return [start, goal]
    low, high = problem["floor"], problem["max_height"]
    if problem["carry_upper"] is not None:
        high = min(high, problem["carry_upper"])
    axes = [set((start[k], goal[k])) for k in range(3)]
    axes[2].update((low, high))
    padding = max(0.002, checker.spacing)
    for region in problem["regions"]:
        for k, (first, last) in enumerate(zip(region.lo, region.hi)):
            axes[k].update((first - padding, last + padding))
    axes[2] = {z for z in axes[2] if low <= z <= high}
    coords = [sorted(axis) for axis in axes]
    begin = tuple(coords[k].index(start[k]) for k in range(3))
    finish = tuple(coords[k].index(goal[k]) for k in range(3))

    def at(index):
        return tuple(coords[k][index[k]] for k in range(3))

    frontier = [(distance(start, goal), 0.0, begin)]
    costs, parents = {begin: 0.0}, {}
    while frontier:
        checker.tick()
        _, cost, node = heapq.heappop(frontier)
        if cost > costs[node] + 1e-12:
            continue
        if node == finish:
            path = [at(node)]
            while node != begin:
                node = parents[node]
                path.append(at(node))
            return path[::-1]
        current = at(node)
        for k in range(3):
            for delta in (-1, 1):
                other = list(node)
                other[k] += delta
                if not 0 <= other[k] < len(coords[k]):
                    continue
                other = tuple(other)
                target = at(other)
                proposed = cost + distance(current, target)
                if proposed >= costs.get(other, math.inf) - 1e-12:
                    continue
                if checker.edge(current, target):
                    continue
                costs[other], parents[other] = proposed, node
                heapq.heappush(frontier, (proposed + distance(target, goal), proposed, other))
    return None


def modify(body: Any, *, planning_timeout: float = 5.0, sample_spacing: float = 0.005,
           assumed_clearance: float = 0.015, keep_out_xy_margin_m: float = 0.0) -> dict:
    """Return a GelatoReply-shaped result; failed requests never contain a path."""
    began = time.perf_counter()
    info = dict(mode="task_space", changed=False, checked={}, applied=[],
                not_enforced_here=["speed_scale", "max_tilt_deg", "whole_arm_collision",
                                   "robot_self_collision", "actual_executed_tcp_path",
                                   "carried_object_footprint: not supplied; keep-out checks use the TCP point plus keep_out_xy_margin_m"],
                reason="", violations=[], assumptions=[], conflict_with_target=False)

    def reply(success: bool, status: str, points=(), reason="", violations=()):
        info.update(reason=reason, violations=list(violations), planning_time_s=time.perf_counter() - began)
        return dict(points=[list(p) for p in points], success=success, status=status, info=info)

    try:
        timeout = number(planning_timeout, "planning_timeout")
        spacing = number(sample_spacing, "sample_spacing")
        if timeout <= 0 or spacing <= 0:
            raise BadRequest("Planning timeout and sample spacing must be positive.")
        problem = parse(body, assumed_clearance=assumed_clearance, keep_out_xy_margin_m=keep_out_xy_margin_m)
        deadline = began + timeout
        checker = Checker(problem, deadline, spacing)
        info["applied"] = ["obstacles", "floor", "max_height"]
        if problem["carry_upper"] is not None:
            info["applied"].append("max_carry_height_m")
            info["height_reference"] = problem["conversion"]
        info["assumptions"] = problem["assumptions"]
        info["keep_out_xy_margin_m"] = problem["keep_out_xy_margin_m"]
        if any(region.constraint == "keep_out" for region in problem["regions"]):
            info["applied"].append("keep_out")
        known = {"max_carry_height_m", "keep_out", "speed_scale", "max_tilt_deg"}
        info["not_enforced_here"].extend(sorted(set(problem["constraints"]) - known))
        goal_bad = checker.point(problem["goal"])
        if any(v["constraint"] in {"max_height", "max_carry_height_m", "floor"} for v in goal_bad):
            info["checked"] = checker.checked
            return reply(False, "refused_goal_violates_height", reason="The goal violates a height limit.", violations=goal_bad)
        if any(v["constraint"] == "keep_out" for v in goal_bad):
            info["checked"] = checker.checked
            conflicts = [v for v in goal_bad if v["constraint"] == "keep_out" and v.get("is_target")]
            info["conflict_with_target"] = bool(conflicts)
            reason = "The goal lies in a keep-out column."
            if conflicts:
                detail = "; ".join(f"{v['label']}: {v['text']}" for v in conflicts)
                reason = f"The goal conflicts with target keep-out: {detail}."
            return reply(False, "refused_goal_in_keep_out", reason=reason, violations=goal_bad)
        start_bad = checker.point(problem["start"])
        if start_bad:
            info["checked"] = checker.checked
            return reply(False, "refused_start_invalid", reason="The start violates a path constraint.", violations=start_bad)
        if goal_bad:
            info["checked"] = checker.checked
            return reply(False, "no_path", reason="The goal lies inside an obstacle.", violations=goal_bad)
        nominal_bad = checker.path(problem["nominal"])
        info["nominal_violations"] = nominal_bad
        info["search_checked"] = checker.checked
        if not nominal_bad:
            info["checked"] = checker.checked
            return reply(True, "ok", points=problem["nominal_raw"], reason="The nominal path passes every supported constraint.")
        route = _route(problem, checker)
        if route is None:
            info["checked"] = checker.checked
            return reply(False, "no_path", reason="No checked route was found on the search grid.", violations=nominal_bad)
        final = Checker(problem, deadline, spacing)
        final_bad = final.path(route)
        info["checked"] = final.checked
        if final_bad:
            return reply(False, "no_path", reason="The proposed route failed final checking.", violations=final_bad)
        info["changed"] = True
        return reply(True, "ok", points=route, reason="A new path passes every supported constraint.")
    except BadRequest as error:
        return reply(False, "bad_request", reason=str(error), violations=[dict(constraint="request", detail=str(error))])
    except PlanningTimeout:
        if "checker" in locals():
            info["checked"] = checker.checked
        return reply(False, "timeout", reason="The planning time limit was reached.")


def make_server(host: str = "127.0.0.1", port: int = 8773, *, planning_timeout: float = 5.0,
                sample_spacing: float = 0.005, assumed_clearance: float = 0.015,
                keep_out_xy_margin_m: float = 0.0) -> HTTPServer:
    """Create a single-request-at-a-time HTTP server without new dependencies."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send_json(self, payload: dict, code: int = 200) -> None:
            data = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True

        def do_GET(self) -> None:
            if self.path == "/v1/health":
                self.send_json(dict(status="ok", service="scoop", mode="task_space", version="1", planning_timeout_s=planning_timeout,
                                    assumed_clearance_m=assumed_clearance, keep_out_xy_margin_m=keep_out_xy_margin_m))
            else:
                self.send_json(dict(error="Unknown endpoint."), 404)

        def do_POST(self) -> None:
            if self.path != "/v1/modify":
                self.send_json(dict(error="Unknown endpoint."), 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if length < 0 or length > MAX_BODY_BYTES:
                    raise BadRequest("A bounded Content-Length is required.")
                self.connection.settimeout(10.0)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise BadRequest("The request body is incomplete.")
                body = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(BadRequest("Nonfinite JSON numbers are not allowed.")))
            except (ValueError, OSError, BadRequest):
                # Report a short stable reason, never echo a potentially secret body.
                self.send_json(dict(points=[], success=False, status="bad_request",
                                    info=dict(mode="task_space", reason="The HTTP JSON body is invalid.", violations=[dict(constraint="request")],
                                              checked={}, applied=[], not_enforced_here=[], planning_time_s=0.0)))
                return
            self.send_json(modify(body, planning_timeout=planning_timeout, sample_spacing=sample_spacing,
                                  assumed_clearance=assumed_clearance, keep_out_xy_margin_m=keep_out_xy_margin_m))

        def log_message(self, format: str, *args) -> None:
            # Paths and response codes are sufficient; request bodies are not logged.
            super().log_message(format, *args)

    return HTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8773)
    parser.add_argument("--planning-timeout", type=float, default=5.0)
    parser.add_argument("--sample-spacing", type=float, default=0.005)
    parser.add_argument("--assumed-clearance", type=float, default=0.015,
                        help="bottom clearance assumed only when the request omits scoop metadata (m)")
    parser.add_argument("--keep-out-xy-margin-m", type=float, default=0.0)
    args = parser.parse_args()
    if not math.isfinite(args.planning_timeout) or args.planning_timeout <= 0 or not math.isfinite(args.sample_spacing) or args.sample_spacing <= 0:
        parser.error("Timeout and spacing must be finite positive numbers.")
    if not math.isfinite(args.assumed_clearance) or args.assumed_clearance < 0 or not math.isfinite(args.keep_out_xy_margin_m) or args.keep_out_xy_margin_m < 0:
        parser.error("Clearance and keep-out XY margin must be finite nonnegative numbers.")
    server = make_server(args.host, args.port, planning_timeout=args.planning_timeout, sample_spacing=args.sample_spacing,
                         assumed_clearance=args.assumed_clearance, keep_out_xy_margin_m=args.keep_out_xy_margin_m)
    print(f"SCOOP task space service on http://{args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
