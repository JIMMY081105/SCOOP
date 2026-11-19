"""Run compiled-spec planner comparisons in isolated, resource-guarded children.

No language frontend is imported or called. Test runs require a frozen preregistration
and a local GO S3 receipt. Existing run directories are never overwritten.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

METRIC_KEYS = ("plan_s", "search_s", "post_s", "search_predicate_calls", "post_predicate_calls", "state_queries", "expansions", "lazy_rejects", "edges_evaluated", "goal_count", "goal_set_sha256", "raw_waypoints", "waypoints_after", "joint_length_l2", "joint_length_uniform", "joint_length_weighted", "hand_length_m", "hand_detour_ratio", "hand_z_excess_m", "link4_z_excess_m", "duration_s", "first_failed_gate", "strict_midpoint_ok", "strict_midpoint_failures")

def utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resource_status():
    """Read real Windows AC/available memory; disk floor applies on all hosts."""
    import psutil
    result = dict(available_memory=psutil.virtual_memory().available, ac=None, battery_percent=None)
    if os.name == "nt":
        class Power(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte), ("life", ctypes.c_uint32), ("full", ctypes.c_uint32)]
        p = Power()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)):
            raise OSError("Cannot verify Windows power status")
        result.update(ac=int(p.ac), battery_percent=int(p.percent))
    return result


def blocked(root):
    r = resource_status()
    if shutil.disk_usage(root).free < 10_000_000_000:
        return "DISK_FLOOR"
    if r["available_memory"] < 2_000_000_000:
        return "LOW_MEMORY"
    if r["ac"] == 0 and r["battery_percent"] < 25:
        return "LOW_BATTERY"
    return None


def first_failed_gate(result):
    for key in ("tracking", "no_arm_contacts", "positive_sampled_clearance"):
        if result.get("gates", {}).get(key) is False:
            return key
    if result.get("reached_B") is False:
        return "reached_B"
    for key, value in result.get("semantic", {}).items():
        if value.get("applicable") and value.get("passed") is not True:
            return "semantic." + key
    if result.get("payload_clean") is False:
        return "payload_clean"
    return None


def check_reference_points(checker, q):
    """Gate on all frozen output samples; report additional midpoints separately."""
    import numpy as np
    from scoop.config import CONFIG

    first_calls = checker.calls
    valid_points = [bool(checker.valid(v)) for v in q]
    point_calls = checker.calls-first_calls
    midpoint_count = 0
    failed_midpoints = []
    for index, (a, b) in enumerate(zip(q[:-1], q[1:])):
        n = max(1, int(np.ceil(np.max(np.abs(b-a))/CONFIG.edge_step_rad)))
        if n > 1:
            for value in np.linspace(a, b, n+1)[1:-1]:
                midpoint_count += 1
                if not checker.valid(value):
                    failed_midpoints.append(index)
    passed = all(valid_points)
    return dict(passed=passed, policy="ALL_FROZEN_REFERENCE_Q_POINTS", points_checked=len(q),
                invalid_point_count=sum(not v for v in valid_points),
                invalid_point_indices=[i for i, v in enumerate(valid_points) if not v],
                point_predicate_calls=point_calls, predicate_calls=checker.calls-first_calls,
                strict_midpoint_ok=passed and not failed_midpoints,
                strict_midpoint_failures=len(failed_midpoints), strict_midpoint_samples=midpoint_count,
                strict_midpoint_failed_segments=failed_midpoints,
                strict_midpoints_are_gate=False)


def worker(request_path):
    """Plan, certify, measure FK quality, then use the exact frozen CLI call order."""
    import gc
    import numpy as np
    from scoop.planner.registry import PLANNERS
    from scoop.planner.joint import StateChecker
    from scoop.planner.postprocess import path_metrics

    req = read(request_path)
    out = Path(req["output"])
    settings, name = req["settings"], req["planner"]
    PLANNERS[name](out, req["seed"], settings)
    planning = read(out / "joint_plan.json")
    stats = planning.get("lattice_stats", {})
    row = {key: req[key] for key in ("set", "task_id", "planner", "config_id", "seed", "purpose")}
    row.update(status=planning["status"], reason=planning.get("reason"), plan_s=planning["elapsed_s"],
               search_s=planning.get("search_s"), post_s=planning.get("post_s", 0.0),
               search_predicate_calls=planning.get("search_predicate_calls"), post_predicate_calls=planning.get("post_predicate_calls", 0),
               state_queries=planning["state_queries"], goal_count=planning["goal_count"], goal_set_sha256=planning["goal_set_sha256"],
               expansions=stats.get("expansions", 0), lazy_rejects=stats.get("lazy_rejects", 0), edges_evaluated=stats.get("edges_evaluated", 0),
               raw_waypoints=planning.get("raw_waypoints", 0), waypoints_after=planning.get("waypoints_after", 0),
               duration_s=planning.get("duration_s"), budget_s=planning["budget_s"], executed=False, SAFE_DONE=False, SAFE_DONE_plus_payload=False,
               first_failed_gate=None, output=str(out), spec_sha256=req["spec_sha256"], started_utc=req["started_utc"],
               joint_length_l2=None, joint_length_uniform=None, joint_length_weighted=None, hand_length_m=None, hand_detour_ratio=None,
               strict_midpoint_ok=None, strict_midpoint_failures=None, post_rollback_stages=planning.get("post_rollback_stages", []),
               hand_z_excess_m=None, link4_z_excess_m=None, planned_sha256=None)
    spec = read(out / "spec.json")
    if planning["status"] == "PLANNED":
        with np.load(out / "whole_reference.npz") as z:
            q, hand = z["q"].copy(), z["robot_pos"].copy()
        checker = StateChecker(spec)
        cert_tick = time.monotonic()
        certificate = check_reference_points(checker, q)
        certified = certificate["passed"]
        row.update(strict_midpoint_ok=certificate["strict_midpoint_ok"], strict_midpoint_failures=certificate["strict_midpoint_failures"], strict_midpoint_samples=certificate["strict_midpoint_samples"])
        write(out / "path_certificate.json", dict(certificate,
              elapsed_s=time.monotonic()-cert_tick, planned_sha256=sha(out / "planned.npz"),
              checker_sha256=sha(Path(sys.modules[StateChecker.__module__].__file__))))
        if not certified:
            row.update(status="PLAN_INVALID", reason="REFERENCE_POINT_CERTIFICATION_FAILED", first_failed_gate="path_certification")
        else:
            body_id = checker.model.body("link4").id
            zs = []
            for joints in q:
                checker.set(joints)
                zs.append(float(checker.data.xpos[body_id, 2]))
            weights = np.asarray(settings.get("lattice", {}).get("joint_weights", [1.0]*7))
            row.update(path_metrics(q, hand, {"link4": np.asarray(zs)}, weights))
            row["joint_length_uniform"] = row["joint_length_l2"]
            row["planned_sha256"] = sha(out / "planned.npz")
        del checker, q, hand
        gc.collect()
        if certified and req["execute"]:
            from scoop.sim.joint import execute
            from scoop.eval.execution import measure
            from scoop.eval.payload import replay as payload_replay

            execute(
                Path(spec["scene"]),
                out / "whole_reference.npz",
                Path(spec["state"]),
                out / "native",
                q_reference=out / "whole_reference.npz",
                object_id=spec["object_id"],
                mode=spec["mode"],
            )
            result = measure(spec, out)
            write(out / "execution_result.json", result)
            payload = payload_replay(out, out / "payload.json")
            result.update(payload_clean=payload["payload_clean"],
                          SAFE_DONE_plus_payload=result["SAFE_DONE"] and payload["payload_clean"],
                          native_executed=True, output=str(out), instruction=spec.get("prompt_text", ""))
            write(out / "result.json", result)
            row.update(executed=True, SAFE_DONE=result["SAFE_DONE"], SAFE_DONE_plus_payload=result["SAFE_DONE_plus_payload"],
                       first_failed_gate=first_failed_gate(result), execution_status=result["status"])
    if not (out / "result.json").exists():
        write(out / "result.json", dict(status=row["status"], SAFE_DONE=False, SAFE_DONE_plus_payload=False,
              native_executed=False, planning=planning, output=str(out)))
    row["finished_utc"] = utc()
    write(out / "run_metrics.json", row)


def guard(request, root, command=None):
    """Track only this child's PID/birth-bound descendants, including the venv launcher."""
    import psutil
    out = Path(request["output"])
    while blocked(root) in ("LOW_MEMORY", "LOW_BATTERY"):
        time.sleep(2)
    if blocked(root) == "DISK_FLOOR":
        raise RuntimeError("BLOCKER: D: below 10 GB")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", TEMP=str(root / "work/tmp"), TMP=str(root / "work/tmp"))
    tick = time.monotonic()
    meta = dict(started_utc=utc(), owner_pid=os.getpid(), peak_rss_bytes=0, peak_private_bytes=0, pauses=0)
    timeout = request["budget_s"] + 120.0
    with (out / "worker.log").open("w", encoding="utf-8") as log:
        command = command or [sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), "--worker", str(out / "request.json")]
        p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        parent = psutil.Process(p.pid)
        owned = {parent.pid: parent.create_time()}
        meta.update(pid=p.pid, birth=owned[p.pid], timeout_s=timeout)
        write(out / "process.json", meta)
        paused = False

        def action(method):
            for pid, birth in reversed(list(owned.items())):
                try:
                    child = psutil.Process(pid)
                    if child.create_time() == birth:
                        getattr(child, method)()
                except psutil.NoSuchProcess:
                    pass

        while p.poll() is None:
            try:
                children = [parent] + parent.children(recursive=True)
                for child in children:
                    owned.setdefault(child.pid, child.create_time())
                    m = child.memory_info()
                    meta["peak_rss_bytes"] = max(meta["peak_rss_bytes"], m.rss)
                    meta["peak_private_bytes"] = max(meta["peak_private_bytes"], getattr(m, "private", 0))
                    if max(m.rss, getattr(m, "private", 0)) > 2_000_000_000:
                        meta["termination"] = "PROCESS_MEMORY_LIMIT"
                why = blocked(root)
                if why == "DISK_FLOOR":
                    meta["termination"] = why
                if time.monotonic()-tick >= timeout:
                    meta["termination"] = "HARD_TIMEOUT"
                if meta.get("termination"):
                    action("kill")
                    break
                if why and not paused:
                    action("suspend")
                    meta["pauses"] += 1
                    paused = True
                elif not why and paused:
                    action("resume")
                    paused = False
            except psutil.NoSuchProcess:
                pass
            time.sleep(.2)
        meta.update(exit_code=p.wait(), elapsed_s=time.monotonic()-tick, finished_utc=utc(), owned_processes=owned)
        write(out / "process.json", meta)
    return meta


def append_result(root, phase, row):
    """Serialize append + CSV export across task workers without rewriting JSONL."""
    import msvcrt
    directory = root / "results"
    directory.mkdir(exist_ok=True)
    with (directory / (phase + ".lock")).open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        try:
            file = directory / (phase + ".jsonl")
            with file.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
            keys = list(dict.fromkeys(key for r in rows for key in r))
            temporary = directory / (phase + f".{os.getpid()}.csv.tmp")
            with temporary.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)
            os.replace(temporary, directory / (phase + ".csv"))
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def run_one(root, task, planner, settings, phase, config_id, execute=False, purpose="main", seed=None):
    from scoop.config import CONFIG
    root = Path(root)
    if phase == "dev" and task["set"] != "v5":
        raise ValueError("Development runs are restricted to v5")
    budget = CONFIG.budget_s if planner == "rrt" else float(settings.get("budget_s", CONFIG.budget_s))
    if not 0 < budget <= CONFIG.budget_s:
        raise ValueError("Planning budget must be positive and no larger than the frozen budget")
    if planner == "rrt" and float(settings.get("budget_s", CONFIG.budget_s)) != CONFIG.budget_s:
        raise ValueError("Frozen RRT cannot shorten its budget")
    if phase == "test":
        if task["set"] not in ("v6", "v7b", "scan") or budget != CONFIG.budget_s or budget != 575:
            raise ValueError("Test sets require the frozen 575 second budget")
        prereg_path = root / "prereg/search_planners_test.json"
        receipt = read(root / "prereg/GO_S3.json")
        if receipt["prereg_sha256"] != sha(prereg_path):
            raise ValueError("Preregistration hash differs from GO S3 receipt")
        frozen = read(prereg_path)["planners"][planner]["settings"]
        if settings != frozen:
            raise ValueError("Test settings differ from preregistration")
        if datetime.fromisoformat(read(prereg_path)["frozen_utc"]) >= datetime.now(timezone.utc):
            raise ValueError("Preregistration must precede all test runs")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", config_id):
        raise ValueError("Unsafe config_id")
    if sha(task["spec_path"]) != task["spec_sha256"]:
        raise ValueError("Source spec changed after manifest")
    out = root / "runs" / phase / task["set"] / task["task_id"] / planner / config_id
    out.mkdir(parents=True, exist_ok=False)
    source = read(task["spec_path"])
    write(out / "spec.json", dict(source, planner=planner, planner_settings=settings))
    req = dict(task, planner=planner, settings=settings, config_id=config_id, execute=execute, purpose=purpose,
               seed=task["seed"] if seed is None else seed, output=str(out), started_utc=utc(), budget_s=budget)
    if phase == "test":
        req.update(prereg_sha256=sha(prereg_path), prereg_mtime_ns=prereg_path.stat().st_mtime_ns,
                   go_receipt_sha256=sha(root / "prereg/GO_S3.json"))
    write(out / "request.json", req)
    meta = guard(req, root)
    if meta.get("termination") or meta["exit_code"] != 0 or not (out / "run_metrics.json").is_file():
        row = dict.fromkeys(METRIC_KEYS)
        row.update({k: req[k] for k in ("set", "task_id", "planner", "config_id", "seed", "purpose", "started_utc", "budget_s", "spec_sha256")})
        if (out / "joint_plan.json").is_file():
            planning = read(out / "joint_plan.json")
            row.update({k: planning.get(k) for k in METRIC_KEYS if k in planning})
            row.update(plan_s=planning.get("elapsed_s"), planning_status=planning.get("status"))
        row.update(status=meta.get("termination", "WORKER_ERROR"), reason=meta.get("termination", "NONZERO_EXIT_OR_MISSING_METRICS"), output=str(out), executed=False, SAFE_DONE=False, SAFE_DONE_plus_payload=False, finished_utc=utc())
        write(out / "run_metrics.json", row)
    else:
        row = read(out / "run_metrics.json")
    row.update(worker_peak_rss_bytes=meta["peak_rss_bytes"], worker_peak_private_bytes=meta["peak_private_bytes"], resource_pauses=meta["pauses"])
    if phase == "test":
        row.update({k: req[k] for k in ("prereg_sha256", "prereg_mtime_ns", "go_receipt_sha256")})
    write(out / "run_metrics.json", row)
    append_result(root, phase, row)
    print(json.dumps({k: row.get(k) for k in ("set", "task_id", "planner", "config_id", "status", "plan_s", "SAFE_DONE")}), flush=True)
    if meta.get("termination") == "DISK_FLOOR":
        raise RuntimeError("BLOCKER: disk below 10 GB; dispatch stopped")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--planner", choices=("rrt", "rrt-opt", "astar", "lazy-astar"))
    p.add_argument("--settings", type=Path)
    p.add_argument("--phase", choices=("dev", "test"))
    p.add_argument("--config-id")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--sets", nargs="+")
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--purpose", default="main")
    args = p.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not all((args.manifest, args.root, args.planner, args.settings, args.phase, args.config_id)):
        p.error("manifest, root, planner, settings, phase and config-id are required")
    tasks = [r for r in read(args.manifest) if (not args.sets or r["set"] in args.sets) and (not args.tasks or r["task_id"] in args.tasks)]
    settings = read(args.settings)
    safe_workers = max(1, int((resource_status()["available_memory"]-2_000_000_000)/650_000_000))
    with ThreadPoolExecutor(max_workers=min(args.workers, safe_workers)) as pool:
        futures = [pool.submit(run_one, args.root, t, args.planner, settings, args.phase, args.config_id, args.execute, args.purpose) for t in tasks]
        for future in as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()
