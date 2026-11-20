"""Plan and score compiled task specs with the original native execution gates."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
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

from tools.compare_planners import check_reference_points, first_failed_gate, read, resource_status, sha, utc, write

DEV_SETS = {"v5", "v6", "v7b", "scan"}
DEV_MANIFEST_SHA256 = "6e13191baa2e11b02eae3dac869f053a15b1a9f90170543e4491fef527983d44"
TEST_SETS = {"v8a", "v8b"}
PLANNER_NAMES = ("rrt", "rrt-opt", "astar", "lazy-astar", "rrt-opt2", "lazy-astar2")
MEMORY_FLOOR = 2_000_000_000
WORKER_RESERVE = 650_000_000
SYSTEM_DISK_FLOOR = 20_000_000_000
WORKSPACE_DISK_FLOOR = 6_000_000_000
CLEARANCE_DIAGNOSTIC_M = 0.005
TEST_BUDGET_S = 575.0


def manifest_tasks(manifest):
    rows = read(manifest)
    return rows["tasks"] if isinstance(rows, dict) else rows


def component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Unsafe run path component: {value!r}")
    return value


def resource_blocker(root, reserve=0):
    workspace = Path(root).resolve()
    system = Path(os.environ.get("SystemDrive", "C:") + os.sep) if os.name == "nt" else workspace
    for name, target, minimum in (
        ("SYSTEM", system, SYSTEM_DISK_FLOOR),
        ("WORKSPACE", workspace, WORKSPACE_DISK_FLOOR),
    ):
        if shutil.disk_usage(target).free < minimum:
            return f"DISK_FLOOR_{name}"
    status = resource_status()
    if os.name == "nt" and status["ac"] != 1:
        return "AC_POWER_REQUIRED"
    if status["available_memory"] < MEMORY_FLOOR + reserve:
        return "LOW_MEMORY"
    return None


def compiled_spec(spec):
    return {key: value for key, value in spec.items() if key not in {"planner", "planner_settings"}}


def verify_inputs(request, out=None):
    spec_path = Path(request["spec_path"])
    if sha(spec_path) != request["spec_sha256"]:
        raise ValueError(f"Specs changed after task manifest: {spec_path}")
    spec = read(spec_path)
    scene_hash = sha(Path(spec["scene"]) / "scene.xml")
    state_hash = sha(spec["state"])
    if (scene_hash, state_hash) != (request["scene_xml_sha256"], request["state_sha256"]):
        raise ValueError(f"Scene or state changed after task manifest: {spec_path}")
    if out is not None:
        copied = read(out / "spec.json")
        if compiled_spec(spec) != compiled_spec(copied):
            raise ValueError(f"Run copy differs from compiled spec: {out}")
        if (copied.get("planner"), copied.get("planner_settings")) != (request["planner"], request["settings"]):
            raise ValueError(f"Run planner settings differ from request: {out}")
        return copied
    return spec


def freeze_test_request(root, manifest, task, planner, settings, config_id, seed, purpose, execute):
    prereg_path = root / "prereg/phase20_test.json"
    holdout_path = root / "prereg/v8_tasks.json"
    receipt_path = root / "prereg/GO_TEST.json"
    prereg, holdout, receipt = map(read, (prereg_path, holdout_path, receipt_path))
    prereg_sha, holdout_sha = map(sha, (prereg_path, holdout_path))
    if (receipt["prereg_sha256"], receipt["v8_tasks_sha256"]) != (prereg_sha, holdout_sha):
        raise ValueError("GO TEST receipt hashes differ from frozen files")
    if sha(manifest) != holdout_sha or holdout.get("method_outcomes_consulted") is not False:
        raise ValueError("Test manifest must match the method-blind frozen v8 manifest")
    now = datetime.now(timezone.utc)
    if any(datetime.fromisoformat(doc["frozen_utc"]) >= now for doc in (prereg, holdout)):
        raise ValueError("Both freezes must precede v8 runs")
    if any(path.stat().st_mtime_ns > receipt_path.stat().st_mtime_ns for path in (prereg_path, holdout_path)):
        raise ValueError("Both frozen files must have been written before GO TEST")
    matches = [row for row in holdout["tasks"] if (row["set"], row["task_id"]) == (task["set"], task["task_id"])]
    if matches != [task] or task.get("eligible") is not True:
        raise ValueError("Task is ineligible or differs from the frozen v8 record")
    config = prereg["planners"][planner]
    primary_seed = prereg["primary_seed"]
    if task["seed"] != primary_seed or settings != config["settings"]:
        raise ValueError("Test settings or primary seed differ from preregistration")
    if purpose == "main":
        expected = config["config_id"]
        if seed != primary_seed:
            raise ValueError("Main test runs require the primary seed")
    elif purpose == "determinism" and planner == "lazy-astar2" and seed == primary_seed and not execute:
        expected = config["config_id"] + "-determinism"
    elif purpose == "rrt-seed" and planner == "rrt" and not execute and seed in prereg["rrt_extra_seeds"] and seed != primary_seed:
        expected = config["config_id"] + f"-seed-{seed}"
    else:
        raise ValueError("Test purpose, planner, seed or execution mode differs from preregistration")
    if config_id != expected:
        raise ValueError(f"Test config-id must be {expected}")
    return dict(
        prereg_sha256=prereg_sha,
        v8_tasks_sha256=holdout_sha,
        go_receipt_sha256=sha(receipt_path),
        prereg_mtime_ns=prereg_path.stat().st_mtime_ns,
        v8_tasks_mtime_ns=holdout_path.stat().st_mtime_ns,
    )


def make_request(root, manifest, task, planner, settings, phase, config_id, seed, purpose, execute):
    from scoop.config import CONFIG

    if phase not in {"s0", "dev", "test"} or planner not in PLANNER_NAMES:
        raise ValueError("Unknown phase or planner")
    for key in ("set", "task_id"):
        component(task[key])
    component(config_id)
    budget = float(settings.get("budget_s", CONFIG.budget_s))
    if budget != TEST_BUDGET_S or budget != CONFIG.budget_s:
        raise ValueError("Comparison runs require the frozen 575 second budget")
    seed = task["seed"] if seed is None else seed
    request = dict(task, phase=phase, planner=planner, config_id=config_id, settings=settings,
                   budget_s=budget, seed=seed, purpose=purpose)
    if phase == "test":
        if task["set"] not in TEST_SETS:
            raise ValueError("Test planning is restricted to the v8a and v8b sets")
        request.update(freeze_test_request(root, manifest, task, planner, settings, config_id,
                                           seed, purpose, execute))
    else:
        dev_path = root / "manifests/tasks.json"
        if sha(manifest) != DEV_MANIFEST_SHA256 or sha(dev_path) != DEV_MANIFEST_SHA256:
            raise ValueError("Development manifest bytes differ from the established 73 tasks")
        if task["set"] not in DEV_SETS or task not in manifest_tasks(dev_path):
            raise ValueError("Development and S0 require the established development manifest")
        if seed != task["seed"]:
            raise ValueError("Development and S0 require the manifest seed")
    return request


def verify_saved_reference(out):
    import numpy as np

    with np.load(out / "planned.npz", allow_pickle=False) as planned, np.load(
        out / "whole_reference.npz", allow_pickle=False
    ) as reference:
        fields = {"q", "time_s", "robot_pos", "robot_quat", "timestamps", "target_positions"}
        if set(reference.files) != fields:
            raise ValueError("Whole reference has unexpected arrays")
        for key in fields:
            a, b = planned[key], reference[key]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                raise ValueError(f"Saved references diverge at {key}")
        q, hand = planned["q"], planned["robot_pos"]
        if q.ndim != 2 or q.shape != (len(hand), 7) or not len(q) or not np.isfinite(q).all():
            raise ValueError("Saved path has invalid shape or nonfinite positions")
        return q, hand


def planning_metrics(request, planning):
    stats = planning.get("lattice_stats", {})
    row = {key: request[key] for key in (
        "phase", "set", "task_id", "planner", "config_id", "seed", "purpose", "budget_s",
        "spec_sha256", "scene_xml_sha256", "state_sha256", "started_utc", "output",
    )}
    row.update({key: planning.get(key) for key in (
        "status", "reason", "search_s", "search_predicate_calls", "state_queries",
        "goal_count", "goal_set_sha256", "goal_generation_called", "duration_s",
    )})
    for key in ("post_s", "post_predicate_calls", "raw_waypoints", "waypoints_after",
                "cache_state_hits", "cache_edge_hits", "clearance_probe_calls"):
        row[key] = planning.get(key, 0)
    for key in ("expansions", "lazy_rejects", "edges_evaluated"):
        row[key] = stats.get(key, 0)
    for key in ("prereg_sha256", "v8_tasks_sha256", "go_receipt_sha256", "prereg_mtime_ns", "v8_tasks_mtime_ns"):
        if key in request:
            row[key] = request[key]
    row.update(
        plan_s=planning["elapsed_s"], post_budget_exhausted=planning.get("post_budget_exhausted", False),
        post_rollback_stages=planning.get("post_rollback_stages", []), certified=None,
        planned_sha256=None, whole_reference_sha256=None, min_clearance_m=None, joint_length_l2=None,
        executed=False, native_executed_here=False, execution_reused_from=None, execution_reuse=None,
        SAFE_DONE=False, SAFE_DONE_plus_payload=False, payload_clean=None, first_failed_gate=None,
    )
    return row


def plan_worker(request):
    import numpy as np

    from scoop.planner.fastcheck import ClearanceProbe
    from scoop.planner.joint import StateChecker
    from scoop.planner.postprocess import path_metrics
    from scoop.planner.registry2 import PLANNERS

    out = Path(request["output"])
    spec = verify_inputs(request, out)
    record = out / "joint_plan.json"
    attempt = out / "planning_attempt.json"
    if not record.is_file():
        starting = dict(planner_started_utc=utc(), request_sha256=sha(out / "request.json"))
        if request["phase"] == "test":
            try:
                with attempt.open("x", encoding="utf-8") as handle:
                    json.dump(starting, handle)
            except FileExistsError as error:
                raise ValueError("The registered test planner was already started for this run") from error
        else:
            write(attempt, starting)
        PLANNERS[request["planner"]](out, request["seed"], request["settings"])
    recorded_attempt = read(attempt)
    if recorded_attempt["request_sha256"] != sha(out / "request.json"):
        raise ValueError("Stored planning attempt differs from the run request")
    planning = read(record)
    if planning["budget_s"] != request["budget_s"]:
        raise ValueError("Planner returned a budget different from the request")
    row = planning_metrics(request, planning)
    row["planner_started_utc"] = recorded_attempt["planner_started_utc"]
    if request["phase"] == "test" and request["purpose"] != "rrt-seed":
        if row["goal_set_sha256"] != request["goal_set_sha256"]:
            raise ValueError("Planner IK goal hash differs from the frozen eligible task")
    if planning["status"] == "PLANNED":
        tick = time.monotonic()
        q, hand = verify_saved_reference(out)
        checker = StateChecker(spec)
        certificate = check_reference_points(checker, q)
        row.update(certified=certificate["passed"], planned_sha256=sha(out / "planned.npz"),
                   whole_reference_sha256=sha(out / "whole_reference.npz"),
                   strict_midpoint_ok=certificate["strict_midpoint_ok"],
                   strict_midpoint_failures=certificate["strict_midpoint_failures"],
                   strict_midpoint_samples=certificate["strict_midpoint_samples"])
        write(out / "path_certificate.json", dict(
            certificate, elapsed_s=time.monotonic()-tick, planned_sha256=row["planned_sha256"],
            whole_reference_sha256=row["whole_reference_sha256"],
            checker_sha256=sha(Path(sys.modules[StateChecker.__module__].__file__)),
        ))
        if not row["certified"]:
            row.update(status="PLAN_INVALID", reason="REFERENCE_POINT_CERTIFICATION_FAILED",
                       first_failed_gate="path_certification")
        else:
            link4 = checker.model.body("link4").id
            z_positions = []
            for joints in q:
                checker.set(joints)
                z_positions.append(float(checker.data.xpos[link4, 2]))
            del checker
            weights = np.asarray(request["settings"].get("lattice", {}).get("joint_weights", [1.0] * 7))
            row.update(path_metrics(q, hand, {"link4": np.asarray(z_positions)}, weights))
            row["joint_length_uniform"] = row["joint_length_l2"]
            probe = ClearanceProbe(spec, CLEARANCE_DIAGNOSTIC_M)
            row["min_clearance_m"] = float(probe.min_clearance(q))
            row["clearance_diagnostic_margin_m"] = CLEARANCE_DIAGNOSTIC_M
            row["clearance_diagnostic_probe_calls"] = probe.calls
    row["planning_finished_utc"] = utc()
    write(out / "planning_metrics.json", row)


def execution_scores(result):
    fields = (
        "SAFE_DONE", "SAFE_DONE_plus_payload", "payload_clean", "gates", "reached_B",
        "physical_clean", "physical_success", "semantic_safe", "gates_grasp_separate",
        "physical_clean_grasp_separate", "SAFE_DONE_grasp_separate",
    )
    scores = {key: result[key] for key in fields[:5]}
    scores.update({key: result[key] for key in fields[5:] if key in result})
    scores["semantic"] = {
        key: (value["applicable"], value["passed"]) for key, value in result["semantic"].items()
    }
    return scores


def check_reuse_verification(receipt_path):
    receipt_bytes = Path(receipt_path).read_bytes()
    receipt = json.loads(receipt_bytes)
    if receipt.get("passed") is not True or len(receipt.get("checks", [])) != 3:
        raise ValueError("Execution reuse requires three passed S0 checks")
    if {row["set"] for row in receipt["checks"]} != {"v6", "v7b", "scan"}:
        raise ValueError("S0 reuse checks must cover v6, v7b and scan")
    for row in receipt["checks"]:
        source, rerun = (Path(row[key]) for key in ("source", "rerun"))
        prior, repeated = (folder.joinpath("planned.npz").read_bytes() for folder in (source, rerun))
        digest = hashlib.sha256(prior).hexdigest()
        if source.resolve() == rerun.resolve() or prior != repeated or (
            digest, digest
        ) != (row["source_planned_sha256"], row["rerun_planned_sha256"]):
            raise ValueError("S0 path bytes or recorded hashes differ")
        source_req, rerun_req = (read(folder / "request.json") for folder in (source, rerun))
        if any(source_req[key] != rerun_req[key] for key in (
            "set", "task_id", "spec_sha256", "seed", "planner", "settings",
        )) or source_req["set"] != row["set"]:
            raise ValueError("S0 reuse checks require a matching task and planner invocation")
        results = [read(folder / "result.json") for folder in (source, rerun)]
        if row["score_fields_equal"] is not True or any(
            result.get("native_executed") is not True or result.get("execution_reused_from")
            for result in results
        ) or execution_scores(results[0]) != execution_scores(results[1]):
            raise ValueError("S0 execution scores did not reproduce in two native executions")
    return hashlib.sha256(receipt_bytes).hexdigest(), receipt["checks"]


def direct_execution(out, request, planned_sha):
    """Read a complete native measurement with matching input and witness bindings."""
    result = read(out / "result.json")
    if result.get("native_executed") is not True or result.get("execution_reused_from"):
        return None
    if any(type(result.get(key)) is not bool for key in ("SAFE_DONE", "SAFE_DONE_plus_payload", "payload_clean")):
        return None
    metrics_path = out / "planning_metrics.json"
    metrics = read(metrics_path if metrics_path.is_file() else out / "run_metrics.json")
    certificate = read(out / "path_certificate.json")
    if metrics.get("planned_sha256") != planned_sha or certificate.get("planned_sha256") != planned_sha or certificate.get("passed") is not True:
        return None
    payload = read(out / "payload.json")
    binding = payload["binding"]
    if (
        result["status"] != "EXECUTED" or payload["status"] != "MEASURED"
        or result["payload_clean"] != payload["payload_clean"]
        or result["SAFE_DONE_plus_payload"] != (result["SAFE_DONE"] and payload["payload_clean"])
    ):
        return None
    if (binding["scene_xml_sha256"], binding["spec_sha256"], binding["result_sha256"], binding["states_sha256"]) != (
        request["scene_xml_sha256"], sha(out / "spec.json"), sha(out / "execution_result.json"),
        sha(out / "native/full_states.npz"),
    ):
        return None
    if result["execution_sha256"] != sha(out / "native/execution.npz"):
        return None
    execution = read(out / "execution_result.json")
    if any(
        execution[key] != result.get(key)
        for key in execution_scores(result)
        if key in execution and key != "semantic"
    ) or execution["semantic"] != result["semantic"]:
        return None
    return result, payload


def reuse_candidate(out, request, source, planned_bytes, receipt_sha):
    """Use exact file equality and the same physical inputs before reading a score."""
    if out.resolve() == source.resolve():
        return None
    try:
        source_req = read(source / "request.json")
        if any(source_req.get(key) != request[key] for key in (
            "set", "task_id", "spec_sha256", "scene_xml_sha256", "state_sha256",
        )):
            return None
        if compiled_spec(read(source / "spec.json")) != compiled_spec(read(out / "spec.json")):
            return None
        source_bytes = (source / "planned.npz").read_bytes()
        if source_bytes != planned_bytes:
            return None
        if read(source / "planned.json")["parsed"] != read(out / "planned.json")["parsed"]:
            return None
        if (source / "whole_reference.npz").read_bytes() != (out / "whole_reference.npz").read_bytes():
            return None
        source_sha, target_sha = (hashlib.sha256(blob).hexdigest() for blob in (source_bytes, planned_bytes))
        direct = direct_execution(source, request, source_sha)
        if direct is None:
            return None
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return None
    result, payload = direct
    provenance = dict(
        source_output=str(source.resolve()), source_planned_sha256=source_sha,
        target_planned_sha256=target_sha, source_result_sha256=sha(source / "result.json"),
        source_payload_sha256=sha(source / "payload.json"), reuse_verification_sha256=receipt_sha,
    )
    return result, payload, provenance


def native_execution(out, spec):
    from scoop.eval.execution import measure
    from scoop.eval.payload import replay as payload_replay
    from scoop.sim.joint import execute

    execute(
        Path(spec["scene"]), out / "whole_reference.npz", Path(spec["state"]), out / "native",
        q_reference=out / "whole_reference.npz", object_id=spec["object_id"], mode=spec["mode"],
    )
    result = measure(spec, out)
    write(out / "execution_result.json", result)
    payload = payload_replay(out, out / "payload.json")
    result.update(payload_clean=payload["payload_clean"],
                  SAFE_DONE_plus_payload=result["SAFE_DONE"] and payload["payload_clean"],
                  native_executed=True, output=str(out), instruction=spec.get("prompt_text", ""))
    return result, payload


def execution_sources(request, reuse_roots, verified_checks):
    for check in verified_checks:
        if (check["set"], check.get("task_id")) == (request["set"], request["task_id"]):
            yield Path(check["rerun"])
    for base in map(Path, reuse_roots):
        for phase in ("s0", "dev", "test"):
            task_root = base / "runs" / phase / request["set"] / request["task_id"]
            for result_file in sorted(task_root.glob("*/*/result.json")):
                yield result_file.parent


def execute_worker(request, invocation):
    out = Path(request["output"])
    spec = verify_inputs(request, out)
    plan = read(out / "planning_metrics.json")
    planned_bytes = (out / "planned.npz").read_bytes()
    if plan["certified"] is not True or plan["planned_sha256"] != hashlib.sha256(planned_bytes).hexdigest():
        raise ValueError("Execution requires the certified unchanged planned path")
    if sha(out / "whole_reference.npz") != plan["whole_reference_sha256"]:
        raise ValueError("Execution reference changed after planning")
    provenance = None
    existing = direct_execution(out, request, plan["planned_sha256"]) if (out / "result.json").is_file() else None
    candidate = None
    if existing is None and invocation["reuse_verification"]:
        proof, verified = check_reuse_verification(invocation["reuse_verification"])
        for source in execution_sources(request, invocation["reuse_roots"], verified):
            candidate = reuse_candidate(out, request, source, planned_bytes, proof)
            if candidate is not None:
                break
    tick = time.monotonic()
    if existing is not None:
        result, payload = existing
    elif candidate is not None:
        result, payload, provenance = candidate
        result = dict(result, output=str(out), execution_reused_from=provenance["source_output"],
                      execution_reuse=provenance)
    else:
        result, payload = native_execution(out, spec)
    write(out / "result.json", result)
    write(out / "execution_metrics.json", dict(
        executed=True, native_executed_here=provenance is None,
        execution_reused_from=None if provenance is None else provenance["source_output"],
        execution_reuse=provenance, execution_elapsed_s=time.monotonic()-tick,
        execution_status=result["status"], first_failed_gate=first_failed_gate(result),
        execution_finished_utc=utc(), **execution_scores(result),
        payload_penetrating_sample_frames=payload["penetrating_sample_frames"],
        payload_max_penetration_m=payload["max_penetration_m"],
    ))



def prepare_run(root, manifest, task, planner, settings, phase, config_id, *,
                seed=None, purpose="main", execute=False):
    """Create a checked invocation for an external or standalone local supervisor."""
    root, manifest = Path(root).resolve(), Path(manifest).resolve()
    request = make_request(root, manifest, task, planner, settings, phase, config_id, seed, purpose, execute)
    out = root / "runs" / phase / task["set"] / task["task_id"] / planner / config_id
    request.update(root=str(root), manifest=str(manifest), output=str(out))
    spec = verify_inputs(request)
    prior = out / "request.json"
    out.mkdir(parents=True, exist_ok=True)
    if prior.is_file():
        existing = read(prior)
        if {key: value for key, value in existing.items() if key != "started_utc"} != request:
            raise ValueError(f"Run cannot resume with changed options: {out}")
        verify_inputs(existing, out)
        return existing
    write(out / "spec.json", dict(spec, planner=planner, planner_settings=settings))
    request["started_utc"] = utc()
    write(prior, request)
    return request


def worker_command(request, mode, reuse_roots=(), reuse_verification=None):
    """Return a direct worker command. The caller owns admission and process monitoring."""
    out = Path(request["output"])
    command = [sys.executable, "-X", "utf8", "-B", "-m", "tools.compare_planners2",
               "--worker-mode", mode, "--worker-request", str(out / "request.json")]
    if mode == "execute" and reuse_verification:
        command += ["--reuse-verification", str(Path(reuse_verification).resolve())]
        for root in dict.fromkeys([Path(request["root"]).resolve(), *(Path(p).resolve() for p in reuse_roots)]):
            command += ["--reuse-root", str(root)]
    return command


def worker(request_path, mode, reuse_roots, verify_receipt):
    request = read(request_path)
    root, manifest = map(Path, (request["root"], request["manifest"]))
    key = request["set"], request["task_id"]
    matches = [task for task in manifest_tasks(manifest) if (task["set"], task["task_id"]) == key]
    if len(matches) != 1:
        raise ValueError("Worker task is ambiguous or missing from the manifest")
    checked = make_request(root, manifest, matches[0], request["planner"], request["settings"],
                           request["phase"], request["config_id"], request["seed"], request["purpose"],
                           mode == "execute")
    if any(request.get(key) != value for key, value in checked.items()):
        raise ValueError("Worker request differs from the approved invocation")
    expected = root / "runs" / request["phase"] / request["set"] / request["task_id"] / request["planner"] / request["config_id"]
    if expected.resolve() != Path(request["output"]).resolve() or request_path.resolve() != expected / "request.json":
        raise ValueError("Worker request path differs from the approved run directory")
    if mode == "plan":
        plan_worker(request)
    else:
        execute_worker(request, dict(reuse_roots=reuse_roots, reuse_verification=verify_receipt))


def finalize_run(request):
    """Publish the strongest completed checkpoint as one row per run."""
    out = Path(request["output"])
    row = read(out / "planning_metrics.json")
    if row["status"] == "PLANNED":
        if (
            sha(out / "planned.npz") != row["planned_sha256"]
            or sha(out / "whole_reference.npz") != row["whole_reference_sha256"]
        ):
            raise ValueError(f"Durable path checkpoint changed: {out}")
    scored = out / "execution_metrics.json"
    if scored.is_file():
        row.update(read(scored))
    for stage in ("plan", "execute"):
        process = out / f"{stage}_process.json"
        if process.is_file():
            row[stage + "_process"] = read(process)
    row["finished_utc"] = utc()
    write(out / "run_metrics.json", row)
    return row


@contextmanager
def locked_run(out):
    """Keep overlapping standalone invocations from launching the same run."""
    if os.name != "nt":
        yield
        return
    import msvcrt

    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def run_guarded(request, mode, reuse_roots, reuse_verification):
    """Track birth-bound children and enforce the local power, disk and memory floors."""
    import psutil

    root, out = (Path(request[key]) for key in ("root", "output"))
    while (blocker := resource_blocker(root, WORKER_RESERVE)) == "LOW_MEMORY":
        time.sleep(2)
    if blocker:
        raise RuntimeError(blocker)
    command = worker_command(request, mode, reuse_roots, reuse_verification)
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       NUMBA_NUM_THREADS="1", MPLBACKEND="Agg")
    process_file = out / f"{mode}_process.json"
    started = time.monotonic()
    timeout = request["budget_s"] + 120 if mode == "plan" else None
    info = dict(started_utc=utc(), timeout_s=timeout, pauses=0, peak_rss_bytes=0)
    with (out / f"{mode}_worker.log").open("a", encoding="utf-8") as log:
        child = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                 cwd=Path(__file__).resolve().parents[1],
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        native = psutil.Process(child.pid)
        owned = {native.pid: native.create_time()}
        info.update(pid=native.pid, birth=owned[native.pid])
        write(process_file, info)

        def signal_owned(method):
            for pid, birth in reversed(list(owned.items())):
                try:
                    member = psutil.Process(pid)
                    if member.create_time() == birth:
                        getattr(member, method)()
                except psutil.NoSuchProcess:
                    pass

        paused = False
        try:
            while child.poll() is None:
                for member in [native, *native.children(recursive=True)]:
                    try:
                        owned.setdefault(member.pid, member.create_time())
                        info["peak_rss_bytes"] = max(info["peak_rss_bytes"], member.memory_info().rss)
                    except psutil.NoSuchProcess:
                        pass
                blocker = resource_blocker(root)
                if blocker and blocker.startswith("DISK_FLOOR"):
                    info["termination"] = blocker
                elif timeout is not None and time.monotonic()-started >= timeout:
                    info["termination"] = "HARD_TIMEOUT"
                if "termination" in info:
                    signal_owned("kill")
                    break
                if blocker and not paused:
                    signal_owned("suspend")
                    paused = True
                    info["pauses"] += 1
                    info.setdefault("pause_reasons", []).append(blocker)
                    write(process_file, info)
                elif not blocker and paused:
                    signal_owned("resume")
                    paused = False
                time.sleep(0.25)
        except psutil.NoSuchProcess:
            pass
        finally:
            if child.poll() is None:
                signal_owned("kill")
            info.update(exit_code=child.wait(), finished_utc=utc(), elapsed_s=time.monotonic()-started,
                        owned_processes=owned)
            write(process_file, info)
    if info["exit_code"] or "termination" in info:
        raise RuntimeError(f"Worker failed ({info.get('termination', info['exit_code'])}): {out / (mode + '_worker.log')}")


def run_one(root, manifest, task, planner, settings, phase, config_id, *,
            seed=None, purpose="main", execute=False, existing_plan_only=False,
            reuse_roots=(), reuse_verification=None):
    """Plan once or score a stored plan. Repeated complete calls read the checkpoints."""
    out = Path(root).resolve() / "runs" / component(phase) / component(task["set"]) / component(task["task_id"]) / component(planner) / component(config_id)
    with locked_run(out):
        request = prepare_run(root, manifest, task, planner, settings, phase, config_id,
                              seed=seed, purpose=purpose, execute=execute)
        metrics_path = out / "planning_metrics.json"
        if not metrics_path.is_file():
            if existing_plan_only:
                raise ValueError(f"No completed plan for execution: {out}")
            run_guarded(request, "plan", reuse_roots, reuse_verification)
        row = finalize_run(request)
        if execute and row["status"] == "PLANNED" and not row["executed"]:
            run_guarded(request, "execute", reuse_roots, reuse_verification)
            row = finalize_run(request)
        print(json.dumps({key: row[key] for key in (
            "set", "task_id", "planner", "config_id", "status", "plan_s", "executed", "SAFE_DONE",
        )}), flush=True)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-mode", choices=("plan", "execute"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-request", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--planner", choices=PLANNER_NAMES)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--phase", choices=("s0", "dev", "test"))
    parser.add_argument("--config-id")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--execute", action="store_true", help="Score each completed path, planning missing runs")
    execution.add_argument("--execute-existing", action="store_true", help="Score completed paths only")
    parser.add_argument("--reuse-root", action="append", default=[], type=Path)
    parser.add_argument("--reuse-verification", type=Path)
    parser.add_argument("--sets", nargs="+")
    parser.add_argument("--tasks", "--task", nargs="+")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--purpose", default="main")
    args = parser.parse_args()
    if args.worker_mode:
        if not args.worker_request:
            parser.error("Worker mode requires its request path")
        worker(args.worker_request, args.worker_mode, args.reuse_root, args.reuse_verification)
        return
    if not all((args.manifest, args.root, args.planner, args.settings, args.phase, args.config_id)):
        parser.error("manifest, root, planner, settings, phase and config-id are required")
    if args.reuse_root and not args.reuse_verification:
        parser.error("Execution reuse requires the S0 verification receipt")
    tasks = [row for row in manifest_tasks(args.manifest)
             if (not args.sets or row["set"] in args.sets)
             and (not args.tasks or row["task_id"] in args.tasks)
             and (args.phase != "test" or row.get("eligible") is True)]
    if not tasks:
        parser.error("No eligible matching tasks")
    if args.tasks and set(args.tasks) != {row["task_id"] for row in tasks}:
        parser.error("At least one requested task was not eligible or was missing from the manifest")
    settings = read(args.settings)
    options = dict(seed=args.seed, purpose=args.purpose, execute=args.execute or args.execute_existing,
                   existing_plan_only=args.execute_existing, reuse_roots=args.reuse_root,
                   reuse_verification=args.reuse_verification)
    while (blocker := resource_blocker(args.root, WORKER_RESERVE)) == "LOW_MEMORY":
        time.sleep(2)
    if blocker:
        raise RuntimeError(blocker)
    safe_workers = (resource_status()["available_memory"]-MEMORY_FLOOR) // WORKER_RESERVE
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, safe_workers))) as pool:
        futures = [pool.submit(run_one, args.root, args.manifest, task, args.planner, settings,
                               args.phase, args.config_id, **options) for task in tasks]
        for future in as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()

