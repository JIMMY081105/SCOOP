"""Run-control checks using local fixtures without starting a planner."""

from datetime import datetime, timezone

import pytest

from tools import compare_planners2 as runner


def _inputs(root):
    scene = root / "scene"
    scene.mkdir()
    (scene / "scene.xml").write_text("<mujoco/>", encoding="utf-8")
    state = root / "state.npz"
    state.write_bytes(b"initial joint state")
    spec = root / "spec.json"
    runner.write(spec, {"scene": str(scene), "state": str(state), "goal": [0, 1, 2]})
    return dict(
        set="v8a",
        task_id="sample",
        eligible=True,
        seed=20261110,
        goal_set_sha256="sample-goal-hash",
        spec_path=str(spec),
        spec_sha256=runner.sha(spec),
        scene_xml_sha256=runner.sha(scene / "scene.xml"),
        state_sha256=runner.sha(state),
    )


def _freeze(root, task):
    settings = {"budget_s": 575, "clearance_m": 0.002}
    prereg = root / "prereg/phase20_test.json"
    manifest = root / "prereg/v8_tasks.json"
    receipt = root / "prereg/GO_TEST.json"
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat()
    runner.write(prereg, {
        "frozen_utc": timestamp,
        "primary_seed": task["seed"],
        "rrt_extra_seeds": [20261111, 20261112, 20261113, 20261114],
        "planners": {"lazy-astar2": {"config_id": "selected", "settings": settings}},
    })
    runner.write(manifest, {
        "frozen_utc": timestamp,
        "method_outcomes_consulted": False,
        "tasks": [task],
    })
    runner.write(receipt, {
        "prereg_sha256": runner.sha(prereg),
        "v8_tasks_sha256": runner.sha(manifest),
    })
    return manifest, settings


def test_frozen_request_requires_575_seconds_and_exact_settings(tmp_path):
    task = _inputs(tmp_path)
    manifest, settings = _freeze(tmp_path, task)

    def prepare(candidate):
        return runner.prepare_run(tmp_path, manifest, task, "lazy-astar2", candidate, "test", "selected")

    request = prepare(settings)
    assert request["budget_s"] == 575
    assert request["v8_tasks_sha256"] == runner.sha(manifest)
    with pytest.raises(ValueError, match="575 second budget"):
        prepare({**settings, "budget_s": 574})
    with pytest.raises(ValueError, match="differ from preregistration"):
        prepare({**settings, "clearance_m": 0.005})
    assert prepare(settings) == request


def test_frozen_request_rejects_changed_spec_and_manifest(tmp_path):
    task = _inputs(tmp_path)
    manifest, settings = _freeze(tmp_path, task)

    def prepare():
        return runner.prepare_run(tmp_path, manifest, task, "lazy-astar2", settings, "test", "selected")

    assert prepare()["spec_sha256"] == task["spec_sha256"]
    spec = runner.Path(task["spec_path"])
    before = spec.read_bytes()
    spec.write_bytes(before + b" ")
    with pytest.raises(ValueError, match="changed after task manifest"):
        prepare()
    spec.write_bytes(before)
    runner.write(manifest, {**runner.read(manifest), "method_outcomes_consulted": True})
    with pytest.raises(ValueError, match="GO TEST receipt hashes"):
        prepare()


def _prior_measurement(source, request):
    execution = source / "native/execution.npz"
    states = source / "native/full_states.npz"
    execution.parent.mkdir()
    execution.write_bytes(b"native execution samples")
    states.write_bytes(b"full original state samples")
    original = {
        "status": "EXECUTED",
        "SAFE_DONE": True,
        "reached_B": True,
        "gates": {"tracking": True, "no_arm_contacts": True, "positive_sampled_clearance": True},
        "semantic": {"SPEED": {"applicable": True, "passed": True}},
        "execution_sha256": runner.sha(execution),
    }
    result = {**original, "SAFE_DONE_plus_payload": True, "payload_clean": True, "native_executed": True}
    runner.write(source / "execution_result.json", original)
    runner.write(source / "result.json", result)
    runner.write(source / "payload.json", {
        "status": "MEASURED",
        "payload_clean": True,
        "binding": {
            "scene_xml_sha256": request["scene_xml_sha256"],
            "spec_sha256": runner.sha(source / "spec.json"),
            "states_sha256": runner.sha(states),
            "result_sha256": runner.sha(source / "execution_result.json"),
        },
    })
    path_hash = runner.sha(source / "planned.npz")
    runner.write(source / "path_certificate.json", {"passed": True, "planned_sha256": path_hash})
    runner.write(source / "run_metrics.json", {"planned_sha256": path_hash, "executed": True})
    return result


def test_reuse_requires_equal_planned_bytes_and_same_spec(tmp_path):
    task = _inputs(tmp_path)
    source, target = (tmp_path / name for name in ("source", "target"))
    spec = runner.read(task["spec_path"])
    for folder, name in ((source, "lazy-astar"), (target, "lazy-astar2")):
        folder.mkdir()
        runner.write(folder / "spec.json", {**spec, "planner": name})
        runner.write(folder / "planned.json", {"parsed": {"constraints": []}, "source": name})
        runner.write(folder / "request.json", {**task, "planner": name})
        (folder / "planned.npz").write_bytes(b"complete planned path contents")
        (folder / "whole_reference.npz").write_bytes(b"frozen reference contents")
    expected = _prior_measurement(source, task)

    def candidate():
        return runner.reuse_candidate(target, task, source, (target / "planned.npz").read_bytes(), "s0-proof")

    result, payload, evidence = candidate()
    assert result == expected
    assert payload["payload_clean"] is True
    assert evidence["source_output"] == str(source.resolve())
    assert evidence["source_planned_sha256"] == evidence["target_planned_sha256"] == runner.sha(target / "planned.npz")

    plan = target / "planned.npz"
    data = plan.read_bytes()
    plan.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    assert candidate() is None
    plan.write_bytes(data)
    runner.write(target / "spec.json", {**spec, "goal": [0, 1, 3]})
    assert candidate() is None



def test_s0_proof_requires_reexecuted_matching_scores(tmp_path):
    receipt = tmp_path / "execution_reuse.json"
    checks = []
    for name in ("v6", "v7b", "scan"):
        root = tmp_path / name
        root.mkdir()
        task = {**_inputs(root), "set": name, "planner": "rrt", "settings": {"budget_s": 575}}
        source, rerun = (root / folder for folder in ("source", "rerun"))
        for directory in (source, rerun):
            directory.mkdir()
            runner.write(directory / "request.json", task)
            (directory / "planned.npz").write_bytes(b"complete planned path contents")
            runner.write(directory / "spec.json", runner.read(task["spec_path"]))
            _prior_measurement(directory, task)
        checks.append({
            "set": name, "task_id": task["task_id"], "source": str(source), "rerun": str(rerun),
            "source_planned_sha256": runner.sha(source / "planned.npz"),
            "rerun_planned_sha256": runner.sha(rerun / "planned.npz"), "score_fields_equal": True,
        })
    runner.write(receipt, {"passed": True, "checks": checks})
    proof, verified = runner.check_reuse_verification(receipt)
    assert proof == runner.sha(receipt)
    assert verified == checks
    assert list(runner.execution_sources({"set": "v7b", "task_id": "sample"}, [], verified)) == [
        tmp_path / "v7b/rerun"
    ]

    result_path = tmp_path / "scan/rerun/result.json"
    changed = runner.read(result_path)
    changed["gates"]["tracking"] = False
    runner.write(result_path, changed)
    with pytest.raises(ValueError, match="scores did not reproduce"):
        runner.check_reuse_verification(receipt)



def test_frozen_path_certificate_rejects_inserted_native_collision():
    import numpy as np

    from conftest import FIXTURES, load_spec
    from scoop.planner.joint import StateChecker

    checker = StateChecker(load_spec(FIXTURES / "regression/I01"))
    q0 = checker.q0
    assert checker.valid(q0)
    baseline = np.stack([q0, q0])
    original = runner.check_reference_points(checker, baseline)
    assert original["passed"] and original["points_checked"] == 2

    rng = np.random.default_rng(20261120)
    samples = rng.uniform(checker.limits[:, 0], checker.limits[:, 1], size=(128, len(q0)))
    collision = None
    for sample in samples:
        before = checker.rejects.get("NATIVE_CONTACT", 0)
        if not checker.valid(sample) and checker.rejects.get("NATIVE_CONTACT", 0) == before + 1:
            collision = sample
            break
    assert collision is not None, "Control requires a real in-range native contact"
    modified = np.insert(baseline, 1, collision, axis=0)
    certificate = runner.check_reference_points(checker, modified)
    assert not certificate["passed"]
    assert certificate["points_checked"] == 3
    assert certificate["invalid_point_indices"] == [1]
    assert certificate["invalid_point_count"] == 1

