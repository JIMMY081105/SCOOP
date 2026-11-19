"""Check the reporting contract and frozen-file verifier with corrupt inputs."""
import hashlib
from pathlib import Path
import sys
import time

import pytest

from tools.check_frozen_files import check
from tools.compare_planners import first_failed_gate, guard, run_one


def test_frozen_file_corruption_is_rejected(tmp_path):
    source = Path(__file__).parents[1] / "scoop/planner/joint.py"
    target = tmp_path / "scoop/planner/joint.py"
    target.parent.mkdir(parents=True)
    original = source.read_bytes()
    target.write_bytes(original)
    expected = {"scoop/planner/joint.py": hashlib.sha256(original).hexdigest()}
    assert check(tmp_path, expected) == []
    target.write_bytes(original + b"\n")
    assert check(tmp_path, expected) == ["scoop/planner/joint.py"]


def test_first_failure_reports_the_unchanged_physical_gate_order():
    row = dict(gates=dict(tracking=True, no_arm_contacts=False, positive_sampled_clearance=False), reached_B=False)
    assert first_failed_gate(row) == "no_arm_contacts"
    row["gates"]["tracking"] = False
    assert first_failed_gate(row) == "tracking"


def test_hard_timeout_terminates_an_owned_sleeping_child(tmp_path, monkeypatch):
    # Test the guard directly with a short deadline; real run_one rejects negative budgets.
    monkeypatch.setattr("tools.compare_planners.blocked", lambda root: None)
    start = time.monotonic()
    result = guard(dict(output=str(tmp_path), budget_s=-119.5), tmp_path,
                   [sys.executable, "-c", "import time; time.sleep(30)"])
    assert result["termination"] == "HARD_TIMEOUT"
    assert result["exit_code"] != 0
    assert time.monotonic()-start < 10


def test_development_cannot_run_a_test_task(tmp_path):
    with pytest.raises(ValueError, match="restricted to v5"):
        run_one(tmp_path, {"set": "v6"}, "lazy-astar", {}, "dev", "forbidden")


def test_test_budget_change_is_rejected_before_any_run(tmp_path):
    with pytest.raises(ValueError, match="575"):
        run_one(tmp_path, {"set": "v6"}, "lazy-astar", {"budget_s": 120}, "test", "forbidden")
