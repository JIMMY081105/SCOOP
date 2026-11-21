"""Contracts for the structural moves and both failure controls."""

import pytest

from tools import check_refactor


@pytest.fixture(scope="module")
def original_modules():
    return check_refactor.old_sources()


def test_moved_definitions_match_and_constant_change_is_detected(original_modules):
    assert check_refactor.check_ast(original_modules) > 0
    check_refactor.check_mutation(original_modules)


def test_legacy_imports_preserve_objects_and_missing_shim_is_detected(original_modules):
    report = check_refactor.check_imports(original_modules)
    assert report["modules"] == len(original_modules)
    assert report["symbols"] > 0
    check_refactor.check_imports(original_modules, negative=True)


def test_canonical_registry_preserves_legacy_lookup_names():
    from scoop.planner.registry import PLANNERS as original
    from scoop.planner.registry2 import PLANNERS as legacy
    from scoop.planners.registry import PLANNERS as canonical

    assert tuple(original) == ("rrt", "rrt-opt", "astar", "lazy-astar")
    assert tuple(legacy) == (*original, "rrt-opt2", "lazy-astar2")
    assert all(handler is canonical[name] for name, handler in legacy.items())
    assert canonical["rrt-opt-cached"] is canonical["rrt-opt2"]
    assert canonical["lazy-astar-cached"] is canonical["lazy-astar2"]



def test_legacy_monkeypatch_affects_canonical_plan_and_copied_shim_fails():
    check_refactor.check_joint_patch()
    check_refactor.check_copied_shim()
