"""Check that the reorganised source and imports preserve the frozen SCOOP modules."""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


BASELINE = "0b3fbbefe831b183bafc3d25664cd4baf5558ced"
REPO = Path(__file__).resolve().parents[1]
PACKAGES = ("scoop", "scoop_service", "llm_server")
VENDORED_IMPORTS = "third_party/gelato"

MODULE_MOVES = {
    "scoop._io": "scoop.core.io",
    "scoop.assets": "scoop.core.assets",
    "scoop.config": "scoop.core.config",
    "scoop.paths": "scoop.core.paths",
    "scoop.planner.fastcheck": "scoop.checking.cached",
    "scoop.planner.joint": "scoop.planners.rrt_connect",
    "scoop.planner.lattice": "scoop.planners.lattice",
    "scoop.planner.postprocess": "scoop.optimize.shortcut",
    "scoop.planner.postprocess2": "scoop.optimize.shortcut_cached",
    "scoop.planner.registry": "scoop.planners._standard",
    "scoop.planner.registry2": "scoop.planners._cached",
    "scoop.planner.timing": "scoop.optimize.timing",
    "scoop_service.server": "scoop.service.server",
}
PACKAGE_MOVES = {
    "scoop.baselines": "scoop.experimental.baselines",
    "scoop.eval": "scoop.evaluation",
    "scoop.hybrid": "scoop.experimental.hybrid",
    "scoop.scene": "scoop.tasks.scene",
    "scoop.sim": "scoop.execution",
}
SPLIT_SYMBOLS = {
    ("scoop.planner.joint", "StateChecker"): "scoop.checking.state",
    ("scoop.planner.fastcheck", "ClearanceProbe"): "scoop.checking.clearance",
    ("scoop.planner.fastcheck", "clearance_rule"): "scoop.checking.clearance",
    ("scoop.planner.postprocess", "path_metrics"): "scoop.optimize.metrics",
}
REGISTRY_EXPORTS = {
    ("scoop.planner.registry", "PLANNERS"): ("scoop.planners.registry", "ORIGINAL_PLANNERS"),
    ("scoop.planner.registry2", "PLANNERS"): ("scoop.planners.registry", "LEGACY_PLANNERS"),
    ("scoop.planner.registry2", "ORIGINAL_PLANNERS"): ("scoop.planners.registry", "ORIGINAL_PLANNERS"),
}
NEW_PACKAGES = ("scoop.core", "scoop.checking", "scoop.planners", "scoop.optimize",
                "scoop.service", "scoop.experimental", "scoop.planners.gcs")
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
SEMANTIC_SOURCE_BEFORE = ast.dump(ast.parse(
    'Path(__file__).parent.parent / "eval/semantic.py"', mode="eval"
).body)
SEMANTIC_SOURCE_AFTER = ast.dump(ast.parse(
    'Path(__file__).parents[2] / "evaluation/semantic.py"', mode="eval"
).body)


def canonical(module):
    if module in MODULE_MOVES:
        return MODULE_MOVES[module]
    for old, new in PACKAGE_MOVES.items():
        if module == old or module.startswith(old + "."):
            return new + module[len(old):]
    return module


def target_symbol(module, name):
    return REGISTRY_EXPORTS.get((module, name), (SPLIT_SYMBOLS.get((module, name), canonical(module)), name))


def module_name(path):
    parts = Path(path).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def module_path(root, module):
    path = root.joinpath(*module.split("."))
    file = path.with_suffix(".py")
    return file if file.is_file() else path / "__init__.py"


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def archived_sources(*paths):
    with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", BASELINE, *paths))) as archive:
        return {path: archive.read(path) for path in archive.namelist() if path.endswith(".py")}


def old_sources():
    return archived_sources(*PACKAGES)


def definitions(source):
    return {node.name: node for node in ast.parse(source).body if isinstance(node, FUNCTIONS)}


class CompareDefinitions(ast.NodeTransformer):
    """Remove non-executable text and recognise the exact relocated source path."""

    def __init__(self, semantic_source=None):
        self.semantic_source = semantic_source

    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None

    def visit_BinOp(self, node):
        if self.semantic_source and ast.dump(node) == self.semantic_source:
            return ast.Name(id="_relocated_semantic_source", ctx=ast.Load())
        return self.generic_visit(node)

    def definition(self, node):
        if ast.get_docstring(node, clean=False) is not None:
            node.body.pop(0)
        return self.generic_visit(node)

    visit_FunctionDef = definition
    visit_AsyncFunctionDef = definition
    visit_ClassDef = definition


def check_ast(sources, root=REPO, replacements=None):
    parsed = {}
    count = 0
    for path, source in sources.items():
        module = module_name(path)
        for name, old in definitions(source).items():
            destination, _ = target_symbol(module, name)
            if destination not in parsed:
                file = (replacements or {}).get(destination, module_path(root, destination))
                parsed[destination] = definitions(file.read_bytes())
            new = parsed[destination].get(name)
            if new is None:
                raise ValueError(f"Missing definition {destination}.{name} from {module}")
            is_height = (module, name) == ("scoop.scene.height", "classify")
            old_normalizer = CompareDefinitions(SEMANTIC_SOURCE_BEFORE if is_height else None)
            new_normalizer = CompareDefinitions(SEMANTIC_SOURCE_AFTER if is_height else None)
            if ast.dump(old_normalizer.visit(old)) != ast.dump(new_normalizer.visit(new)):
                raise ValueError(f"AST differs for {module}.{name} in {destination}")
            count += 1
    return count


def runtime_exports(module):
    exports = {}
    for name in dir(module):
        if not name.startswith("_"):
            value = getattr(module, name)
            exports[name] = value.__name__ if inspect.ismodule(value) else None
    return exports


def probe(root, request):
    # An editable install may otherwise resolve a deleted shim from the live tree.
    sys.path[:] = [str(root), *(entry for entry in sys.path if Path(entry).resolve() != REPO)]
    sys.meta_path[:] = [finder for finder in sys.meta_path
                        if not getattr(finder, "__module__", "").startswith("__editable___scoop_")]
    if request.get("patch_only"):
        check_joint_patch()
        return {"monkeypatch": "passed"}
    loaded = {}
    for name in request["modules"]:
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f"Import escaped the selected SCOOP tree: {name}")
        loaded[name] = module
    if "exports" not in request:
        return {name: runtime_exports(module) for name, module in loaded.items()}

    for package in NEW_PACKAGES:
        importlib.import_module(package)
    for name in request["module_aliases"]:
        if loaded[name] is not importlib.import_module(canonical(name)):
            raise ValueError(f"{name} does not identify the canonical module")
    count = 0
    for name, module in loaded.items():
        for symbol, old_module_object in request["exports"][name].items():
            if not hasattr(module, symbol):
                raise ValueError(f"Missing old name {name}.{symbol}")
            actual = getattr(module, symbol)
            if old_module_object:
                expected = importlib.import_module(old_module_object)
            else:
                target, target_name = target_symbol(name, symbol)
                expected = getattr(importlib.import_module(target), target_name)
            if actual is not expected:
                raise ValueError(f"{name}.{symbol} does not identify the canonical object")
            count += 1
    for destination in sorted({canonical(name) for name in loaded} | set(SPLIT_SYMBOLS.values())):
        importlib.import_module(destination)
    registry = importlib.import_module("scoop.planners.registry").PLANNERS
    for old, new in (("rrt-opt2", "rrt-opt-cached"), ("lazy-astar2", "lazy-astar-cached")):
        if registry[old] is not registry[new]:
            raise ValueError(f"Registry alias does not identify the same planner: {old}")
    return {"modules": len(loaded), "symbols": count}


def inspect_in_process(root, request):
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--probe", str(root)],
        input=json.dumps(request), stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
        check=False, cwd=root,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip())
    return json.loads(result.stdout)


def materialise(root, entries):
    for path, source in entries.items():
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source)


def current_snapshot(root, scratch):
    current = git("ls-files", "-z", "--", *PACKAGES, VENDORED_IMPORTS).decode().split("\0")
    files = {path: (root / path).read_bytes() for path in current
             if path.endswith((".py", ".json"))}
    materialise(scratch, files)


def check_imports(sources, root=REPO, *, negative=False):
    moves = [module_name(path) for path in sources if not path.endswith("/__init__.py")
             and module_name(path) != canonical(module_name(path))]
    request = {"modules": sorted(map(module_name, sources)), "module_aliases": sorted(moves)}
    with tempfile.TemporaryDirectory(prefix="scoop-old-imports-") as folder:
        scratch = Path(folder)
        materialise(scratch, sources)
        materialise(scratch, archived_sources(VENDORED_IMPORTS))
        request["exports"] = inspect_in_process(scratch, request)
    if not negative:
        return inspect_in_process(root, request)

    with tempfile.TemporaryDirectory(prefix="scoop-missing-shim-") as folder:
        scratch = Path(folder)
        current_snapshot(root, scratch)
        (scratch / "scoop/config.py").unlink()
        try:
            inspect_in_process(scratch, request)
        except ValueError as error:
            if "No module named 'scoop.config'" not in str(error):
                raise
            return
        raise ValueError("Old import check accepted a missing scoop.config shim")


def check_joint_patch():
    """Call the canonical planner after replacing search through the legacy module."""
    from unittest.mock import patch

    old = importlib.import_module("scoop.planner.joint")
    current = importlib.import_module("scoop.planners.rrt_connect")

    class ReplacementReached(Exception):
        pass

    class UnpatchedSearch(Exception):
        pass

    def replaced(*args):
        raise ReplacementReached

    def original(*args):
        raise UnpatchedSearch

    with tempfile.TemporaryDirectory(prefix="scoop-joint-patch-") as folder:
        output = Path(folder)
        (output / "spec.json").write_text("{}", encoding="utf-8")
        with patch.object(current, "search", original), patch.object(old, "search", replaced):
            try:
                current.plan(output, 0)
            except ReplacementReached:
                return
            except UnpatchedSearch as error:
                raise ValueError("Legacy monkeypatch did not reach canonical plan") from error
    raise ValueError("Canonical plan did not call the replaced search")


def check_copied_shim(root=REPO):
    """Prove the monkeypatch check fails for a forwarder that only copies names."""
    with tempfile.TemporaryDirectory(prefix="scoop-copied-shim-") as folder:
        scratch = Path(folder)
        current_snapshot(root, scratch)
        forwarding = scratch / "scoop/planner/joint.py"
        forwarding.write_text("from scoop.planners.rrt_connect import *\n", encoding="utf-8")
        try:
            inspect_in_process(scratch, {"patch_only": True})
        except ValueError as error:
            if "Legacy monkeypatch did not reach canonical plan" not in str(error):
                raise
            return
        raise ValueError("The monkeypatch check accepted a copied namespace")


def check_mutation(sources):
    target = "scoop.planners.rrt_connect"
    source = module_path(REPO, target).read_bytes()
    search = definitions(source)["search"]
    marker = next(node for node in ast.walk(search)
                  if isinstance(node, ast.Constant) and type(node.value) is int)
    lines = source.splitlines(keepends=True)
    line = lines[marker.lineno - 1]
    lines[marker.lineno - 1] = (line[:marker.col_offset] + str(marker.value + 1).encode()
                               + line[marker.end_col_offset:])
    with tempfile.TemporaryDirectory(prefix="scoop-mutated-planner-") as folder:
        file = Path(folder) / "rrt_connect.py"
        file.write_bytes(b"".join(lines))
        try:
            check_ast(sources, replacements={target: file})
        except ValueError as error:
            if "AST differs for scoop.planner.joint.search" not in str(error):
                raise
            return
        raise ValueError("AST check accepted a changed planner constant")


def migration_table(sources):
    rows = []
    for path in sorted(sources):
        old = module_name(path)
        primary = canonical(old)
        if old == primary:
            continue
        targets = [primary]
        targets.extend(
            f"{destination} ({name})" for (module, name), destination in SPLIT_SYMBOLS.items()
            if module == old
        )
        if old in {"scoop.planner.registry", "scoop.planner.registry2"}:
            targets.insert(0, "scoop.planners.registry (planner table)")
        rows.append(f"| {old} | {', '.join(targets)} |")
    return "\n".join([
        "# SCOOP import migration",
        "",
        "Generated by python -m tools.check_refactor --migration.",
        "",
        "The old paths still resolve. The two cached planner names in the new registry are "
        "rrt-opt-cached and lazy-astar-cached. The old names also resolve to those planners.",
        "",
        "| Previous module | Current module |",
        "| --- | --- |",
        *rows,
        "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migration", action="store_true", help="print the migration table")
    parser.add_argument("--negative-controls", action="store_true", help="also verify the failure controls")
    parser.add_argument("--probe", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe(args.probe, json.load(sys.stdin))))
        return
    sources = old_sources()
    if args.migration:
        print(migration_table(sources), end="")
        return
    report = {"definitions": check_ast(sources), **check_imports(sources)}
    check_joint_patch()
    if args.negative_controls:
        check_mutation(sources)
        check_imports(sources, negative=True)
        check_copied_shim()
        report["negative_controls"] = "passed"
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
