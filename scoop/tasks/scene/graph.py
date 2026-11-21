"""Load local Koyo scene graphs and apply rigid layout transforms with offline rules."""

from __future__ import annotations
from typing import Any
from pathlib import Path
import copy
import importlib
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from scoop.core.paths import GRAPH, KOYO
from scoop.core.io import read


def edge_key(e: Any) -> Any:
    """Edge key using the frozen runtime contract."""
    return tuple((e.get(k) for k in ("id", "kind", "from", "to", "label")))


class Graph:
    def node(self, node: Any) -> Any:
        """Node using the frozen runtime contract."""
        return next((n for n in self.data["nodes"] if n["id"] == int(node)))

    def __init__(
        self,
        directory: str | Path = GRAPH,
        *,
        upstream: str | Path = KOYO,
        exported_path: str | Path | None = None,
    ) -> None:
        """Load an explicit graph, pinned rule parameters and its own exports."""
        self.directory = Path(directory)
        self.upstream = Path(upstream)
        self.kind = "offline"
        if not (self.directory / "scene_graph.json").is_file():
            raise FileNotFoundError("A graph directory must contain scene_graph.json")
        sys.path.insert(0, str(self.upstream))
        self.query = importlib.import_module("query_scene_graph")
        constraints = importlib.import_module("scene_constraints")
        constraints.load_params(self.upstream / "scene_graph_params.py")
        self.compute = constraints.compute
        self.raw = read(self.directory / "scene_graph.json")
        words_path = self.directory / "words.json"
        self.words = (
            read(words_path)["nodes"]
            if words_path.is_file()
            else {
                str(n["id"]): {
                    "word": n.get("class", n.get("name", f"object_{n['id']}")),
                    "uncertain": False,
                }
                for n in self.raw["nodes"]
            }
        )
        exports = (
            Path(exported_path)
            if exported_path is not None
            else self.directory / "exported_objects.json"
        )
        if not exports.is_file():
            if self.directory.resolve() == GRAPH.resolve():
                exports = (
                    self.upstream / "object-registration" / "exported_objects.json"
                )
            else:
                raise FileNotFoundError(
                    "A new scene needs its own exported_objects.json"
                )
        self.exported_path = exports
        self.exported = read(exports)
        self.data = copy.deepcopy(self.raw)
        for node in self.data["nodes"]:
            node["word"] = self.words.get(str(node["id"]), {})
        self.data["constraints"] = copy.deepcopy(
            self.raw.get("constraints") or self.compute(self.data, self.words)
        )
        self.backend = "Pinned offline scene query and constraint rules"
        self.stored_post_contact = any(
            edge.get("phase") == "post-contact"
            for edge in self.data["constraints"].get("edges", [])
        )
        if self.stored_post_contact:
            from scoop.tasks.scene.stored import StoredQuery

            self.query = StoredQuery(self.query)
            self.backend = "Saved post-contact constraint edges; no rule recomputation"

    def edges(self, kind: Any = None) -> Any:
        """Edges using the frozen runtime contract."""
        return self.query.cons(self.data, kind)

    def find(self, words: Any, k: Any = 4) -> Any:
        """Find using the frozen runtime contract."""
        result = self.query.find(self.data, lambda _: None, words, k)
        result["source"] = "local_word_match"
        result["graph"] = self.kind
        for m in result["matches"]:
            m["uncertain"] = bool(self.node(m["id"])["word"].get("uncertain"))
        return result

    def plan(self, node: Any) -> Any:
        """Plan using the frozen runtime contract."""
        n = self.node(node)
        return dict(
            before=self.query.before(self.data, n),
            how=self.query.how(self.data, n),
            keepout=self.query.keepout(self.data, n),
        )

    def clone(self) -> Any:
        """Clone using the frozen runtime contract."""
        new = copy.copy(self)
        new.raw = copy.deepcopy(self.raw)
        new.data = copy.deepcopy(self.data)
        return new

    def apply_motion(self, node: Any, dT: Any) -> Any:
        """Apply motion using the frozen runtime contract."""
        T = np.asarray(dT, float)
        if (
            T.shape != (4, 4)
            or not np.allclose(T[3], [0, 0, 0, 1])
            or (not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-06))
            or (np.linalg.det(T[:3, :3]) < 0)
        ):
            raise ValueError("expected rigid transform")
        new = self.clone()
        n = new.node(node)
        R, t = (T[:3, :3], T[:3, 3])

        def transform(p: Any) -> Any:
            """Transform using the frozen runtime contract."""
            return (np.asarray(p) @ R.T + t).tolist()

        n["centroid"] = transform(n["centroid"])
        lo = np.array(n["bbox"]["min"])
        hi = np.array(n["bbox"]["max"])
        corners = np.array(np.meshgrid(*zip(lo, hi))).T.reshape(-1, 3) @ R.T + t
        n["bbox"] = {"min": corners.min(0).tolist(), "max": corners.max(0).tolist()}
        pr = n["primitive"]
        pr["position"] = transform(pr["position"])
        pr["orientation"] = (
            (
                Rotation.from_matrix(R)
                * Rotation.from_quat(pr["orientation"], scalar_first=True)
            )
            .as_quat(scalar_first=True)
            .tolist()
        )
        gm = pr.get("geometry", {})
        for key in ("corners", "endpoints", "apex", "base", "center"):
            if key in gm:
                gm[key] = transform(gm[key])
        if "R" in gm:
            gm["R"] = (R @ np.asarray(gm["R"])).tolist()
        if n.get("physics", {}).get("com_robot") is not None:
            n["physics"]["com_robot"] = transform(n["physics"]["com_robot"])
        if n.get("mesh", {}).get("T") is not None:
            n["mesh"]["T"] = (T @ np.asarray(n["mesh"]["T"])).tolist()
        n["pose"] = (T @ np.asarray(n.get("pose", np.eye(4)))).tolist()
        tol = self.raw.get("params", {}).get("tol", 0.02)
        margin = self.raw.get("params", {}).get("margin", 0.01)
        on = []
        for a in new.data["nodes"]:
            candidates = []
            a0 = np.array(a["bbox"]["min"])
            a1 = np.array(a["bbox"]["max"])
            for b in new.data["nodes"]:
                if a["id"] == b["id"]:
                    continue
                b0 = np.array(b["bbox"]["min"])
                b1 = np.array(b["bbox"]["max"])
                if (
                    abs(a0[2] - b1[2]) < tol
                    and b1[2] < a1[2]
                    and np.all(np.asarray(a["centroid"])[:2] >= b0[:2] - margin)
                    and np.all(np.asarray(a["centroid"])[:2] <= b1[:2] + margin)
                ):
                    candidates.append(b)
            b = (
                max(candidates, key=lambda x: x["bbox"]["max"][2])
                if candidates
                else None
            )
            a["parent"] = b["id"] if b else None
            if b:
                on.append(dict(child=a["id"], parent=b["id"], relation="on"))
        new.data["edges"] = on
        new.data["constraints"] = new.compute(new.data, new.words)
        old = {edge_key(e): e for e in self.edges()}
        after = {edge_key(e): e for e in new.edges()}
        delta = dict(
            removed=[old[k] for k in old.keys() - after.keys()],
            added=[after[k] for k in after.keys() - old.keys()],
            geometry_source="JSON bbox fallback; Gaussians unavailable; primitive geometry transformed rigidly",
        )
        return (new, delta)


def load(
    directory: str | Path = GRAPH,
    *,
    upstream: str | Path = KOYO,
    exported_path: str | Path | None = None,
) -> Graph:
    """Load an offline scene graph at the pinned rule implementation."""
    return Graph(directory, upstream=upstream, exported_path=exported_path)
