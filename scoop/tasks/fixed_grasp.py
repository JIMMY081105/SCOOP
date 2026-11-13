"""Transport registered grasps or run the original candidate search for a new object."""

from __future__ import annotations

import copy

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from scoop._io import read, sha
from scoop.paths import REPO, ROOT
from scoop.scene.functions import FunctionsV2
from scoop.sim.initialize import reach_down
from scoop.tasks.layouts import transform


def fixed_grasp(object_id: int, graph: object, reach: object) -> dict:
    """Preserve an object's registered relative grasp before considering new candidates."""
    registry = read(REPO / "scoop/resources/grasps.json")
    registered = registry.get(str(object_id))
    node = graph.node(object_id)
    word = graph.words[str(object_id)]["word"]
    same_object = (
        registered is not None
        and registered["word"] == word
        and registered["primitive_type"] == node["primitive"]["type"]
        and np.array_equal(
            np.asarray(registered["primitive_size"]),
            np.asarray(node["primitive"]["size"]),
        )
    )
    if not same_object:
        if getattr(graph, "stored_post_contact", False):
            from scoop.scene.top_grasp import generic_top_grasp

            return generic_top_grasp(object_id, graph, reach)
        from scoop.tasks.grasps import search_grasp

        functions = FunctionsV2(graph, tcp=True, lower_carry=True)
        destination = next(
            value["id"]
            for value in sorted(graph.data["nodes"], key=lambda item: item["id"])
            if value["id"] != object_id
        )
        position = functions.fn_place(object_id, destination)
        baseline = dict(
            grasp=position["grasp"],
            pregrasp=position["pregrasp"],
            source="primitive placement convention",
        )
        identity = (
            sha(reach.scene / "scene.xml")[:16]
            + sha(reach.scene / "settled_state.npz")[:16]
        )
        result = search_grasp(
            object_id,
            reach.scene,
            baseline,
            ROOT / "grasps" / str(object_id) / identity,
        )
        if result["status"] != "CLEAN_GRASP":
            raise ValueError(
                "No original-policy clean grasp candidate for object " + str(object_id)
            )
        return result["selected"]
    old = registered["selected"]
    old_transform = transform(
        registered["source_pose"]["position"], registered["source_pose"]["quaternion"]
    )
    body = reach.model.body(f"k_obj_{object_id}_cleaned").id
    reach.data.qpos[:] = reach.initial
    mujoco.mj_forward(reach.model, reach.data)
    new_transform = transform(reach.data.xpos[body], reach.data.xquat[body])
    change = new_transform @ np.linalg.inv(old_transform)
    rotation = Rotation.from_matrix(change[:3, :3])
    selected = copy.deepcopy(old)
    for key in ("grasp", "pregrasp"):
        selected[key] = (rotation.apply(old[key]) + change[:3, 3]).tolist()
    selected["quat"] = (
        (rotation * Rotation.from_quat(old["quat"], scalar_first=True))
        .as_quat(scalar_first=True)
        .tolist()
    )
    selected["grasp_reach"] = reach_down(
        reach, selected["grasp"], selected["quat"], object_id, reach.initial[reach.qi]
    )
    return selected
