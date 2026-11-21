"""Assemble a Panda and an exported local MuJoCo scene without changing upstream assets."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from scoop.core.io import sha, write
from scoop.core.assets import prepare_assets
from scoop.core.config import HOME
from scoop.core.paths import KOYO
from scoop.execution.scene import robot_indices


def copy_scene(source: str | Path, destination: str | Path) -> None:
    """Copy a scene while retaining the same resolved mesh directory."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    tree = ET.parse(source)
    compiler = tree.getroot().find("compiler")
    if compiler is not None and compiler.get("meshdir"):
        meshes = (source.parent / compiler.get("meshdir")).resolve()
        compiler.set(
            "meshdir", os.path.relpath(meshes, destination.parent).replace("\\", "/")
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="utf-8")


def build_scene(
    output: str | Path, *, exported_assets: str | Path | None = None
) -> Path:
    """Combine pinned Panda geometry with a caller-supplied exported mesh world."""
    output = Path(output).resolve()
    if (output / "scene.xml").exists():
        raise FileExistsError("Choose a new scene output directory")
    source = Path(
        exported_assets or KOYO / "object-registration/mujoco_assets"
    ).resolve()
    if not (source / "scene.xml").is_file():
        raise FileNotFoundError(
            "Exported mesh assets must include scene.xml and its meshes"
        )
    assets = prepare_assets()
    output.mkdir(parents=True, exist_ok=True)
    robot = ET.parse(assets / "panda/panda.xml").getroot()
    robot.set("model", "scoop_scene")
    compiler = robot.find("compiler")
    compiler.set("meshdir", os.path.relpath(assets, output).replace("\\", "/"))
    robot.find("option").attrib.update(timestep="0.002", gravity="0 0 -9.81")
    keyframes = robot.find("keyframe")
    if keyframes is not None:
        robot.remove(keyframes)
    for geometry in robot.findall(".//worldbody//geom"):
        geometry.set("group", "5")
    for item in robot.find("asset"):
        if item.get("file"):
            item.set("file", "panda/" + Path(item.get("file")).name)
    world = ET.parse(source / "scene.xml").getroot()
    world_compiler = world.find("compiler")
    mesh_directory = source / (
        world_compiler.get("meshdir", "meshes")
        if world_compiler is not None
        else "meshes"
    )
    for element in world.iter():
        for attribute in ("name", "mesh", "material", "texture"):
            if element.get(attribute):
                element.set(attribute, "k_" + element.get(attribute))
    for item in world.find("asset"):
        if item.get("file"):
            original = mesh_directory / item.get("file")
            if not original.is_file():
                raise FileNotFoundError(
                    "An exported scene mesh is missing: " + original.name
                )
            item.set("file", os.path.relpath(original, assets).replace("\\", "/"))
        robot.find("asset").append(copy.deepcopy(item))
    for item in world.find("worldbody"):
        robot.find("worldbody").append(copy.deepcopy(item))
    path = output / "scene.xml"
    ET.ElementTree(robot).write(path, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    qi = robot_indices(model)
    data.qpos[qi] = HOME
    data.ctrl[:7] = HOME
    data.ctrl[7] = 255
    for _ in range(1000):
        mujoco.mj_step(model, data)
    data.qpos[qi] = HOME
    data.qvel[:] = 0
    data.ctrl[:7] = HOME
    mujoco.mj_forward(model, data)
    np.savez_compressed(
        output / "settled_state.npz", qpos=data.qpos, qvel=data.qvel, ctrl=data.ctrl
    )
    table = model.geom("k_table").id
    write(
        output / "scene_report.json",
        dict(
            scene_sha256=sha(path),
            table_surface_z=float(model.geom_pos[table, 2] + model.geom_size[table, 2]),
            settlement_seconds=2.0,
            geometry_edited=False,
            source_scene_sha256=sha(source / "scene.xml"),
            mujoco_version=mujoco.__version__,
        ),
    )
    return output
