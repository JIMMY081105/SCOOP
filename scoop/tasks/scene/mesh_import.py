"""Combine saved mesh worlds with the Panda while preserving physical defaults."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET


def world_name(name: str) -> str:
    """Normalize only object ID spelling and namespace imported identifiers."""
    return 'k_' + re.sub(r'obj_(\d+)_cleaned', lambda match: f'obj_{int(match[1])}_cleaned', name)


def append_world(robot: ET.Element, source: Path, assets: Path) -> dict:
    """Append unchanged world geometry with isolated defaults and exact mesh paths."""
    world = ET.parse(source / 'scene.xml').getroot()
    compiler = world.find('compiler')
    mesh_directory = source / (compiler.get('meshdir', 'meshes') if compiler is not None else 'meshes')
    robot_angle = robot.find('compiler').get('angle', 'degree')
    world_angle = compiler.get('angle', 'degree') if compiler is not None else 'degree'
    if world_angle != robot_angle:
        raise ValueError('Robot/world angle conventions differ')
    rename = {}
    for element in world.iter():
        for attribute in ('name', 'mesh', 'material', 'texture', 'class', 'childclass'):
            if element.get(attribute):
                original = element.get(attribute)
                rename[original] = world_name(original)
                element.set(attribute, world_name(original))
    defaults = world.find('default')
    if defaults is not None:
        defaults.set('class', 'k_saved_world')
        parent_default = robot.find('default')
        if parent_default is None:
            parent_default = ET.SubElement(robot, 'default')
        parent_default.append(copy.deepcopy(defaults))
    for item in world.find('asset'):
        if item.get('file'):
            original = mesh_directory / item.get('file')
            if not original.is_file():
                raise FileNotFoundError(original)
            item.set('file', os.path.relpath(original, assets).replace('\\', '/'))
        robot.find('asset').append(copy.deepcopy(item))
    for item in world.find('worldbody'):
        if defaults is not None:
            if item.tag == 'body' and not item.get('childclass'):
                item.set('childclass', 'k_saved_world')
            elif item.tag in ('geom', 'site', 'camera', 'light') and not item.get('class'):
                if item.tag in ('geom', 'site'):
                    item.set('class', 'k_saved_world')
        robot.find('worldbody').append(copy.deepcopy(item))
    return dict(name_mapping=rename, original_default_preserved=defaults is not None,
                geometry_edited=False, physics_edited=False)


def build_mesh_scene(output: str | Path, exported_assets: str | Path) -> Path:
    """Build and settle the saved world using only checksum-verified offline assets."""
    import mujoco
    import numpy as np
    from scoop.core.io import sha, write
    from scoop.core.assets import prepare_assets
    from scoop.core.config import HOME
    from scoop.execution.scene import robot_indices

    output, source = Path(output).resolve(), Path(exported_assets).resolve()
    if output.exists():
        raise FileExistsError('Use a new mesh-scene output directory')
    assets = prepare_assets(offline=True)
    output.mkdir(parents=True)
    robot = ET.parse(assets / 'panda/panda.xml').getroot()
    robot.set('model', 'scoop_saved_mesh_scene')
    robot.find('compiler').set('meshdir', os.path.relpath(assets, output).replace('\\', '/'))
    robot.find('option').attrib.update(timestep='0.002', gravity='0 0 -9.81')
    keyframes = robot.find('keyframe')
    if keyframes is not None:
        robot.remove(keyframes)
    for geom in robot.findall('.//worldbody//geom'):
        geom.set('group', '5')
    for item in robot.find('asset'):
        if item.get('file'):
            item.set('file', 'panda/' + Path(item.get('file')).name)
    adapter = append_world(robot, source, assets)
    scene = output / 'scene.xml'
    ET.ElementTree(robot).write(scene, encoding='utf-8')
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    qi = robot_indices(model)
    data.qpos[qi] = HOME
    data.ctrl[:7], data.ctrl[7] = HOME, 255
    mujoco.mj_forward(model, data)
    np.savez_compressed(output / 'before_settlement.npz', qpos=data.qpos, qvel=data.qvel, ctrl=data.ctrl)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    data.qpos[qi], data.qvel[:], data.ctrl[:7] = HOME, 0, HOME
    mujoco.mj_forward(model, data)
    np.savez_compressed(output / 'settled_state.npz', qpos=data.qpos, qvel=data.qvel, ctrl=data.ctrl)
    table = model.geom('k_table').id
    write(output / 'scene_report.json', dict(scene_sha256=sha(scene),
          table_surface_z=float(model.geom_pos[table, 2]+model.geom_size[table, 2]),
          source_scene_sha256=sha(source/'scene.xml'), settlement_seconds=2.0,
          mujoco_version=mujoco.__version__, **adapter))
    return output
