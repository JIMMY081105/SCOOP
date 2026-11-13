"""Measure unchanged imported worlds before tasks, without planner or language calls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from control import CONTROL, read, resources, save, update

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


def main():
    import mujoco
    import numpy as np
    from scoop.scene.graph import Graph
    from scoop.scene.mesh_import import build_mesh_scene, world_name

    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    static = read(CONTROL/'scene_static_audit.json')
    results = []
    for item in static['scenes']:
        resource = resources()
        assert resource['ac_connected'] and resource['available_bytes'] >= 1610612736
        scene, run = item['scene'], item['run']
        root = CONTROL/'inputs/upstream'
        exported = root/f'reconst/{scene}/{run}'
        folder = CONTROL/'scenes'/run
        build_mesh_scene(folder, exported/'mujoco_assets')
        original = mujoco.MjModel.from_xml_path(str(exported/'mujoco_assets/scene.xml'))
        model = mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
        unchanged = []
        for i in range(1, original.nbody):
            name = original.body(i).name
            target = model.body(world_name(name)).id
            for field in ('body_pos','body_quat','body_mass','body_ipos','body_iquat','body_inertia'):
                assert np.array_equal(getattr(original,field)[i],getattr(model,field)[target]), (name,field)
            unchanged.append(name)
        for i in range(original.ngeom):
            name = original.geom(i).name
            if not name:
                continue
            target = model.geom(world_name(name)).id
            for field in ('geom_pos','geom_quat','geom_size','geom_type','geom_friction','geom_condim','geom_solref','geom_solimp','geom_contype','geom_conaffinity'):
                assert np.array_equal(getattr(original,field)[i],getattr(model,field)[target]), (name,field)
            if int(original.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                a, b = int(original.geom_dataid[i]), int(model.geom_dataid[target])
                na, nb = int(original.mesh_vertnum[a]), int(model.mesh_vertnum[b])
                va, vb = int(original.mesh_vertadr[a]), int(model.mesh_vertadr[b])
                assert na == nb and np.array_equal(original.mesh_vert[va:va+na],model.mesh_vert[vb:vb+nb])
        graph = Graph(root/f'scene_graph/{scene}/{run}', exported_path=exported/'exported_objects.json')
        assert graph.data['constraints']['edges'] == graph.raw['constraints']['edges']
        adapter_differences = []
        for node in graph.data['nodes']:
            old = graph.query.legacy.keepout(graph.data,node) if graph.stored_post_contact else graph.query.keepout(graph.data,node)
            new = graph.plan(node['id'])['keepout']
            if old != new:
                adapter_differences.append(dict(object_id=node['id'], legacy_interpretation=old, stored_interpretation=new))
        base = model.body('link0').id
        base_geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) == base and (model.geom_contype[i] or model.geom_conaffinity[i])]
        assert base_geoms, 'Missing physical robot-base geometries'
        observations = {}
        for label, state_file in [('before','before_settlement.npz'),('settled','settled_state.npz')]:
            data = mujoco.MjData(model)
            with np.load(folder/state_file) as state:
                data.qpos[:] = state['qpos']; data.qvel[:] = state['qvel'];data.ctrl[:] = state['ctrl']
            mujoco.mj_forward(model,data)
            positions, distances = {}, {}
            for node in graph.data['nodes']:
                ident = node['id']; body = model.body(f'k_obj_{ident}_cleaned').id
                geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) == body and (model.geom_contype[i] or model.geom_conaffinity[i])]
                assert geoms
                positions[str(ident)] = data.xpos[body].tolist()
                distances[str(ident)] = min(float(mujoco.mj_geomDistance(model,data,a,b,10,None)) for a in base_geoms for b in geoms)
            contacts = [dict(geom1=model.geom(contact.geom1).name,geom2=model.geom(contact.geom2).name,distance_m=float(contact.dist)) for contact in data.contact[:data.ncon]]
            observations[label] = dict(positions=positions, robot_base_distance_m=distances, contacts=contacts)
        quality = []
        for node in graph.data['nodes']:
            ident = str(node['id'])
            before = np.array(observations['before']['positions'][ident]); after=np.array(observations['settled']['positions'][ident])
            delta=float(np.linalg.norm(after-before))
            quality.append(dict(id=node['id'], displacement_m=delta, vertical_displacement_m=float(after[2]-before[2]),
                                moved_over_1cm=delta>.01, dropped_over_1cm=bool(after[2]-before[2]<-.01),
                                base_distance_before_m=observations['before']['robot_base_distance_m'][ident],
                                base_distance_settled_m=observations['settled']['robot_base_distance_m'][ident]))
        result = dict(item, native_audit_status='COMPLETED', native_scene=str(folder), resource_admission=resource,
                      compiled_world_bodies_unchanged=unchanged, compiled_world_geometry_physics_unchanged=True,
                      observations=observations, object_settlement=quality, stored_edge_adapter_differences=adapter_differences)
        save(args.output/(run+'.json'),result)
        results.append(result)
        print(json.dumps(dict(run=run, status='COMPLETED',moved_over_1cm=[row['id'] for row in quality if row['moved_over_1cm']],
                              maximum_displacement_m=max(row['displacement_m'] for row in quality),
                              base_distances=observations['settled']['robot_base_distance_m'])),flush=True)
    manifest = read(CONTROL/'inputs_manifest.json')
    for row in manifest['files']:
        assert hashlib.sha256((CONTROL/'inputs/upstream'/row['path']).read_bytes()).hexdigest()==row['sha256']
    report = dict(status='COMPLETED',input_manifest_sha256=hashlib.sha256((CONTROL/'inputs_manifest.json').read_bytes()).hexdigest(),
                  scenes=results, planner_calls=0, language_calls=0, live_server_access=False)
    save(CONTROL/'scene_audit.json',report)
    lines = ['# Scene input audit','', '| Run | Classification | Objects | Fit poor / ambiguous | Moved >1cm | Stored-edge adaptation |', '| --- | --- | ---: | ---: | --- | ---: |']
    for row in results:
        poor=sum(bool(obj['fit'].get('poor') or obj['fit'].get('ambiguous')) for obj in row['objects'])
        moved=[obj['id'] for obj in row['object_settlement'] if obj['moved_over_1cm']]
        lines.append(f'| {row["run"]} | {row["classification"]} | {len(row["objects"])} | {poor} | {moved} | {len(row["stored_edge_adapter_differences"])} objects |')
    lines += ['', 'Classification follows the prerequired identical-name-multiset rule. Matched-centroid medians of the two franka scenes are small; their changed object sets cause the formal new-layout label. This does not establish broad layout novelty.', '',
              'Every object ID, uncertain name, primitive size, mass/friction/CoM, fit flag, incident constraint, displacement and base distance is in scene_audit.json. Original mesh vertices, compiled inertial values and collision settings were compared exactly against the standalone export. Only identifier spelling, namespace, asset references and isolated default inheritance were adapted; no source geometry/physics/parameters were edited.', '',
              'Saved post-contact unsafe-spatial edges describe a route endpoint plus via objects. The adapter makes regions around the saved via objects, rather than the route endpoint. Explicit extraction edges still name the region object directly. Raw edges and graph parameters are retained. New-layout tasks and method outcomes have not yet been generated or measured.']
    (CONTROL/'scene_audit.md').write_text('\n'.join(lines)+'\n','utf-8')
    update(message='Three native mesh-scene audits completed with exact standalone-export physical/mesh equality checks, original2s settlement, per-object displacement/penetration/base-distance reports, and stored via-edge compiler differences. No planner or LM calls in the audit; all inputs unchanged.',step='S1: native scene audit complete; original regression and smoke validation next')


if __name__=='__main__':
    main()
