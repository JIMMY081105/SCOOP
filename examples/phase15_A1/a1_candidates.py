"""Replay the unchanged candidate order under the authorized A1 admission."""
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import os
import random
import sys

from control import CONTROL,read,resources,save,update
REPO=Path(os.environ['SCOOP_REPOSITORY']);sys.path.insert(0,str(REPO))
ACTIVE=CONTROL/'A1'


def native_measurements(scene):
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation
    from scoop.config import CONFIG
    from scoop.sim.contacts import allowed_contact
    from a1_admission import stability_checks

    folder=Path(scene['native_scene']);model=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));data=mujoco.MjData(model)
    with np.load(folder/'settled_state.npz') as state:
        data.qpos[:]=state['qpos'];data.qvel[:]=state['qvel'];data.ctrl[:]=state['ctrl']
    mujoco.mj_forward(model,data)
    ids=sorted(obj['id'] for obj in scene['objects']);bodies={ident:model.body(f'k_obj_{ident}_cleaned').id for ident in ids}
    reverse={value:key for key,value in bodies.items()}
    initial_positions={ident:data.xpos[body].copy() for ident,body in bodies.items()}
    initial_quats={ident:data.xquat[body].copy() for ident,body in bodies.items()}
    base=model.body('link0').id
    base_geoms=[g for g in range(model.ngeom) if int(model.geom_bodyid[g])==base and (model.geom_contype[g] or model.geom_conaffinity[g])]
    assert base_geoms
    distances={}
    for ident,body in bodies.items():
        geoms=[g for g in range(model.ngeom) if int(model.geom_bodyid[g])==body and (model.geom_contype[g] or model.geom_conaffinity[g])]
        assert geoms
        distances[str(ident)]=min(float(mujoco.mj_geomDistance(model,data,a,b,10,None)) for a in base_geoms for b in geoms)
    def contacts():
        rows=[]
        for contact in data.contact[:data.ncon]:
            a,b=int(contact.geom1),int(contact.geom2);ba,bb=[int(model.geom_bodyid[index]) for index in (a,b)]
            robot=bool(model.geom_group[a]==5 or model.geom_group[b]==5)
            object_pair=ba in reverse and bb in reverse and ba!=bb
            invalid_robot=robot and allowed_contact(model.body(ba).name,model.body(bb).name,model.geom(a).name,model.geom(b).name,-1,None) is None and contact.dist < -CONFIG.geometric_epsilon
            if object_pair or invalid_robot:
                rows.append(dict(body1=model.body(ba).name,body2=model.body(bb).name,
                    object_ids=sorted({reverse[body] for body in (ba,bb) if body in reverse}),
                    distance_m=float(contact.dist),object_pair=object_pair,invalid_robot=invalid_robot))
        return rows
    before=contacts()
    for _ in range(1000):mujoco.mj_step(model,data)
    after=contacts();all_contacts=before+after;measurements={}
    for ident,body in bodies.items():
        old=Rotation.from_quat(initial_quats[ident],scalar_first=True).as_matrix()[:,2]
        new=data.xmat[body].reshape(3,3)[:,2]
        relevant=[row for row in all_contacts if ident in row['object_ids']]
        measurements[str(ident)]=dict(translation_m=float(np.linalg.norm(data.xpos[body]-initial_positions[ident])),
            tilt_deg=float(np.degrees(np.arccos(np.clip(old@new,-1,1)))),
            object_penetration_m=max([max(0.,-row['distance_m']) for row in relevant if row['object_pair']]+[0.]),
            invalid_robot_contact=any(row['invalid_robot'] for row in relevant))
    global_robot=not any(row['invalid_robot'] for row in all_contacts)
    stable=all(all(stability_checks(value).values()) for value in measurements.values()) and global_robot
    return dict(scene_stable=stable,objects=measurements,no_invalid_robot_contacts=global_robot,
                base_distances_m=distances,before_contacts=before,after_contacts=after,
                original_thresholds=True,measurement_interval_s=2)


def main():
    from scoop._io import sha,write
    from scoop.language.extract import with_graph
    from scoop.paths import ROOT
    from scoop.scene.graph import Graph
    from scoop.tasks.build import build_task
    from a1_admission import admit,stability_checks,required_envelope_failures
    assert ROOT.resolve()==(ACTIVE/'data').resolve()
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    assert not (ACTIVE/'tasks_v8.json').exists()
    grasp_summary=read(ACTIVE/'grasp_search_summary.json')
    old_report=read(CONTROL/'candidate_results.json');old_index={row['candidate_id']:row for row in old_report['candidates']}
    protocol=dict(status='A1_PRECONSTRUCTION',recorded_utc=datetime.now(timezone.utc).isoformat(),
        A0_prereg_sha256=sha(CONTROL/'prereg_phase15.json'),A0_candidate_file_sha256=sha(CONTROL/'candidate_results.json'),
        amendment_plan_sha256=sha(ACTIVE/'amendment_plan.json'),grasp_summary_sha256=sha(ACTIVE/'grasp_search_summary.json'),
        original_search_sha256=sha(REPO/'scoop/tasks/grasps.py'),wrapper_sha256=sha(REPO/'scoop/tasks/fixed_grasp.py'),
        admission_code_sha256=sha(Path(__file__).with_name('a1_admission.py')),generator_sha256=sha(Path(__file__)),
        limits=[10,10,6],seed=20261113,planner_calls=0,language_calls=0,
        reference_policy='Every candidate canonical answer/instruction must exactly match the preserved A0 candidate row before construction',
        cache_policy='Reuse construction only for identical scene and complete canonical task; retain original witness and all candidate rows; selection remains first valid fixed order',
        early_envelope_rejection='Only a logical necessary condition of the same A1 guard: unstable-object inflated box overlapping an explicit role must fail whether the object becomes a corridor role or remains a nonrole. No endpoint choice or threshold changes.')
    save(args.output/'generation_policy.json',protocol)
    all_rows=[];tasks=[];answers={};summaries=[]
    for scene_index,scene in enumerate(read(CONTROL/'scene_audit.json')['scenes']):
        resource=resources();assert resource['ac_connected'] and resource['available_bytes']>=1610612736
        graph=Graph(CONTROL/f'inputs/upstream/scene_graph/{scene["scene"]}/{scene["run"]}',
            exported_path=CONTROL/f'inputs/upstream/reconst/{scene["scene"]}/{scene["run"]}/exported_objects.json')
        ids=sorted(node['id'] for node in graph.data['nodes']);folder=Path(scene['native_scene'])
        measurements=native_measurements(scene)
        previous=next(row for row in old_report['scenes'] if row['run']==scene['run'])
        assert measurements['scene_stable'] is previous['initial_stability']['passed']
        save(args.output/(scene['run']+'_native_measurements.json'),measurements)
        grasps={row['object_id']:row for row in grasp_summary['objects'] if row['run']==scene['run']}
        assert set(grasps)==set(ids)
        pool=[]
        for carried in ids:
            for target in ids:
                if carried==target:continue
                pool.extend((carried,target,label,None) for label in ('inherited','LOW','TILT','SLOW'))
                pool.extend((carried,target,'keepout',obstacle) for obstacle in ids if obstacle not in (carried,target))
        random.Random(20261113+scene_index).shuffle(pool)
        count=0;seen=set();cache={};rows=[]
        for index,(carried,target,label,obstacle) in enumerate(pool):
            ident=f'V8_S{scene_index+1}_C{index:04d}';old=old_index[ident]
            canonical=with_graph(dict(status='EXECUTE',carried=carried,destination=dict(relation='next to',target=target),
                regions=[] if obstacle is None else [dict(relation='above',target=obstacle)],
                SLOW=label=='SLOW',LOW=label=='LOW',TILT=label=='TILT'),graph)
            assert old['canonical']==canonical and (old['carried'],old['target'],old['template'])==(carried,target,label)
            keys=['candidate_id','scene','run','carried','target','template','instruction','canonical',
                  'fit_flagged_role_ids','input_quality_moved_role_ids','classification']
            row={key:copy.deepcopy(old[key]) for key in keys}
            row.update(amendment='A1',scene_stable=measurements['scene_stable'],reference_unchanged_from_A0=True)
            if count>=protocol['limits'][scene_index]:
                row.update(status='NOT_EVALUATED_AFTER_TARGET_COUNT',rejection_reasons=[]);rows.append(row);continue
            resource=resources();assert resource['ac_connected'] and resource['available_bytes']>=1610612736
            row['resources']=resource
            required={carried,target}|{region['target'] for region in canonical['regions']}
            required_checks={str(ident):stability_checks(measurements['objects'][str(ident)]) for ident in sorted(required)}
            necessary_failures=required_envelope_failures(canonical,graph.data['nodes'],measurements['objects'])
            checks=dict(grasp_available=grasps[carried]['status']=='CLEAN_GRASP',
                no_carried_object_base_contact=measurements['base_distances_m'][str(carried)]>0,
                no_invalid_initial_robot_contact=measurements['no_invalid_robot_contacts'],
                explicit_roles_stable=all(all(value.values()) for value in required_checks.values()),
                necessary_unstable_envelopes_avoid_explicit_roles=not necessary_failures)
            row.update(checks=checks,explicit_role_checks=required_checks,
                       necessary_envelope_rejections=necessary_failures,
                       shared_grasp_cache_sha256=grasps[carried]['cache_sha256'])
            key=json.dumps(canonical,sort_keys=True)
            if key in seen:
                row.update(status='REJECTED',rejection_reasons=['DUPLICATE_CANONICAL'])
            elif not all(checks.values()):
                row.update(status='REJECTED',rejection_reasons=[name for name,value in checks.items() if not value],
                    dependent_checks={name:dict(passed=None,status='NOT_RUN_DEPENDENCY_FAILED') for name in ['start_IK','goal_IK','endpoint_table_margin','explicit_keepout_activity','corridor_nonrole_admission']})
            else:
                construction=args.output/'construction'/ident
                if key in cache:
                    record,spec,origin=cache[key]
                    row['identical_canonical_construction_reuse']=origin
                else:
                    record,spec=build_task(ident,canonical,graph,folder)
                    construction.mkdir(parents=True);write(construction/'record.json',record)
                    if spec is not None:write(construction/'spec.json',spec)
                    origin=dict(record_relative=(construction/'record.json').relative_to(CONTROL).as_posix(),record_sha256=sha(construction/'record.json'))
                    cache[key]=(record,spec,origin)
                checks.update({name:bool(value) for name,value in record.get('checks',{}).items()})
                row.update(construction=origin,original_constructor_status=record['status'])
                guard=None
                if spec is not None:
                    guard=admit(canonical,graph.data['nodes'],measurements['objects'],spec['declared_start'],spec['goal'])
                    checks['A1_role_and_nonrole_admission']=guard['passed'];row['A1_admission']=guard
                else:
                    checks['A1_has_valid_endpoint']=False
                    row['corridor_nonrole_admission']=dict(status='NOT_RUN_DEPENDENCY_FAILED',passed=None)
                valid=spec is not None and record['status']=='FEASIBLE' and all(checks.values())
                row.update(status='VALID_SELECTED' if valid else 'REJECTED',
                    rejection_reasons=[] if valid else [name for name,value in checks.items() if not value])
                if guard is not None and not guard['passed']:row['rejection_reasons']+=guard['rejection_reasons']
                if valid:
                    seen.add(key);count+=1
                    target_folder=ACTIVE/'tasks'/ident;target_folder.mkdir(parents=True)
                    write(target_folder/'spec.json',spec)
                    roles=set(guard['role_ids']);objects={obj['id']:obj for obj in scene['objects']}
                    flagged=sorted(role for role in roles if objects[role]['fit'].get('poor') or objects[role]['fit'].get('ambiguous'))
                    moved=sorted(role for role in roles if any(item['id']==role and item['moved_over_1cm'] for item in scene['object_settlement']))
                    entry=dict(row,spec_relative=f'tasks/{ident}/spec.json',spec_sha256=sha(target_folder/'spec.json'),
                        native_scene_sha256=sha(folder/'scene.xml'),settled_state_sha256=sha(folder/'settled_state.npz'),
                        all_role_fit_flagged_ids=flagged,all_role_input_quality_moved_ids=moved,
                        shared_grasp_cache_relative=grasps[carried]['cache_relative'])
                    tasks.append(entry);answers[ident]=canonical
            rows.append(row)
            if index%25==0 or row['status']=='VALID_SELECTED':save(args.output/'candidate_results_partial.json',all_rows+rows)
            print(dict(candidate=ident,run=scene['run'],status=row['status'],selected_count=count,reasons=row['rejection_reasons']),flush=True)
        all_rows+=rows
        summaries.append(dict(run=scene['run'],scene=scene['scene'],scene_stable=measurements['scene_stable'],
            candidate_count=len(rows),maximum_requested=protocol['limits'][scene_index],selected=count,native_measurements=measurements))
    report=dict(status='COMPLETED_A1',generation_policy=protocol,scenes=summaries,candidates=all_rows,planner_calls=0,language_calls=0)
    save(ACTIVE/'candidate_results.json',report)
    save(ACTIVE/'tasks_v8.json',dict(amendment='A1',created_utc=datetime.now(timezone.utc).isoformat(),tasks=tasks,
        A0_prereg_sha256=sha(CONTROL/'prereg_phase15.json'),candidate_results_sha256=sha(ACTIVE/'candidate_results.json'),preregistration_status='NOT_YET_FROZEN'))
    save(ACTIVE/'reference_answers_v8.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),answers=answers,
        unchanged_A0_candidate_canonicals=True,written_before_any_language_extraction=True))
    update(message=f'A1 fixed-order construction completed: selected{len(tasks)}, per-scene{[row["selected"] for row in summaries]}, all candidates retained. All selected answers exactly match A0 candidate canonicals; original36 grasps shared, full-scene stability retained and A1 corridor/role/nonrole checks recorded. No planner/model calls, final A1 registration still required.',step='S2 A1: cohort constructed; regression, final freeze/push and method campaign pending')
    print(dict(status='COMPLETED_A1',selected=len(tasks),scenes=[row['selected'] for row in summaries]),flush=True)


if __name__=='__main__':main()
