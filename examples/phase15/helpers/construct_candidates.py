"""Construct a fixed, planner-free v8 cohort and retain every candidate disposition."""
import argparse
from datetime import datetime, timezone
import random
from pathlib import Path
import sys

from control import CONTROL, read, resources, save, update

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))


def main():
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation
    from scoop._io import sha,write
    from scoop.config import CONFIG
    from scoop.language.extract import with_graph
    from scoop.scene.graph import Graph
    from scoop.sim.reach import Reach
    from scoop.tasks.fixed_grasp import fixed_grasp
    from scoop.tasks.build import build_task
    from scoop.sim.contacts import allowed_contact

    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert not (CONTROL/'tasks_v8.json').exists()
    scenes=read(CONTROL/'scene_audit.json')['scenes']
    all_candidates=[];tasks=[];references={};scene_summaries=[]
    policy=dict(status='PRECONSTRUCTION_FROZEN',recorded_utc=datetime.now(timezone.utc).isoformat(),seed=20261113,
                order='All ordered distinct carried/target pairs crossed with inherited,LOW,TILT,SLOW plus each third-object explicit-above template; full list shuffled once per scene with seed+scene_index',
                first_valid_limit=[10,10,6],deduplicate='Canonical carried/destination/regions/how equality, no outcome information',
                inputs_manifest_sha256=sha(CONTROL/'inputs_manifest.json'),
                generic_grasp_rule_sha256=sha(REPO/'scoop/scene/top_grasp.py'),
                helper_sha256=sha(Path(__file__)),planner_calls=0,language_calls=0)
    save(args.output/'generation_policy.json',policy)
    for scene_index,audit in enumerate(scenes):
        run,scene=audit['run'],audit['scene']
        folder=Path(audit['native_scene'])
        graph=Graph(CONTROL/f'inputs/upstream/scene_graph/{scene}/{run}',
                    exported_path=CONTROL/f'inputs/upstream/reconst/{scene}/{run}/exported_objects.json')
        reach=Reach(folder)
        ids=sorted(node['id'] for node in graph.data['nodes'])
        words=graph.words
        model=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));data=mujoco.MjData(model)
        with np.load(folder/'settled_state.npz') as state:
            data.qpos[:]=state['qpos'];data.qvel[:]=state['qvel'];data.ctrl[:]=state['ctrl']
        mujoco.mj_forward(model,data)
        base_body=model.body('link0').id
        base_geoms=[i for i in range(model.ngeom) if int(model.geom_bodyid[i])==base_body and (model.geom_contype[i] or model.geom_conaffinity[i])]
        assert base_geoms
        base_distances={}
        for ident in ids:
            body=model.body(f'k_obj_{ident}_cleaned').id
            geoms=[i for i in range(model.ngeom) if int(model.geom_bodyid[i])==body and (model.geom_contype[i] or model.geom_conaffinity[i])]
            assert geoms
            base_distances[ident]=min(float(mujoco.mj_geomDistance(model,data,a,b,10,None)) for a in base_geoms for b in geoms)
        before={ident:data.xpos[model.body(f'k_obj_{ident}_cleaned').id].copy() for ident in ids}
        before_quats={ident:data.xquat[model.body(f'k_obj_{ident}_cleaned').id].copy() for ident in ids}
        def invalid_robot_contacts():
            result=[]
            for contact in data.contact[:data.ncon]:
                a,b=int(contact.geom1),int(contact.geom2)
                if not (model.geom_group[a]==5 or model.geom_group[b]==5):
                    continue
                first,second=[model.body(int(model.geom_bodyid[index])).name for index in (a,b)]
                if allowed_contact(first,second,model.geom(a).name,model.geom(b).name,-1,None) is None and contact.dist < -CONFIG.geometric_epsilon:
                    result.append(dict(a=model.geom(a).name,b=model.geom(b).name,distance_m=float(contact.dist)))
            return result
        before_invalid_robot=invalid_robot_contacts()
        object_bodies={model.body(f'k_obj_{ident}_cleaned').id for ident in ids}
        for _ in range(1000):
            mujoco.mj_step(model,data)
        displacement={str(ident):float(np.linalg.norm(data.xpos[model.body(f'k_obj_{ident}_cleaned').id]-before[ident])) for ident in ids}
        tilt={}
        for ident in ids:
            old_axis=Rotation.from_quat(before_quats[ident],scalar_first=True).as_matrix()[:,2]
            new_axis=data.xmat[model.body(f'k_obj_{ident}_cleaned').id].reshape(3,3)[:,2]
            tilt[str(ident)]=float(np.degrees(np.arccos(np.clip(old_axis@new_axis,-1.,1.))))
        disallowed_contacts=[dict(a=model.geom(contact.geom1).name,b=model.geom(contact.geom2).name,distance_m=float(contact.dist))
                             for contact in data.contact[:data.ncon]
                             if int(model.geom_bodyid[contact.geom1]) in object_bodies
                             and int(model.geom_bodyid[contact.geom2]) in object_bodies
                             and float(contact.dist)<-CONFIG.settlement_penetration_m]
        after_invalid_robot=invalid_robot_contacts()
        settled=bool(all(value<=CONFIG.settlement_translation_m for value in displacement.values())
                     and all(value<=CONFIG.settlement_tilt_deg for value in tilt.values())
                     and not disallowed_contacts and not before_invalid_robot and not after_invalid_robot)
        stability=dict(displacement_over_additional_2s_m=displacement,passed=settled,
                       unchanged_frozen_start_state=True,invalid_object_contacts=disallowed_contacts,
                       tilt_change_deg=tilt,invalid_robot_contacts_before=before_invalid_robot,
                       invalid_robot_contacts_after=after_invalid_robot,
                       allowed_support_contacts='Static table/floor support contacts retained; object-object tolerance is original1mm')
        save(args.output/(run+'_initial_stability.json'),stability)
        grasp_valid={};grasp_reasons={}
        for ident in ids:
            resource=resources();assert resource['ac_connected'] and resource['available_bytes']>=1610612736
            try:
                fixed_grasp(ident,graph,reach)
                grasp_valid[ident]=True
            except ValueError as error:
                grasp_valid[ident]=False;grasp_reasons[ident]=str(error)
        pool=[]
        for carried in ids:
            for target in ids:
                if carried==target:
                    continue
                for template in ('inherited','LOW','TILT','SLOW'):
                    pool.append((carried,target,template,None))
                for obstacle in ids:
                    if obstacle not in (carried,target):
                        pool.append((carried,target,'keepout',obstacle))
        random.Random(20261113+scene_index).shuffle(pool)
        limit=[10,10,6][scene_index]
        count=0;seen=set();candidate_rows=[]
        for index,(carried,target,template,obstacle) in enumerate(pool):
            ident=f'V8_S{scene_index+1}_C{index:04d}'
            canonical=dict(status='EXECUTE',carried=carried,destination=dict(relation='next to',target=target),
                           regions=[] if obstacle is None else [dict(relation='above',target=obstacle)],
                           SLOW=template=='SLOW',LOW=template=='LOW',TILT=template=='TILT')
            canonical=with_graph(canonical,graph)
            carried_name=words[str(carried)]['word'];target_name=words[str(target)]['word']
            instruction=f'Move the {carried_name} (object {carried}) next to the {target_name} (object {target})'
            suffix={'inherited':'','LOW':', keeping it low','TILT':', keeping it upright','SLOW':', slowly',
                    'keepout':f', without passing over the {words[str(obstacle)]["word"]} (object {obstacle})' if obstacle is not None else ''}[template]
            instruction+=suffix+'.'
            roles={carried,target}|{region['target'] for region in canonical['regions']}
            objects={obj['id']:obj for obj in audit['objects']}
            bad_fits=sorted(role for role in roles if objects[role]['fit'].get('poor') or objects[role]['fit'].get('ambiguous'))
            moved=sorted(role for role in roles if any(row['id']==role and row['moved_over_1cm'] for row in audit['object_settlement']))
            row=dict(candidate_id=ident,scene=scene,run=run,carried=carried,target=target,template=template,
                     instruction=instruction,canonical=canonical,fit_flagged_role_ids=bad_fits,
                     input_quality_moved_role_ids=moved,classification=audit['classification'])
            if count>=limit:
                row.update(status='NOT_EVALUATED_AFTER_TARGET_COUNT',rejection_reasons=[])
                candidate_rows.append(row);continue
            resource=resources();assert resource['ac_connected'] and resource['available_bytes']>=1610612736
            row['resources']=resource
            row['native_carried_base_distance_m']=base_distances[carried]
            checks=dict(initial_settled_and_no_invalid_collision=settled,
                        no_carried_object_base_contact=base_distances[carried]>0,
                        grasp_available=grasp_valid[carried])
            key=repr(canonical)
            if key in seen:
                row.update(status='REJECTED',checks=checks,rejection_reasons=['DUPLICATE_CANONICAL'])
            elif not all(checks.values()):
                row.update(status='REJECTED',checks=checks,rejection_reasons=[name for name,value in checks.items() if not value],
                           grasp_rejection=grasp_reasons.get(carried),dependent_start_goal_checks='NOT_RUN_AFTER_FAILED_PHYSICAL_OR_GRASP_PREREQUISITE',
                           dependent_checks={name:dict(passed=None,status='NOT_RUN_DEPENDENCY_FAILED') for name in ['start_IK','goal_IK','endpoint_table_and_margin','explicit_keepout_activity']})
            else:
                record,spec=build_task(ident,canonical,graph,folder)
                construction=args.output/'construction'/ident
                construction.mkdir(parents=True)
                write(construction/'record.json',record)
                if spec is not None:
                    write(construction/'spec.json',spec)
                checks.update({name:bool(value) for name,value in record.get('checks',{}).items()})
                valid=spec is not None and record['status']=='FEASIBLE' and all(checks.values())
                row.update(status='VALID_SELECTED' if valid else 'REJECTED',checks=checks,
                           rejection_reasons=[] if valid else [name for name,value in checks.items() if not value],
                           construction_relative=str((construction/'record.json').relative_to(CONTROL)),
                           construction_sha256=sha(construction/'record.json'))
                if valid:
                    seen.add(key);count+=1
                    task_folder=CONTROL/'tasks'/ident
                    task_folder.mkdir(parents=True)
                    write(task_folder/'spec.json',spec)
                    entry=dict(row,spec_relative=f'tasks/{ident}/spec.json',spec_sha256=sha(task_folder/'spec.json'),
                               native_scene_sha256=sha(folder/'scene.xml'),settled_state_sha256=sha(folder/'settled_state.npz'))
                    tasks.append(entry);references[ident]=canonical
            candidate_rows.append(row)
            if index%25==0 or row['status']=='VALID_SELECTED' or index==len(pool)-1:
                save(args.output/'candidate_results_partial.json',all_candidates+candidate_rows)
            print(dict(candidate=ident,run=run,status=row['status'],selected_count=count,reasons=row.get('rejection_reasons')),flush=True)
        all_candidates+=candidate_rows
        scene_summaries.append(dict(run=run,maximum_requested=limit,selected=count,candidate_count=len(pool),
                                    initial_stability=stability,grasp_availability=grasp_valid))
    report=dict(status='COMPLETED',generation_policy=policy,scenes=scene_summaries,candidates=all_candidates,
                planner_calls=0,language_calls=0)
    save(CONTROL/'candidate_results.json',report)
    save(CONTROL/'tasks_v8.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),seed=20261113,tasks=tasks,
                                    candidate_results_sha256=sha(CONTROL/'candidate_results.json'),preregistration_status='NOT_YET_FROZEN'))
    save(CONTROL/'reference_answers_v8.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),answers=references,
                                                written_before_any_language_extraction=True))
    update(message=f'Fixed-seed planner-free v8 candidate checks completed: selected{len(tasks)} tasks from{len(all_candidates)} generated candidates. Every selected task passed physical/base/grasp/IK/endpoint/activity checks. Failed prerequisites retain explicit dependent-check nonexecution, all rejections and unexamined remainder recorded. No rejection solely from fit/movement labels, no planner or model calls; preregistration still not frozen.',
           step='S2: candidate validity and reference answers recorded; final frozen preregistration required before methods')
    print(dict(status='COMPLETED',selected=len(tasks),scenes=[{key:row[key] for key in ['run','selected','candidate_count']} for row in scene_summaries]))


if __name__=='__main__':
    main()
