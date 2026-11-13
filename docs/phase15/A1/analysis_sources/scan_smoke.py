"""Complete only the previously construction-rejected S1 scan smoke under A1."""
import argparse,os,sys,traceback
from datetime import datetime,timezone
from pathlib import Path

R=Path(os.environ['SCOOP_REPOSITORY']);sys.path[:0]=[str(R/'examples/phase15_A1'),str(R)]
from common import CONTROL,ACTIVE,read,save
from control import resources


def main():
    import numpy as np
    from scoop.config import BASELINE_CONFIG
    from scoop._io import sha,write
    from scoop.scene.graph import Graph
    from scoop.sim.reach import Reach
    from scoop.tasks.fixed_grasp import fixed_grasp
    from scoop.tasks.base import spec_for
    from scoop.sim.initialize import initialize_task
    from scoop.planner.joint import plan
    from native_units import execute_and_score
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();args.output.mkdir(parents=True)
    audit=next(s for s in read(CONTROL/'scene_audit.json')['scenes'] if s['scene']=='scan_seed42')
    resource=resources();assert resource['ac_connected'] and resource['available_bytes']>=1610612736
    run=audit['run'];graph=Graph(CONTROL/f'inputs/upstream/scene_graph/scan_seed42/{run}',
        exported_path=CONTROL/f'inputs/upstream/reconst/scan_seed42/{run}/exported_objects.json')
    blank=graph.clone();blank.data['constraints']['edges']=[]
    scene=Path(audit['native_scene']);reach=Reach(scene);candidates=[];selected=None
    summary=read(ACTIVE/'grasp_search_summary.json')['objects']
    for node in sorted(graph.data['nodes'],key=lambda n:n['id']):
        ident=node['id'];cached=next(row for row in summary if row['run']==run and row['object_id']==ident)
        try:
            assert sha(ACTIVE/cached['cache_relative'])==cached['cache_sha256']
            grasp=fixed_grasp(ident,graph,reach)
            assert sha(ACTIVE/cached['cache_relative'])==cached['cache_sha256'], 'Shared grasp cache must remain unchanged'
            start=np.asarray(grasp['pregrasp']);goal=start+np.array([.03,0,0])
            task=dict(id='SMOKE_A1_SCAN_EXCLUDED_V8_'+run+'_'+str(ident),instruction_id='SMOKE_EXCLUDED_V8',
                object_id=ident,target_id=None,relation='adjacent_offset',grasp=grasp['grasp'],start=start.tolist(),goal=goal.tolist(),
                upright=False,tcp_geometry=True,lower_carry=False,keepout_ids=[],epoch='SMOKE_ONLY_NOT_V8',force_pose_tracking=True,reach_start={},reach_goal={})
            spec=spec_for(task,'scoop',.1,scene=scene,compiled_graph=blank)
            state,initialization=initialize_task(task,selected=grasp,source_state=spec['state'],scene=scene)
            with np.load(state) as z:qpos=z['qpos'].copy()
            checks=[reach.check(initialization[key],current_q=qpos[reach.qi],orientation=initialization['fixed_orientation'],
                qpos=qpos,object_id=ident,mode='carry') for key in ['actual_start','goal']]
            valid=all(check['passed'] for check in checks)
            candidates.append(dict(object_id=ident,status='VALID' if valid else 'IK_REJECTED',start_check=checks[0],goal_check=checks[1]))
            if not valid:continue
            spec.update(state=str(state),initialization=initialization,declared_start=initialization['actual_start'],
                goal=initialization['goal'],fixed_orientation=initialization['fixed_orientation'],baseline_speed=BASELINE_CONFIG.reference_speed_m_s,
                method='scoop',executor='joint',reach_start=checks[0],reach_goal=checks[1],semantic_stage=True)
            selected=(ident,spec);break
        except Exception as error:candidates.append(dict(object_id=ident,status='CONSTRUCTION_REJECTED',reason=f'{type(error).__name__}: {error}'))
    row=dict(run=run,amendment='A1',classification='S1_SCAN_SMOKE_ONLY_EXCLUDED_FROM_V8',resources=resource,candidates=candidates,
        started_utc=datetime.now(timezone.utc).isoformat(),live_model_calls=0,explicit_and_inherited_constraints=[],
        source_sha256=sha(Path(__file__)),origin='Original S1 fixed3cm+x rule and sorted-first-valid construction; only scan, no new franka run')
    if selected is None:row.update(status='NO_VALID_SMOKE_CONSTRUCTION',native_executed=False,SAFE_DONE=False)
    else:
        ident,spec=selected;row['object_id']=ident;write(args.output/'spec.json',spec)
        try:
            plan(args.output,20261113);planning=read(args.output/'joint_plan.json')
            row.update(execute_and_score(spec,args.output) if planning['status']=='PLANNED' else dict(status=planning['status'],SAFE_DONE=False,native_executed=False))
        except Exception as error:
            (args.output/'error.txt').write_text(traceback.format_exc(),'utf-8');row.update(status='ERROR',error=f'{type(error).__name__}: {error}',SAFE_DONE=False,native_executed=False)
    row['finished_utc']=datetime.now(timezone.utc).isoformat()
    row['witness_sha256']={p.relative_to(args.output).as_posix():sha(p) for p in args.output.rglob('*') if p.is_file() and p.suffix in ['.json','.npz']}
    save(args.output/'smoke_report.json',row)
    print({key:row.get(key) for key in ['classification','object_id','status','SAFE_DONE','SAFE_DONE_plus_payload','native_executed']})


if __name__=='__main__':main()
