"""Freeze the unmodified original36-candidate grasp selection once per object."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import os
import sys

from control import CONTROL,read,resources,save,update
REPO=Path(os.environ['SCOOP_REPOSITORY']);sys.path.insert(0,str(REPO))
ACTIVE=CONTROL/'A1'


def main():
    from scoop._io import sha
    from scoop.paths import ROOT
    from scoop.scene.graph import Graph
    from scoop.sim.reach import Reach
    from scoop.tasks.fixed_grasp import fixed_grasp
    assert ROOT.resolve()==(ACTIVE/'data').resolve()
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    a0=read(CONTROL/'prereg_phase15.json')
    assert sha(REPO/'scoop/tasks/grasps.py')==a0['frozen_code_files']['scoop/tasks/grasps.py']
    protocol=dict(classification='A1_PREMETHOD_SHARED_GRASP_SELECTION',recorded_utc=datetime.now(timezone.utc).isoformat(),
        search_source_sha256=sha(REPO/'scoop/tasks/grasps.py'),wrapper_sha256=sha(REPO/'scoop/tasks/fixed_grasp.py'),
        archived_A0_single_rule_sha256=sha(REPO/'scoop/scene/top_grasp.py'),
        policy='Exact original36 candidates: depth0/5/10mm crossed with12 yaw angles; original guards and original selected ranking, no re-fit or outcome-based retry',
        role='One cached choice/object/frozen scene shared by every method; unavailable objects remain unavailable')
    save(args.output/'grasp_protocol.json',protocol)
    rows=[]
    for scene in read(CONTROL/'scene_audit.json')['scenes']:
        graph=Graph(CONTROL/f'inputs/upstream/scene_graph/{scene["scene"]}/{scene["run"]}',
                    exported_path=CONTROL/f'inputs/upstream/reconst/{scene["scene"]}/{scene["run"]}/exported_objects.json')
        folder=Path(scene['native_scene']);reach=Reach(folder)
        identity=sha(folder/'scene.xml')[:16]+sha(folder/'settled_state.npz')[:16]
        for obj in sorted(scene['objects'],key=lambda row:row['id']):
            resource=resources();assert resource['ac_connected'] and resource['available_bytes']>=1610612736
            started=datetime.now(timezone.utc).isoformat();error=None;selected=None
            try:selected=fixed_grasp(obj['id'],graph,reach)
            except ValueError as exc:error=str(exc)
            cache=ROOT/'grasps'/str(obj['id'])/identity/'grasp.json'
            result=read(cache) if cache.exists() else None
            if result is not None:
                assert len(result['candidates'])==36
                assert bool(selected is not None)==(result['status']=='CLEAN_GRASP')
            row=dict(run=scene['run'],scene=scene['scene'],object_id=obj['id'],name=obj['name'],resources=resource,
                started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),
                status='CLEAN_GRASP' if selected is not None else 'NO_CLEAN_GRASP',error=error,
                original_candidate_count=len(result['candidates']) if result else None,
                eligible_candidate_count=sum(candidate['eligible'] for candidate in result['candidates']) if result else None,
                selected=selected,cache_relative=cache.relative_to(ACTIVE).as_posix() if cache.exists() else None,
                cache_sha256=sha(cache) if cache.exists() else None)
            rows.append(row);save(args.output/'completed.json',rows)
            print({key:row[key] for key in ['run','object_id','status','eligible_candidate_count']},flush=True)
    save(ACTIVE/'grasp_search_summary.json',dict(protocol=protocol,objects=rows))
    update(message=f'A1 exact original36-candidate shared grasp search completed for{len(rows)}objects; clean{sum(row["status"]=="CLEAN_GRASP" for row in rows)}, all choices/rejections cached once. Original search source and guards unchanged, A0 single-candidate rule retained but unused. No v8 planner/model call.',step='S2 A1: shared original-policy grasps frozen; admission by task roles and final preregistration pending')


if __name__=='__main__':main()
