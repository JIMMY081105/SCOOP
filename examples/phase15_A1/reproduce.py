"""Rebuild A1 construction from verified saved inputs without method or model calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='A new directory')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[2]
    output=args.output.resolve();inputs=args.inputs.resolve()
    assert not output.exists(), 'Use a new directory'
    docs=repo/'docs/phase15'
    manifest=json.loads((docs/'inputs_manifest.json').read_text('utf-8'))
    for row in manifest['files']:
        source=inputs/row['path']
        assert source.is_file() and source.stat().st_size==row['size'] and digest(source)==row['sha256'], row['path']
    output.mkdir(parents=True)
    for row in manifest['files']:
        target=output/'inputs/upstream'/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(inputs/row['path'],target)
    for name in ['inputs_manifest.json','scene_static_audit.json','candidate_results.json','prereg_phase15.json']:
        shutil.copyfile(docs/name,output/name)
    active=output/'A1';active.mkdir()
    shutil.copyfile(docs/'A1/amendment_plan.json',active/'amendment_plan.json')
    env=dict(os.environ,SCOOP_PHASE15_ROOT=str(output),SCOOP_REPOSITORY=str(repo),
        SCOOP_DATA=str(active/'data'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def run(script,label):
        folder=output/'validation'/label;folder.mkdir(parents=True)
        with (folder/'execution.log').open('wb') as log:
            subprocess.run([sys.executable,'-X','utf8','-u','-B',str(script),'--output',str(folder)],
                cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    here=Path(__file__).parent
    run(here/'native_audit.py','native_audit')
    run(repo/'examples/phase15/helpers/prepare_settled.py','uniform_convergence')
    run(here/'a1_prepare_grasps.py','original_grasps')
    run(here/'a1_candidates.py','a1_candidates')
    actual=json.loads((active/'candidate_results.json').read_text('utf-8'))
    index=json.loads((docs/'A1/candidate_manifest.json').read_text('utf-8'))
    expected=[]
    for part in index['parts']:
        path=docs/'A1'/part['path'];assert digest(path)==part['sha256']
        expected.extend(json.loads(path.read_text('utf-8'))['candidates'])
    keys=['candidate_id','scene','run','carried','target','template','instruction','canonical','status','rejection_reasons']
    strip=lambda rows:[{key:row.get(key) for key in keys} for row in rows]
    assert strip(actual['candidates'])==strip(expected), 'Inspect raw witnesses: candidate dispositions differ'
    result=dict(status='REPRODUCED',generated=len(actual['candidates']),
        selected=sum(row['status']=='VALID_SELECTED' for row in actual['candidates']),
        scope='Fresh construction only; no holdout planner, native method or language request')
    (output/'reproduction_result.json').write_text(json.dumps(result,indent=2)+'\n','utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    main()
