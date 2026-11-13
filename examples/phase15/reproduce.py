"""Reproduce the fixed-input native audit and all planner-free candidate rejections."""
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
    parser.add_argument('--inputs',type=Path,required=True,help='Existing sparse checkout at the recorded upstream commit')
    parser.add_argument('--output',type=Path,required=True,help='New output directory; existing data is never replaced')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[2]
    inputs=args.inputs.resolve();output=args.output.resolve()
    assert not output.exists(), 'Choose a new output directory'
    manifest=json.loads((repo/'docs/phase15/inputs_manifest.json').read_text('utf-8'))
    for record in manifest['files']:
        path=inputs/record['path']
        assert path.is_file() and path.stat().st_size==record['size'] and digest(path)==record['sha256'], record['path']
    output.mkdir(parents=True)
    # Copy only verified input files; no access to a live scene service.
    for record in manifest['files']:
        target=output/'inputs/upstream'/record['path'];target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(inputs/record['path'],target)
    for name in ['inputs_manifest.json','scene_static_audit.json']:
        shutil.copyfile(repo/'docs/phase15'/name,output/name)
    environment=dict(os.environ,SCOOP_PHASE15_ROOT=str(output),SCOOP_REPOSITORY=str(repo),
        SCOOP_DATA=str(output/'data'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    helpers=Path(__file__).with_name('helpers')
    def run(name,label):
        folder=output/'validation'/label;folder.mkdir(parents=True)
        with (folder/'execution.log').open('wb') as stream:
            subprocess.run([sys.executable,'-X','utf8','-u','-B',str(helpers/name),'--output',str(folder)],
                           cwd=repo,env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True)
    run('native_audit.py','native_audit')
    run('construct_candidates.py','fixed_2s')
    archive=output/'construction_attempts/fixed_2s';archive.mkdir(parents=True)
    for name in ['candidate_results.json','tasks_v8.json','reference_answers_v8.json']:
        (output/name).rename(archive/name)
    run('prepare_settled.py','uniform_convergence')
    run('construct_candidates.py','final_candidates')
    actual=json.loads((output/'candidate_results.json').read_text('utf-8'))
    expected=json.loads((repo/'docs/phase15/candidate_results.json').read_text('utf-8'))
    keys=['candidate_id','scene','run','carried','target','template','canonical','status','rejection_reasons']
    strip=lambda report:[{key:row[key] for key in keys} for row in report['candidates']]
    assert strip(actual)==strip(expected), 'Candidate dispositions changed; inspect raw witnesses'
    report=dict(status='REPRODUCED',generated=len(actual['candidates']),
                selected=sum(row['status']=='VALID_SELECTED' for row in actual['candidates']),
                output=str(output),scope='Input preparation and construction only; no holdout method/model calls')
    (output/'reproduction_result.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    print(json.dumps(report))


if __name__=='__main__':
    main()
