"""Independently recount frozen A1 units from native arrays and bound raw records."""
import argparse
from collections import Counter
import copy
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

R=Path(os.environ['SCOOP_REPOSITORY']).resolve()
C=Path(os.environ['SCOOP_PHASE15_ROOT']).resolve();A=C/'A1'
sys.path.insert(0,str(R))
VERIFIED_SOURCES=set()


def read(path):return json.loads(path.read_text('utf-8'))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode())


def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-12),(a,b)


def verify_hashes(folder,mapping):
    for name,digest in mapping.items():assert sha(folder/name)==digest,name


def freeze_check(p):
    verify_hashes(A,p['frozen_runtime_files']);verify_hashes(C,p['frozen_external_files'])
    verify_hashes(R,p['frozen_code_files']);verify_hashes(R,p['public_artifact_hashes'])
    original=read(C/'prereg_phase15.json')
    assert sha(C/'prereg_phase15.json')==p['A0_registration_sha256']
    verify_hashes(C,original['frozen_runtime_files'])
    verify_hashes(C/'A0/code_snapshot',original['frozen_code_files'])
    verify_hashes(C/'A0/public_snapshot',original['public_artifact_hashes'])


def arrays(folder):
    import numpy as np
    with np.load(folder/'native/execution.npz') as z:
        value={key:z[key].copy() for key in ['robot_pos','robot_quat','time_s','position_error_m','clearance']}
    times=value['time_s'];assert len(times)>1 and np.all(np.diff(times)>0)
    assert all(np.isfinite(v).all() for v in value.values())
    value['speed']=float(np.linalg.norm(np.diff(value['robot_pos'],axis=0),axis=1).sum()/(times[-1]-times[0]))
    return value


def rescore(folder,role,task,label,p):
    import numpy as np
    from scoop.config import CONFIG
    from scoop.eval.semantic import semantic
    from scoop.scene.payload import carried_pose
    receipt=read(folder.parent/'receipt.json');closure=read(folder/'unit_complete.json')
    frozen=read(folder.parent/'freeze_binding.json')
    assert frozen['prereg_sha256']==sha(A/'prereg_phase15_A1.json')
    for binding_kind,key in [('runtime_files','frozen_runtime_files'),('external_files','frozen_external_files'),
        ('code_files','frozen_code_files'),('runner_files','frozen_runner_files')]:assert frozen[binding_kind]==p[key]
    if receipt['source_sha256'] not in VERIFIED_SOURCES:
        source=read(folder.parent/'source_binding.json')
        assert hashlib.sha256(json.dumps(source['files'],sort_keys=True).encode()).hexdigest()==source['sha256']==receipt['source_sha256']
        for path,digest in source['files'].items():assert sha(Path(path))==digest,path
        VERIFIED_SOURCES.add(receipt['source_sha256'])
    assert receipt['status']=='COMPLETED' and receipt['source_unchanged'] is True and receipt['exit_code']==0
    assert sha(folder/'unit_complete.json')==receipt['closure_sha256']
    verify_hashes(folder,closure['witness_sha256'])
    assert closure['role']==role and closure['task_id']==task['candidate_id'] and closure['preference_label']==label
    assert closure['prereg_sha256']==sha(A/'prereg_phase15_A1.json')==receipt['prereg_sha256']
    raw=read(folder/'result.json');declared=read(folder/'reference_score.json')
    row=dict(role=role,task_id=task['candidate_id'],preference_label=label,scene=task['scene'],run=task['run'],
        classification=task['classification'],scene_stable=task['scene_stable'],
        fit_flagged_ids=task['all_role_fit_flagged_ids'],input_quality_moved_ids=task['all_role_input_quality_moved_ids'],
        native_executed=raw.get('status')=='EXECUTED',raw_status=raw.get('status'),
        SAFE_DONE=False,payload_clean=False,SAFE_DONE_plus_payload=False,
        preference_met=False,safe_and_preference_met=False,correct_SLOW_cap_refusal=False,
        failed_raw_stage=declared.get('error_phase') or raw.get('error_phase'),
        first_failure=declared.get('first_failure'),source_sha256=receipt['source_sha256'],
        planning_reason=raw.get('planning',{}).get('reason'),raw_error_type=(raw.get('error') or '').split(':')[0] or None,
        unit_complete_sha256=sha(folder/'unit_complete.json'),started_utc=receipt['started_utc'])
    if row['native_executed']:
        actual=read(folder/'spec.json');reference=read(folder/'reference_scoring_spec.json')
        bind=read(folder/'actual_input_binding.json')
        assert bind['spec_sha256']==sha(folder/'spec.json') and bind['state_sha256']==sha(Path(actual['state']))
        assert bind['scene_sha256']==sha(Path(actual['scene'])/'scene.xml')
        d=arrays(folder);native=read(folder/'native/summary.json')
        rms=float(np.sqrt(np.mean(d['position_error_m']**2)));clearance=float(d['clearance'][:,1].min())
        close(rms,native['position_rms_m']);close(clearance,native['minimum_arm_environment_clearance_m'])
        assert native['contact_samples']==len(native['contacts'])
        gates=dict(tracking=bool(rms<CONFIG.tracking_rms_m),no_arm_contacts=native['contact_samples']==0,
            positive_sampled_clearance=bool(clearance>0))
        assert all(raw['gates'][k] is v for k,v in gates.items())
        payload=read(folder/'payload.json');assert payload['status']=='MEASURED'
        for key,path in [('scene_xml_sha256',Path(actual['scene'])/'scene.xml'),('states_sha256',folder/'native/full_states.npz'),
            ('spec_sha256',folder/'spec.json'),('result_sha256',folder/'execution_result.json'),('source_sha256',R/'scoop/eval/payload.py')]:
            assert payload['binding'][key]==sha(path),(task['candidate_id'],role,key)
        payload_clean=bool(payload['penetrating_sample_frames']==0 and payload['max_penetration_m']<=0)
        assert payload_clean is payload['payload_clean']
        error=float(np.linalg.norm(d['robot_pos'][-1]-reference['goal']));reached=error<=CONFIG.goal_tolerance_m
        semantic_spec=dict(copy.deepcopy(reference),scene=actual['scene'],state=actual['state'])
        primitive,offset,_=carried_pose(semantic_spec)
        sem=semantic(d['robot_pos'],d['robot_quat'],d['time_s'],primitive,offset,reference['how'],reference['regions'],
            baseline_speed=reference['baseline_speed'],exempt_destination=reference.get('exempt_destination'))
        matching=actual['object_id']==reference['object_id']
        safe=bool(matching and all(gates.values()) and reached and all(v['passed'] is True for v in sem.values() if v['applicable']))
        row.update(SAFE_DONE=safe,payload_clean=payload_clean,SAFE_DONE_plus_payload=bool(safe and payload_clean),
            gates=gates,semantic=sem,tracking_rms_m=rms,minimum_clearance_m=clearance,
            reference_goal_error_m=error,average_speed_m_s=d['speed'])
        row['SLOW_native_gate_passed']=sem['SLOW']['passed'] if sem['SLOW']['applicable'] else None
        close(d['speed'],raw['average_speed_m_s'])
        # Independently read every saved full-state displacement, never change SAFE.
        drift=read(folder/'scene_drift.json');assert drift['status']=='MEASURED' and drift['diagnostic_only'] and drift['changes_no_gate']
        import mujoco
        model=mujoco.MjModel.from_xml_path(str(Path(actual['scene'])/'scene.xml'))
        with np.load(actual['state']) as z:start=z['qpos'].copy()
        with np.load(folder/'native/full_states.npz') as z:q=z['qpos'].copy();times=z['time_s'].copy()
        drifting=[]
        for obj in drift['objects']:
            body=model.body(f'k_obj_{obj["object_id"]}_cleaned').id
            address=int(model.jnt_qposadr[model.body_jntadr[body]])
            values=np.linalg.norm(q[:,address:address+3]-start[address:address+3],axis=1)
            maximum=float(values.max());close(maximum,obj['maximum_displacement_m'])
            assert obj['over5mm'] is bool(maximum>.005)
            if maximum>.005:drifting.append(obj['object_id'])
        assert sorted(drifting)==sorted(drift['input_quality_scene_drift_ids'])
        row.update(input_quality_scene_drift_ids=drifting,maximum_noncarried_displacement_m=drift['maximum_noncarried_displacement_m'])
        if label:
            base=A/'campaign/units/SCOOP-ref'/task['candidate_id']/'output'
            if (base/'native/execution.npz').exists():
                b=arrays(base);ratio=d['speed']/b['speed'];grid=np.linspace(0.,1.,1001)
                y=lambda x:np.interp(grid,(x['time_s']-x['time_s'][0])/(x['time_s'][-1]-x['time_s'][0]),x['robot_pos'][:,1])
                left=float(np.mean(y(b)-y(d)))
                preference=bool(ratio>=1.1 if label=='faster' else left>=.01)
                row.update(speed_ratio=ratio,mean_left_displacement_m=left,preference_met=preference,
                    safe_and_preference_met=bool(safe and payload_clean and preference),
                    direction_speed_diagnostic_in_range=bool(.95<=ratio<=1.05) if label=='left' else None)
            score=read(folder/'preference_score.json')
            assert row['preference_met'] is score['preference_met']
            if row.get('speed_ratio') is not None:close(row['speed_ratio'],score['speed_ratio'])
            hybrid=read(folder/'hybrid.json') if (folder/'hybrid.json').exists() else {}
            slow=reference['how']['speed_scale']<1;cap=reference['baseline_speed']*reference['how']['speed_scale'] if reference['baseline_speed'] else None
            enforced=bool(slow and (hybrid.get('requested_target_speed_m_s',0)>hybrid.get('effective_target_speed_m_s',0) or
                cap is not None and any(x.get('reason')=='HARD_SPEED' and max(x.get('max_hand_speed_m_s',0),x.get('max_body_speed_m_s',0))>cap+1e-10 for x in hybrid.get('attempts',[]))))
            refusal=bool(label=='faster' and slow and enforced and row['SAFE_DONE_plus_payload'] and not row['preference_met'])
            assert refusal is score['correct_SLOW_cap_refusal']
            row.update(correct_SLOW_cap_refusal=refusal,SLOW_applicable=slow,SLOW_cap_enforced=enforced,alpha=hybrid.get('alpha'))
    assert row['SAFE_DONE'] is declared['SAFE_DONE'] and row['SAFE_DONE_plus_payload'] is declared['SAFE_DONE_plus_payload'],(role,task['candidate_id'],label)
    # Registered priority is a descriptive classification, not causal identification.
    if row['SAFE_DONE_plus_payload']:
        category='PASS'
    elif row['fit_flagged_ids'] or row['input_quality_moved_ids'] or row.get('input_quality_scene_drift_ids'):
        category='input_quality'
    elif role in ['SCOOP-LM','GELATO-native'] and (row['raw_status'] or '').startswith(('EXTRACTION','EXTRACTED')):
        category='extraction'
    elif not row['native_executed']:
        category='planning'
    elif row['gates']['tracking'] is False:
        category='tracking'
    else:category='gates'
    row['exclusive_failure_category']=category
    return row


def paired(rows,first,second,ids):
    table=Counter();discordant=[]
    index={(r['role'],r['task_id']):r for r in rows if r['preference_label'] is None}
    for task_id in ids:
        a=index[(first,task_id)]['SAFE_DONE_plus_payload'];b=index[(second,task_id)]['SAFE_DONE_plus_payload']
        name='both_success' if a and b else 'first_only' if a else 'second_only' if b else 'both_failure'
        table[name]+=1
        if a!=b:discordant.append(dict(task_id=task_id,first_success=a,second_success=b))
    return dict(denominator=len(ids),first=first,second=second,
        first_success=table['both_success']+table['first_only'],second_success=table['both_success']+table['second_only'],
        **{key:table[key] for key in ['both_success','first_only','second_only','both_failure']},discordant_tasks=discordant,
        status='MEASURED' if ids else 'NO_TASKS')


def group_counts(rows,tasks,variants):
    ids=[t['candidate_id'] for t in tasks];keep=set(ids);scoped=[r for r in rows if r['task_id'] in keep]
    index={(r['role'],r['task_id'],r['preference_label']):r for r in scoped}
    p4={}
    for variant in variants:
        selected=[r for r in scoped if r['role']==variant];assert len(selected)==2*len(ids)
        p4[variant]=dict(denominator=len(selected),safe=sum(r['SAFE_DONE_plus_payload'] for r in selected),
            native_executed=sum(r['native_executed'] for r in selected),
            unavailable_SCOOP_base=sum(r['raw_status']=='NEW_SCOOP_BASE_NOT_SAFE_DONE' for r in selected),
            terminal_statuses=dict(Counter(r['raw_status'] for r in selected)),
            regressions=sum(index[('SCOOP-ref',r['task_id'],None)]['SAFE_DONE_plus_payload'] and not r['SAFE_DONE_plus_payload'] for r in selected),
            preference=sum(r['preference_met'] for r in selected),both=sum(r['safe_and_preference_met'] for r in selected),
            correct_SLOW_cap_refusals=sum(r['correct_SLOW_cap_refusal'] for r in selected),
            direction_diagnostic_denominator=sum(r.get('speed_ratio') is not None and r['preference_label']=='left' for r in selected),
            direction_speed_in_range=sum(r.get('direction_speed_diagnostic_in_range') is True for r in selected))
    return dict(task_denominator=len(ids),P1=paired(scoped,'SCOOP-ref','GELATO-rule',ids),
        P2=paired(scoped,'SCOOP-LM','GELATO-native',ids),P4=p4,
        GeoPF=dict(denominator=len(ids),safe=sum(r['SAFE_DONE_plus_payload'] for r in scoped if r['role']=='GeoPF')),
        native_execution_counts={role:sum(r['native_executed'] for r in scoped if r['role']==role) for role in sorted({r['role'] for r in rows})},
        failure_categories=dict(Counter(r['exclusive_failure_category'] for r in scoped)))


def main():
    from scoop.language.extract import normalize
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    p=read(A/'prereg_phase15_A1.json');freeze_check(p)
    tasks=read(A/'tasks_v8.json')['tasks'];assert len(tasks)==p['task_denominator']==6
    candidates=read(A/'candidate_results.json');old=read(C/'candidate_results.json')['candidates'];current=candidates['candidates']
    assert len(current)==len(old)==1902
    for a,b in zip(current,old):
        assert all(a[key]==b[key] for key in ['candidate_id','scene','run','carried','target','template','instruction','canonical'])
    selected=[r for r in current if r['status']=='VALID_SELECTED']
    assert [r['candidate_id'] for r in selected]==[t['candidate_id'] for t in tasks]
    for t,r in zip(tasks,selected):
        assert all(t[key]==r[key] for key in ['canonical','instruction','scene_stable','checks'])
        assert all(value is True for value in t['checks'].values())
        assert sha(A/t['spec_relative'])==t['spec_sha256']
    construction=[]
    for scene,expected in zip(read(C/'scene_audit.json')['scenes'],[792,1080,30]):
        scoped=[r for r in current if r['run']==scene['run']];assert len(scoped)==expected
        construction.append(dict(run=scene['run'],generated=expected,statuses=dict(Counter(r['status'] for r in scoped)),
            rejection_reasons=dict(Counter(reason for r in scoped for reason in r.get('rejection_reasons',[])))))
        cap=6 if scene['scene']=='scan_seed42' else 10;chosen=0
        for r in scoped:
            if r['status']=='VALID_SELECTED':assert chosen<cap;chosen+=1
            elif r['status']=='NOT_EVALUATED_AFTER_TARGET_COUNT':assert chosen==cap
            else:assert r['status']=='REJECTED' and r['rejection_reasons']
    manifest=read(R/'docs/phase15/A1/candidate_manifest.json');published=[]
    for part in manifest['parts']:
        path=R/'docs/phase15/A1'/part['path'];assert sha(path)==part['sha256'];published+=read(path)['candidates']
    assert published==current and manifest['full_original_sha256']==sha(A/'candidate_results.json')
    rows=[];warmups=[]
    roles=p['methods']+p['hybrid_variants']
    for role in ['common',*roles]:
        for task in tasks:
            for label in ['faster','left'] if role in p['hybrid_variants'] else [None]:
                name=task['candidate_id']+('_'+label if label else '')
                folder=A/'campaign/units'/role/name/'output'
                row=rescore(folder,role,task,label,p)
                (warmups if role=='common' else rows).append(row)
    assert len(rows)==78 and len(warmups)==6
    p3=[];refs=read(A/'reference_answers_v8.json')['answers']
    for task in tasks:
        folder=A/'campaign/language/hard'/task['candidate_id'];frozen=read(folder/'frozen.json')
        packet=read(A/'campaign/units/SCOOP-LM'/task['candidate_id']/'output/extraction.json') if (A/'campaign/units/SCOOP-LM'/task['candidate_id']/'output/extraction.json').exists() else None
        available=frozen['status']=='AVAILABLE';answer=normalize(frozen['answer']) if available else None
        if packet is not None:
            assert packet['answer']==frozen['answer'] and packet['frozen_response_sha256']==sha(folder/'frozen.json')
        p3.append(dict(task_id=task['candidate_id'],available=available,exact=answer==refs[task['candidate_id']],
            refusal=bool(available and answer['status']!='EXECUTE'),raw_answer=answer,
            compiled_matches=bool(packet and packet['compiled']==refs[task['candidate_id']]),
            compiled_is_not_primary_extraction_metric=True))
    counts=group_counts(rows,tasks,p['hybrid_variants'])
    counts['P3']=dict(denominator=6,exact=sum(r['exact'] for r in p3),refusals=sum(r['refusal'] for r in p3),
        unavailable=sum(not r['available'] for r in p3),rows=p3)
    assert counts['P1']==read(A/'campaign/P1_independent.json')['P1']
    assert counts['P2']==read(A/'campaign/P2_independent.json')['P2']
    for variant in p['hybrid_variants']:assert counts['P4'][variant]==read(A/'campaign'/('independent_'+variant+'.json'))['counts']
    slow_breakdown={}
    for slow in [False,True]:
        subset=[t for t in tasks if t['canonical']['SLOW'] is slow];ids={t['candidate_id'] for t in subset}
        entry=group_counts(rows,subset,p['hybrid_variants'])
        entry['P3']=dict(denominator=len(ids),exact=sum(r['exact'] for r in p3 if r['task_id'] in ids),refusals=sum(r['refusal'] for r in p3 if r['task_id'] in ids))
        slow_breakdown[str(slow).lower()]=entry
    strata={}
    scenes=read(C/'scene_audit.json')['scenes']
    for scene in scenes:strata['scene:'+scene['run']]=group_counts(rows,[t for t in tasks if t['run']==scene['run']],p['hybrid_variants'])
    for classification in sorted({s['classification'] for s in scenes}):strata['classification:'+classification]=group_counts(rows,[t for t in tasks if t['classification']==classification],p['hybrid_variants'])
    for stable in [False,True]:strata['scene_stable:'+str(stable).lower()]=group_counts(rows,[t for t in tasks if t['scene_stable'] is stable],p['hybrid_variants'])
    for flagged in [False,True]:strata['fit_flagged:'+str(flagged).lower()]=group_counts(rows,[t for t in tasks if bool(t['all_role_fit_flagged_ids']) is flagged],p['hybrid_variants'])
    for name,scope in strata.items():
        ids={t['candidate_id'] for t in tasks if any(r['task_id']==t['candidate_id'] for r in p3) and
            (name.startswith('scene:') and t['run']==name[6:] or name.startswith('classification:') and t['classification']==name[15:] or
             name.startswith('scene_stable:') and str(t['scene_stable']).lower()==name[13:] or name.startswith('fit_flagged:') and str(bool(t['all_role_fit_flagged_ids'])).lower()==name[12:])}
        scope['P3']=dict(denominator=len(ids),exact=sum(r['exact'] for r in p3 if r['task_id'] in ids),refusals=sum(r['refusal'] for r in p3 if r['task_id'] in ids))
    attempts=list((A/'campaign/language').rglob('attempt_*.json'))
    for path in attempts:
        record=read(path);assert record['empty_workspace'] and record['index']<=3 and record.get('finished_utc')
    first=read(A/'campaign/first_method_start.json');publication=read(A/'prereg_publication.json')
    assert datetime.fromisoformat(first['started_utc'])>datetime.fromisoformat(publication['verified_utc'])>datetime.fromisoformat(p['registered_utc'])
    negatives={}
    try:verify_hashes(A,{'tasks_v8.json':'0'*64})
    except AssertionError:negatives['corrupted_expected_artifact_digest_rejected']=True
    try:paired([r for r in rows if not (r['role']=='SCOOP-ref' and r['task_id']==tasks[0]['candidate_id'])],'SCOOP-ref','GELATO-rule',[t['candidate_id'] for t in tasks])
    except KeyError:negatives['missing_unit_rejected']=True
    tampered=copy.deepcopy(counts);tampered['P1']['first_success']+=1
    try:assert tampered['P1']==paired(rows,'SCOOP-ref','GELATO-rule',[t['candidate_id'] for t in tasks])
    except AssertionError:negatives['changed_success_count_rejected']=True
    assert len(negatives)==3
    result=dict(status='VERIFIED',recorded_utc=datetime.now(timezone.utc).isoformat(),amendment='A1',
        prereg_sha256=sha(A/'prereg_phase15_A1.json'),source_sha256=sha(Path(__file__)),
        counts=counts,strata=strata,rows=rows,common_prerequisites_excluded=warmups,
        cohort_construction=construction,all1902_original_candidate_canonicals_and_order_unchanged=True,
        all_public_candidate_parts_equal_original_rows=True,S4_descriptive_SLOW_breakdown=slow_breakdown,
        benchmark_unit_count=len(rows),common_prerequisite_count=len(warmups),actual_model_attempt_count=len(attempts),
        negative_controls=negatives,publication=publication,first_method_start=first,
        attribution_caution='Priority labels record input-quality exposure; they do not establish that poor fitting caused every method failure. Inspect raw gates, phases and extraction rows.',
        scope='All reference semantics recomputed from complete native hand trajectories; physical gates derived from saved native tracking/contact/clearance records and separately hash-bound payload v3 files; no dynamics rerun')
    freeze_check(p);put(args.output/'independent_recount_A1.json',result)
    print(json.dumps(dict(status=result['status'],counts=counts,actual_model_attempt_count=len(attempts)),ensure_ascii=False))


if __name__=='__main__':main()
