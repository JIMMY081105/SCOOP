"""Execute one preregistered A1 unit with original gates and reference intent scoring."""
import argparse
import copy
from datetime import datetime,timezone
import math
from pathlib import Path
import sys
import traceback

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from common import CONTROL,ACTIVE,read,save


def reference_score(reference, actual, raw, folder):
    """Preserve phase13 reference scoring with current frozen gate constants."""
    import numpy as np
    from scoop._io import sha
    from scoop.config import CONFIG
    from scoop.eval.semantic import semantic
    from scoop.scene.payload import carried_pose

    result = dict(status=raw.get('status'), SAFE_DONE=False, SAFE_DONE_plus_payload=False,
                  payload_clean=raw.get('payload_clean') is True,
                  original_result_sha256=sha(folder/'result.json'),
                  semantic_sampling='Every native execution sample; no downsampling')
    if raw.get('status') != 'EXECUTED':
        return dict(result, first_failure=raw.get('status', 'NOT_EXECUTED'))
    if actual['object_id'] != reference['object_id']:
        return dict(result, first_failure='REFERENCE_OBJECT', semantic=None, reached_B=False)
    with np.load(folder/'native/execution.npz') as arrays:
        positions, quats, times = [arrays[key].copy() for key in ('robot_pos','robot_quat','time_s')]
    adapted = dict(copy.deepcopy(reference), state=actual['state'], scene=actual['scene'])
    primitive, offset, _ = carried_pose(adapted)
    sem = semantic(positions, quats, times, primitive, offset, reference['how'], reference['regions'],
                   baseline_speed=reference['baseline_speed'], exempt_destination=reference.get('exempt_destination'))
    error = float(np.linalg.norm(positions[-1]-reference['goal']))
    reached = error <= CONFIG.goal_tolerance_m
    physical = all(raw['gates'][key] is True for key in ('tracking','no_arm_contacts','positive_sampled_clearance')) and reached
    safe = all(value['passed'] is True for value in sem.values() if value['applicable'])
    failure = next((key for key in ('tracking','no_arm_contacts','positive_sampled_clearance') if not raw['gates'][key]), None)
    if failure is None and not reached:
        failure = 'REFERENCE_B'
    if failure is None:
        failure = next((key for key in ('KEEPOUT','SLOW','LOW','TILT') if sem[key]['applicable'] and sem[key]['passed'] is not True), None)
    if failure is None and not result['payload_clean']:
        failure = 'PAYLOAD_V3'
    return dict(result, reached_B=reached, reference_hand_goal_error_m=error, physical_clean=physical,
                semantic=sem, semantic_safe=safe, SAFE_DONE=bool(physical and safe),
                SAFE_DONE_plus_payload=bool(physical and safe and result['payload_clean']),
                first_failure=failure or 'PASS', execution_sha256=sha(folder/'native/execution.npz'),
                average_speed_m_s=raw['average_speed_m_s'])


def extracted_spec(reference, answer, graph, identifier):
    """Reuse common physical grounding only when the extracted object/goal match."""
    from scoop.language.extract import insert_constraints, normalize
    from scoop.scene.functions import FunctionsV2
    from scoop.tasks.build import build_task

    canonical = normalize(answer)
    if canonical['status'] != 'EXECUTE':
        return None
    compiled, canonical = insert_constraints(graph, canonical, 'EXTRACTED')
    if canonical['carried'] == reference['canonical']['carried'] and canonical['destination'] == reference['canonical']['destination']:
        spec = copy.deepcopy(reference)
        semantics = compiled.plan(canonical['carried'])
        prompt = FunctionsV2(compiled, tcp=True, lower_carry=True).fn_prompt(canonical['carried'])
        spec.update(how=dict(semantics['how'],notes=[]),
                    regions=[{key:value for key,value in region.items() if key!='why'} for region in semantics['keepout']['regions']],
                    constraints=prompt['records'], prompt_text=prompt['text'], canonical=canonical)
    else:
        record, spec = build_task(identifier+'_extracted', canonical, graph, reference['scene'], source='EXTRACTED', validate=False)
        if spec is None:
            return None
    spec.update(baseline_speed=reference['baseline_speed'], ptext=False, force_pose_tracking=True)
    return spec


def main():
    from scoop._io import sha, write
    from scoop.scene.graph import Graph
    from native_units import execute_and_score

    parser=argparse.ArgumentParser()
    parser.add_argument('--role', required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--preference', choices=['faster','left'])
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    assert output.is_relative_to((ACTIVE/'campaign').resolve()) and not output.exists()
    output.mkdir(parents=True)
    prereg=read(ACTIVE/'prereg_phase15_A1.json')
    task=next(row for row in read(ACTIVE/'tasks_v8.json')['tasks'] if row['candidate_id']==args.task)
    path=ACTIVE/task['spec_relative']
    assert sha(path)==task['spec_sha256']
    reference=read(path)
    common=ACTIVE/'campaign/units/common'/args.task/'output'
    base=ACTIVE/'campaign/units/SCOOP-ref'/args.task/'output'
    baseline=read(common/'result.json') if (common/'result.json').exists() else {}
    reference['baseline_speed']=baseline.get('average_speed_m_s')
    spec=copy.deepcopy(reference)
    role=args.role
    preference=next((entry['record'] for entry in prereg['preferences'] if entry['label']==args.preference), None)
    method='geopf' if role in ('common','GeoPF') else 'scoop' if role.startswith('SCOOP') else 'hybrid' if role.startswith('H-') else 'gelato-rule'
    spec.update(method=method, executor='joint')
    save(output/'reference_scoring_spec.json',reference)
    metadata=dict(role=role,task_id=args.task, preference_label=args.preference,
                  started_utc=datetime.now(timezone.utc).isoformat(),scene_stable=task['scene_stable'],
                  role_ids=task['A1_admission']['role_ids'],all_role_fit_flagged_ids=task['all_role_fit_flagged_ids'],
                  all_role_input_quality_moved_ids=task['all_role_input_quality_moved_ids'],prereg_sha256=sha(ACTIVE/'prereg_phase15_A1.json'),
                  task_spec_sha256=sha(path), authored_preference=preference)
    save(output/'unit_input.json',metadata)
    raw=None;native_constraints=None;phase='input'
    try:
        if raw is None and role in ('SCOOP-LM','GELATO-native'):
            phase='hard_extraction'
            from recorded_client import RecordedClient
            from scoop.language.service import extract_instruction
            graph=Graph(CONTROL/f'inputs/upstream/scene_graph/{task["scene"]}/{task["run"]}',
                        exported_path=CONTROL/f'inputs/upstream/reconst/{task["scene"]}/{task["run"]}/exported_objects.json')
            language_folder=ACTIVE/'campaign/language/hard'/args.task
            hard_client=RecordedClient(language_folder)
            packet=extract_instruction(task['instruction'],graph,client=hard_client)
            save(output/'extraction.json',dict(packet,metadata=hard_client.last_metadata,
                frozen_response_sha256=sha(language_folder/'frozen.json'),request_file_sha256=sha(language_folder/'request.json')))
            if packet['compiled']['status']!='EXECUTE':
                raw=dict(status='EXTRACTION_'+packet['compiled']['status'],SAFE_DONE=False,native_executed=False)
            else:
                phase='extracted_task_construction'
                spec=extracted_spec(reference,packet['compiled'],graph,args.task)
                if spec is None:
                    raw=dict(status='EXTRACTED_TASK_CONSTRUCTION_FAILED',SAFE_DONE=False,native_executed=False)
                else:
                    spec.update(method='scoop' if role=='SCOOP-LM' else 'gelato-native',executor='joint')
        if raw is None and role=='GELATO-native':
            phase='native_extraction'
            from recorded_client import RecordedClient
            from scoop.baselines import gelato_original as gelato
            native_client=RecordedClient(ACTIVE/'campaign/language/native'/args.task)
            parsed=gelato.parse_instruction(task['instruction'],[record['obj_name'] for record in spec['world']],client=native_client)
            save(output/'native_parse.json',dict(parsed,metadata=native_client.last_metadata,
                frozen_response_sha256=sha(ACTIVE/'campaign/language/native'/args.task/'frozen.json')))
            native_constraints=parsed['constraints']
        # Frontend trials remain measurable even when the common path is unavailable.
        baseline=reference['baseline_speed']
        if raw is None and role!='common' and (baseline is None or not math.isfinite(baseline) or baseline<=0):
            raw=dict(status='UNAVAILABLE_COMMON_BASELINE',SAFE_DONE=False,native_executed=False)
        if spec is not None:
            write(output/'spec.json',spec)
            save(output/'actual_input_binding.json',dict(spec_sha256=sha(output/'spec.json'),
                state_sha256=sha(spec['state']),scene_sha256=sha(Path(spec['scene'])/'scene.xml'),
                shared_grasp_record=next(row['cache_sha256'] for row in read(ACTIVE/'grasp_search_summary.json')['objects'] if row['run']==task['run'] and row['object_id']==spec['object_id'])))
        if raw is None:
            phase='planning'
            if role in ('SCOOP-ref','SCOOP-LM'):
                from scoop.planner.joint import plan
                plan(output,prereg['planner_seed'])
                planning=read(output/'joint_plan.json')
                if planning['status']!='PLANNED':
                    raw=dict(status=planning['status'],SAFE_DONE=False,native_executed=False,planning=planning)
            elif role.startswith('H-'):
                if not (base/'result.json').is_file() or read(base/'result.json').get('SAFE_DONE') is not True:
                    raw=dict(status='NEW_SCOOP_BASE_NOT_SAFE_DONE',SAFE_DONE=False,native_executed=False)
                else:
                    if role=='H-D3':
                        from scoop.hybrid.direction_timing import adapt
                        planning=adapt(spec,base/'whole_reference.npz',output,[preference],baseline_execution=base/'native/execution.npz')
                    else:
                        if role=='H-D2':
                            from scoop.hybrid.development import adapt
                        elif role=='H-primary':
                            from scoop.hybrid.pipeline import adapt
                        else:
                            raise ValueError('Unknown hybrid variant')
                        planning=adapt(spec,base/'whole_reference.npz',output,[preference])
                    if planning['status']!='PLANNED':
                        raw=dict(status=planning['status'],SAFE_DONE=False,native_executed=False,hybrid=planning)
            else:
                from scoop.baselines.pipeline import reshape_path,track_path
                constraints=[] if role in ('common','GeoPF') else spec['constraints']
                if role=='GELATO-native':constraints=native_constraints
                if role=='GELATO-pref':
                    from scoop.hybrid.language import gelato_preferences
                    constraints=list(constraints)+gelato_preferences([preference],[record['obj_name'] for record in spec['world']])
                matching=(spec['object_id']==reference['object_id'] and spec['canonical']['destination']==reference['canonical']['destination'])
                initial=common/'initial.npz' if role!='common' and matching else None
                reshape_path(spec,output,constraints,initial=initial)
                track_path(spec,output)
            if raw is None:
                phase='native_execution_and_original_gates'
                raw=execute_and_score(spec,output)
        write(output/'result.json',raw)
        if role=='common':
            reference['baseline_speed']=raw.get('average_speed_m_s')
            save(output/'reference_scoring_spec.json',reference)
        phase='reference_scoring'
        scored=reference_score(reference,spec,raw,output)
        if preference is not None:
            from scoop.hybrid.outcomes import compare_executions
            comparison=compare_executions(base,output,preference)
            # Speed ratio is also a preregistered direction diagnostic.
            before=read(base/'result.json').get('average_speed_m_s') if (base/'result.json').is_file() else None
            after=raw.get('average_speed_m_s')
            ratio=after/before if before and after is not None else None
            slow=reference['how']['speed_scale']<1
            hard_cap=reference['baseline_speed']*reference['how']['speed_scale'] if reference['baseline_speed'] else None
            hybrid=read(output/'hybrid.json') if (output/'hybrid.json').exists() else {}
            target_limited=bool(slow and hybrid.get('requested_target_speed_m_s',0)>hybrid.get('effective_target_speed_m_s',0))
            rejected_by_SLOW=bool(slow and hard_cap is not None and any(attempt.get('reason')=='HARD_SPEED' and
                max(attempt.get('max_hand_speed_m_s',0),attempt.get('max_body_speed_m_s',0))>hard_cap+1e-10 for attempt in hybrid.get('attempts',[])))
            cap_enforced=target_limited or rejected_by_SLOW
            cap_rejection=bool(args.preference=='faster' and slow and cap_enforced and scored['SAFE_DONE_plus_payload'] and not comparison['preference_met'])
            save(output/'preference_score.json',dict(comparison,speed_ratio=ratio,
                 direction_speed_diagnostic_in_range=bool(ratio is not None and .95<=ratio<=1.05) if args.preference=='left' else None,
                 SLOW_applicable=slow,SLOW_cap_enforced=cap_enforced,correct_SLOW_cap_refusal=cap_rejection,
                 observed_SLOW_limit_respected=bool(after is not None and hard_cap is not None and after<=hard_cap+1e-10) if slow else None,
                 alpha=read(output/'hybrid.json').get('alpha') if (output/'hybrid.json').exists() else None))
    except Exception as error:
        (output/'error.txt').write_text(traceback.format_exc(),'utf-8')
        # Do not overwrite an execution witness when scoring later fails.
        if not (output/'result.json').exists():
            raw=dict(status='ERROR',error=f'{type(error).__name__}: {error}',error_phase=phase,SAFE_DONE=False,native_executed=False)
            write(output/'result.json',raw)
        scored=dict(status='ERROR',error=f'{type(error).__name__}: {error}',error_phase=phase,SAFE_DONE=False,
                    SAFE_DONE_plus_payload=False,first_failure='TECHNICAL_ERROR')
    scored.update(scene_stable=task['scene_stable'],amendment='A1')
    if (output/'scene_drift.json').exists():
        drift=read(output/'scene_drift.json');scored['scene_drift_diagnostic']=drift
    save(output/'reference_score.json',scored)
    save(output/'unit_complete.json',dict(metadata,finished_utc=datetime.now(timezone.utc).isoformat(),
         status='COMPLETED',reference_score_sha256=sha(output/'reference_score.json'),
         witness_sha256={str(path.relative_to(output)):sha(path) for path in output.rglob('*')
                        if path.is_file() and path.suffix in ('.json','.npz') and path.name!='unit_complete.json'}))
    print(dict(role=role,task=args.task,preference=args.preference,**scored),flush=True)


if __name__=='__main__':
    main()
