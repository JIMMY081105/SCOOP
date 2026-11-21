"""Preserve measured base average speed for direction-only shape adaptations."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from scoop.core.io import read, sha, write
from scoop.core.config import CONFIG, HYBRID_CONFIG
from scoop.experimental.hybrid.development import check_reference, densify, load_reference, propose, retime_path
from scoop.planners.rrt_connect import StateChecker


def average_execution_speed(path: str | Path) -> float:
    """Measure hand path length over the complete saved native execution clock."""
    with np.load(path) as arrays:
        positions, times = arrays['robot_pos'].copy(), arrays['time_s'].copy()
    if (len(times) < 2 or positions.shape != (len(times), 3) or not np.isfinite(positions).all()
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError('A complete finite native baseline execution is required')
    speed = float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()/(times[-1]-times[0]))
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError('Measured baseline average hand speed must be positive')
    return speed


def preserve_average_clock(reference: dict[str, np.ndarray], speed: float, *, slow_applicable: bool = False) -> tuple[dict, dict]:
    """Normalize a SCOOP clock to measured base average, then reapply original bounds."""
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError('A finite positive baseline average speed is required')
    result = {key:value.copy() for key,value in reference.items()}
    length = float(np.linalg.norm(np.diff(result['robot_pos'],axis=0),axis=1).sum())
    duration = float(result['time_s'][-1]-result['time_s'][0])
    if duration <= 0:
        raise ValueError('SCOOP reference duration must be positive')
    scale = length/(speed*duration)
    original_dt = np.diff(result['time_s'])
    lower = np.maximum(CONFIG.minimum_segment_s,
                       np.max(np.abs(np.diff(result['q'],axis=0)),axis=1)/CONFIG.joint_speed_rad_s)
    if slow_applicable:
        lower = np.maximum(lower,original_dt)
    desired_dt = original_dt*scale
    final_dt = np.maximum(desired_dt,lower)
    result['time_s'] = np.r_[0.,np.cumsum(final_dt)]
    result['timestamps'] = result['time_s'].copy()
    return result, dict(target_average_hand_speed_m_s=speed,hand_path_length_m=length,
                        original_scoop_duration_s=duration,requested_clock_scale=scale,
                        original_floor_joint_and_SLOW_lower_bounds_preserved=True,
                        bound_limited_segments=int(np.count_nonzero(lower>desired_dt)),
                        final_duration_s=float(result['time_s'][-1]),
                        planned_average_hand_speed_m_s=length/float(result['time_s'][-1]))


def adapt(spec: dict, base_reference: str | Path, output: str | Path,
          preferences: list[dict], *, baseline_execution: str | Path) -> dict:
    """Use unchanged D2 geometry/checks, with an average-speed cap for direction/distance."""
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    base = load_reference(base_reference)
    state = StateChecker(spec)
    base_check, _ = check_reference(spec,base,checker=state)
    directional = bool(preferences) and all(record['kind'] in ('direction','distance') for record in preferences)
    target_average = average_execution_speed(baseline_execution) if directional else None
    metadata = dict(experimental=True,variant='H-D3',preferences=preferences,
                    base_reference_sha256=sha(base_reference),base_check=base_check,
                    alpha=None,attempts=[],proposal_error=None,direction_average_preserved=directional)
    if directional:
        metadata.update(baseline_execution_sha256=sha(baseline_execution),
                        measured_base_average_hand_speed_m_s=target_average)
    if not base_check['passed']:
        metadata.update(status='BASE_PATH_UNSAFE')
        write(output/'hybrid.json',metadata)
        return metadata
    candidate,ratio=None,1.0
    if preferences:
        try:
            candidate=propose(spec,base,preferences,output,state)
        except Exception as error:
            metadata['proposal_error']=f'{type(error).__name__}: {error}'
        if (output/'development_speed_request.json').is_file():
            ratio=read(output/'development_speed_request.json')['ratio']
    configured_base=float(spec['baseline_speed']*spec['how'].get('speed_scale',1.0))
    requested=configured_base if directional else configured_base*ratio
    effective=min(requested,configured_base) if spec['how']['speed_scale']<1 else requested
    metadata.update(gelato_average_speed_ratio=ratio,gelato_ratio_applied=not directional,
                    configured_scoop_base_speed_m_s=configured_base,requested_target_speed_m_s=requested,
                    effective_target_speed_m_s=effective,
                    clock_policy='Original SCOOP clock normalized to measured base average, then original minimum-segment/joint/SLOW lower bounds; no r for direction/distance')
    chosen=None
    for alpha in HYBRID_CONFIG.alphas:
        if alpha>0 and candidate is None:
            metadata['attempts'].append(dict(alpha=alpha,passed=False,reason='INVALID_SOFT_PROPOSAL'))
            continue
        q=base['q'].copy() if alpha==0 else (1-alpha)*base['q']+alpha*candidate['q']
        q[0],q[-1]=base['q'][0],base['q'][-1]
        q,_=densify(q,np.arange(len(q),dtype=float))
        retimed=retime_path(q,state,effective)
        clock_audit=None
        if directional:
            retimed,clock_audit=preserve_average_clock(retimed,target_average,slow_applicable=spec['how']['speed_scale']<1)
        audit,_=check_reference(spec,retimed,checker=state)
        metadata['attempts'].append(dict(alpha=alpha,clock_audit=clock_audit,**audit))
        if audit['passed']:
            chosen=retimed;metadata['alpha']=alpha
            break
    if chosen is None:
        metadata.update(status='NO_SAFE_MIXTURE')
        write(output/'hybrid.json',metadata)
        return metadata
    np.savez_compressed(output/'whole_reference.npz',**chosen)
    speed=np.linalg.norm(np.diff(chosen['robot_pos'],axis=0),axis=1)/np.diff(chosen['time_s'])
    trajectory=np.c_[chosen['robot_pos'],np.r_[speed,0.0],np.full(len(chosen['q']),50.0)]
    np.savez_compressed(output/'planned.npz',**chosen,traj_ori=trajectory,traj=trajectory)
    write(output/'planned.json',dict(parsed=dict(constraints=[]),source='Experimental shape with direction average-speed clock',
                                     soft_preferences=preferences,alpha=metadata['alpha']))
    metadata.update(status='PLANNED',selected_reference_sha256=sha(output/'whole_reference.npz'))
    write(output/'hybrid.json',metadata)
    write(output/'plan_result.json',dict(plan_status='PLANNED',measurement_only=False,
                                         source_sha256=sha(__file__),planned_sha256=sha(output/'planned.npz')))
    return metadata
