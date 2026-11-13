"""Preserve native gates and separately record all non-carried scene drift."""
from pathlib import Path
import re


def record_scene_drift(spec,output,*,destination=None):
    import mujoco
    import numpy as np
    from scoop._io import sha,write
    model=mujoco.MjModel.from_xml_path(str(Path(spec['scene'])/'scene.xml'))
    with np.load(spec['state']) as state:initial=state['qpos'].copy()
    with np.load(output/'native/full_states.npz') as states:
        values=states['qpos'].copy();times=states['time_s'].copy()
    assert len(times)==len(values) and len(values)>0 and values.shape[1]==model.nq and np.isfinite(values).all()
    rows=[]
    for body in range(model.nbody):
        match=re.fullmatch(r'k_obj_(\d+)_cleaned',model.body(body).name or '')
        if not match or int(match[1])==spec['object_id']:continue
        assert model.body_parentid[body]==0
        joint=int(model.body_jntadr[body]);assert model.jnt_type[joint]==mujoco.mjtJoint.mjJNT_FREE
        address=int(model.jnt_qposadr[joint])
        displacement=np.linalg.norm(values[:,address:address+3]-initial[address:address+3],axis=1)
        maximum=int(np.argmax(displacement))
        rows.append(dict(object_id=int(match[1]),maximum_displacement_m=float(displacement[maximum]),
            time_of_maximum_s=float(times[maximum]),over5mm=bool(displacement[maximum]>.005)))
    report=dict(status='MEASURED',diagnostic_only=True,changes_no_gate=True,
        maximum_noncarried_displacement_m=max([row['maximum_displacement_m'] for row in rows]+[0.]),objects=rows,
        input_quality_scene_drift_ids=[row['object_id'] for row in rows if row['over5mm']],
        sampling='All saved native full-state samples; body-origin translation from exact initialized start; no resampling',
        sample_count=len(values),maximum_sample_interval_s=float(np.diff(times).max()) if len(times)>1 else None,
        states_sha256=sha(output/'native/full_states.npz'),start_state_sha256=sha(spec['state']),source_sha256=sha(Path(__file__)))
    write(destination or output/'scene_drift.json',report)
    return report


def execute_and_score(spec,output):
    from scoop._io import write
    from scoop.sim.joint import execute
    from scoop.eval.execution import measure
    from scoop.eval.payload import replay
    execute(Path(spec['scene']),output/'whole_reference.npz',Path(spec['state']),output/'native',
        q_reference=output/'whole_reference.npz',object_id=spec['object_id'],mode=spec['mode'])
    try:
        drift=record_scene_drift(spec,output)
    except Exception as error:
        drift=dict(status='UNMEASURED',diagnostic_only=True,changes_no_gate=True,error_type=type(error).__name__,error=str(error))
        write(output/'scene_drift.json',drift)
    result=measure(spec,output);write(output/'execution_result.json',result)
    payload=replay(output,output/'payload.json')
    result.update(payload_clean=payload['payload_clean'],SAFE_DONE_plus_payload=bool(result['SAFE_DONE'] and payload['payload_clean']),
        native_executed=True,output=str(output),scene_drift_diagnostic=drift)
    write(output/'result.json',result)
    return result
