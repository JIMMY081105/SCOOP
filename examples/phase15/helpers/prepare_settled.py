"""Prepare the first stable native start without changing meshes or gate values."""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import sys

from control import CONTROL, read, resources, save, update
import os
REPO=Path(os.environ['SCOOP_REPOSITORY'])

sys.path.insert(0,str(REPO))


def main():
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation
    from scoop._io import sha
    from scoop.config import CONFIG, HOME
    from scoop.scene.mesh_import import build_mesh_scene
    from scoop.sim.contacts import allowed_contact
    from scoop.sim.scene import robot_indices

    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    original=read(CONTROL/'scene_audit.json')
    assert not (CONTROL/'scene_audit_initial_2s.json').exists()
    save(CONTROL/'scene_audit_initial_2s.json',original)
    # This protocol is written before inspecting any longer-settlement outcome.
    policy=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),maximum_native_seconds=60,
                candidate_seconds=list(range(2,61,2)),validation_window_seconds=2,
                criterion='First whole-scene candidate passing unchanged5mm/3deg/object-contact1mm and robot-contact checks',
                continuous_physics_between_candidates=True,source_input_edits=False,
                candidate_state='Panda HOME and all qvel zero as original native scene builder; test a separate copied data state',
                all_three_scenes_same_policy=True,prior_fixed_2s_candidate_attempt_retained=True,
                method_outcomes_used=False,language_calls=0,planner_calls=0,
                helper_sha256=sha(Path(__file__)),config_sha256=sha(REPO/'scoop/config.py'))
    save(args.output/'settlement_policy.json',policy)
    result=copy.deepcopy(original)
    for audit in result['scenes']:
        resource=resources();assert resource['ac_connected'] and resource['available_bytes']>=1610612736
        scene,run=audit['scene'],audit['run']
        folder=CONTROL/'scenes'/(run+'_converged')
        build_mesh_scene(folder,CONTROL/f'inputs/upstream/reconst/{scene}/{run}/mujoco_assets')
        model=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
        data=mujoco.MjData(model);probe=mujoco.MjData(model)
        qi=robot_indices(model)
        with np.load(folder/'before_settlement.npz') as initial:
            data.qpos[:]=initial['qpos'];data.qvel[:]=initial['qvel'];data.ctrl[:]=initial['ctrl']
        mujoco.mj_forward(model,data)
        ids=sorted(obj['id'] for obj in audit['objects'])
        bodies=[model.body(f'k_obj_{ident}_cleaned').id for ident in ids]
        source_positions=data.xpos[bodies].copy()
        source_quats=data.xquat[bodies].copy()
        object_bodies=set(bodies)
        windows=[];chosen=None
        for seconds in policy['candidate_seconds']:
            for _ in range(1000):
                mujoco.mj_step(model,data)
            probe.qpos[:]=data.qpos;probe.qpos[qi]=HOME
            probe.qvel[:]=0;probe.ctrl[:]=data.ctrl;probe.ctrl[:7]=HOME
            mujoco.mj_forward(model,probe)
            candidate=dict(qpos=probe.qpos.copy(),qvel=probe.qvel.copy(),ctrl=probe.ctrl.copy())
            before_positions=probe.xpos[bodies].copy()
            before_quats=probe.xquat[bodies].copy()
            def invalid_robot():
                contacts=[]
                for contact in probe.contact[:probe.ncon]:
                    a,b=int(contact.geom1),int(contact.geom2)
                    if model.geom_group[a]!=5 and model.geom_group[b]!=5:
                        continue
                    ba,bb=[model.body(int(model.geom_bodyid[index])).name for index in (a,b)]
                    if allowed_contact(ba,bb,model.geom(a).name,model.geom(b).name,-1,None) is None and contact.dist < -CONFIG.geometric_epsilon:
                        contacts.append(dict(a=model.geom(a).name,b=model.geom(b).name,distance_m=float(contact.dist)))
                return contacts
            invalid_before=invalid_robot()
            for _ in range(1000):
                mujoco.mj_step(model,probe)
            displacement=np.linalg.norm(probe.xpos[bodies]-before_positions,axis=1)
            old_axes=Rotation.from_quat(before_quats,scalar_first=True).as_matrix()[:,:,2]
            new_axes=probe.xmat[bodies].reshape(-1,3,3)[:,:,2]
            tilt=np.degrees(np.arccos(np.clip((old_axes*new_axes).sum(1),-1.,1.)))
            invalid_objects=[dict(a=model.geom(contact.geom1).name,b=model.geom(contact.geom2).name,distance_m=float(contact.dist))
                for contact in probe.contact[:probe.ncon] if int(model.geom_bodyid[contact.geom1]) in object_bodies
                and int(model.geom_bodyid[contact.geom2]) in object_bodies and contact.dist < -CONFIG.settlement_penetration_m]
            invalid_after=invalid_robot()
            passed=bool(np.all(displacement<=CONFIG.settlement_translation_m) and np.all(tilt<=CONFIG.settlement_tilt_deg)
                        and not invalid_objects and not invalid_before and not invalid_after)
            row=dict(native_seconds=seconds,passed=passed,displacement_m=dict(zip(map(str,ids),displacement.tolist())),
                     tilt_change_deg=dict(zip(map(str,ids),tilt.tolist())),invalid_robot_contacts_before=invalid_before,
                     invalid_robot_contacts_after=invalid_after,invalid_object_contacts=invalid_objects)
            windows.append(row)
            save(args.output/(run+'_windows.json'),windows)
            print(dict(run=run,native_seconds=seconds,passed=passed,max_displacement_m=float(displacement.max())),flush=True)
            if passed:
                chosen=candidate
                break
        if chosen is not None:
            np.savez_compressed(folder/'settled_state.npz',**chosen)
            probe.qpos[:]=chosen['qpos'];probe.qvel[:]=chosen['qvel'];probe.ctrl[:]=chosen['ctrl'];mujoco.mj_forward(model,probe)
            final_positions=probe.xpos[bodies].copy()
            final_quats=probe.xquat[bodies].copy()
            preparation=dict(status='CONVERGED',native_seconds=windows[-1]['native_seconds'],
                scene_sha256=sha(folder/'scene.xml'),state_sha256=sha(folder/'settled_state.npz'),
                policy_sha256=sha(args.output/'settlement_policy.json'),windows=windows,
                original_source_positions_m=source_positions.tolist(),original_source_quats=source_quats.tolist(),
                final_positions_m=final_positions.tolist(),final_quats=final_quats.tolist(),
                displacement_from_source_m=dict(zip(map(str,ids),np.linalg.norm(final_positions-source_positions,axis=1).tolist())),
                original_audit_native_scene=audit['native_scene'])
            report=read(folder/'scene_report.json');report.update(settlement_seconds=preparation['native_seconds'],convergence=preparation)
            save(folder/'scene_report.json',report)
            audit['native_scene']=str(folder)
        else:
            preparation=dict(status='NOT_CONVERGED_WITHIN_60S',windows=windows,
                policy_sha256=sha(args.output/'settlement_policy.json'),original_2s_state_retained=True)
        audit['additional_preparation']=preparation
        save(args.output/(run+'_preparation.json'),preparation)
    save(CONTROL/'scene_audit.json',result)
    save(CONTROL/'settlement_preparation_latest.json',dict(output=str(args.output),policy_sha256=sha(args.output/'settlement_policy.json'),
        scenes=[dict(run=row['run'],status=row['additional_preparation']['status'],native_scene=row['native_scene']) for row in result['scenes']]))
    update(message='Uniform pre-freeze convergence preparation completed for all3 scenes; original2s audit and zero-selected candidate attempt retained. Unchanged physics and stability thresholds, no grasp/geometry edits or method/LM outcomes. Each scene uses first passing2s stability window up to60s, or retains explicit failure.',step='S2: physical preparation recorded; replay the identical fixed candidate order before final preregistration')


if __name__=='__main__':
    main()
