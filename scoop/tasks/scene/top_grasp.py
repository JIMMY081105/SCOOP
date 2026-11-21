"""Define one primitive-based top grasp for unregistered saved-scene objects."""
from __future__ import annotations

from pathlib import Path

from scoop.core.io import read, sha, write
from scoop.core.paths import ROOT


def generic_top_grasp(object_id: int, graph: object, reach: object) -> dict:
    """Check one original primitive/TCP top target with the original native guards."""
    from scoop.core.config import CONFIG
    from scoop.tasks.scene.functions import FunctionsV2
    from scoop.tasks.scene.tcp import calibration
    from scoop.execution.initialize import reach_down
    from scoop.tasks.grasps import HandProbe

    rule_hash = sha(Path(__file__))
    identity = sha(reach.scene/'scene.xml')[:16] + sha(reach.scene/'settled_state.npz')[:16]
    result_path = ROOT/'generic_top_grasps'/str(object_id)/identity/'grasp.json'
    if result_path.exists():
        result = read(result_path)
        if result['rule_sha256'] != rule_hash:
            raise ValueError('Generic grasp rule changed after caching')
    else:
        functions = FunctionsV2(graph, tcp=True, lower_carry=True)
        destination = next(node['id'] for node in sorted(graph.data['nodes'],key=lambda item:item['id']) if node['id'] != object_id)
        position = functions.fn_place(object_id,destination)
        quat = calibration()['down_quat']
        probe = HandProbe(reach.scene)
        measured = probe.at(object_id,position['grasp'],quat)
        grasp_reach = reach_down(reach,position['grasp'],quat,object_id,reach.initial[reach.qi])
        best = min(grasp_reach['solutions'].values(),key=lambda row:(not row['passed'],row['position_error_m']))
        pre_reach = reach_down(reach,position['pregrasp'],quat,object_id,best['q'])
        eligible = bool(measured['d_obj']>=0 and measured['d_env']>=CONFIG.pad_floor_margin_m
                        and measured['fingertip_min_z']>=measured['table_plus5mm'] and grasp_reach['passed'] and pre_reach['passed'])
        selected = dict(grasp=position['grasp'],pregrasp=position['pregrasp'],quat=quat,
                        grasp_reach=grasp_reach,pregrasp_reach=pre_reach,eligible=eligible,**measured)
        result = dict(status='CLEAN_GRASP' if eligible else 'NO_CLEAN_GRASP',object_id=object_id,
                      selected=selected,rule_sha256=rule_hash,candidates_evaluated=1,
                      primitive=graph.node(object_id)['primitive'],scene_sha256=sha(reach.scene/'scene.xml'),
                      policy='Single original primitive placement top target, fixed measured down TCP; no yaw/depth search or fitting')
        write(result_path,result)
    if result['status'] != 'CLEAN_GRASP':
        raise ValueError('Generic primitive top grasp unavailable for object '+str(object_id))
    return result['selected']
