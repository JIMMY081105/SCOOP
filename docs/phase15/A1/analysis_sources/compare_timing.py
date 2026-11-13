"""Compare frozen H-D3/H-D2 arrays and plot available direction diagnostics."""
from datetime import datetime,timezone
import hashlib,json,msvcrt,os
from pathlib import Path
import sys
import numpy as np

from a1_recount import A,C,R,read,put,sha,freeze_check
sys.path.insert(0,str(R/'examples/phase15_A1'))
from control import resources


def equal_arrays(first,second):
    with np.load(first) as a,np.load(second) as b:
        assert set(a.files)==set(b.files)
        return {key:bool(np.array_equal(a[key],b[key])) for key in a.files}


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    resource=resources();assert resource['ac_connected'] and resource['available_bytes']>=1610612736
    p=read(A/'prereg_phase15_A1.json');freeze_check(p)
    for variant in ['H-D3','H-D2']:assert read(A/'campaign'/('group_'+variant+'.json'))['status']=='COMPLETED'
    folder=args.output;folder.mkdir(parents=True)
    tasks=read(A/'tasks_v8.json')['tasks'];comparisons=[]
    for task in tasks:
        for label in ['faster','left']:
            name=task['candidate_id']+'_'+label
            a=A/'campaign/units/H-D3'/name/'output';b=A/'campaign/units/H-D2'/name/'output'
            ca,cb=[read(x/'unit_complete.json') for x in [a,b]]
            for x,c in [(a,ca),(b,cb)]:
                for relative,digest in c['witness_sha256'].items():assert sha(x/relative)==digest
            ia,ib=[read(x/'actual_input_binding.json') for x in [a,b]]
            assert all(ia[key]==ib[key] for key in ['state_sha256','scene_sha256','shared_grasp_record'])
            soft=[x/'soft_gelato.npz' for x in [a,b]]
            assert soft[0].exists()==soft[1].exists()
            comparison=dict(task_id=task['candidate_id'],preference_label=label,
                shared_state_sha256=ia['state_sha256'],proposal_arrays_equal=None,whole_reference_arrays_equal=None)
            if all(x.exists() for x in soft):
                comparison['proposal_arrays_equal']=equal_arrays(*soft)
                assert all(comparison['proposal_arrays_equal'].values()), 'Unexpected difference in common GELATO proposal'
                whole=[x/'whole_reference.npz' for x in [a,b]]
                if all(x.exists() for x in whole):
                    comparison['whole_reference_arrays_equal']=equal_arrays(*whole)
                    if label=='faster':assert all(comparison['whole_reference_arrays_equal'].values()), 'Speed preference should remain unchanged'
            comparisons.append(comparison)
    data={variant:read(A/'campaign'/('independent_'+variant+'.json')) for variant in ['H-D3','H-D2']}
    direction=[]
    for task in tasks:
        pairs={variant:next(row for row in d['rows'] if row['role']==variant and row['task_id']==task['candidate_id'] and row['preference_label']=='left') for variant,d in data.items()}
        if not all(row.get('speed_ratio') is not None for row in pairs.values()):continue
        direction.append(dict(task_id=task['candidate_id'],**{variant:{key:row[key] for key in ['speed_ratio','mean_left_displacement_m','SAFE_DONE_plus_payload','preference_met']} for variant,row in pairs.items()}))
    assert len(direction)==5
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    x=np.arange(len(direction));labels=[row['task_id'].split('_')[-1] for row in direction]
    colors={'H-D3':'#1864ab','H-D2':'#d9480f'}
    for variant in ['H-D3','H-D2']:
        axes[0].plot(x,[row[variant]['speed_ratio'] for row in direction],'o-',label=variant,color=colors[variant])
        axes[1].plot(x,[100*row[variant]['mean_left_displacement_m'] for row in direction],'o-',label=variant,color=colors[variant])
    axes[0].axhspan(.95,1.05,color='#d3e9d4',alpha=.6,label='Diagnostic range')
    axes[0].axhline(1,color='#666666',lw=.8,ls=':')
    values=[row[v]['speed_ratio'] for row in direction for v in colors]
    axes[0].set_ylim(min(.9,min(values)*.98),max(1.1,max(values)*1.02))
    axes[0].set_ylabel('Actual speed / SCOOP-ref actual speed')
    axes[1].axhline(1,color='#666666',lw=.8,ls=':',label='Preference threshold')
    axes[1].set_ylabel('Mean left displacement (cm)')
    for axis in axes:
        axis.set_xticks(x,labels);axis.set_xlabel('Frozen scan task');axis.grid(alpha=.2);axis.legend(fontsize=8)
    fig.suptitle('A1 direction requests: five available native executions',fontsize=12)
    fig.text(.5,.015,'Six frozen tasks; C0000 has no safe SCOOP base and is not plotted. Counts retain all 12 conditions.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    deliver=C/'delivery';deliver.mkdir(exist_ok=True)
    for suffix in ['png','svg']:fig.savefig(deliver/('A1_direction_timing.'+suffix),dpi=180)
    plt.close(fig)
    result=dict(status='VERIFIED',recorded_utc=datetime.now(timezone.utc).isoformat(),resources=resource,
        source_sha256=sha(Path(__file__)),prereg_sha256=sha(A/'prereg_phase15_A1.json'),
        H_D3_source_sha256=sha(R/'scoop/hybrid/direction_timing.py'),H_D2_source_sha256=sha(R/'scoop/hybrid/development.py'),
        raw_array_comparisons=comparisons,direction_rows=direction,
        all_available_common_proposals_bitwise_equal=True,all_available_faster_reference_arrays_bitwise_equal=True,
        scope='Read-only posthoc diagnostic; no planner, dynamics or model rerun and no gate change',
        independent_inputs={v:sha(A/'campaign'/('independent_'+v+'.json')) for v in data},
        plot_sha256={suffix:sha(deliver/('A1_direction_timing.'+suffix)) for suffix in ['png','svg']})
    freeze_check(p);put(folder/'timing_comparison.json',result);put(deliver/'A1_timing_comparison.json',result)
    (folder/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print(json.dumps(dict(output=str(folder),status='VERIFIED',direction_rows=direction)))


if __name__=='__main__':main()
