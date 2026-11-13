"""Authorized A1 role and drift-envelope admission, before method outcomes."""
import math


def box_segment_distance_xy(lo,hi,start,goal):
    """Exact minimum Euclidean distance between a closed XY AABB and segment."""
    lo,hi,start,goal=[tuple(float(v) for v in values[:2]) for values in (lo,hi,start,goal)]
    assert all(math.isfinite(v) for values in (lo,hi,start,goal) for v in values)
    assert all(a<=b for a,b in zip(lo,hi))
    direction=tuple(b-a for a,b in zip(start,goal));lower,upper=0.,1.
    intersects=True
    for axis in range(2):
        if direction[axis]==0:
            if not lo[axis]<=start[axis]<=hi[axis]:intersects=False;break
        else:
            first=(lo[axis]-start[axis])/direction[axis];second=(hi[axis]-start[axis])/direction[axis]
            lower=max(lower,min(first,second));upper=min(upper,max(first,second))
            if lower>upper:intersects=False;break
    if intersects:return 0.
    def point_box(point):
        return math.sqrt(sum(max(lo[axis]-point[axis],0.,point[axis]-hi[axis])**2 for axis in range(2)))
    length=sum(v*v for v in direction)
    def point_segment(point):
        u=max(0.,min(1.,sum((point[axis]-start[axis])*direction[axis] for axis in range(2))/length)) if length else 0.
        return math.sqrt(sum((point[axis]-start[axis]-u*direction[axis])**2 for axis in range(2)))
    return min(point_box(start),point_box(goal),*(point_segment((x,y)) for x in (lo[0],hi[0]) for y in (lo[1],hi[1])))


def overlaps(first,second):
    """Closed3D AABBs overlap when all three intervals overlap, including touch."""
    return all(first['max'][axis]>=second['min'][axis] and second['max'][axis]>=first['min'][axis] for axis in range(3))


def stability_checks(value):
    from scoop.config import CONFIG
    return dict(translation=value['translation_m']<=CONFIG.settlement_translation_m,
                tilt=value['tilt_deg']<=CONFIG.settlement_tilt_deg,
                object_penetration=value['object_penetration_m']<=CONFIG.settlement_penetration_m,
                no_invalid_robot_contact=not value['invalid_robot_contact'])


def required_envelope_failures(canonical,nodes,measurements):
    """Necessary rejection independent of endpoint/IK; it cannot remove a valid task."""
    boxes={node['id']:node['bbox'] for node in nodes}
    required={canonical['carried'],canonical['destination']['target']}|{region['target'] for region in canonical['regions']}
    failures=[]
    for ident in sorted(set(boxes)-required):
        value=measurements[str(ident)]
        if all(stability_checks(value).values()):continue
        amount=value['translation_m']*15.
        inflated=dict(min=[v-amount for v in boxes[ident]['min']],max=[v+amount for v in boxes[ident]['max']])
        overlapping=[role for role in sorted(required) if overlaps(inflated,boxes[role])]
        if overlapping:
            failures.append(dict(object_id=ident,inflation_m=amount,inflated_bbox=inflated,overlapping_explicit_role_ids=overlapping,
                proof='If this unstable object becomes a corridor role it fails role stability; otherwise its inflated box overlaps an explicit role, which fails the original A1 nonrole condition.'))
    return failures


def admit(canonical,nodes,measurements,start,goal):
    """Keep thresholds fixed; record every role and every unstable nonrole envelope."""
    from scoop.config import CONFIG
    boxes={node['id']:node['bbox'] for node in nodes}
    required={canonical['carried'],canonical['destination']['target']}|{region['target'] for region in canonical['regions']}
    assert required<=set(boxes)
    distances={ident:box_segment_distance_xy(box['min'],box['max'],start,goal) for ident,box in boxes.items()}
    roles=required|{ident for ident,distance in distances.items() if distance<=.05}
    def checks(ident):return stability_checks(measurements[str(ident)])
    per_role={str(ident):checks(ident) for ident in sorted(roles)}
    failures=[f'ROLE_{ident}_{name}' for ident,row in per_role.items() for name,passed in row.items() if not passed]
    nonroles=[]
    for ident in sorted(set(boxes)-roles):
        stability=checks(ident)
        if all(stability.values()):continue
        amount=measurements[str(ident)]['translation_m']*15.
        inflated=dict(min=[value-amount for value in boxes[ident]['min']],max=[value+amount for value in boxes[ident]['max']])
        distance=box_segment_distance_xy(inflated['min'],inflated['max'],start,goal)
        overlapping=[role for role in sorted(roles) if overlaps(inflated,boxes[role])]
        passed=distance>.05 and not overlapping
        nonroles.append(dict(object_id=ident,original_checks=stability,translation_over2s_m=measurements[str(ident)]['translation_m'],
            extrapolation_horizon_s=30,inflation_m=amount,inflated_bbox=inflated,
            inflated_xy_corridor_distance_m=distance,overlapping_role_ids=overlapping,passed=passed))
        if not passed:failures.append(f'UNSTABLE_NONROLE_{ident}_ENVELOPE')
    return dict(passed=not failures,role_ids=sorted(roles),explicit_role_ids=sorted(required),
        corridor=dict(kind='Straight start-to-goal XY segment',start_xy=list(start[:2]),goal_xy=list(goal[:2]),distance_threshold_m=.05),
        bbox_xy_corridor_distance_m={str(ident):value for ident,value in distances.items()},
        role_checks=per_role,unstable_nonrole_envelopes=nonroles,rejection_reasons=failures,
        thresholds=dict(translation_m=CONFIG.settlement_translation_m,tilt_deg=CONFIG.settlement_tilt_deg,
                        object_penetration_m=CONFIG.settlement_penetration_m))
