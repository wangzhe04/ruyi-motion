"""Build explicit changes on a request copy. Keep all task checks and existing targets visible.
Only the solver's intermediate interpolation is then corrected, in reference-skeleton units."""
from copy import deepcopy
import numpy as np
import motion_keys_solve as solver
import motion_keys


def recommend(stage,seat,hip,arms):
    """Map displacements to a separate request; no hand-contact labels or implicit task edits."""
    q=deepcopy(stage.args)
    # Local hand spaces refer to the resulting hip/chest rotation. A body-space target
    # can arrive late. Use the solver clock, never the frame of a neighbouring key.
    clock=solver.Solver(motion_keys.fit(stage.args),None,stage.n,{})
    edits=[]
    for i,pose in enumerate(q['poses']):
        f=int(pose['frame'])
        if f<seat.first:continue
        values={'pelvis':hip[f]}
        for side,move in arms.items():
            name=side+'Hand'
            hand=pose.get(name,{})
            space=hand.get('space','world')
            delta=move[f]
            if space in ('pelvis','chest'):
                at=clock.arrival(side+'-arm',f)
                j=0 if space=='pelvis' else 3
                delta=stage.turned[at,j].T@move[at]
            values[name]=delta
        for name,delta in values.items():
            spec=pose.get(name,{})
            if 'position' not in spec or np.linalg.norm(delta)<.00008:continue
            prev=spec['position']
            spec['position']=(np.asarray(prev)+delta).tolist()
            edits.append(dict(frame=f,index=i,key=name,space=spec.get('space','world'),
                              positionBefore=prev,positionAfter=spec['position']))
    return q,edits


class _Watch(solver.Solver):
    """Read nominal hand paths, before arm IK. No change to the actual solver."""
    def hand_track(self,side,keys,free,lives=True):
        track=super().hand_track(side,keys,free,lives)
        if lives:
            self.path[side]=track[0].copy()
        return track


def _path(args,n,tracks):
    view=_Watch(args,None,n,{},tracks)
    view.path={}
    view.run()
    return view.path


def residual(steps,revised,stage,hip,arms):
    """Preserve fitted interpolation after explicitly moving the request's anchors.
    Inputs are plans from the same authored take, measured on the same skeleton."""
    size=stage.size;n=stage.n
    def nominal(params):
        s=solver.Solver(params,None,n,{})
        s.pelvis()
        return s.p
    orig=dict(steps,pelvisShift=hip/size)
    revised=dict(revised,pelvisShift=nominal(orig)-nominal(revised))
    if not arms:
        return revised
    tracks=dict(stage.tracks,posed_joints=stage.xyz/size,root_positions=stage.root/size)
    old=_path(orig,n,tracks)
    now=_path(revised,n,tracks)
    diff={side:old[side]+h/size-now[side] for side,h in arms.items()}
    if any(np.max(np.linalg.norm(a,axis=1))>.14 for a in diff.values()):
        raise ValueError('largeResidual')
    return dict(revised,_panelReach=diff)


def prepare(steps,stage,seat,hip,arms):
    """Plan a request-copy suggestion. The interpolation trace is zero at authored hand keys."""
    request,edits=recommend(stage,seat,hip,arms)
    n=stage.n;size=stage.size
    original=stage.args
    args,_=motion_keys.chosen(deepcopy(request),feedback=[])
    revised,_,src=motion_keys.walked(args,None,n)
    if src:raise ValueError('sources')
    if 'eased' in steps:revised=dict(revised,eased=steps['eased'])
    from motion_rules import rule
    if rule() >= 52:
        from motion_seat_local import retain_journeys
        revised = retain_journeys(steps, revised, seat, edits)
    prepared=residual(steps,revised,stage,hip,arms)
    if not arms:
        return request,args,prepared,edits
    # Body-space targets can also change the automatically added drag and sway.
    # Invert that small deterministic response for explicit hand keys rather
    # than leaving a second, invisible correction on a written target.
    clock=solver.Solver(prepared,None,n,{})
    refs=[]
    for i,row in enumerate(request['poses']):
        for side in arms:
            spec=row.get(side+'Hand',{})
            if 'position' not in spec:continue
            f=row['frame']
            mode=spec.get('space','world')
            arrival=clock.arrival(side+'-arm',f) if mode!='world' else f
            rot=stage.turned[arrival,0 if mode=='pelvis' else 3] if mode!='world' else np.eye(3)
            refs.append((i,side,arrival,rot))
    for _ in range(4):
        changed=False
        for i,side,at,rot in refs:
            move=prepared['_panelReach'][side][at]
            if at<=seat.first or np.linalg.norm(move)<.00008:continue
            spec=request['poses'][i][side+'Hand']
            spec['position']=(np.array(spec['position'])+rot.T@move*size).tolist()
            changed=True
        if not changed:break
        args,_=motion_keys.chosen(deepcopy(request),feedback=[])
        revised,_,_=motion_keys.walked(args,None,n)
        if 'eased' in steps:revised=dict(revised,eased=steps['eased'])
        prepared=residual(steps,revised,stage,hip,arms)
    for i,side,at,rot in refs:
        prepared['_panelReach'][side][at]=0.
    edits=[e for e in edits if e['key']=='pelvis']
    for i,side,at,rot in refs:
        name=side+'Hand';before=original['poses'][i][name];after=request['poses'][i][name]
        if before['position']!=after['position']:
            edits.append(dict(frame=request['poses'][i]['frame'],index=i,key=name,space=before.get('space','world'),
                              positionBefore=before['position'],positionAfter=after['position']))
    return request,args,prepared,edits
