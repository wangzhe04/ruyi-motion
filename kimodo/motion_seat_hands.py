"""Local outward guidance, in world metres, for hand/leg relationships measured on the source take."""
import numpy as np
import motion_body_touch as bt
import motion_seat_trajectory as traj
import motion_seat_rays as hull


def state(stage,side,first):
    flags=np.zeros((stage.n,4),bool)
    for _,f,p in bt._measure(stage,side,side,np.arange(first,stage.n),{'leg'}):
        clear=not(p[4]or p[5])
        flags[f]=[p[0]and clear,p[1]and clear,p[4],p[5]]
    return flags


def outward(stage,side,first):
    """Keep vertical travel for hands explicitly placed on top in world space."""
    spec=[p[side+'Hand'].get('space','world') for p in stage.poses if p['frame']>=first and 'position' in p.get(side+'Hand',{})]
    if not spec:
        return None
    if all(v=='world' for v in spec):
        return np.broadcast_to([0.,1.,0.],stage.root.shape)
    return guidance(stage,side)


def guidance(stage,side):
    # At an incoming side touch the palm can be level with the thigh axis.
    # Retain the outward component without moving a hand down through a seat.
    d=hull.radial(stage,side)
    near=d[:,1]>=-.10
    d[near,1]=np.maximum(d[near,1],.22)
    return hull.unit(d)


def fit(old,new,seat,side,prev=None,original=None,direction=None,attempt=0):
    n=old.n
    first=seat.first
    a=state(old,side,first)if original is None else original
    b=state(new,side,first)
    on=a[:,0]
    cross=b[:,2]|b[:,3]
    bad=(on&~b[:,0])|cross|(a[:,1]&~b[:,1])
    if not bad.any():
        return prev,None
    if direction is None:
        direction=outward(old,side,first)
    if direction is None:
        return None,'noHandControl'
    if np.any(bad&(direction[:,1]<.18)):
        return None,'lowDirection'
    # An already clean contact on the immutable boundary needs no new
    # displacement constraint. If it has actually deteriorated, do not override it.
    if bad[:first+1].any():return None,'boundaryHand'
    active=(bad|on)&(np.arange(n)>first)
    # The safety check is a triangle test. Rays are only used for proposing motion.
    idx=np.flatnonzero(active)
    d=hull.pairs(new,side,idx,direction[idx])
    if not np.isfinite(d).all():
        return None,'rayMiss'
    size=old.size
    amount=np.zeros(n) if prev is None else (prev*direction).sum(1)
    need=amount[idx]+d
    margin=.0026*size
    base=amount.copy()
    limit=.110*size
    lo=np.full(n,-limit)
    hi=np.full(n,limit)
    lo[:first+1]=hi[:first+1]=0.
    # Only preserve the original hand-leg touch where evidenced. A crossing alone
    # calls for safe separation, not necessarily a new contact.
    lo[idx]=np.maximum(lo[idx],need+(.0016 if not attempt else .0020)*size)
    hi[idx]=np.where(on[idx],np.minimum(hi[idx],need+.0035*size),hi[idx])
    base[idx]=np.where(on[idx],need+margin,np.maximum(0.,need+margin*2))
    for pose in old.poses:
        f=pose['frame']
        if 'position' in pose.get(side+'Hand',{}) and not on[max(first,f-5):f+6].any() and not active[f]:
            lo[f]=hi[f]=0.
    if np.any(lo>hi):
        return None,'outsideReach'
    # Smooth the correction along the outward normal, preserving an eased lead-in.
    fraction=traj.smooth(np.zeros(n),base,lo,hi,bend=26.,jerk=18.)
    return fraction[:,None]*direction,None



def suggest(old,new,seat,trial,*,passes=5,half=None):
    prior={side:state(old,side,seat.first) for side in ('left','right')}
    # A brief real touch can occur only between samples immediately before
    # penetration. Ask for proximity on both adjacent samples for interpolation.
    # These are constraints for fitting only, never substituted for evidence.
    if half is not None:
        for side,a in prior.items():
            if not (a[:,2:]|a[:,:2]).any():continue
            near=state(half,side,seat.first)[:,0]
            alone=near&~(a[:-1,0]&a[1:,0])
            a[:-1,0]|=alone
            a[1:,0]|=alone
    vectors={side:outward(old,side,seat.first)for side in prior}
    for side,a in prior.items():
        if vectors[side] is not None:
            side_normal=guidance(old,side)
            if np.any((a[:,0]|a[:,2]) & (side_normal[:,1]<.5)):
                vectors[side]=side_normal
    moves={}
    for attempt in range(passes+1):
        changes={}
        for side,a in prior.items():
            v,why=fit(old,new,seat,side,moves.get(side),a,vectors[side],attempt)
            if why=='rayMiss' and side not in moves:
                vectors[side]=guidance(old,side)
                v,why=fit(old,new,seat,side,moves.get(side),a,vectors[side],attempt)
            if why:return None,why
            if v is not moves.get(side):changes[side]=v
        if not changes:return moves,None
        moves.update(changes)
        if attempt<passes:new=trial(moves)
    return None,'uncertainHand'
