"""Retain the authored free-arm swing when a different shoulder height creates extra checks."""
import numpy as np
from scipy.spatial.transform import Rotation
import motion_alive
import motion_readback
import motion_keys_solve as solver


def restore(original,seat,steps,found):
    """Return a guarded copy. Requires all the same geometry and score checks after FK."""
    r=found[0]
    n=original.n
    if steps.get('layers',{}).get('phrasing') or steps.get('_panelReach'):
        return found,()
    stops=lambda lr:motion_readback.stops(dict(local_rot_mats=lr),original.sk)
    if len(stops(r))<=len(stops(original.local)):
        return found,()
    restored=r.copy()
    names=[]
    for side in ('left','right'):
        # The engine's full free-arm mask already excludes grips, authored
        # targets, supports and any fade into or out of those commitments.
        free=motion_alive.idle_arm(steps,side,n)
        if not np.all(free[seat.first:]>=1.-1.e-7):continue
        if any(p.get(side+'Hand',{}).keys()-{'relax'} for p in original.poses if p['frame']>=seat.first):continue
        joints=list(solver.SIDES[side]['arm'][1:3])
        now=r[:,joints]
        rel=now.swapaxes(-1,-2)@original.local[:,joints]
        turn=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(n,2,3)
        if np.linalg.norm(turn[seat.first:],axis=2).max()>np.deg2rad(12):continue
        u=np.clip((np.arange(n)-seat.first)/max(6,seat.fixed-seat.first),0.,1.)
        correction=turn*(u*u*(3.-2.*u))[:,None,None]
        restored[:,joints]=now@Rotation.from_rotvec(correction.reshape(-1,3)).as_matrix().reshape(n,2,3,3)
        names.append(side)
    if not names or len(stops(restored))>=len(stops(r)):return found,()
    return (restored,*found[1:]),tuple(names)
