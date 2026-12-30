"""Small, reversible descent adjustments. The original geometric tests decide after actual IK."""
import numpy as np
from scipy.spatial import ConvexHull,QhullError
import motion_seat_geometry as geo
import motion_seat_kinematics as kine
import motion_seat_trajectory as trajectory
import motion_seat_review as review
import motion_surface_support as ss


def pressure(stage,seat,first):
    margins=kine.support_full(stage,seat,first)[0]
    return margins[:,2]


def exposure(margins,at):
    return tuple(int((v<0.).sum())for v in (margins[:at],margins[at:]))


def retime(stage,seat,first,prior,current):
    """Linearise the horizontal force response over the same 9-frame time span.
    Only adjust the transition, never the supported feet or authored hip anchors.
    Contact geometry and all scores are checked after solving this guess."""
    n=stage.n
    a,b=seat.touch,seat.fixed
    mask=(current<0)&(prior>=0)
    mask[:a-first]=False
    where=np.flatnonzero(mask)+first
    if not len(where):return None
    if where[0] < 4 or where[-1] >= min(n-4, b+5):
        return None
    centre=kine.mass(stage)
    proj=ss._projection(centre,stage.ground)
    # When only the feet are loaded the support edge can lie on either side
    # of the reaction line. Use its outward normal, not a guessed direction.
    directions=[]
    heights=[]
    feet=[ss._samples(stage,part,where)[3]for part in ss.FEET]
    vertices=geo.support.patch().points_at(stage.turned[where],stage.xyz[where]/stage.size)*stage.size
    gaps=geo.support._gap(seat.solid,vertices,np.broadcast_to([0.,1.,0.],(len(where),3)),stage.size)
    for k,f in enumerate(where):
        sample=[v[k]for v in feet]
        high=centre[f,1]-stage.ground
        near=(gaps[k]<=.005)&(gaps[k]>=-seat.soft-.005)&(vertices[k,:,1]<stage.root[f,1]-.06*stage.size)
        if near.sum()>=3:
            off=(proj[f,1]-proj[f,0])*(seat.top-stage.ground)/high
            sample.append(vertices[k,near,::2]+off)
            high=centre[f,1]-seat.top
        try:
            lines=ConvexHull(np.concatenate(sample)).equations
        except (QhullError,ValueError):
            return None
        face=np.argmax(lines[:,:2]@proj[f,1]+lines[:,2])
        directions.append(lines[face,:2])
        heights.append(max(.105*stage.size,high))
    lo=max(4,a+1)
    hi=min(b+4,n-4)
    if hi<=lo:return None
    free=np.zeros(n,bool)
    free[lo:hi]=True
    for pose in stage.poses:
        if 'position'in pose.get('pelvis',{}):free[pose['frame']]=False
    ids=np.flatnonzero(free)
    if not len(ids):return None
    # Keep the local least-squares problem bounded on long takes.
    if len(ids)>48:return None
    t=np.arange(-4,5)
    poly=t*t-(t*t).mean()
    weights=2.*30**2*poly/(poly@poly)
    cols=np.zeros((n,len(ids)))
    cols[ids,np.arange(len(ids))]=1.
    along=where[:,None]+t
    gravity=9.81+centre[along,1]@weights
    need=np.asarray(directions)*((.005*stage.size-current[where-first]/1000.)*gravity/np.asarray(heights))[:,None]
    # Approximate the transported mass; the ankles remain planted.
    load=.84*np.einsum('fsk,s->fk',cols[along],weights)
    acc=np.diff(cols,n=2,axis=0)
    jerk=np.diff(acc,axis=0)
    matrix=np.vstack((load,2.4*cols,12.*acc,7.2*jerk))
    target=np.vstack((need,np.zeros((len(cols)+len(acc)+len(jerk),2))))
    shift=cols@np.linalg.lstsq(matrix,target,rcond=None)[0]
    return shift/max(1.,np.linalg.norm(shift,axis=1).max()/(.0045*stage.size))


def calibrated(stage,seat,solve,hip):
    """Use measured reaction bounds for deciding whether a second trajectory is worth trying."""
    first=max(0,min(seat.first,seat.touch-15)-1)
    at=seat.touch-first
    previous=pressure(stage,seat,first)
    old=exposure(previous,at)

    def result(x):
        take=solve(x,{})
        gaps=geo.sample(take,seat.solid)[1]
        fitted=trajectory.response_step(take,seat,x,gaps)
        if fitted is not x:
            x=fitted
            take=solve(x,{})
        measured=pressure(take,seat,first)
        return x,take,measured,exposure(measured,at)
    original=result(hip)
    current=original
    # Do not start the braking correction early if the approach loses balance.
    if current[-1][0]>old[0]:
        early=trajectory.vertical(stage,seat,lead=0.)
        if early is not None:
            choice=result(early)
            if choice[-1][0]<current[-1][0]:current=choice
    if current[-1][1]>old[1]:
        # On a loaded seat a deeper, still valid cushion compression leaves
        # more time and distance to brake. Do not lower across the bearing onset.
        where=np.flatnonzero((current[2]<0)&(previous>=0))
        if np.any(where>at):
            deep=trajectory.vertical(stage,seat,cushion=.05)
            if deep is not None:
                choice=result(deep)
                below=lambda state:np.nanmin(state[2][at:])
                if (choice[-1][0]<=current[-1][0] and choice[-1][1]<=current[-1][1]
                        and below(choice)>below(current) and review.check_seat(choice[1],seat)[1] is None):
                    current=choice
    if current[-1][1]>old[1]:
        move=retime(current[1],seat,first,previous,current[2])
        if move is not None:
            x=current[0].copy()
            x[:,::2]+=move
            choice=result(x)
            if (choice[-1][0]<=current[-1][0] and choice[-1][1]<current[-1][1]
                    and review.check_seat(choice[1],seat)[1] is None):
                current=choice
    return current[:2]
