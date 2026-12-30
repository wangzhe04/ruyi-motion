"""Bounded response in world metres. Only use on a measured, stationary, upright seat."""
import numpy as np
from scipy.optimize import minimize


def smooth(y, prior, lower, upper, *, bend=18., jerk=12.):
    """Keep within the pointwise displacement bounds, softening acceleration and jerk of the resulting trajectory."""
    initial=np.clip(prior, lower, upper)
    def cost(z):
        position=y+z
        r=z-prior
        a=np.diff(position,n=2)
        j=np.diff(a)
        grad=r.copy()
        p=bend*a
        p[:-1]-=jerk*j
        p[1:]+=jerk*j
        grad[:-2]+=p
        grad[1:-1]-=2.*p
        grad[2:]+=p
        return .5*(r@r+bend*(a@a)+jerk*(j@j)),grad
    fitted=minimize(cost, initial, jac=True, bounds=list(zip(lower,upper)),method='L-BFGS-B',
                    options={'maxiter':90,'ftol':1.e-10,'gtol':1.e-7,'maxcor':8})
    return fitted.x


def vertical(stage, seat, *, response=.90, compression=.54, bend=18., jerk=12., lead=.032, cushion=.50):
    """No change before the final descent, and no movement outside the surface-based feasible range."""
    n=stage.n
    a=seat.touch
    top=seat.gaps[:,0]
    third=seat.gaps[:,2]
    wanted=seat.soft*compression
    pad=min(.0015*stage.size,.12*seat.soft)
    # Only close during the last part of the descent. Keep the previous first near frame.
    idx=np.arange(n)
    start=max(a-9,seat.first)
    low=np.zeros(n)
    high=np.zeros(n)
    high[start+1:a]=.018*stage.size
    # Decelerate over several frames rather than abruptly arresting the fall on
    # contact. The lower bound keeps the same approach outside the near band.
    pre=third[start+1:a]
    low[start+1:a]=np.clip((.021*stage.size-pre)/response,-lead*stage.size,0.)
    low[a:]=np.maximum(0.,(-seat.soft+pad-top[a:])/response)
    high[a:]=np.maximum(0.,(.018*stage.size-third[a:])/response)
    high[a]=min(high[a],max(0.,.016*stage.size-third[a]))
    # The existing near band is wider than a hard bearing contact. Do not
    # postpone the first plausible physical support just to retain "near".
    bearing=(idx>=a)&(third<=.005)
    high[bearing]=np.minimum(high[bearing],np.maximum(0.,(.001*stage.size-third[bearing])/response))
    required=idx>=min(seat.fixed,seat.still)
    high[required]=(-pad-third[required])/response
    if np.any(high+1.e-8<low) or np.any(low>.14*stage.size):
        return None
    prior=np.maximum(0.,(-top-wanted)/response)
    prior[:a]=0.
    high[a:]=np.minimum(high[a:],.14*stage.size)
    # A constant offset on a settled seat leaves the authored breathing, nods
    # and secondary weight shifts intact. Extend it backwards only while feasible.
    anchor=seat.still
    lo=float(np.max(low[anchor:]))
    hi=float(np.min(high[anchor:]))
    if hi>=lo:
        while anchor > max(a+1,seat.fixed) and max(lo,low[anchor-1])<=min(hi,high[anchor-1]):
            anchor-=1
            lo=max(lo,low[anchor])
            hi=min(hi,high[anchor])
        value=lo+(hi-lo)*cushion
        low[anchor:]=value
        high[anchor:]=value
        prior[anchor:]=value
    shift=np.zeros_like(stage.root)
    shift[:,1]=smooth(stage.root[:,1],prior,low,high,bend=bend,jerk=jerk)
    return shift





def response_step(current,seat,initial,gaps):
    """One bounded update from measured post-IK errors. Leave the contact onset unchanged."""
    n=current.n
    a=seat.touch
    j=min(seat.fixed,seat.still)
    size=current.size
    low=np.zeros(n)
    high=np.zeros(n)
    if np.min(gaps[a:,0])>=-seat.soft and np.max(gaps[j:,2])<=0.:return initial
    pad=min(.00075*size,seat.soft*.07)
    low[a:]=(-seat.soft+pad-gaps[a:,0])/.90
    high[a:]=(.017*size-gaps[a:,2])/.90
    high[j:]=(-pad-gaps[j:,2])/.90
    if not np.any((low>0)|(high<0)):return initial
    low[a]=high[a]=0.
    low=np.maximum(low,-.007*size)
    high=np.minimum(high,.007*size)
    if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low>high):
        return initial
    out=initial.copy()
    out[:,1]+=smooth(np.zeros(n),np.zeros(n),low,high,bend=40.,jerk=30.)
    if np.max(abs(out[:,1]))>.140*size:return initial
    return out
