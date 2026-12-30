"""Even out a released arm's avoidance of static obstacles.

Record an outward direction during the original solve. Only after the original
body and reach choices are settled, try adding a fraction of a degree of give.
Keep the original whenever the revised span fails a motion or distance check.
"""
from types import SimpleNamespace
import numpy as np


def widen(mask, frames):
    from scipy.ndimage import maximum_filter1d
    return maximum_filter1d(mask, size=2*frames+1, mode="constant")


def prepare(s, side, boxes, obstacle, give, hanging, free, top, mid, pose):
    """Remember the extra give direction. Do not change the arm used to plan a reach."""
    import motion_alive
    from motion_keys_solve import SIDES, inv, vector
    if (s.n < 20 or s.sk.name != "somaskel77" or s.based or s.life.loop or s.seen or s.sourced or s.hits
            or s.flights or "hands" in s.impulse or any(motion is not None for _, motion in boxes)):
        return
    _, top_joint, mid_joint, _ = SIDES[side]["arm"]
    # Do not borrow from a hold, a timed action, or the end of the elbow's search.
    spare = (free >= .5) & (hanging == 1.) & ~widen(give >= 95., 6)
    open_ = spare & (give > .05) & (give < 60.)
    for row in s.args["poses"]:
        hand = row.get(side+"Hand", {})
        if (row.get("ease", "smooth") != "smooth" or set(row.get("pose", {}))-{"preset"}
                or hand.get("fingers", "relaxed") != "relaxed"
                or any(k in row for k in ("hit", "holdFrames", "accent", "beat"))):
            return
        frame = row["frame"]
        pad = 4 if "pose" in row or hand and not hand.get("relax") else 0
        open_[max(0,frame-pad):frame+pad+1] = False
    for name, lo, hi in motion_alive.hand_windows(s.args):
        if name == side:
            spare[max(0,lo-4):hi+4] = False
    if not (open_ & obstacle).any():
        return
    active = spare & widen(obstacle & open_, 7)
    if not active.any():
        return
    extra, bend = pose(give+1.)
    axis = vector(np.stack((inv(top) @ extra, inv(mid) @ bend), axis=1))
    s.soft_arms[side] = SimpleNamespace(active=active, eligible=open_, axis=axis,
                                        baseline=s.r[:, [top_joint, mid_joint]], boxes=boxes)


def proposal(points, slope, move, cap=.48, jerk=.45, fidelity=.35):
    """Bounded correction along the collision solver's outward direction.

    Fit world-space second and third differences, with a penalty on travel.
    The open interval has three known frames on each side.
    """
    p, q = (a.reshape(len(a), -1) for a in (points, slope))
    def same(x, y):
        return np.einsum("ij,ij->i", x, y)
    mag = np.maximum(1.e-12, same(q,q))
    kernel = np.array([-jerk, 1.+6*jerk, -4.-15*jerk, 6.+20*jerk])
    def curvature(v):
        return (kernel[3]*v[3:-3] + kernel[2]*(v[2:-4]+v[4:-2])
                + kernel[1]*(v[1:-5]+v[5:-1]) + kernel[0]*(v[:-6]+v[6:]))
    # On this diagonal scaling, ||D2||^2 <= 16 and ||D3||^2 <= 64.
    y = x = np.zeros(len(p))
    step = 1./(16.+64*jerk+fidelity)
    ceiling = move[3:-3] * cap
    for k in range(24):
        g = same(q[3:-3],curvature(p+q*y[:,None])) / mag[3:-3] + fidelity*y[3:-3]
        z = np.zeros_like(x)
        z[3:-3] = np.clip(y[3:-3]-step*g,0.,ceiling)
        x,y = z,z+(k/(k+3.))*(z-x)
    return x


def norm(v):
    return np.linalg.norm(v,axis=-1)


def safe_step(s, side, before, after, boxes):
    """Keep the original floor, limb and obstacle clearances within their safety margins."""
    import motion_readback
    from motion_keys_solve import SIDES
    row = SIDES[side]
    _, upper, lower, wrist = row["arm"]
    tips = [j for j in row["fingers"] if s.sk.bone_order_names[j].endswith("End")]
    other = SIDES["right" if side == "left" else "left"]
    pairs = []
    for spec in (row, other):
        hip, knee, ankle = spec["leg"]
        pairs.extend(((hip, knee, .13), (knee, ankle, .11)))
    _, arm, elbow, hand = other["arm"]
    pairs.extend(((arm, elbow, .11), (elbow, hand, .105), (0, 3, .18)))
    starts = before[:,None,[a for a,_,_ in pairs]]
    ends_of_body = before[:,None,[b for _,b,_ in pairs]]
    radii = np.array([r for _,_,r in pairs])
    def room(x):
        ends = x[:,tips]
        a,b,c = (x[:,j] for j in (upper, lower, wrist))
        spans = ((a,b), (b,c), (c,ends[:,2]))
        u = np.linspace(0.,1.,9)[:,None]
        probes = np.concatenate([ends, *(p[:,None]+(q-p)[:,None]*u for p,q in spans)],1)
        gaps = np.array([solid.distance(probes*s.size, .201*s.size)/s.size for solid,_ in boxes])
        ground = np.minimum(np.minimum(b[:,1], c[:,1])-.045,ends[:,:,1].min(axis=1)-.018) - s.ground
        first = np.stack([p for p,_ in spans], axis=1)[:,:,None]
        last = np.stack([q for _,q in spans], axis=1)[:,:,None]
        body = motion_readback._apart(first, last, starts, ends_of_body)-radii
        body[:,0,-1] = 0.   # The upper arm begins at the shoulder, on the trunk.
        return np.vstack((ground, body.reshape(len(x),-1).T)), gaps
    a,old = room(before)
    b,new = room(after)
    ok = (b >= np.minimum(a, 0.)-1.e-8).all(axis=0)
    ok &= (new >= np.minimum(old, .07)-1.e-8).all(axis=(0,2))
    low, high = old.min(axis=2),new.min(axis=2)
    ok &= (high >= np.minimum(low, .20)-1.e-8).all(axis=0)
    return ok, np.minimum(low,high) < .20


def nearest(solid, points, scale):
    """The minimum signed distance per frame. For a box, reduce before taking the square root."""
    if solid.shape == "convex":
        return hull_minimum(solid, points, .151*scale)
    if solid.shape != "box":
        return solid.distance(points,.151*scale).min(axis=1)
    if np.array_equal(solid.turned,np.eye(3)):
        x,y,z = (np.abs(points[:,:,j]-solid.middle[j])-solid.half[j] for j in range(3))
    else:
        x,y,z = np.moveaxis(np.abs((points-solid.middle) @ solid.turned)-solid.half,-1,0)
    d = np.sqrt((np.maximum(x,0.)**2+np.maximum(y,0.)**2+np.maximum(z,0.)**2).min(axis=1))
    inside = d == 0.
    if inside.any():
        d[inside] = np.maximum(np.maximum(x[inside],y[inside]),z[inside]).min(axis=1)
    return d


def hull_minimum(solid, points, limit):
    """Plane bounds are exact inside a convex solid. Outside, prune against a measured upper bound."""
    normals, offsets, _ = solid.hull
    lower = np.full(points.shape[:2], -np.inf)
    for i in range(0, len(normals), 8):
        plane = points @ normals[i:i+8].T+offsets[i:i+8]
        np.maximum(lower, plane.max(axis=2), out=lower)
    best = lower.min(axis=1)
    active = np.flatnonzero((best > 1.e-9) & (best < limit))
    best[best > 1.e-9] = limit
    if not len(active):
        return best
    # A support plane facing the nearest corner also eliminates vertices beside an edge.
    j = lower[active].argmin(axis=1)
    point = points[active,j]
    diff = point-solid.surface(point)
    length = norm(diff)
    best[active] = np.minimum(best[active], length)
    direction = diff/np.maximum(1.e-12,length[:,None])
    plane = np.einsum("npi,ni->np",points[active],direction) - (direction @ solid.points.T).max(axis=1)[:,None]
    near = np.maximum(lower[active], plane) <= best[active,None]+1.e-10
    near[np.arange(len(j)),j] = False
    frame, spot = np.nonzero(near)
    if len(spot):
        rows = active[frame]
        np.minimum.at(best,rows,solid.distance(points[rows,spot],limit))
    return best


def skin_loss(s, side, old, new, boxes, check):
    """A turning finger may come closer even when its centre moves away."""
    import motion_skin
    frames = np.flatnonzero(check.any(axis=0))
    loss = np.zeros(check.shape[1],bool)
    for start in range(0,len(frames),16):
        ids = frames[start:start+16]
        def skin(pair):
            turn, pos = pair
            return np.concatenate([motion_skin.all_of(side+"-"+part,turn[ids],pos[ids]) for part in ("arm","hand")],axis=1)*s.size
        try:
            a, b = skin(old), skin(new)
        except (ImportError, FileNotFoundError):
            # No verification on a light installation, so keep the old span.
            return np.ones_like(loss)
        for test,(solid,_) in zip(check, boxes):
            chosen = test[ids]
            if chosen.any():
                u,v = [nearest(solid,p[chosen],s.size) for p in (a,b)]
                loss[ids[chosen]] |= v < np.minimum(u, .15*s.size)-1.e-7
    return loss


def assess(a, b):
    """Keep the incoming and outgoing step, elbow and finger peaks and the wrist silhouette."""
    lock = np.zeros(len(a), bool)
    better = True
    for k, slack in [(1, .00025), (2, .00005), (3, .00005)]:
        u, v = [norm(np.diff(x, axis=0, n=k)) for x in (a, b)]
        high = np.any(v > u.max(axis=0)+slack, axis=1)
        if high.any():
            for i in range(k+1):
                lock[i:i+len(high)] |= high
        old, new = np.sum(u*u, axis=0), np.sum(v*v, axis=0)
        better &= not (new > old*(1.004 if k == 1 else 1.)).any()
        if k == 1:
            better &= abs(u[:,0].sum()-v[:,0].sum()) < .04*u[:,0].sum()
        if k == 3:
            better &= new[0] < .95*old[0]
    return lock, better


def finish(args, arms, sk, r, p):
    """Bound temporary skin buffers to 16 frames. Never write to a cached solve."""
    from motion_keys_solve import offsets_of
    work = SimpleNamespace(r=r.copy(), p=p, sk=sk, rest=offsets_of(sk), soft_arms=arms,
                           size=args.get("characterScale", 1.), ground=args.get("groundMetres", 0.))
    apply(work)
    return work.r


def apply(s):
    from motion_keys_solve import SIDES,apply as rotate,forward,matrix
    for side, plan in s.soft_arms.items():
        axis, baseline, boxes = plan.axis, plan.baseline, plan.boxes
        _, arm, elbow, hand = SIDES[side]["arm"]
        # Keep three fixed samples on either side of every actual IK change.
        changed = np.max(abs(s.r[:,[arm,elbow]]-baseline),axis=(1,2,3)) >= 1.e-8
        active = ~widen(~plan.active | changed, 3)
        active[:3] = active[-3:] = False
        move = active & plan.eligible
        if not move.any():
            continue
        # Restrict forward kinematics to local windows.
        broad = widen(move,3)
        spans = np.flatnonzero(np.diff(np.r_[False,broad,False])).reshape(-1,2)
        fingers = [j for j in SIDES[side]["fingers"] if s.sk.bone_order_names[j].endswith("End")]
        for a,b in spans:
            sl = slice(a,b)
            if b-a < 10 or b-a > 180:
                continue
            local = s.r[sl].copy()
            world,x = forward(local,s.p[sl],s.sk,s.rest)
            pts = x[:,[elbow,hand,fingers[2]]]
            shoulder,fore = (rotate(world[:,key],axis[sl,i]) for i,key in enumerate((arm,elbow)))
            slope = np.cross(shoulder[:,None],pts-x[:,arm,None])+np.cross(fore[:,None],pts-x[:,elbow,None])
            weight = np.array([.65,1.,.65])[None,:,None]
            allowed = move[sl].copy()
            links = [hand,elbow,*fingers]
            def silhouette(track):
                return np.concatenate((track[:,links], track[:,hand,None]-track[:,arm,None]),axis=1)
            # The first fit is linearized. Recheck exact FK and freeze unsafe frames
            # before each retry, so a blocked frame never receives a partial edit.
            for _ in range(3):
                delta = proposal(pts*weight,slope*weight,allowed)
                delta[delta<.002] = 0.
                if delta.max() < .08:
                    break
                trial = local.copy()
                trial[:,[arm,elbow]] = baseline[sl] @ matrix(axis[sl]*delta[:,None,None])
                trial[delta<=0.] = local[delta<=0.]
                rot,y = forward(trial,s.p[sl],s.sk,s.rest)
                lock, better = assess(silhouette(x),silhouette(y))
                lock |= norm(y[:,links]-x[:,links]).max(axis=1)*s.size > .005
                ok, near = safe_step(s,side,x,y,boxes)
                lock |= ~ok
                if not lock.any() and better:
                    lock |= skin_loss(s,side,(world,x),(rot,y),boxes,near & (delta > 0.))
                if lock.any():
                    allowed &= ~lock
                    continue
                if not better:
                    break
                s.r[sl] = trial
                break
