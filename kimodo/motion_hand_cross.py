"""Triangle intersection checks for opposite hands and arms on the 77-joint skin.

An intersection is a proper cut of two surfaces, never contact alone. Distances are
local estimates at skin vertices, not the depth of the whole solid overlap.
Intervals use the first and last positive sample, both inclusive. Fast intervals
are sampled more densely and identified if the requested density exceeds the cap.
"""
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

import motion_body_touch as mesh
import motion_grasp
import motion_keys_solve as solver
import motion_skin


PAIRS = (("left-hand", "right-hand"), ("left-hand", "right-arm"), ("right-hand", "left-arm"))
_CHUNK = 16


@dataclass(frozen=True)
class Patch:
    faces: np.ndarray
    names: tuple


@lru_cache(maxsize=4)
def _patch(side, hand):
    data = motion_skin.body()
    ids = [np.flatnonzero(data["part"] == motion_skin.PARTS.index(side+"-"+s)) for s in ("hand", "arm")]
    faces = mesh._faces(np.concatenate(ids))
    seam = (faces < len(ids[0])).any(axis=1)
    source = faces[seam if hand else ~seam]
    used, remap = np.unique(source, return_inverse=True)
    names = tuple(data["names"][int(k)] for k in data["owner"][np.concatenate(ids)[used]])
    return Patch(remap.reshape(source.shape), names), used


def _along(triangles, signed):
    """Segment clipped by the opposite triangle's plane. Call only for true straddles."""
    vertices = np.where(signed > 0., 1, 0)
    # Use the vertex whose sign occurs only once. A point exactly on the plane
    # joins the non-positive pair, yielding a segment ending at that point.
    odd = np.where((vertices.sum(axis=1) == 1)[:, None], vertices, 1-vertices).argmax(axis=1)
    ii = np.arange(len(odd))
    a = triangles[ii, odd]
    ea = signed[ii, odd]
    def cut(j):
        k = (odd+j) % 3
        t = ea/(ea-signed[ii, k])
        return a+(triangles[ii, k]-a)*t[:, None]
    return cut(1), cut(2)


def _cut(one, other, eps):
    """Require both faces to straddle each other and overlap for positive length."""
    a = np.cross(one[:, 1]-one[:, 0], one[:, 2]-one[:, 0])
    b = np.cross(other[:, 1]-other[:, 0], other[:, 2]-other[:, 0])
    d1 = np.einsum("nij,nj->ni", one-other[:, :1], b)
    d2 = np.einsum("nij,nj->ni", other-one[:, :1], a)
    ea, eb = np.linalg.norm(a, axis=1)*eps, np.linalg.norm(b, axis=1)*eps
    ids = np.flatnonzero((d1.min(1) < -eb) & (d1.max(1) > eb) & (d2.min(1) < -ea) & (d2.max(1) > ea))
    if not len(ids):
        return None
    u, v = _along(one[ids], d1[ids])
    w, z = _along(other[ids], d2[ids])
    delta = v-u
    distance = np.linalg.norm(delta, axis=1)
    axis = delta/np.maximum(distance[:, None], 1.e-15)
    lo = mesh._dot(axis, w-u)
    hi = mesh._dot(axis, z-u)
    start = np.maximum(0., np.minimum(lo, hi))
    end = np.minimum(distance, np.maximum(lo, hi))
    active = np.flatnonzero(end-start > eps)
    if not len(active):
        return None
    return u[active]+axis[active]*((start[active]+end[active])*.5)[:, None], ids[active]


def _tri(points, patch, lower, upper):
    a,b,c = (points[v] for v in patch.faces.T)
    lo = np.minimum(np.minimum(a,b),c)
    hi = np.maximum(np.maximum(a,b),c)
    keep = ((hi >= lower) & (lo <= upper)).all(axis=1)
    return patch.faces[keep], lo[keep], hi[keep]


def _location(points, one, faces, hit):
    ids = faces
    index = ids[np.argmin(np.sum((points[ids]-hit)**2,axis=1))]
    return one.names[int(index)]


def _estimate(points, one, against, other, cuts, limit):
    """Nearest oriented triangle to exposed local vertices. Exclude ties on the outside."""
    # Include every cut on this pair, including a second finger further away.
    within = np.flatnonzero(((points >= cuts.min(0)-limit) & (points <= cuts.max(0)+limit)).all(axis=1))
    distance, nearby = cKDTree(cuts, balanced_tree=False).query(points[within], p=np.inf)
    candidates = within[distance <= limit]
    if not len(candidates):
        return None
    p = points[candidates]
    # The closest vertex bounds the distance to a closest face. It may be on a
    # neighbouring narrow finger rather than on the faces crossed first.
    radius = cKDTree(against, balanced_tree=False).query(p)[0]+1.e-10
    faces, lo, hi = _tri(against, other, (p-radius[:,None]).min(0), (p+radius[:,None]).max(0))
    if not len(faces):
        return None
    nearest = np.full(len(p), np.inf)
    outside = nearest.copy()
    closest = np.full(len(p), -1, int)
    a, b, c = (against[k] for k in faces.T)
    normal = np.cross(b-a, c-a)
    square = mesh._dot(normal, normal)
    cutoff = -1.e-8*np.sqrt(square)
    for i,j in mesh._pairs(p-radius[:,None], p+radius[:,None], lo, hi):
        # _pairs keeps every candidate face of a given point in one batch.
        # To be inside, at least one face within the nearest-vertex radius
        # must face inward at that point. Match _distance on degenerate faces.
        inward = (mesh._dot(p[i]-a[j], normal[j]) < cutoff[j]) | (square[j] <= 1.e-24)
        x, y = i[inward], j[inward]
        excess = np.maximum(0., np.maximum(p[x]-hi[y], lo[y]-p[x]))
        possible = x[mesh._dot(excess, excess) <= radius[x]**2]
        if not len(possible):
            continue
        # Keep all faces of each surviving point. Outward ties still veto it.
        keep = np.bincount(possible, minlength=len(p))[i] > 0
        i, j = i[keep], j[keep]
        d, free = mesh._distance(p[i], against[faces[j]])
        np.minimum.at(nearest, i, d)
        np.minimum.at(outside, i[free], d[free])
        match = nearest[i] == d
        closest[i[match]] = j[match]
    use = (closest >= 0) & (outside > nearest+1.e-16)
    if not use.any():
        return None
    k = int(np.argmax(np.where(use, nearest, -1.)))
    face = faces[closest[k]]
    return float(np.sqrt(nearest[k])), one.names[candidates[k]], _location(against, other, face, p[k]), int(nearby[distance <= limit][k])


def crossing(p, one, q, other, *, depth=False, scale=1.):
    """First non-tangential cut in this pair. p, q are the surfaces' vertices in world metres."""
    lower = np.maximum(p.min(0), q.min(0))
    upper = np.minimum(p.max(0), q.max(0))
    if np.any(lower > upper):
        return None
    a, alo, ahi = _tri(p, one, lower, upper)
    b, blo, bhi = _tri(q, other, lower, upper)
    if not len(a) or not len(b):
        return None
    cuts = []
    for i, j in mesh._pairs(alo, ahi, blo, bhi):
        found = _cut(p[a[i]], q[b[j]], scale*1.e-8)
        if found is None:
            continue
        hit, k = found
        cuts.append((hit, i[k], j[k]))
        if not depth:
            break
    if not cuts:
        return None
    points, first, second = (np.concatenate(block) for block in zip(*cuts))
    peak, row = 0, {}
    if depth:
        for x,u,y,v in ((p,one,q,other),(q,other,p,one)):
            estimate = _estimate(x,u,y,v,points,.028*scale)
            if estimate is not None and estimate[0] > row.get("depthEstimateMetres", 0.):
                value, cause, tissue, peak = estimate
                row.update(depthEstimateMetres=round(value,7), insideBone=cause, surfaceBone=tissue)
    hit = points[peak]
    return dict(row, point=hit.tolist(), bone=_location(p,one,a[first[peak]],hit),
                otherBone=_location(q,other,b[second[peak]],hit))


class Sampler:
    """Forward kinematics on demand, with the same interpolation as the other interval checks."""
    def __init__(self, stage):
        self.stage = stage
        self.rest = solver.offsets_of(stage.sk)

    def sample(self, ticks, parts):
        stage = self.stage
        t = np.asarray(ticks,float)
        base = np.floor(t).astype(int)
        positions = stage.xyz[base].copy()
        global_r = stage.turned[base].copy()
        mid = t != base
        if mid.any():
            i = base[mid]
            f = t[mid]-i
            relative = stage.local[i].swapaxes(-1,-2) @ stage.local[i+1]
            vectors = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(*relative.shape[:-2],3)
            rotations = Rotation.from_rotvec((vectors*f[:,None,None]).reshape(-1,3)).as_matrix()
            joints = stage.local[i] @ rotations.reshape(relative.shape)
            root = stage.root[i]+(stage.root[i+1]-stage.root[i])*f[:,None]
            global_r[mid], positions[mid] = solver.forward(joints,root,stage.sk,self.rest*stage.size)
        small = SimpleNamespace(xyz=positions, turned=global_r, size=stage.size)
        rows = {}
        for side in ("left","right"):
            names = [side+"-hand",side+"-arm"]
            if not any(n in parts for n in names):
                continue
            region = np.concatenate([motion_grasp._points(small,n,np.arange(len(t))) for n in names],axis=1)
            for k, part in enumerate(names):
                if part in parts:
                    rows[part] = region[:,_patch(side,k==0)[1]]
        return rows


def _ranges(x, bounds=None):
    low, high = bounds if bounds is not None else (x.min(axis=1), x.max(axis=1))
    delta = np.diff(x, axis=0)
    return (np.minimum(low[:-1], low[1:]), np.maximum(high[:-1], high[1:]),
            delta.min(axis=1), delta.max(axis=1))


def _density(one, other, scale, cap, changes, *, ranges=None):
    """Subdivide half intervals only where opposing swept patches approach at speed."""
    first, second = ranges if ranges is not None else (_ranges(one), _ranges(other))
    low, high, lo1, hi1 = first
    bot, top, lo2, hi2 = second
    travel = np.linalg.norm(np.maximum(hi1-lo2, hi2-lo1), axis=1)
    margin = (.003*scale+.2*travel)[:,None]
    close = ((high+margin >= bot) & (top+margin >= low)).all(axis=1)
    required = np.where(close, np.maximum(1,np.ceil(travel/(.006*scale)).astype(int)), 1)
    # Crossing onset and release need a midpoint even on a slow approach. Also
    # sample a slow pass when the boxes sweep across each other without a hit.
    refine = changes | (close & (travel > .0015*scale))
    required[refine] = np.maximum(required[refine], 2)
    return np.minimum(required,cap),required>cap


def _spans(times, samples, joint, other):
    runs = np.flatnonzero(np.diff(np.r_[False,[v is not None for v in samples],False])).reshape(-1,2)
    result = []
    for start,end in runs:
        group = samples[start:end]
        peak = max(range(len(group)),key=lambda i:group[i].get("depthEstimateMetres",0.))
        ids = times[start:end]
        row = dict(joint=joint, other=other, firstFrame=float(ids[0]), lastFrame=float(ids[-1]),
                   frame=float(ids[peak]), sampledHits=len(group), wholeFrames=int((ids==np.floor(ids)).sum()), **group[peak])
        result.append(row)
    return result


def scan(sampler, first, end, scale, patches, pairs, *, depth=True, max_substeps=16, stop=False):
    """Samples in [first,end). max_substeps bounds subdivisions per frame, minimum 2.

    The boolean guard may exit on any witness. A capped no-hit result is
    unresolved. Full reports distinguish absent cuts from undersampling.
    """
    if (type(max_substeps) is not int or not 2 <= max_substeps <= 32 or max_substeps % 2 or
            first < 0 or end <= first or not np.isfinite(scale) or scale <= 0.):
        raise ValueError("Use an ordered window and an even temporal cap of 2..32.")
    records = {pair:{} for pair in pairs}
    tested = dense = 0
    limited = set()
    parts = sorted({p for pair in pairs for p in pair})
    def boxes(packet):
        return {k:(v.min(axis=1),v.max(axis=1)) for k,v in packet.items()}

    def inspect(times, packet, extra, bounds):
        nonlocal tested, dense
        if not all(np.isfinite(packet[k]).all() for k in parts):
            raise ValueError("Non-finite skin.")
        for one,other in pairs:
            p,q = packet[one],packet[other]
            lo,hi = bounds[one]
            a,b = bounds[other]
            close = ((hi>=a)&(b>=lo)).all(axis=1)
            for i,t in enumerate(times):
                if t in records[one,other]:
                    continue
                value = None
                if close[i]:
                    tested += 1
                    value = crossing(p[i],patches[one],q[i],patches[other],depth=depth,scale=scale)
                records[one,other][t] = value
                if stop and value is not None:
                    return dict(joint=one,other=other,frame=float(t),**value)
        if extra:
            dense += len(times)
    for start in range(first,end,_CHUNK):
        last = min(start+_CHUNK,end-1)
        times = np.arange(2*start,2*last+1)*.5
        packet = sampler.sample(times,parts)
        bounds = boxes(packet)
        found = inspect(times,packet,False,bounds)
        if found is not None:
            return found
        if max_substeps==2 or len(times)<2:
            continue
        # Reuse per-limb bounds and travel on all pairs within this packet.
        ranges = {k:_ranges(packet[k], bounds[k]) for k in parts}
        counts = []
        for a,b in pairs:
            state = np.array([records[a,b][t] is not None for t in times])
            count, skipped = _density(packet[a],packet[b],scale,max_substeps//2,np.diff(state),
                                      ranges=(ranges[a],ranges[b]))
            counts.append(count)
            limited.update(float(t) for t in times[:-1][skipped])
        extra = [t+.5*k/n for t,n in zip(times[:-1],np.maximum.reduce(counts)) for k in range(1,n)]
        for offset in range(0,len(extra),2*_CHUNK):
            sub = extra[offset:offset+2*_CHUNK]
            more = sampler.sample(sub,parts)
            found = inspect(sub,more,True,boxes(more))
            if found is not None:
                return found
    if stop:
        return dict(frame=min(limited), unresolved=True) if limited else None
    events = []
    for (one,other),values in records.items():
        times = np.array(sorted(values))
        events += _spans(times,[values[t] for t in times],one,other)
    events.sort(key=lambda row:(row["firstFrame"],row["joint"],row["other"]))
    return dict(events=events,narrowPairs=tested,extraSamples=dense,
                samples=(end-first)*2-1+dense,cappedHalfIntervals=sorted(limited))


def inspect(stage,first=0,end=None,*,pairs=PAIRS,depth=True,max_substeps=16,stop=False):
    """Report cuts on the requested pairs. With stop=True, return a witness, an unresolved interval, or None."""
    end = stage.n if end is None else end
    pairs = tuple(pairs)
    if (end > stage.n or stage.local is None or stage.local.shape[1] != 77 or not pairs
            or any(pair not in PAIRS for pair in pairs)):
        raise ValueError("Use the delivered 77-joint rotation track, supported pairs and an in-range window.")
    patches = {part:_patch(part.split("-")[0],part.endswith("-hand"))[0] for pair in pairs for part in pair}
    return scan(Sampler(stage),first,end,stage.size,patches,pairs,depth=depth,max_substeps=max_substeps,stop=stop)
