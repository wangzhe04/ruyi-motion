"""Optional sustained hand contact with the performer's own leg, tested on delivered skin.

Each specified frame is evaluated. Contact requires nearby hand vertices on the
outside of target triangles. A proper crossing of the leg by either the hand or
forearm invalidates it, even outside the requested knee or ankle region. A clear
sample does not prove grip strength, pressure or clearance between frames.
"""
from functools import lru_cache

import numpy as np

import motion_grasp
import motion_grasp_contact
import motion_skin
import motion_surface_trace

BAND = .005
CENTRES = {"knee": ("Shin", .14), "ankle": ("Foot", .10)}
_CHUNK = 24


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _faces(ids):
    data = motion_skin.body()
    local = np.full(len(data["part"]), -1)
    local[ids] = np.arange(len(ids))
    tri = local[data["faces"]]
    return tri[(tri >= 0).all(axis=1)]


@lru_cache(maxsize=2)
def _arm(side):
    # Include the triangles on the wrist seam. Exclude the adjacent upper arm.
    data = motion_skin.body()
    ids = lambda limb: np.flatnonzero(data["part"] == motion_skin.PARTS.index(side+"-"+limb))  # noqa: E731
    hand, arm = ids("hand"), ids("arm")
    forearm = np.flatnonzero(data["owner"][arm] == data["names"].index(side.capitalize()+"ForeArm"))
    triangles = _faces(np.r_[hand, arm[forearm]])
    wrist = (triangles < len(hand)).any(axis=1)
    palm = motion_surface_trace.regions(side)[0]
    region = motion_grasp_contact._regions(side+"-hand")
    weight = motion_grasp._weights(side+"-hand")[palm]
    return forearm, triangles[wrist], triangles[~wrist], palm, weight/weight.sum(), region


@lru_cache(maxsize=2)
def _leg(side):
    # Keep the seam across the ankle in the same mesh.
    data = motion_skin.body()
    ids = [np.flatnonzero(data["part"] == motion_skin.PARTS.index(side+"-"+name)) for name in ("leg", "foot")]
    return _faces(np.concatenate(ids))


def _pairs(lo, hi, lower, upper):
    """Yield every pair of overlapping bounds, bounding temporary storage on close poses."""
    j = np.flatnonzero(((lower <= hi.max(axis=0)) & (upper >= lo.min(axis=0))).all(axis=1))
    if not len(j):
        return
    lower, upper = lower[j], upper[j]
    i = np.flatnonzero(((lo <= upper.max(axis=0)) & (hi >= lower.min(axis=0))).all(axis=1))
    size = max(1, 262144//len(j))
    for k in range(0, len(i), size):
        ids = i[k:k+size]
        mask = lo[ids, 0, None] <= upper[:, 0]
        mask &= hi[ids, 0, None] >= lower[:, 0]
        for d in (1, 2):
            mask &= lo[ids, d, None] <= upper[:, d]
            mask &= hi[ids, d, None] >= lower[:, d]
        a, b = np.nonzero(mask)
        if len(a):
            yield ids[a], j[b]


def _distance(points, tri):
    """Squared point-to-triangle distance and outward half-space, including edges and corners."""
    a, b, c = np.moveaxis(tri, 1, 0)
    e, f, d = b-a, c-a, points-a
    normal = np.cross(e, f)
    sq = _dot(normal, normal)
    u = _dot(np.cross(d, f), normal)
    v = _dot(np.cross(e, d), normal)
    inside = (u >= 0.) & (v >= 0.) & (u+v <= sq) & (sq > 1.e-24)
    signed = _dot(d, normal)

    def edge(x, y):
        w, along = points-x, y-x
        t = np.clip(_dot(w, along)/np.maximum(_dot(along, along), 1.e-24), 0., 1.)
        gap = w-along*t[:, None]
        return _dot(gap, gap)

    gap = np.where(inside, signed*signed/np.maximum(sq, 1.e-24),
                   np.minimum.reduce((edge(a, b), edge(a, c), edge(b, c))))
    return gap, (sq > 1.e-24) & (signed >= -1.e-8*np.sqrt(sq))


def _near(points, triangles, lo, hi):
    nearest = np.full(len(points), np.inf)
    facing = nearest.copy()
    for i, j in _pairs(points, points, lo-BAND, hi+BAND):
        gap, outside = _distance(points[i], triangles[j])
        np.minimum.at(nearest, i, gap)
        np.minimum.at(facing, i[outside], gap[outside])
    return (nearest <= BAND**2) & (facing <= nearest+1.e-16)


def _pierces(one, other):
    """Proper segment through a triangle. Coplanar rubbing or an endpoint alone is not a crossing."""
    a, b, c = np.moveaxis(other, 1, 0)
    e, f = b-a, c-a
    for k in range(3):
        d, along = one[:, k]-a, one[:, (k+1) % 3]-one[:, k]
        p, q = np.cross(along, f), np.cross(d, e)
        denominator = _dot(e, p)
        active = abs(denominator) > 1.e-16
        safe = np.where(active, denominator, 1.)
        u, v, t = _dot(d, p)/safe, _dot(along, q)/safe, _dot(f, q)/safe
        hit = active & (u >= 0.) & (v >= 0.) & (u+v <= 1.) & (t > 1.e-8) & (t < 1.-1.e-8)
        if hit.any():
            i = hit.argmax()
            return one[i, k]+t[i]*along[i]


def _crossing(points, faces, tri, lo, hi):
    # Most triangles are far from the other surface. Reject a whole limb if possible.
    if (points.min(axis=0) > hi.max(axis=0)).any() or (points.max(axis=0) < lo.min(axis=0)).any():
        return None
    a, b, c = (points[ids] for ids in faces.T)
    lower, upper = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    for i, j in _pairs(lower, upper, lo, hi):
        one, two = points[faces[i]], tri[j]
        for x, y in ((one, two), (two, one)):
            where = _pierces(x, y)
            if where is not None:
                return where


def _measure(stage, hand, target, frames, parts):
    """Share the skin, candidates and crossing decisions between all overlapping requests."""
    fore, fingers, sleeve, palm, weights, region = _arm(hand)
    triangles = _leg(target)
    centre = {part: (stage.joint(target.capitalize()+CENTRES[part][0]), CENTRES[part][1]*stage.size)
              for part in parts if part in CENTRES}
    for start in range(0, len(frames), _CHUNK):
        sample = frames[start:start+_CHUNK]
        def skin(name):
            return motion_grasp._points(stage, name, sample)
        hands = skin(hand+"-hand")
        arms = np.concatenate((hands, skin(hand+"-arm")[:, fore]), axis=1)
        legs = np.concatenate((skin(target+"-leg"), skin(target+"-foot")), axis=1)
        if not np.isfinite(arms).all() or not np.isfinite(legs).all():
            raise ValueError("No finite skin.")
        for f, points, arm, leg in zip(sample, hands, arms, legs):
            a, b, c = (leg[ids] for ids in triangles.T)
            lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
            tri = leg[triangles]
            near = _near(points, tri, lo, hi)
            wrist = _crossing(arm, fingers, tri, lo, hi)
            elbow = _crossing(arm[len(points):], sleeve-len(points), tri, lo, hi)
            at = wrist if wrist is not None else elbow
            for part in parts:
                good = near
                if part in centre:
                    joint, radius = centre[part]
                    diff = points-joint[f]
                    good = near & (_dot(diff, diff) <= radius**2)
                pad = good[palm]
                both = np.count_nonzero(good & (region == 1)) >= 2 and np.count_nonzero(good & (region >= 2)) >= 2
                yield part, f, (good.any(), pad.sum() >= 3, both, pad @ weights, wrist is not None, elbow is not None, at)


def _test(row, samples):
    part = row["part"].split("-")[1]
    start, end = row["startFrame"], row["endFrame"]
    values = [samples[part, f] for f in range(start, end)]
    skin, palm, digits, share, hand, arm = np.asarray([v[:-1] for v in values]).T
    evidence = {"skin": skin, "palm": palm, "thumbAndFinger": digits}[row.get("evidence", "skin")]
    passed = (evidence > 0) & (hand == 0) & (arm == 0)
    answer = dict(row, passed=bool(passed.all()), withinFrames=int(passed.sum()), evidenceBandMetres=BAND,
                  skinNearFrames=int(skin.sum()), palmNearFrames=int(palm.sum()), thumbAndFingerFrames=int(digits.sum()),
                  medianPalmShare=round(float(np.median(share)), 8), handCrossFrames=int(hand.sum()),
                  forearmCrossFrames=int(arm.sum()))
    if answer["passed"]:
        return answer
    first = int(np.argmax(~passed))
    after = next((k for k in range(first+1, len(values)) if passed[k]), len(values))
    f, target, control = start+first, row["part"], row["joint"].split("-")[0]+"Hand"
    answer.update(frame=f, missingFrame=f, missingEndFrame=start+after)
    if hand[first] or arm[first]:
        where = "hand or wrist" if hand[first] else "forearm"
        answer.update(at=values[first][-1].round(6).tolist(), why=f"The {where} intersects the leg or foot near {target}.",
                      fix=f"At frame {f} draw {control} outside the leg, adjust swivelDegrees for the elbow, then close the fingers.")
    else:
        wanted = {"palm": "three palm vertices", "thumbAndFinger": "two distal thumb vertices and two on the other fingers",
                  "skin": "a hand vertex"}[row.get("evidence", "skin")]
        answer.update(why=f"Need {wanted} within 5 mm outside {target}.",
                      fix=f"At frame {f} turn {control}.palm toward {target} and approach its skin, keeping the forearm clear.")
    return answer


def checks(stage, rows):
    """A missing reference skin or a failed measurement must never count as a pass."""
    unknown = "Use a finite 77-joint reference skin with rotations to check body contact."
    if not motion_skin.can(stage.sk, stage.tracks) or stage.names != motion_skin.body()["names"]:
        return [dict(r, passed=None, why=unknown) for r in rows]
    groups = {}
    for i, row in enumerate(rows):
        hand, target = (row[k].split("-")[0] for k in ("joint", "part"))
        groups.setdefault((hand, target), []).append(i)
    result = [None]*len(rows)
    for (hand, target), group in groups.items():
        parts = {rows[i]["part"].split("-")[1] for i in group}
        spans = [range(rows[i]["startFrame"], rows[i]["endFrame"]) for i in group]
        frames = np.array(sorted(set().union(*spans)))
        try:
            samples = {(part, f): values for part, f, values in _measure(stage, hand, target, frames, parts)}
            for i in group:
                result[i] = _test(rows[i], samples)
        except (ValueError, IndexError, FloatingPointError):
            for i in group:
                result[i] = dict(rows[i], passed=None, why=unknown)
    return result
