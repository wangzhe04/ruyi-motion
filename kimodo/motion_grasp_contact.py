"""Descriptive skin evidence, independent of the requested grip or its score.

On a single visible collision part, compare facing distal finger patches to the
thumb. An upward-facing palm under a solid is recorded separately. Neither test
can establish friction, force, a secure grasp or support of the object's weight.
"""
from functools import lru_cache

import numpy as np

import motion_grasp as grasp
import motion_rules
import motion_skin


@lru_cache(maxsize=2)
def _regions(hand):
    """Distal two segments of each digit. The hand and four metacarpals form the palm."""
    prefix = hand.split("-")[0].capitalize()+"Hand"
    names = motion_skin.body()["names"]
    region = {prefix: 0}
    for i, digit in enumerate(("Thumb", "Index", "Middle", "Ring", "Pinky"), 1):
        if i > 1:
            region[prefix+digit+"1"] = 0
        for j in (("2", "3") if i == 1 else ("3", "4")):
            region[prefix+digit+j] = i
    return np.array([region.get(names[i], -1) for i in motion_skin.owners(hand)])


def _unit(vectors):
    return vectors/np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1.e-12)


def _opposition(n, frames, digit, distance, normals, surface):
    """One facing patch per digit and frame, all from this same convex part."""
    slot = frames*5+digit-1
    nearest = np.full(n*5, np.inf)
    np.minimum.at(nearest, slot, distance)
    # Reject a lone vertex. Average the closest 1.5 mm of each remaining patch.
    keep = distance <= nearest[slot]+.0015
    group = slot[keep]
    enough = (np.bincount(slot, minlength=n*5) >= 3) & (np.bincount(group, minlength=n*5) >= 2)
    def mean(values):
        answer = np.zeros((n*5, 3))
        np.add.at(answer, group, values[keep])
        answer /= np.maximum(1, np.bincount(group, minlength=n*5))[:, None]
        answer[~enough] = 0.
        return answer.reshape(n, 5, 3)
    at, outward = mean(surface), _unit(mean(normals))
    line = _unit(at[:, :1]-at[:, 1:])
    thumb, other = outward[:, :1], outward[:, 1:]
    # Opposite normals by themselves can include two distant contacts along a long bar.
    across = ((thumb*line).sum(axis=2) > .4) & ((other*line).sum(axis=2) < -.4)
    return np.where(across, (thumb*other).sum(axis=2), 1.)


def _box_normal(solid, points, distance, normal):
    """A zero-length ray has no direction. Only resolve a unique nearest box face."""
    index = np.flatnonzero(abs(distance) <= 1.e-10)
    if not len(index):
        return
    local = (points[index]-solid.middle) @ solid.turned
    faces = abs(abs(local)-solid.half) <= 1.e-9
    usual = faces.sum(axis=1) == 1
    normal[index[usual]] = (faces[usual]*np.sign(local[usual])) @ solid.turned.T


def _margin(points):
    """Least inward distance to hull edge lines, measured from the origin in horizontal metres."""
    from scipy.spatial import ConvexHull, QhullError
    if len(points) < 3 or not np.isfinite(points).all():
        return np.nan
    try:
        hull = ConvexHull(points)
    except QhullError:
        return np.nan
    # Degenerate or nearly collinear samples give no useful footprint.
    if hull.volume <= 1.e-12:
        return np.nan
    return round(float(-hull.equations[:, 2].max()), 9)


class Projection:
    """Only for explicitly requested palmBelow checks on a single identified box."""
    def __init__(self, solids, on, start, end, *, capture=False):
        candidates = [solid for solid in solids if on is None or solid.name == on]
        self.box = candidates[0] if len(candidates) == 1 and candidates[0].shape == "box" else None
        self.start = start
        self.margin = np.full(end-start, np.nan) if self.box else None
        self.points = {} if capture else None

    def record(self, sample, solid, turn, frames, surface):
        if solid is not self.box:
            return
        # Project both the box centre and the *same exposed surface samples*
        # vertically onto world XZ. Translation cancels, tilt does not.
        count = np.bincount(frames, minlength=len(turn))
        for f in np.flatnonzero(count >= 3):
            xz = (surface[frames == f]-solid.middle) @ turn[f].T[:, ::2]
            frame = (sample.start or 0)+int(f)
            self.margin[frame-self.start] = _margin(xz)
            if self.points is not None:
                self.points[frame] = xz

    def summary(self, a, b, clean):
        if self.box is None:
            return dict(measuredFrames=0, unmeasured="Name a single box collision part with onSolid.")
        values = self.margin[a-self.start:b-self.start]
        ok = clean & np.isfinite(values)
        row = dict(solid=self.box.name, eligibleFrames=int(clean.sum()), measuredFrames=int(ok.sum()),
                   insideFrames=int(np.count_nonzero(ok & (values >= 0.))))
        if ok.any():
            at = int(np.argmin(np.where(ok, values, np.inf)))
            row.update(frame=a+at, leastMarginMetres=round(float(values[at]), 9),
                       note="Vertical projection of this box centre onto the palm contact hull. A negative margin is outside. No force or stability test.")
        elif clean.any():
            row["unmeasured"] = "No nondegenerate palm footprint in the contact band."
        else:
            row["unmeasured"] = "No palmBelow frame also passed the whole-hand contact band."
        return row


def collect(stage, hand, sample, solids, turn, points, gap, owner, valid, *, on=None, band_limit=grasp.BAND, projection=None, pairs=None):
    """Consume the current batch of prop-local skin points and closest-part indices in place."""
    regions = _regions(hand)
    n = len(points)
    # At a join between two parts, only credit the exposed surface of the closest one.
    band = np.abs(gap) <= band_limit
    if on is not None:
        band &= np.array([s.name == on for s in solids], bool)[owner]
    handle = (band & np.array([s.kind == "handle" for s in solids])[owner]).any(axis=1)
    thumb = band[:, regions == 1].any(axis=1)
    wide, strict, below = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    fi, vi = np.nonzero(band & valid[:, None] & (regions >= 0))
    if len(fi):
        outward = _unit(motion_skin._every(hand).normals_at(stage.turned[sample])[fi, vi])
        for i, solid in enumerate(solids):
            here = owner[fi, vi] == i
            if not here.any():
                continue
            f, v, skin = fi[here], vi[here], outward[here]
            p, d = points[f, v], gap[f, v]
            q = solid.surface(p)
            normal = _unit((p-q)*np.sign(d)[:, None])
            if solid.shape == "box" and motion_rules.rule() >= 41:
                _box_normal(solid, p, d, normal)
            world = (turn[f] @ normal[:, :, None])[:, :, 0]
            facing = (world*skin).sum(axis=1) < -.3
            palm = facing & (regions[v] == 0) & (skin[:, 1] > .5) & (world[:, 1] < -.5)
            below |= np.bincount(f[palm], minlength=n) >= 3
            if projection is not None:
                projection.record(sample, solid, turn, f[palm], q[palm])
            use = facing & (regions[v] > 0)
            if solid.shape == "ring" or not (regions[v[use]] == 1).any():
                continue
            dots = _opposition(n, f[use], regions[v[use]], d[use], normal[use], q[use])
            wide = np.maximum(wide, (dots <= -.5).sum(axis=1))
            facing_pairs = dots <= -np.sqrt(.75)
            if pairs is not None and solid.name == on:
                pairs[sample] |= facing_pairs
            strict = np.maximum(strict, facing_pairs.sum(axis=1))
    if on is not None:
        return np.column_stack((handle, thumb, wide, strict, below, band.any(axis=1)))
    return np.column_stack((handle, thumb, wide, strict, below))


def _hold(study, name, hand, a, b):
    row = dict(object=name, joint=hand, startFrame=a, endFrame=b)
    series = study.measure(name, hand)
    if series is None:
        return dict(row, unmeasured="A human hand skin and visible collision parts are needed.")
    stage, solids = study.stage, series["parts"]
    turn, at = stage.moving[name]
    # Solid coordinates are the authored pose at zero angle. Placed.way
    # maps home onto at[f], so home itself is already in solid coordinates.
    origin = np.asarray(stage.homes.get(name, at[0]), float)
    distances = [float(s.distance(origin[None], within=np.inf)[0]) for s in solids]
    i = int(np.argmin(distances))
    palm = stage.palms[hand.split("-")[0]][0][a]
    row.update(palmOffsetMetres=np.round(turn[a].T @ (palm-at[a]), 6).tolist(),
               originSolid=solids[i].name, originMetres=round(distances[i], 6))
    if "contact" not in series:
        series = grasp._series(stage, name, hand, a, b, solids, collect=True)
    if series is None or series["contact"] is None:
        return dict(row, unmeasured="Could not measure finger and palm patches.")
    samples = series["contact"][a-series["first"]:b-series["first"]]
    counts = np.count_nonzero(samples, axis=0)
    maximum = int(samples[:, 2].max())
    row.update(zip(("handleNearFrames", "thumbNearFrames", "opposed120Frames", "opposed150Frames",
                    "palmBelowFrames"), counts.tolist()), maxOpposingDigits=maximum)
    return row


def observe(study):
    """Holds first, then any other declared touch intervals, in the study's absolute frame window."""
    result = []
    for name, hand, a, b in dict.fromkeys(study.holds+study.touches):
        try:
            result.append(_hold(study, name, hand, a, b))
        except (ImportError, FileNotFoundError, ValueError, ArithmeticError):
            result.append(dict(object=name, joint=hand, startFrame=a, endFrame=b,
                               unmeasured="Cannot measure the hand patches against this shape."))
    return result
