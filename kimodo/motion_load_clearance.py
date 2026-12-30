"""A held rigid object and the other solids of a keyframe take, in scene metres.

Test the delivered transforms, including their translations and turns between keys.
Separation of oriented boxes and of parallel round sections is exact at a sample.
For other pairs only report a point proved inside both solids. The absence of a
finding is not proof of clearance between samples, or for a load without geometry.
"""
from functools import cached_property, lru_cache

import numpy as np

from motion_solids import Solid
from motion_throw import home_of


TOLERANCE = .005                    # reference metres of placement error, above the softness of both materials
SPACING = .02                       # target relative travel between tests, in reference metres
SUBSTEPS = 12                       # samples per frame at most
LIMIT = 24


def norm(v):
    return np.linalg.norm(v, axis=-1)


def dot(a, b):
    return (a*b).sum(axis=-1)


def sample_times(scene, solids, count, scale):
    """Choose a common time grid for both sides of a collision. A distant tip may move quickly about a stationary grip."""
    from scipy.spatial.transform import Rotation
    if count == 1:
        return np.array([0]), np.array([0.]), {name: (r, p-r @ home) for name, (r, p, home) in scene.items()}
    fastest, next_fastest = np.zeros((2, count-1))
    turns = {}
    for name, (turn, at, home) in scene.items():
        radius = max(float(norm(s.corners-home).max()) for s in solids if s.carrier == name)
        angles = Rotation.from_matrix(turn[:-1].transpose(0, 2, 1) @ turn[1:]).as_rotvec()
        turns[name] = angles
        speed = norm(np.diff(at, axis=0))+radius*norm(angles)
        next_fastest = np.maximum(next_fastest, np.minimum(fastest, speed))
        fastest = np.maximum(fastest, speed)
    # Two moving pieces can meet between samples even when neither one travels a full grid interval.
    travel = fastest+next_fastest
    steps = np.r_[np.clip(np.ceil((travel/(SPACING*scale)).round(6)), 1, SUBSTEPS).astype(int), 1]
    frames = np.repeat(np.arange(count), steps)
    fraction = (np.arange(len(frames))-(np.cumsum(steps)-steps)[frames])/steps[frames]
    between = fraction > 0
    k, t = frames[between], fraction[between, None]
    sampled = {}
    for name, (turn, at, home) in scene.items():
        r, p = turn[frames].astype(float), at[frames].astype(float)
        if len(k):
            r[between] = r[between] @ Rotation.from_rotvec(turns[name][k]*t).as_matrix()
            p[between] += (at[k+1]-at[k])*t
        sampled[name] = r, p-r @ home
    return frames, fraction, sampled


class Body:
    """Centre, enclosing extents and local axes of one rigid part at the shared samples."""

    def __init__(self, s, scene):
        self.s = s
        self.turn, self.shift = scene.get(s.carrier, (np.eye(3)[None], np.zeros((1, 3))))
        self.center = self.turn @ s.middle+self.shift
        if s.shape == "box":
            self.axes = self.turn @ s.turned
            self.half = np.abs(self.axes) @ s.half
        elif s.shape == "convex":
            self.half = np.abs(self.turn) @ np.abs(s.points-s.middle).max(axis=0)
        elif s.shape == "ring":
            self.half = np.full((1, 3), s.radius+s.rim)
        else:
            self.length = np.linalg.norm(s.b-s.a)/2
            self.axis = self.turn @ ((s.b-s.a)/max(2*self.length, 1e-12))
            self.half = np.abs(self.axis)*self.length+s.radius

    @cached_property
    def probes(self):
        """Points in the actual volume. In particular the centre of a ring and corners of a round envelope are not material."""
        s = self.s
        if s.shape == "ring":
            from motion_solids import across
            a, b = across(s.axis)
            return np.array([s.middle+s.radius*(a*np.cos(t)+b*np.sin(t)) for t in np.arange(24)*np.pi/12])
        if s.shape == "capsule":
            return np.linspace(s.a, s.b, 17)
        if s.shape == "box":
            return s.middle+(np.indices((3, 3, 3)).reshape(3, -1).T-1)*s.half @ s.turned.T
        if s.shape == "convex":
            return np.vstack((s.points, s.points.mean(0)))
        return np.vstack((s.corners, (s.corners[:12]+s.corners[12:])/2, s.a, s.middle, s.b))

    def inside(self, other, indices):
        """A lower bound from material of this shape found inside the other, in its local axes."""
        mine, theirs = (indices if body.s.carrier else 0 for body in (self, other))
        points = self.probes @ self.turn[mine].swapaxes(-1, -2)
        points = points+(self.shift[mine]-other.shift[theirs])[..., None, :]
        local = points @ other.turn[theirs]
        # A capsule and a ring contain a solid ball about each point on their centre line.
        reach = self.s.radius if self.s.shape == "capsule" else self.s.rim if self.s.shape == "ring" else 0.
        return reach-other.s.distance(local, within=reach).min(axis=1)


def boxes(a, b, i, j, delta):
    """Overlap along the 6 face normals and 9 edge cross products of two boxes."""
    u, v = a.axes[i], b.axes[j]
    depth = np.full(len(i), np.inf)
    for x in range(3):
        for axis in (u[:, :, x], v[..., :, x], *(np.cross(u[:, :, x], v[..., :, y]) for y in range(3))):
            length = norm(axis)
            along = np.abs(axis[..., None, :] @ u) @ a.s.half + np.abs(axis[..., None, :] @ v) @ b.s.half
            overlap = along[..., 0]-np.abs(dot(delta, axis))
            depth = np.minimum(depth, np.where(length > 1e-8, overlap/np.maximum(length, 1e-8), np.inf))
    return depth


def round_sections(a, b, i, j, delta):
    """Cylinder and parallel cylinder, or cylinder perpendicular to a box face. Return NaN for a skew pair."""
    axis = a.axis[i]
    if b.s.shape == "cylinder":
        straight = np.abs(dot(axis, b.axis[j])) > 1-1e-12
        height = dot(delta, axis)
        radial = a.s.radius+b.s.radius-norm(delta-axis*height[:, None])
        return np.where(straight, np.minimum(radial, a.length+b.length-np.abs(height)), np.nan)
    local = b.axes[j]
    along = np.abs((axis[..., None, :] @ local)[..., 0, :])
    normal = np.argmax(along, axis=1)
    edges = np.abs((delta[:, None] @ local)[:, 0])-b.s.half
    rows = np.arange(len(delta))
    height = a.length-edges[rows, normal]
    edges[rows, normal] = -np.inf
    radial = a.s.radius-norm(np.maximum(0., edges))-np.minimum(0., edges.max(axis=1))
    return np.where(along.max(axis=1) > 1-1e-12, np.minimum(radial, height), np.nan)


def penetration(a, b, indices):
    """Positive only for penetration. The first body moves, the other may stand still."""
    i, j = indices, indices if b.s.carrier else 0
    delta = a.center[i]-b.center[j]
    if a.s.shape == b.s.shape == "box":
        return boxes(a, b, i, j, delta)
    if a.s.shape == "cylinder" and b.s.shape in ("cylinder", "box"):
        depth = round_sections(a, b, i, j, delta)
    elif b.s.shape == "cylinder" and a.s.shape == "box":
        depth = round_sections(b, a, j, i, -delta)
    else:
        depth = np.full(len(i), np.nan)
    unknown = np.isnan(depth)
    if unknown.any():
        part = i[unknown]
        depth[unknown] = np.maximum(a.inside(b, part), b.inside(a, part))
    return depth


def _finding(a, b, hold, times, depth, limit):
    start, stop = int(times[0]), int(np.ceil(times[-1]))+1
    peak = int(depth.argmax())
    when = float(times[peak])
    name = a.s.carrier
    fix = f"Add a key for {hold['joint']} before frame {int(when)} to take the whole of {name} around {b.s.name}."
    if b.s.carrier:
        fix = f"Move {name} past {b.s.carrier} at a different time, or change the path of {hold['joint']} near frame {int(when)}."
    elif b.s.shape == "box" and b.s.half[1] < min(b.s.half[0], b.s.half[2]) and abs(b.s.turned[1, 1]) > .99:
        fix = f"Pull the whole of {name} past the edge of {b.s.name} before changing height. Add a low or high hand key near frame {int(when)}."
    if start == hold["startFrame"] and times[0] == start:
        fix = f"Check the pickup pose and the starting positions of {a.s.name} and {b.s.name} at frame {start}."
    row = dict(object=name, solid=a.s.name, obstacle=b.s.name, joint=hold["joint"], startFrame=start, endFrame=stop, peakFrame=int(when),
               depthMetres=round(float(depth[peak]), 5), toleranceMetres=round(limit, 5), fix=fix)
    if b.s.carrier:
        row["otherObject"] = b.s.carrier
    if when != int(when):
        row.update(betweenFrames=[int(when), int(when)+1], fraction=round(when-int(when), 4))
    return row


def collisions(args, moving, count, *, window=None):
    """Compare each held solid with separate obstacles. A window selects frames of the full tracks, keeping absolute frame numbers."""
    start, end = (0, count) if window is None else (max(0, window[0]), min(count, window[1]))
    if start >= end:
        return []
    size = args.get("characterScale", 1.)
    shapes = [Solid(row) for row in args.get("obstacles", ()) if not row.get("ghost")]
    names = {s.carrier for s in shapes if s.carrier in moving}
    objects = {o["name"]: o for o in args.get("objects", ()) if o["name"] in names}
    if not any(o.get("held") for o in objects.values()) or len({s.carrier for s in shapes}) <= 1:
        return []
    # Slice before interpolating. The transition into the first frame and out of the last belongs to neither endpoint.
    scene = {name: (moving[name][0][start:end], moving[name][1][start:end], home_of(obj)) for name, obj in objects.items()}
    frames, fraction, samples = sample_times(scene, shapes, end-start, size)
    frames += start
    solids = [s for s in shapes if s.carrier is None or s.carrier in objects]

    @lru_cache(maxsize=max(2, 800000//len(frames)))        # Bound the total number of cached shape samples on long clips.
    def placed(s):
        return Body(s, samples)

    times = frames+fraction
    spans, snaps = {}, {}
    for name, obj in objects.items():
        active = np.full(len(frames), -1)
        for i, hold in enumerate(obj.get("held", ())):
            active[(hold["startFrame"] <= times) & (times <= hold["endFrame"]-1)] = i
        spans[name] = active
        snaps[name] = (fraction > 0) & np.isin(frames+1, [h["startFrame"] for h in obj.get("held", ()) if h.get("snap")])
    def rank(row):
        return -row["depthMetres"], row["peakFrame"]

    out = []
    for piece in solids:
        owner = piece.carrier
        if owner is None or not objects[owner].get("held"):
            continue
        a = placed(piece)
        for obstacle in solids:
            other = obstacle.carrier
            if owner == other:
                continue
            b = placed(obstacle)
            # Where two hands carry different things, count their collision once. Never sweep across a snap.
            active = spans[owner] >= 0
            if other is not None:
                active &= ~snaps[other]
                if other < owner:
                    active &= spans[other] < 0
            limit = TOLERANCE*size+a.s.soft+b.s.soft
            possible = active & np.all(np.abs(a.center-b.center) < a.half+b.half-limit, axis=1)
            ii = np.flatnonzero(possible)
            if not len(ii):
                continue
            depth = np.zeros(len(times))
            for first in range(0, len(ii), 1024):
                part = ii[first:first+1024]
                depth[part] = penetration(a, b, part)
            hits = np.flatnonzero(depth > limit+1e-7)
            if not len(hits):
                continue
            breaks = (np.diff(hits) > 1) | (np.diff(spans[owner][hits]) != 0)
            for group in np.split(hits, np.flatnonzero(breaks)+1):
                hold = objects[owner]["held"][spans[owner][group[0]]]
                out.append(_finding(a, b, hold, times[group], depth[group], limit))
                if len(out) >= 2*LIMIT:
                    out = sorted(out, key=rank)[:LIMIT]
    return sorted(out, key=rank)[:LIMIT]


def measure(args, tracks, sk):
    """Use scene metres, the delivered hand and the very same object tracks as the body clearance check."""
    import motion_keys_solve as solver
    loaded = {obj["name"] for obj in args.get("objects", ()) if obj.get("held")}
    if not loaded or not any(row.get("object") in loaded and not row.get("ghost") for row in args.get("obstacles", ())):
        return []
    count = len(tracks["root_positions"])
    moving = solver.tracks_of(args, count, solver.carried_by(tracks, sk, args.get("characterScale", 1.)))
    return collisions(args, moving, count)
