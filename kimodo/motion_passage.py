"""Check passage through a named opening. Straight chords between skin samples, relative to each solid."""
from dataclasses import dataclass

import numpy as np

import motion_skin


@dataclass
class Opening:
    across: np.ndarray
    normal: np.ndarray
    left: float
    right: float
    near: float
    far: float
    plane: float
    low: float
    high: float


def opening(left, right):
    """Two static boxes flank the opening. Their edges must be parallel and overlap in height and depth."""
    if any(s.shape != "box" or s.carrier or abs(s.turned[1, 1]) < .9999999 for s in (left, right)):
        return
    delta = right.middle-left.middle
    dx = delta @ left.turned[:, [0, 2]]
    axis = left.turned[:, 2*int(np.argmax(abs(dx)))]
    axis = axis*np.sign(delta @ axis)
    normal = np.cross(axis, [0., 1., 0.])
    if abs(right.turned.T @ axis).max() < .9999999:
        return
    a, b = (s.corners @ np.column_stack((axis, [0., 1., 0.], normal)) for s in (left, right))
    low = np.maximum(a.min(axis=0), b.min(axis=0))
    high = np.minimum(a.max(axis=0), b.max(axis=0))
    if low[1] < high[1] and low[2] < high[2] and a[:, 0].max() < b[:, 0].min():
        return Opening(axis, normal, a[:, 0].max(), b[:, 0].min(), min(a[:, 2].min(), b[:, 2].min()),
                       max(a[:, 2].max(), b[:, 2].max()), (low[2]+high[2])/2, low[1], high[1])


def _occupied(hips, chest, lo, hi):
    """Every subinterval during which some part of the moving spine lies in the slab."""
    tracks = np.stack((hips, chest), axis=1)
    for i, (p, q) in enumerate(zip(tracks, tracks[1:])):
        if max(p.max(), q.max()) < lo or min(p.min(), q.min()) > hi:
            continue
        delta = q-p
        edges = [0., 1.]
        for origin, step in zip(p, delta):
            if abs(step) > 1.e-12:
                edges.extend(t for t in ((lo-origin)/step, (hi-origin)/step) if 0. < t < 1.)
        edges.sort()
        for u, v in zip(edges, edges[1:]):
            point = p+delta*((u+v)*.5)
            if point.min() <= hi and point.max() >= lo:
                yield i, u, v


def posture(stage, gate, a, b):
    """Least turn of the shoulder line while the spine crosses the jambs, including interpolated entry and exit."""
    axis, normal = gate.across, gate.normal
    shoulders = (stage.joint("LeftArm")-stage.joint("RightArm"))[a:b]
    side, forward = shoulders @ normal, shoulders @ axis
    chest = stage.joint("Chest")[a:b]
    result, least = {}, None
    d = gate.plane
    for label, p in (("pelvis", stage.root[a:b]), ("chest", chest)):
        x, z = p @ axis, p @ normal
        passage = np.flatnonzero((z[:-1]-d)*(z[1:]-d) <= 0.)
        if not len(passage):
            return dict(crosses=False, why="The spine did not cross the plane between the jambs.")
        j = int(passage[0])
        t = float((d-z[j])/(z[j+1]-z[j])) if z[j] != z[j+1] else 0.
        where = x[j]+t*(x[j+1]-x[j])
        height = p[j, 1]+t*(p[j+1, 1]-p[j, 1])
        result[label+"Crossing"] = round(a+j+t, 5)
        if not gate.left <= where <= gate.right or not gate.low <= height <= gate.high:
            return dict(result, crosses=False, why="The spine crosses outside the opening.")
    padding = .12*stage.size
    for i, lo, hi in _occupied(stage.root[a:b] @ normal, chest @ normal, gate.near-padding, gate.far+padding):
        # On a line segment the projected direction turns monotonically, but it can cross zero.
        ds, df = side[i+1]-side[i], forward[i+1]-forward[i]
        close = np.clip(-(side[i]*ds+forward[i]*df)/max(1.e-12, ds*ds+df*df), lo, hi)
        if np.hypot(side[i]+close*ds, forward[i]+close*df) < .04*stage.size:
            return dict(result, crosses=None, why="The horizontal shoulder axis is undefined near the opening.")
        probes = [lo, hi]
        if abs(ds) > 1.e-12 and lo < -side[i]/ds < hi:
            probes.append(-side[i]/ds)
        for s in probes:
            angle = np.degrees(np.arctan2(abs(side[i]+s*ds), abs(forward[i]+s*df)))
            entry = float(angle), float(a+i+s)
            if least is None or entry < least:
                least = entry
    if least is None:
        return dict(result, crosses=None, why="No duration in the doorway to measure the turn.")
    return dict(result, crosses=True, leastSideDegrees=round(least[0], 5), sideFrame=round(least[1], 5))


class Sweep:
    """Find the closest skin chord. An endpoint distance minus intervening travel is a conservative lower bound."""
    def __init__(self, margin):
        # Zero requested clearance still excludes exact contact.
        self.margin = margin if margin > 0 else 1.e-9
        self.best = margin+.03
        self.hit = None
        self.uncertain = False

    def observe(self, solid, points, f, vertex, weight):
        gap = solid.distance(points, within=self.margin+.031)
        i = int(np.argmin(gap))
        if gap[i] < self.best:
            self.best = float(gap[i])
            self.hit = solid.name, int(vertex[i]), float(f[i]+weight[i])
        return gap

    def chords(self, solid, local, start):
        # The boxes used to draw round shapes sample only a few radial directions.
        if solid.shape in ("cylinder", "capsule"):
            low = np.minimum(solid.a, solid.b)-solid.radius
            high = np.maximum(solid.a, solid.b)+solid.radius
        elif solid.shape == "ring":
            low, high = solid.middle-(solid.radius+solid.rim), solid.middle+(solid.radius+solid.rim)
        else:
            low, high = solid.bounds
        cutoff = max(.0, self.best)
        # Discard an entire chord only when its axis-aligned bounds do not meet this padded solid.
        keep = np.ones(local[:-1].shape[:2], bool)
        for i in range(3):
            q = local[:, :, i]
            keep &= np.maximum(q[:-1], q[1:]) >= low[i]-cutoff
            keep &= np.minimum(q[:-1], q[1:]) <= high[i]+cutoff
        frame, vertex = np.nonzero(keep)
        if not len(frame):
            return
        p, q = local[frame, vertex], local[frame+1, vertex]
        frame += start
        u, v = np.zeros(len(frame)), np.ones(len(frame))
        g0 = self.observe(solid, p, frame, vertex, u)
        g1 = self.observe(solid, q, frame, vertex, v)
        for depth in range(14):
            bound = (g0+g1-np.linalg.norm(p-q, axis=1))*.5
            # Keep refining near the requested limit, even if the current best is close enough to print.
            limit = self.best-.0001 if self.best < self.margin else max(self.margin, self.best-.0001)
            keep = bound < limit
            if not keep.any():
                return
            if depth == 13 or np.count_nonzero(keep) > 150000:
                self.uncertain |= bool((bound < self.margin).any())
                return
            p, q, u, v, g0, g1, frame, vertex = (x[keep] for x in (p, q, u, v, g0, g1, frame, vertex))
            m, w = (p+q)*.5, (u+v)*.5
            gm = self.observe(solid, m, frame, vertex, w)
            p, q, u, v, g0, g1, frame, vertex = (np.concatenate(pair) for pair in (
                (p, m), (m, q), (u, w), (w, v), (g0, gm), (gm, g1), (frame, frame), (vertex, vertex)))

    def report(self, stage):
        clear = False if self.best < self.margin else None if self.uncertain else True
        answer = dict(clear=clear)
        if self.hit:
            name, vertex, time = self.hit
            rig = motion_skin.body()
            f = int(time)
            point = stage.skin(f)[vertex]
            if time > f:
                point = point+(time-f)*(stage.skin(f+1)[vertex]-point)
            answer.update(obstacle=name, signedMetres=round(self.best, 6), bone=str(rig["names"][rig["owner"][vertex]]),
                          closestFrame=round(time, 6), at=point.round(6).tolist())
        elif clear:
            answer["atLeastMetres"] = round(self.best-.0001, 6)
        return answer


def traverse(stage, gate, solids, a, b, margin):
    query = Sweep(margin)
    axis, normal, mid = gate.across, gate.normal, gate.plane
    direction = 1. if stage.root[a] @ normal < mid else -1.
    ways = [stage.placed.way(s, stage.n) for s in solids]
    through = True
    for first in range(a, b-1, 10):
        sl = slice(first, min(first+11, b))
        skin = motion_skin.vertices(stage.turned[sl], stage.xyz[sl], stage.size)
        z = skin @ normal
        if first == a:
            through &= bool(z[0].max() < gate.near if direction > 0 else z[0].min() > gate.far)
        if sl.stop == b:
            through &= bool(z[-1].min() > gate.far if direction > 0 else z[-1].max() < gate.near)
        rows, ids = np.nonzero((z[1:]-mid)*(z[:-1]-mid) <= 0.)
        if len(rows):
            delta = z[rows+1, ids]-z[rows, ids]
            t = np.divide(mid-z[rows, ids], delta, where=delta != 0., out=np.zeros_like(delta))
            p, q = skin[rows, ids], skin[rows+1, ids]
            x = (p+(q-p)*t[:, None]) @ axis
            through &= bool(np.all((x >= gate.left) & (x <= gate.right)))
        for solid, way in zip(solids, ways):
            local = skin if way is None else (skin-way[1][sl, None]) @ way[0][sl]
            query.chords(solid, local, first)
    return dict(query.report(stage), through=through)


def check(stage, row):
    names = list(row["jambs"])+list(row.get("avoid", ()))
    by = {s.name: s for s in stage.placed.solids if not s.ghost}
    failed = [n for n in names if n not in by or by[n].carrier and by[n].carrier not in stage.moving]
    if failed:
        return dict(row, passed=False, why="Missing collision parts or tracks: "+", ".join(failed),
                    fix="Name each visible solid in obstacles, including the panel if present.")
    solids = [by[n] for n in names]
    gate = opening(*solids[:2])
    if gate is None:
        return dict(row, passed=None, why="Use two aligned static upright boxes on opposite sides of the opening.")
    a, b = row["startFrame"], row["endFrame"]
    if not motion_skin.can(stage.sk, stage.tracks) or b-a < 2:
        return dict(row, passed=None, why="Need human skin and at least two frames.")
    margin, turn = row.get("clearanceMetres", 0.), row.get("minSideDegrees", 0.)
    body = posture(stage, gate, a, b)
    result = traverse(stage, gate, solids, a, b, margin)
    answer = dict(row, **body, **result, widthMetres=round(float(gate.right-gate.left), 6))
    side = body.get("leastSideDegrees", 0.) >= turn if body["crosses"] else body["crosses"]
    decisions = [body["crosses"], side, result["through"], result["clear"]]
    answer["passed"] = False if False in decisions else None if None in decisions else True
    if result["clear"] is False:
        f = result["closestFrame"]
        answer.update(frame=int(f), fix=f"Move {result['bone']} clear of {result['obstacle']} near frame {f:.2f}. Check both adjacent poses.")
    elif not result["through"]:
        answer["fix"] = "Start fully outside. Pass between both jambs and finish with the trailing hand and foot clear."
    elif side is False and "sideFrame" in body:
        answer.update(frame=int(body["sideFrame"]), fix="Turn the shoulders earlier and hold the turn until the torso is clear.")
    elif result["clear"] is None:
        answer["why"] = "The clearance could not be resolved between the samples."
    return answer
