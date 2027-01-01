"""A held rigid object and the other solids of a keyframe take, in scene metres. From rule 64 also a thing on its way along its own keys.

Test the delivered transforms, including their translations and turns between keys.
Separation of oriented boxes and of parallel round sections is exact at a sample.
For other pairs only report a point proved inside both solids. The absence of a
finding is not proof of clearance between samples, or for a load without geometry.
"""
from functools import cached_property, lru_cache

import numpy as np

import motion_rules
from motion_solids import Solid
from motion_throw import home_of


TOLERANCE = .005                    # reference metres of placement error, above the softness of both materials
SPACING = .02                       # target relative travel between tests, in reference metres
SUBSTEPS = 12                       # samples per frame at most
LIMIT = 24
FAILS = .02                         # reference metres beyond both softnesses from which on a take does not pass
CREEPS = .005                       # so much deeper than at rest is still the play of a drawer
SILL, SHUTS = .25, np.cos(np.radians(35.))      # a sill is no wider than that, and a leaf is in it only so near to where it comes to rest
BEGINS = .02, .055                  # so far from the axis along the leaf begins what the leaf is hung on, and the sill or the cabinet that it shuts into
LAP = .055, .20                     # so far along its axis may the end of a leaf stand in the sill that shows where it is shut, and in its own sill, as that of a car, where it is shut
JAMB = .03                          # what is so much farther from the axis than the leaf is thick is no part of its frame
FLAT = .998                         # the cosine of 3.6 degrees: a leaf that is shut lies flat
HINGE = .10, .08, .12               # what stands so near to the axis of a door is its frame, the edge of the leaf may turn so far into it, and a leaf is thinner than that
ALONG, STRAIGHT = .05, .01          # how far a guided way leaves the level or the plumb, per metre, and the line itself
NEAR = .20, .33                     # the edge, that is the leaf up to here, and no more than this share of it. The rest of it belongs beside the frame and not in it
SUNK = .5                           # a drawer that is shut is at least so much of its length inside a cabinet that is one solid
FLUSH = .03, .06                    # and its front ends at the face of the cabinet: so far behind it at most, and with the handle so far before it
LOW = .08                              # so far too low also a book or a phone is, which is then wholly in the table
SET = .20                              # metres: who puts a thing down deeper than that into a table did not mean the top of it
HOLLOW = .05                        # what is thinner is a board, and no cabinet or cup
WALL = .35                          # metres: as thick as a wall can be. A cupboard is deeper
OUT = 1.1                           # nobody pulls it farther out than about its length
KEPT = .05                          # and one that is pushed in was not all the way out: so much of its length was still in the cabinet
GONE = .8                           # two thin boards are never FAILS in each other. There so much of the thinner one is too much
RIDES = .10                         # what lies in a drawer stands so far over its top at most
RATTLES = .005, .02                 # metres and radians within which a thing stays where it is
LIFT = .6                           # up to here a thing is lifted over what is in its way, else it goes around
STILL = 1e-5, 1e-5
GAP = 3                             # frames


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


def _directions(rows):
    """Unit ways, each once and without regard to its sign."""
    rows = rows/np.maximum(norm(rows), 1e-12)[:, None]
    rows = rows*np.where((lead := rows[np.arange(len(rows)), np.abs(rows).argmax(axis=1)]) < 0, -1., 1.)[:, None]
    return rows[np.sort(np.unique(rows.round(5), axis=0, return_index=True)[1])]


def _facets(s):
    """Corners and ways of the faces of a box or a hull."""
    return (s.corners, s.turned.T) if s.shape == "box" else (s.points, _directions(s.hull[0]))


def _rims(s):
    """Where two faces of a box or a hull meet: a place on each of these edges and the two ways out of the faces."""
    if "rims" not in s.__dict__:
        rows = []
        if s.shape == "box":
            for i, j in ((0, 1), (0, 2), (1, 2)):
                for one in (1., -1.):
                    rows += [(s.middle+one*s.half[i]*s.turned[:, i]+two*s.half[j]*s.turned[:, j], one*s.turned[:, i], two*s.turned[:, j]) for two in (1., -1.)]
        else:
            from scipy.spatial import ConvexHull
            found = ConvexHull(s.points)
            for one, (corners, sides) in enumerate(zip(found.simplices, found.neighbors)):
                # Across from corner k is neighbour k, and they share the other two corners.
                rows += [(s.points[corners[k-1]], found.equations[one, :3], found.equations[two, :3]) for k, two in enumerate(sides) if one < two and found.equations[one, :3] @ found.equations[two, :3] < 1-1e-9]
        s.__dict__["rims"] = [np.array(part) for part in zip(*rows)]
    return s.__dict__["rims"]


def hulls(a, b, indices):
    """How deep two bodies with flat faces are in each other: the shortest way out along every way of a face and across every pair of edges that can meet.

    Corners alone say nothing of a wedge that has a board in its middle."""
    (points, faces), (others, sides) = _facets(a.s), _facets(b.s)
    (on, one, two), (at, three, four) = _rims(a.s), _rims(b.s)
    along, across = np.cross(two, one), np.cross(four, three)
    depth = np.empty(len(indices))
    for first in range(0, len(indices), 512):
        part = indices[first:first+512]
        j, i = (part if body.s.carrier else np.zeros(len(part), int) for body in (b, a))
        turn = b.turn[j].transpose(0, 2, 1) @ a.turn[i]
        back, shift = turn.transpose(0, 2, 1), np.einsum("nji,nj->ni", b.turn[j], a.shift[i]-b.shift[j])
        ways = np.concatenate([faces @ back, np.broadcast_to(sides, (len(part), *sides.shape))], axis=1)
        here, there = ways @ (points @ back+shift[:, None]).transpose(0, 2, 1), ways @ others.T
        least = np.minimum(here.max(axis=2)-there.min(axis=2), there.max(axis=2)-here.min(axis=2)).min(axis=1)
        depth[first:first+512] = least
        # Two edges meet where the ways between the two faces of one cross those of the other.
        way, u, v = along @ back, one @ back, two @ back
        c, d, e, f = -(way @ three.T), -(way @ four.T), u @ across.T, v @ across.T
        n, k, m = np.nonzero((c*d < 0) & (e*f < 0) & (c*f > 0))
        axis = np.cross(way[n, k], across[m])
        size = norm(axis)
        axis *= np.sign(dot(axis, u[n, k]+v[n, k]))[:, None]
        fine = size > 1e-9
        np.minimum.at(least, n[fine], (dot(axis, np.einsum("nij,nj->ni", turn[n], on[k])+shift[n]-at[m])[fine]/size[fine]))
        depth[first:first+512] = least
    return depth


def freely(obj, turn, at):
    """The steps from frame to frame in which this thing goes by its own keys: nobody holds it, it does not fly, and no partner moves it."""
    count = len(at)
    if count < 2 or not obj.get("keys") or "track" in obj or obj.get("foreign"):
        return np.zeros(max(0, count-1), bool)
    steps = _moves(turn, at)
    for row in (*obj.get("held", ()), *obj.get("flights", ())):
        # The step into a hand and the one out of it belong to neither.
        steps[max(0, row["startFrame"]-1):row.get("endFrame", count)] = False
    return steps


def _moves(turn, at):
    return (norm(np.diff(at, axis=0)) > STILL[0]) | (np.abs(np.diff(turn, axis=0)).max(axis=(1, 2)) > STILL[1])


def _box(s, turned, half):
    """A box in place of this solid."""
    box = Solid.__new__(Solid)
    box.__dict__.update(row={}, name=s.name, shape="box", carrier=s.carrier, soft=s.soft, kind=None, ghost=False, middle=s.middle, turned=turned, half=half)
    return box


def _block(s, going=None, inner=False):
    """An oriented box around a solid, or for a round one the box within it. A side of a round one looks along `going`."""
    if s.shape == "box":
        return s
    if s.shape in ("cylinder", "capsule"):
        from motion_solids import across
        along = (s.b-s.a)/max(norm(s.b-s.a), 1e-12)
        one = across(along)[0]
        if going is not None and norm(flat := going-(going @ along)*along) > 1e-6:
            one = flat/norm(flat)
        length = norm(s.b-s.a)/2+(s.radius if s.shape == "capsule" and not inner else 0.)
        turned, half = np.stack([one, np.cross(along, one), along], axis=1), np.array([s.radius, s.radius, length])*([.5**.5, .5**.5, 1.] if inner else 1.)
    else:
        turned, half = np.eye(3), np.ptp(s.corners, axis=0)/2
    return _box(s, turned, half)


def thickness(s):
    return 2*float(_block(s).half.min())


def _like(body, s):
    """Another solid that goes as this one does."""
    return Body(s, {s.carrier: (body.turn, body.shift)})


def deep(a, b, indices):
    """Penetration, and for a round thing askew at least that of the box within it. The points along its middle say little of a rod that is stuck in a board, and the
    corners of a hull little of a wedge."""
    if "ring" not in (a.s.shape, b.s.shape) and "convex" in (a.s.shape, b.s.shape):
        one, two = (body if body.s.shape in ("box", "convex") else _like(body, _block(body.s, inner=True)) for body in (a, b))
        depth = hulls(one, two, indices)
        return depth if one is a and two is b else np.maximum(depth, penetration(a, b, indices))
    depth = penetration(a, b, indices)
    if "box" != a.s.shape != "ring" or a.s.shape == "box" and b.s.shape in ("cylinder", "capsule"):
        if b.s.shape in ("box", "cylinder", "capsule"):
            depth = np.maximum(depth, penetration(_like(a, _block(a.s, inner=True)), _like(b, _block(b.s, inner=True)), indices))
    return depth


def crossings(a, b, active, depth, limit, homes, size, mine=None):
    """Where this thing goes in on one side of the other and comes out on the opposite one: (sample, metres, the way in the world).

    Two thin boards are never deep in each other, and a quick one is in the other between two samples only. So this asks on which side it is before and after, and
    looks closely at what lies between. mine: the samples of which at least one must be in it."""
    if "ring" in (a.s.shape, b.s.shape) or len(active) < 2:
        return []
    apart, reach = a.center-b.center, np.broadcast_to(a.half+b.half, a.center.shape)
    low, high, wide = np.minimum(apart[:-1], apart[1:]), np.maximum(apart[:-1], apart[1:]), np.maximum(reach[:-1], reach[1:])
    near = active[:-1] & active[1:] & np.all((low < wide) & (high > -wide), axis=1)
    found, edges = [], np.flatnonzero(np.diff(np.r_[False, near, False].astype(int))).reshape(-1, 2)
    for first, last in edges:
        run = np.arange(first, last+1)
        turn = b.turn[run] if b.s.carrier else np.broadcast_to(b.turn[0], (len(run), 3, 3))
        seen = np.einsum("nji,nj->ni", turn, apart[run])
        block = _block(b.s, seen[-1]-seen[0])
        middle = seen @ block.turned
        side = np.where((np.abs(middle) > .001*size) & (depth[run] <= limit+1e-7)[:, None], np.sign(middle), 0.)
        for k in range(3):
            kept = np.flatnonzero(side[:, k])
            for i, j in zip(kept, kept[1:]):
                if side[i, k] != side[j, k] and (mine is None or mine[run[i]:run[j]+1].any()) and (hit := _met(a, b, block, k, run[i], run[j], middle[[i, j], k], homes, size)):
                    found.append(hit)
    return found


def _met(a, b, block, k, start, stop, middle, homes, size):
    """Do the two touch between these samples, and does it go through more than an edge of the other?"""
    from scipy.spatial.transform import Rotation
    thin = max(min(2*float(block.half[k]), thickness(a.s)), .002)
    fine = int(np.clip(np.ceil(4*abs(middle[1]-middle[0])/thin/(stop-start)), 4, max(4, 512//(stop-start))))
    t = np.linspace(start, stop, fine*(stop-start)+1)
    i = np.minimum(t.astype(int), stop-1)
    f, scene = (t-i)[:, None], {}
    for body in (a, b):
        if body.s.carrier:
            r, home = body.turn, homes[body.s.carrier]
            p = body.shift+r @ home
            turn = r[i] @ Rotation.from_rotvec(Rotation.from_matrix(r[i].transpose(0, 2, 1) @ r[i+1]).as_rotvec()*f).as_matrix()
            scene[body.s.carrier] = turn, p[i]+(p[i+1]-p[i])*f-turn @ home
    mine, theirs, whole = Body(a.s, scene), Body(b.s, scene), np.arange(len(t))
    depth = deep(mine, theirs, whole)
    if depth.max() <= .001*size:
        return None
    turn = theirs.turn if b.s.carrier else np.broadcast_to(theirs.turn[0], (len(t), 3, 3))
    way = np.einsum("nji,nj->ni", turn, mine.center-theirs.center) @ block.turned[:, k]
    n = int(np.abs(way).argmin())
    if _aside(mine, theirs, block, k, np.array([n]))[0] < FAILS*size or b.s.shape == "convex" and depth.max() < .35*thin:
        return None
    return int(round(t[n])), float(depth.max()), turn[n] @ block.turned[:, k]*np.sign(middle[1]-middle[0])


def _aside(a, b, block, k, indices):
    """How far would it have to go aside to miss the other thing? That is how deep it is in one without end along this axis."""
    endless = _box(block, block.turned, block.half+np.eye(3)[k]*10.)
    return deep(a, _like(b, endless), indices)


def _rattles(turn, at, steps, size):
    """It hardly leaves its place. How it stands there is no matter of its way."""
    k = np.flatnonzero(steps)
    frames = np.unique(np.r_[k, k+1])
    return np.ptp(at[frames], axis=0).max() < RATTLES[0]*size and np.ptp(turn[frames], axis=0).max() < RATTLES[1]


class Guide:
    """How one thing goes in the space of another over the steps in question, and which of its solids belong around it.

    A drawer slides in its cabinet and a door turns in its frame. They are written as plain boxes, often as one solid block, so they overlap by nature. What tells
    them from a box that somebody carries is the way: level, plumb or about one axis, with nothing else, or a mechanism that the author names."""

    def __init__(self, obj, turn, at, home, steps, size, corners):
        self.others = ()                                                  # all solids that are no part of it, where it is at its ends
        k = np.flatnonzero(steps)
        frames = np.unique(np.r_[k, k+1])
        # Furniture has its size also where a child stands in front of it.
        self.first, self.last, self.size, self.real, self.home, self.corners = int(k[0]), int(k[-1])+1, size, max(1., size), home, corners
        turn, at = turn[frames], at[frames]
        way = at-at[0]
        far = int(norm(way).argmax())
        length = float(norm(way[far]))
        self.ends = self.first, self.last, int(frames[far])
        self.line = way[far]/length if length > .002*size else None
        relative = turn[0].T @ turn
        self.axis = None
        angles = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2)-1)/2, -1, 1))
        if angles.max() > np.radians(1.):
            from scipy.spatial.transform import Rotation
            rows = Rotation.from_matrix(relative).as_rotvec()
            self.axis = rows[angles.argmax()]/norm(rows[angles.argmax()])
            if norm(np.cross(rows, self.axis)).max() > np.radians(1.):
                self.axis = None                                          # It tumbles.
                self.line = np.nan
        self.mechanism = bool((obj.get("mechanism") or {}).get("kind"))
        straight = self.line is not None and self.axis is None and np.all(np.isfinite(self.line)) and norm(way-(way @ self.line)[:, None]*self.line).max() < STRAIGHT*size
        self.level = straight and abs(self.line[1]) < ALONG
        self.slides = straight and (self.level or abs(self.line[1]) > 1-ALONG) or self.mechanism and self.axis is None
        self.turns = self.axis is not None and self.line is None
        self.reach = (float((way @ self.line).min()), float((way @ self.line).max())) if straight else None

    def room(self, a, b, limit, others):
        """Metres by which this pair may be in each other beyond the usual limit. The bodies have three samples: at rest before the way, after it, and at its far end.
        The others are all solids that are no part of the thing."""
        if not (self.slides or self.turns):
            return 0.
        if self.slides and self.line is not None and np.all(np.isfinite(self.line)) and (self.level or self.mechanism) and self._at_home(a, b, others):
            return np.inf
        if self.slides and self.mechanism and self.reach and sunk(a, b, 0, b.turn[0] @ self.line, self.size)[1] > FLUSH[0]*self.real:
            return 0.                                                     # It is in there, and goes out at the back.
        on = stands(a, b, 0) and not self.mechanism
        beside = self.framed(a, b)
        play = max(0., float(deep(a, b, np.array([0]))[0])-limit)+CREEPS*self.size
        if self.ajar(a, b):
            play = CREEPS*self.size
        if beside and self.mechanism and self._shuts_in(a, b, others):
            play = max(play, float(deep(a, b, np.array([1]))[0])-limit+CREEPS*self.size)
        if beside and on:
            play = min(play, HINGE[1]*self.real)
        if not (self.mechanism or beside):
            # It may be a box that is pushed as well as a drawer on its board, or a cart that stands in the wall. What would fail is told of both.
            play = min(play, (FAILS-TOLERANCE)*self.size) if not on or self.slides and self.level else 0.
        return play

    def edge(self):
        """How far from its axis a leaf is still in its frame. That of a small box is small."""
        arm = self.corners-self.home
        return min(NEAR[0]*self.real, NEAR[1]*float(norm(arm-(arm @ self.axis)[:, None]*self.axis).max()))

    def outer(self, s):
        """What of this leaf is not right at its axis, as boxes. Only the edge there may turn into the frame. None for a wheel: it turns where it is."""
        if s.shape in ("cylinder", "capsule", "ring"):
            along, on = (s.axis, s.middle) if s.shape == "ring" else ((s.b-s.a)/max(norm(s.b-s.a), 1e-12), s.a)
            if norm(np.cross(along, self.axis)) < .02 and norm(np.cross(on-self.home, self.axis)) < .005*self.real:
                return None
        block, near = _block(s), self.edge()
        ways = block.turned.T
        middle, parts = (block.middle-self.home) @ block.turned, []
        # First what is beyond the edge along the leaf, then what is beyond it across, as a lid that is taller than deep or a handle.
        low, high = middle-block.half, middle+block.half
        for k in sorted((k for k in range(3) if abs(ways[k] @ self.axis) < .7), key=lambda k: -block.half[k]):
            for start, stop in ((max(near, low[k]), high[k]), (low[k], min(-near, high[k]))):
                if stop-start > .005*self.real:
                    a, b = low.copy(), high.copy()
                    a[k], b[k] = start, stop
                    part = _box(s, block.turned, (b-a)/2)
                    part.middle = self.home+block.turned @ ((a+b)/2)
                    parts.append(part)
            low[k], high[k] = max(low[k], -near), min(high[k], near)
            if high[k] <= low[k]:
                break
        return parts

    def rests(self, a, b, limit):
        """Metres by which this leaf may be in the other thing where it comes to rest: it stands in its sill, or it shuts flush into a block that has no recess for it.
        A sill is as narrow as a wall. A step that the door is opened over is not."""
        if not self._shut(a, b, 1) or not self._lies(a, b, 1):
            return 0.
        k = 1 if b.s.carrier else 0
        axis = a.turn[1] @ self.axis
        mine, theirs = (a.s.corners @ a.turn[1].T+a.shift[1]) @ axis, (b.s.corners @ b.turn[k].T+b.shift[k]) @ axis
        # Only its end may be in there. What a lid as wide as the chest goes through is a side of it.
        ends = (theirs.max()-mine.min(), mine.min()-theirs.min()), (mine.max()-theirs.min(), theirs.max()-mine.max())
        lap = min((reach for reach, beyond in ends if beyond >= (-.005*self.real if abs(self.axis[1]) > .9 else reach-.005*self.real)), default=np.inf)
        if not self._narrow(a, b):
            lap = np.inf
        flat = self._leaf(a.s) and self._along(a, b)
        most = max(lap if lap <= HINGE[1]*self.real else 0., min(HINGE[1]*self.real, thickness(a.s)) if flat else 0.)
        return min(most, float(deep(a, b, np.array([1]))[0]))-limit+CREEPS*self.size

    def framed(self, a, b):
        """Does this door turn beside the other solid, as beside its frame?"""
        on = self.turns and not self.mechanism and abs(self.axis[1]) > .9 and stands(a, b, 0)
        return self.turns and not (on and not (self._leaf(a.s) and (self._shut(a, b, 0) or self._narrow(a, b)))) and self._beside(a, b)

    def ajar(self, a, b):
        """Is this a door that stands open at first? What is wider than a sill and has it in it then is a step or a cupboard, whatever mechanism the door has."""
        return self.turns and abs(self.axis[1]) > .9 and self._leaf(a.s) and not self._shut(a, b, 0) and not self._narrow(a, b)

    def _narrow(self, a, b, k=None):
        """Is the other solid no wider than a sill, across the leaf where it is shut?"""
        block, k = _block(a.s), (0 if self._shut(a, b, 0) else 1) if k is None else k
        return np.ptp(b.s.corners @ (a.turn[k] @ block.turned[:, block.half.argmin()] @ b.turn[k if b.s.carrier else 0])) <= SILL*self.real

    def _shut(self, a, b, k):
        """Is this door shut at its first place (0) or at its last one (1)? It is where it is turned less, for doors are drawn shut. Opened as far as it goes, it is in no sill.
        One that is drawn open tells it by the sill that lies under it at the other end only, unless something at the place where it is drawn says that it is shut there."""
        angles = [np.trace(b.turn[i if b.s.carrier else 0].T @ a.turn[i]) for i in (0, 1)]
        if abs(angles[0]-angles[1]) <= 1e-6:
            return True
        drawn = int(angles[1] > angles[0])
        if abs(self.axis[1]) > .9 and self._leaf(a.s) and self._lies(a, b, 1-drawn, True) and not self._lies(a, b, drawn) and not any(
                shows(a, c, drawn) and not shows(a, c, 1-drawn) for c in self.others if c.s is not b.s for shows in (self._lies, self._strikes)):
            drawn = 1-drawn
        return k == drawn

    def _lies(self, a, b, k, sill=False):
        """Does the other solid lie along this leaf, from its axis on? A sill and a lintel do at an end of it, a wall, a cabinet and a chest over most of it. A radiator, a drawer and a rail only meet
        the middle of it. sill: only what is at an end, and no wider than a sill."""
        (start, across, bottom), (stop, over, top), low, high = self._spans(a, b, k)
        if self._begins(a, b, k) > BEGINS[1]*self.real or min(stop, high[0])-max(0., low[0]) < stop/2 or max(low[1]-over, across-high[1]) > JAMB*self.real:
            return False
        ends = [lap for lap, beyond in ((high[2]-bottom, bottom-low[2]), (top-low[2], high[2]-top)) if lap >= -LAP[0]*self.real and beyond >= -CREEPS*self.real]
        if ends and min(ends) <= LAP[not sill]*self.real and (not sill or self._narrow(a, b, k)):
            return True
        return not sill and min(top, high[2])-max(bottom, low[2]) >= (top-bottom)/2

    def _strikes(self, a, b, k):
        """Does the other solid stand where the free edge of this leaf is, as the post does that it shuts against?"""
        (_, across, bottom), (stop, over, top), low, high = self._spans(a, b, k)
        return (abs(low[0]-stop) <= BEGINS[1]*self.real and max(low[1]-over, across-high[1]) <= 0. and min(top, high[2])-max(bottom, low[2]) >= (top-bottom)/2)

    def _spans(self, a, b, k):
        """Where this leaf and the other solid begin and end at this end of the way, in metres from the axis: along the leaf, across it and along the axis."""
        block = _block(a.s)
        flat = np.abs(block.turned.T @ self.axis) < .7
        along = block.turned[:, int(np.where(flat, block.half, -1.).argmax())]
        along = along*(1. if (block.middle-self.home) @ along >= 0 else -1.)
        ways, j = np.stack([along, np.cross(self.axis, along), self.axis], axis=1), k if b.s.carrier else 0
        mine = (a.s.corners-self.home) @ ways
        theirs = (b.s.corners @ b.turn[j].T+b.shift[j]-a.turn[k] @ self.home-a.shift[k]) @ a.turn[k] @ ways
        return mine.min(axis=0), mine.max(axis=0), theirs.min(axis=0), theirs.max(axis=0)

    def _begins(self, a, b, k):
        """Metres from the axis at which the other solid begins along the leaf, or ends behind it. A frame, a sill and a cabinet begin at the axis, and a rail under a lid does not.
        A leaf that reaches a little behind its axis has its frame behind that."""
        (behind, _, _), _, low, high = self._spans(a, b, k)
        return float(max(low[0], -high[0]-(-behind if 0. < -behind <= BEGINS[1]*self.real else 0.)))

    def _leaf(self, s):
        """A board with the axis at its edge is a door, also where nobody says so and its lower edge is in the sill. A box turns about its middle where it stands."""
        block = _block(s)
        flat = np.abs(block.turned.T @ self.axis) < .7
        k = int(np.where(flat, block.half, -1.).argmax())
        return 2*block.half.min() < HINGE[2]*self.real and block.half[k] > 4*block.half.min() and abs((self.home-block.middle) @ block.turned[:, k]) > block.half[k]-HINGE[0]*self.real

    def _at_home(self, a, b, others):
        """Is the other solid the cabinet of this drawer, or the wall into which this door slides? What it only runs into on its way is not, whatever mechanism it has."""
        along = lambda body, k: body.turn[k if body.s.carrier else 0] @ self.line  # noqa: E731
        share, metres = sunk(a, b, 0, along(b, 0), self.size)
        if share < SUNK and any(sunk(a, c, 0, along(b, 0), self.size)[0] >= SUNK for c in others):
            return False
        ends = [k for k in range(3) if sunk(a, b, k, along(b, k), self.size)[0] >= SUNK]
        if not self.mechanism:
            return thickness(b.s) > HOLLOW*self.size and any(self._drawer(a, b, k, along(b, k)) and (k == 0 or share >= KEPT) for k in ends)
        if share >= SUNK or metres > FLUSH[0]*self.real:
            return self._nearer_out(a, b, along(b, 0))
        if metres >= -FLUSH[0]*self.real and self._wall(b, along(b, 0)):
            return True
        # It comes from outside, but not from far. Then nothing else holds it at first, and its front ends at the face.
        loose = all(stands(a, c, 0) or deep(a, c, np.array([0]))[0] < -FLUSH[0]*self.real for c in others)
        return loose and self.reach is not None and any(k and self.reach[1]-self.reach[0] <= 1.5*(self._flush(a, b, k, along(b, k)) or 0.) for k in ends)

    def _nearer_out(self, a, b, line):
        """It is in there at first. Does it come out on the side to which it is nearer? Out at the back of its cabinet goes no drawer."""
        mine, theirs = (corners @ body.turn[0].T+body.shift[0] for corners, body in ((self.corners, a), (b.s.corners, b)))
        ahead, behind = theirs @ line, mine @ line
        gaps = ahead.max()-behind.max(), behind.min()-ahead.min()
        if self.reach is None:
            return True                                                   # Its cabinet rolls along meanwhile, and nobody can tell the two ways apart.
        low, high = self.reach
        near, other = gaps if high >= -low else gaps[::-1]
        return max(high, -low) <= near+FLUSH[0]*self.real or near <= other+FLUSH[0]*self.real

    def _wall(self, b, line):
        """As thin as a wall across this way. What a drawer runs into in front of its cabinet is a fridge or a bed."""
        corners = b.s.corners @ b.turn[0].T
        side = np.cross(line, [0., 1., 0.] if abs(line[1]) < .9 else [1., 0., 0.])
        side /= norm(side)
        return min(np.ptp(corners @ side), np.ptp(corners @ np.cross(line, side))) <= WALL*self.real

    def would(self, a, b, others):
        """Would this pair be a drawer and its cabinet if the author said so?"""
        if self.mechanism or not self.level:
            return False
        self.mechanism = True
        try:
            return self._at_home(a, b, others)
        finally:
            self.mechanism = False

    def _flush(self, a, b, k, line):
        """Metres of the whole thing in the cabinet, if at this end of its way its front is at the face of it. None otherwise."""
        world = lambda body, points, n: points @ body.turn[n if body.s.carrier else 0].T+body.shift[n if body.s.carrier else 0]  # noqa: E731
        inner = lambda n: b.turn[n if b.s.carrier else 0].T @ (world(a, self.home[None], n)[0]-b.shift[n if b.s.carrier else 0]) @ self.line  # noqa: E731
        here, (low, high) = inner(k)-inner(0), self.reach
        if min(here-low, high-here) > STRAIGHT*self.size:
            return None
        out = line if here-low < high-here else -line
        mine, theirs = world(a, self.corners, k) @ out, world(b, b.s.corners, k) @ out
        inside = min(mine.max(), theirs.max())-max(mine.min(), theirs.min())
        return inside if -FLUSH[0]*self.real <= mine.max()-theirs.max() <= FLUSH[1]*self.real else None

    def _drawer(self, a, b, k, line):
        """At this end of its way the front of the whole thing is at the face of the cabinet, and at the other end it is not all the way out of it.
        A box that somebody carries into a solid block does not keep to this."""
        inside = self._flush(a, b, k, line)
        return inside is not None and self.reach[1]-self.reach[0] <= OUT*inside

    def _shuts_in(self, a, b, others):
        """Does this door end within the other solid, a wall that is written without the opening, and was not shut elsewhere at first?"""
        axis = a.turn[0] @ self.axis
        if not self._along(a, b):
            return False                                                  # A lid that turns 20 degrees too far is in its box, and not shut.
        def tall(body, k):  # noqa: E301
            along = (body.s.corners @ body.turn[k if body.s.carrier else 0].T+body.shift[k if body.s.carrier else 0]) @ axis
            return along.min(), along.max()
        corners = a.s.corners @ a.turn[1].T+a.shift[1]-b.shift[1 if b.s.carrier else 0]
        low, high = tall(a, 0)
        across = a.turn[1] @ _block(a.s).turned[:, _block(a.s).half.argmin()]
        wall = np.ptp(b.s.corners @ b.turn[1 if b.s.carrier else 0].T @ across) <= WALL*self.real
        return wall and b.s.distance(corners @ b.turn[1 if b.s.carrier else 0]).max() < .02*self.real and not any(
            deep(a, c, np.array([0]))[0] > -FLUSH[0]*self.real and min(high, tall(c, 0)[1])-max(low, tall(c, 0)[0]) > (high-low)/2 and not self._beside(a, c) for c in others)

    def _along(self, a, b):
        """Does this leaf lie along a face of the other solid where it comes to rest?"""
        block = _block(a.s)
        across = a.turn[1] @ block.turned[:, block.half.argmin()] @ b.turn[1 if b.s.carrier else 0]
        return b.s.shape in ("box", "convex") and np.abs(_facets(b.s)[1] @ across).max() > FLAT

    def jamb(self, a, b):
        """Is the other solid right at the axis, where the leaf turns on its own thickness, or does it run along the shut leaf from a little beside it?
        A pipe a hand's breadth beside the axis or before it is in the way."""
        k = 0 if self._shut(a, b, 0) else 1
        if self._lies(a, b, k):
            return True
        (_, low, _), (stop, high, _), theirs, beyond = self._spans(a, b, k)
        return (self._beside(a, b, min(HINGE[0], thickness(a.s)/self.real+JAMB)) and self._begins(a, b, k) < BEGINS[0]*self.real
                and max(theirs[1]-high, low-beyond[1]) < JAMB*self.real and min(stop, beyond[0]) < stop/2)

    def _beside(self, a, b, within=HINGE[0]):
        """Is the other solid at the axis of this door? Along the part of the axis that the leaf has."""
        corners = (a.s.corners-self.home) @ self.axis
        points = self.home+np.linspace(corners.min(), corners.max(), 17)[:, None]*self.axis
        world = points @ a.turn[0].T+a.shift[0]
        return float(b.s.distance((world-b.shift[0]) @ b.turn[0]).min()) < within*self.real


def _at(body, k):
    """Middle and half extents of a body at one sample."""
    k, s = k if body.s.carrier else 0, body.s
    half = body.half[min(k, len(body.half)-1)]
    if s.shape in ("cylinder", "ring"):
        # The box that finds what may meet is wider than these are.
        along = body.turn[min(k, len(body.turn)-1)] @ (s.axis if s.shape == "ring" else (s.b-s.a)/max(norm(s.b-s.a), 1e-12))
        flat = s.radius*np.sqrt(np.clip(1-along**2, 0., 1.))
        half = flat+(s.rim if s.shape == "ring" else np.abs(along)*norm(s.b-s.a)/2)
    return body.center[k], half


def stands(a, b, k):
    """Does a stand on b at this sample? The top of b is then between the bottom of a and its middle."""
    (at, half), (under, extent) = _at(a, k), _at(b, k)
    top = under[1]+extent[1]
    return at[1]-half[1]-CREEPS <= top <= at[1]


def sunk(a, b, k, along, size):
    """How much of its length a is in b as a drawer is in a solid cabinet, as a share and in metres. Below zero it is as far before it. The whole cross-section has to fit."""
    i, j = (k if body.s.carrier else 0 for body in (a, b))
    first, second = a.s.corners @ a.turn[i].T+a.shift[i], b.s.corners @ b.turn[j].T+b.shift[j]
    side = np.cross(along, [0., 1., 0.] if abs(along[1]) < .9 else [1., 0., 0.])
    side /= norm(side)
    for axis in (side, np.cross(along, side)):
        mine, theirs = first @ axis, second @ axis
        if mine.min() < theirs.min()-.02*size or mine.max() > theirs.max()+.02*size:
            return -np.inf, -np.inf
    mine, theirs = first @ along, second @ along
    metres = float(min(mine.max(), theirs.max())-max(mine.min(), theirs.min()))
    return metres/max(float(np.ptp(mine)), 1e-9), metres


def _boxed(a, b, indices):
    """Lowest and highest corner of a at these samples and of b, along the own axes of b, and those axes."""
    i, j = indices, indices if b.s.carrier else np.zeros(len(indices), int)
    axes = b.s.turned if b.s.shape == "box" else np.eye(3)
    world = a.s.corners @ a.turn[i].transpose(0, 2, 1)+(a.shift[i]-b.shift[j])[:, None]
    mine, theirs = world @ b.turn[j] @ axes, b.s.corners @ axes
    return mine.min(axis=1), mine.max(axis=1), theirs.min(axis=0), theirs.max(axis=0), axes


def _ways_out(a, b, k, passes, came):
    """Level and plumb ways by which a leaves b at this sample, the likely ones first. What lies over the other thing goes up, and so does what goes on over it.
    What came from below goes down again."""
    (at, half), (there, extent) = _at(a, k), _at(b, k)
    ways = []
    for axis in (1, 0, 2):
        for sign in (1., -1.):
            way = np.zeros(3)
            way[axis] = there[axis]+sign*(extent[axis]+half[axis])-at[axis]
            ways.append(way)
    over = passes or np.all(np.abs(at-there)[[0, 2]] < extent[[0, 2]])
    def rank(way):  # noqa: E301
        plumb = over and way[1] and abs(way[1]) <= (LIFT if passes else LIFT/2)
        return (0 if plumb and way[1]*came >= 0 else 1 if plumb and not came else 2), norm(way)
    return sorted(ways, key=rank)


class Around:
    """What else is there: tells whether a thing would be free of everything at a sample if it went aside by so much."""

    def __init__(self, owner, solids, placed, size, homes=()):
        self.size, self.mine = size, [placed(s) for s in solids if s.carrier == owner]
        self.others = [placed(s) for s in solids if s.carrier != owner and s not in homes]

    def free(self, k, way):
        for a in self.mine:
            there = Body(a.s, {a.s.carrier: (a.turn[k:k+1], a.shift[k:k+1]+way)})
            if way[1] < 0 and (there.center-there.half)[0, 1] < min(0., (a.center[k]-_at(a, k)[1])[1])-TOLERANCE*self.size:
                return False                                              # Not into the floor.
            for b in self.others:
                n = k if b.s.carrier else 0
                other = Body(b.s, {b.s.carrier: (b.turn[n:n+1], b.shift[n:n+1])})
                if deep(there, other, np.array([0]))[0] > TOLERANCE*self.size+a.s.soft+b.s.soft+1e-6:
                    return False
        return True

    def out(self, a, b, k, passes=False, came=0.):
        """The best way out of b that leads into nothing else. Where there is none, the best one."""
        ways = _ways_out(a, b, k, passes, came)
        return next((way for way in ways if self.free(k, way)), ways[0])


def _own_way(a, b, times, depth, limit, group, places, rest, guide, size, written, through, around, hinge, slider):
    """What was found about a thing that goes by its own keys, and what to write: the height if it can go over what is in its way, or a better place at the end."""
    start, stop, name = int(times[group[0]]), int(np.ceil(times[group[-1]]))+1, a.s.carrier
    peak = group[int(depth[group].argmax())]
    when = float(times[peak])
    row = dict(object=name, solid=a.s.name, obstacle=b.s.name, by="keys", startFrame=start, endFrame=stop, peakFrame=int(when),
               depthMetres=round(float(depth[peak]), 5), toleranceMetres=round(limit, 5), **({} if through is None else {"through": True}))
    if through is None and (thin := _thin(a.s, b.s, limit, size)):
        full = group[depth[group] >= thin]
        # Not only an edge of it.
        if len(full) and _aside(a, b, _block(b.s), int(_block(b.s).half.argmin()), full).max() >= FAILS*size:
            row["swallowed"] = True
    if when != int(when):
        row.update(betweenFrames=[int(when), int(when)+1], fraction=round(when-int(when), 4))
    row["fix"] = _advice(a, b, times, group, places, rest, guide, size, start, stop, int(when), through, written, around)
    if b.s.carrier:
        row["otherObject"] = b.s.carrier
    if _goes(b, group):
        pass
    elif guide.turns:
        if hinge:
            row["fix"] += f" If {name} is meant to turn there, on {b.s.name} or in it, give {name} mechanism {{\"kind\":\"hinge\"}}."
    elif through is None:
        row["fix"] += _hollow(a, b, peak, size) or ""
        if slider:
            row["fix"] += f" If {name} is a drawer of it, give {name} mechanism {{\"kind\":\"slider\"}}."
    return row


def _goes(b, group):
    """Does the other thing move while the two are in each other?"""
    if not b.s.carrier:
        return False
    span = slice(max(0, group[0]-1), group[-1]+2)
    return np.ptp(b.center[span], axis=0).max() > RATTLES[0] or np.ptp(b.turn[span], axis=0).max() > RATTLES[1]


def _hollow(a, b, k, size):
    """What it goes into with its whole cross-section may be hollow, and only written as a block. A board is not."""
    low, high, least, most, _ = _boxed(a, b, np.array([k]))
    if thickness(b.s) <= HOLLOW*size or ((low[0] >= least-.01*size) & (high[0] <= most+.01*size)).sum() < 2:
        return ""
    return f" If {b.s.name} is hollow, as a shelf, a bin, an oven or a cup is, write it as boards and not as one solid."


def _thin(one, other, limit, size):
    """Metres from which on two thin boards are too deep in each other, or None. They never reach FAILS, so there it counts how much of the thinner one is gone."""
    a, b = thickness(one), thickness(other)
    return max(GONE*min(a, b), limit+.002*size) if a+b <= 2*(FAILS+TOLERANCE)*size else None


def _advice(a, b, times, group, places, rest, guide, size, start, stop, when, through, written, around):
    name, k = a.s.carrier, group[0]
    if _goes(b, group):
        return f"Move {name} past {b.s.carrier} at another time, or give one of them another way near frame {when}."
    first, last = (next((n for n in group if times[n] == f), None) for f in rest[:2])
    if guide.turns and first is None:
        return f"Turn {name} less far or the other way (the sign of degrees), or move {b.s.name} out of its way."
    (there, extent), half = _at(b, k), np.broadcast_to(a.half, a.center.shape)
    low, high = a.center[group][:, 1]-half[group][:, 1], a.center[group][:, 1]+half[group][:, 1]
    before = max(0, k-1)
    came = 1. if first is None and (a.center[before]-half[before])[1] >= there[1]+extent[1]-.01*size else -1. if first is None and (a.center[before]+half[before])[1] <= there[1]-extent[1]+.01*size else 0.
    # Metres by which it has to rise to clear the top, or to sink to pass under the other thing.
    over, under = float((there[1]+extent[1]-low).max()), float((high-there[1]+extent[1]).max())
    some = group[np.linspace(0, len(group)-1, min(5, len(group))).astype(int)]
    goes = lambda way: all(around.free(n, np.array([0., way, 0.])) for n in some)  # noqa: E731
    sinks = under < over and goes(-under-.02*size) or over <= LIFT*size and under <= LIFT*size and not goes(over+.02*size) and goes(-under-.02*size)
    if sinks:
        lifts, height = True, f"{np.floor(100*(float((places[group][:, 1]).min())-under-.02*size)+1e-6)/100:.2f} or less, the second number of position, from frame {start} to {stop-1}"
    else:
        lifts, height = over <= LIFT*size, f"{np.ceil(100*(float((places[group][:, 1]+(there[1]+extent[1]-low)).max())+.02*size)-1e-6)/100:.2f} or more, the second number of position, from frame {start} to {stop-1}"
    # Where a key of its own puts it into the other thing, another place in this key is what helps.
    inside = [n for n in group if times[n] in written or n in (first, last)]
    if inside and not (guide.level and first is None and sunk(a, b, inside[-1], guide.line, size)[0] >= SUNK):
        ways = [(int(times[n]), way, _spot(places[n]+way*(1. if n in (first, last) else 1.+.02*size/norm(way)), way)) for n in inside[:4] for way in (around.out(a, b, n, n not in (first, last), came),)]
        write = " and ".join(f"{spot} at frame {f}" for f, _, spot in ways)
        if first is not None:
            return f"They are in each other from the start. Check the places of {a.s.name} and {b.s.name}, which are written where {name} stands at first, or write position {write}."
        f, way, spot = ways[0]
        if len(ways) == 1:
            return f"Its place at frame {f} is {norm(way):.2f} m too {'low for' if way[1] > 0 else 'high for' if way[1] else 'far into'} {b.s.name}. Write position {spot} there"+(
                f", and be at that height from frame {start} on: add a key there as well." if way[1] and guide.level and 0 < start < f else ".")
        return f"Keys of its own put it there. Write position {write}."
    if guide.slides and guide.level:
        # A drawer stops, a box that is carried goes higher. Nobody but the author knows which one it is.
        return f"Let {name} stop before frame {start}, move {b.s.name} out of its way, or take {name} "+(f"{'under' if sinks else 'over'} it at a height of {height}: add a key at each." if lifts else "around it with a key more.")
    if through is not None and abs(through[1]) > .7:
        return f"It goes through {b.s.name} from one side to the other. Take {name} past the edge of {b.s.name} first and change its height there: add a key beside it before frame {start}."
    if lifts:
        return f"Have {name} at a height of {height}: add a key at {start} and one at {stop-1}."
    return f"Take {name} around {b.s.name}: add a key beside it near frame {when}."


def _spot(p, way):
    """A place with two digits, rounded on along the way that leads out."""
    digits = [np.ceil(v*100-1e-6)/100 if w > 0 else np.floor(v*100+1e-6)/100 if w < 0 else round(float(v), 2) for v, w in zip(p, way)]
    return "["+", ".join(f"{v+0.:.2f}" for v in digits)+"]"


def grave(row, args):
    """Is this deep enough to fail a take, does it come out on the other side, or is a thin thing gone in a thin one? toleranceMetres holds what both materials give way."""
    return row.get("through", False) or row.get("swallowed", False) or row["depthMetres"]-row["toleranceMetres"] > (FAILS-TOLERANCE)*args.get("characterScale", 1.)


def said(rows, args):
    """The sentences for those that fail the take, worst first."""
    from motion_findings import FAILS as fails
    return [f"'{r['solid']}' on '{r['object']}' is {r['depthMetres']:.2f} m inside '{r['obstacle']}' at frame {r['peakFrame']} (frames {r['startFrame']} to {r['endFrame']-1}), "
            f"{'on the way of its own keys' if r.get('by') == 'keys' else 'while the '+r['joint'].replace('-', ' ')+' carries it'}{', and comes out on the other side' if r.get('through') else ', where hardly anything of it is left to see' if r.get('swallowed') else ''}. {r['fix']} {fails}"
            for r in rows if grave(r, args)][:4]


def _set_down(a, parts, b, hold, times, group, args):
    """Where the poses of a hand put what it holds into the top of something, what to write instead. To go around a table helps nobody who wants it on there.
    parts are all solids of the thing: the lowest one counts, so that the sentences about its handle and its body say the same."""
    if not hold["joint"].endswith("hand"):
        return None
    key, size = hold["joint"].split("-")[0]+"Hand", args.get("characterScale", 1.)
    poses = [(pose["frame"], pose[key]) for pose in args.get("poses", ()) if "position" in pose.get(key, {}) and times[group[0]] <= pose["frame"] <= times[group[-1]]]
    rows = []
    for frame, spec in poses:
        n = group[int(np.abs(times[group]-frame).argmin())]
        (middle, extent), (at, _) = _at(b, n), _at(a, n)
        low = min(float((spot := _at(part, n))[0][1]-spot[1][1]) for part in parts)
        high = max(float((spot := _at(part, n))[0][1]+spot[1][1]) for part in parts)
        up = float(middle[1]+extent[1])-low
        if not 0 < up <= min(SET*size, max(.75*(high-low), LOW*size)) or np.any(np.abs(at-middle)[[0, 2]] > extent[[0, 2]]):
            return None
        rows.append((frame, spec, up))
    if not rows:
        return None
    most = max(up for _, _, up in rows)
    if all(spec.get("space", "world") == "world" and not isinstance(spec["position"][1], str) for _, spec, _ in rows):
        spots = [(frame, _spot(np.array(spec["position"], float)+[0., most+.001*size, 0.], (0., 1., 0.))) for frame, spec, _ in rows]
        write = " and ".join(f"{spot} at {', '.join(str(f) for f, other in spots if other == spot)}" for spot in dict.fromkeys(spot for _, spot in spots))
        return f"The hand puts it {most:.2f} m too low for {b.s.name}. Write {key}.position {write}."
    return f"The hand puts it {most:.2f} m too low for {b.s.name}. Raise {key}.position by that much at {' and '.join(str(frame) for frame, _, _ in rows)}."


def _finding(a, b, hold, times, depth, limit, through=False, goes=True):
    start, stop = int(times[0]), int(np.ceil(times[-1]))+1
    peak = int(depth.argmax())
    when = float(times[peak])
    name = a.s.carrier
    fix = f"Add a key for {hold['joint']} before frame {int(when)} to take the whole of {name} around {b.s.name}."
    if b.s.carrier and (motion_rules.rule() < 64 or goes):
        fix = f"Move {name} past {b.s.carrier} at a different time, or change the path of {hold['joint']} near frame {int(when)}."
    elif b.s.shape == "box" and b.s.half[1] < min(b.s.half[0], b.s.half[2]) and abs(b.s.turned[1, 1]) > .99:
        fix = f"Pull the whole of {name} past the edge of {b.s.name} before changing height. Add a low or high hand key near frame {int(when)}."
    if start == hold["startFrame"] and times[0] == start:
        fix = f"Check the pickup pose and the starting positions of {a.s.name} and {b.s.name} at frame {start}."
    row = dict(object=name, solid=a.s.name, obstacle=b.s.name, joint=hold["joint"], startFrame=start, endFrame=stop, peakFrame=int(when),
               depthMetres=round(float(depth[peak]), 5), toleranceMetres=round(limit, 5), fix=fix, **({"through": True} if through else {}))
    if b.s.carrier:
        row["otherObject"] = b.s.carrier
    if when != int(when):
        row.update(betweenFrames=[int(when), int(when)+1], fraction=round(when-int(when), 4))
    return row


def collisions(args, moving, count, *, window=None):
    """Compare each held solid with separate obstacles, and by rule 64 each one that moves by its keys. A window selects frames of the full tracks, keeping absolute
    frame numbers."""
    start, end = (0, count) if window is None else (max(0, window[0]), min(count, window[1]))
    if start >= end:
        return []
    size = args.get("characterScale", 1.)
    shapes = [Solid(row) for row in args.get("obstacles", ()) if not row.get("ghost")]
    names = {s.carrier for s in shapes if s.carrier in moving}
    objects = {o["name"]: o for o in args.get("objects", ()) if o["name"] in names}
    # The way of a thing is judged as a whole, also where a window shows only a part of it.
    free = {name: steps for name, obj in objects.items() if (steps := freely(obj, *moving[name])).any()} if motion_rules.rule() >= 64 else {}
    if not free and not any(o.get("held") for o in objects.values()) or len({s.carrier for s in shapes}) <= 1:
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
    homes = {name: home_of(obj) for name, obj in objects.items()}

    def rank(row):
        return -row["depthMetres"], row["peakFrame"]

    out, downs = [], {}
    for piece in solids:
        owner = piece.carrier
        if owner in free:
            out += _keyed(piece, objects, moving, free, solids, placed, spans, snaps, (frames, fraction, times, samples), homes, size)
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
            if not len(ii) and (motion_rules.rule() < 64 or not active.any()):
                continue
            depth, passed = np.zeros(len(times)), []
            for first in range(0, len(ii), 1024):
                part = ii[first:first+1024]
                depth[part] = deep(a, b, part) if motion_rules.rule() >= 64 else penetration(a, b, part)
            if motion_rules.rule() >= 64:
                # What it goes through while a hand holds it. It changes hands without going anywhere.
                for hold in np.unique(spans[owner][active]):
                    passed += crossings(a, b, active & (spans[owner] == hold), depth, limit, homes, size)
                for n, metres, _ in passed:
                    depth[n] = max(depth[n], metres, limit+1e-6)
            hits, passed = np.flatnonzero(depth > limit+1e-7), {n for n, _, _ in passed}
            if not len(hits):
                continue
            breaks = (np.diff(hits) > 1) | (np.diff(spans[owner][hits]) != 0)
            for group in np.split(hits, np.flatnonzero(breaks)+1):
                hold = objects[owner]["held"][spans[owner][group[0]]]
                out.append(_finding(a, b, hold, times[group], depth[group], limit, not passed.isdisjoint(group.tolist()), _goes(b, group)))
                if motion_rules.rule() >= 64 and (fix := _set_down(a, [placed(s) for s in solids if s.carrier == owner], b, hold, times, group, args)):
                    downs.setdefault((owner, obstacle.name), []).append((out[-1]["startFrame"], out[-1]["endFrame"], fix))
                if motion_rules.rule() >= 64 and not _goes(b, group) and "through" not in out[-1] and grave(out[-1], args):
                    out[-1]["fix"] += _hollow(a, b, group[int(depth[group].argmax())], size)
                if len(out) >= 2*LIMIT:
                    out = sorted(out, key=rank)[:LIMIT]
    for row in out:
        # Each part of the thing that is in there at that time, also one that is through before the pose.
        fix = next((fix for start, end, fix in downs.get((row["object"], row["obstacle"]), ()) if row["startFrame"] < end and start < row["endFrame"]), None)
        if fix and row.get("by") != "keys":
            row["fix"] = fix
    return sorted(out, key=rank)[:LIMIT]


def _seen(name, other, moving):
    """Turns and places of one thing as they are in the space of another one, or in the scene."""
    turn, at = moving[name]
    if other is None:
        return turn, at
    r, p = moving[other]
    return r.transpose(0, 2, 1) @ turn, np.einsum("nji,nj->ni", r, at-p)


def _still(frames, objects, moving):
    """The transforms of all things at some whole frames, as Body wants them."""
    return {name: (moving[name][0][list(frames)], moving[name][1][list(frames)]-moving[name][0][list(frames)] @ home_of(obj)) for name, obj in objects.items()}


def _rides(owner, obstacle, first, last, objects, moving, free, solids, size):
    """Does this thing lie in a drawer of this very cabinet over these frames, and go along with it?"""
    for name, own in free.items():
        if name in (owner, obstacle.carrier):
            continue
        turn, at = _seen(owner, name, moving)
        if np.ptp(at[first:last+1], axis=0).max() > FAILS*size or np.ptp(turn[first:last+1], axis=0).max() > RATTLES[1]:
            continue
        parts = [s for s in solids if s.carrier == name]
        guide = Guide(objects[name], *_seen(name, obstacle.carrier, moving), home_of(objects[name]), own, size, np.concatenate([s.corners for s in parts]))
        still, there = _still(guide.ends, objects, moving), _still((first, last), objects, moving)
        spans = [[(body.center[0]-body.half[0], body.center[0]+body.half[0]) for body in (Body(s, there) for s in solids if s.carrier == who)] for who in (owner, name)]
        (low, high), (least, most) = ((np.min([a for a, _ in span], axis=0), np.max([b for _, b in span], axis=0)) for span in spans)
        middle = (low+high)/2
        if high[1] > most[1]+RIDES*guide.real or np.any(middle[[0, 2]] < least[[0, 2]]) or np.any(middle[[0, 2]] > most[[0, 2]]):
            continue
        others = [Body(s, still) for s in solids if s.carrier != name and s is not obstacle]
        if any(np.isinf(guide.room(Body(part, still), Body(obstacle, still), 0., others)) for part in parts):
            return True
    return False


def _carries(drawer, cabinet, moving, objects, steps, still, size, solids, limit):
    """Seen from the other side: is that one the drawer, and this one the cabinet that rolls along meanwhile?"""
    name, other = drawer.carrier, cabinet.carrier
    guide = Guide(objects[name], *_seen(name, other, moving), home_of(objects[name]), steps, size, np.concatenate([s.corners for s in solids if s.carrier == name]))
    return np.isinf(guide.room(Body(drawer, still), Body(cabinet, still), limit, [Body(s, still) for s in solids if s.carrier != name and s is not cabinet]))


def _keyed(piece, objects, moving, free, solids, placed, spans, snaps, grid, homes, size):
    """One solid of a thing that goes by its own keys against everything that is not a part of it."""
    (frames, fraction, times, samples), owner, out = grid, piece.carrier, []
    first = lambda name: (not (objects[name].get("mechanism") or {}).get("kind"), name)  # noqa: E731
    a, home = placed(piece), homes[piece.carrier]
    places = a.shift+a.turn @ home
    for obstacle in solids:
        other = obstacle.carrier
        if owner == other:
            continue
        # Only its own steps count, and only where the two move against each other. What goes along with the other thing, as a cup in a drawer, does not.
        steps, (seen_turn, seen_at) = free[owner], _seen(owner, other, moving)
        either = None
        if other is not None:
            apart = _moves(seen_turn, seen_at)
            steps = steps & apart
            if other in free and first(owner) < first(other):
                either = (steps | free[other]) & apart                    # What begins with one of them may end with the other.
            elif other in free:
                steps = steps & ~free[other]                              # The other one has counted it.
        if not steps.any() or _rattles(seen_turn, seen_at, steps, size):
            continue
        # A sample belongs to a step, or to the step before it or after it if it is a whole frame.
        def on(steps):
            padded = np.r_[False, steps, False]
            after = padded[np.minimum(frames+1, len(padded)-1)]
            chosen = np.where(fraction > 0, after, padded[frames] | after)
            return chosen if other is None else chosen & (spans[other] < 0) & ~snaps[other]          # What is held counts by itself.
        active = on(steps)
        # Where nothing moves for a while, the way goes on after it.
        way = steps if either is None else either
        k, n = np.flatnonzero(way), np.arange(len(way))
        whole = on(way | ~_moves(seen_turn, seen_at) & (n > k[0]) & (n < k[-1]))
        b = placed(obstacle)
        limit = TOLERANCE*size+a.s.soft+b.s.soft
        ii = np.flatnonzero(whole & np.all(np.abs(a.center-b.center) < a.half+b.half-limit, axis=1))

        def through(a):
            depth = np.zeros(len(times))
            for k in range(0, len(ii), 1024):
                depth[ii[k:k+1024]] = deep(a, b, ii[k:k+1024])
            return np.where(active, depth, 0.), crossings(a, b, whole, depth, limit, homes, size, active)
        depth, passed = through(a)
        if depth.max() <= limit+1e-7 and not passed:
            continue
        guide = Guide(objects[owner], seen_turn, seen_at, home, steps, size, np.concatenate([s.corners for s in solids if s.carrier == owner]))
        rest = guide.ends
        still = _still(rest, objects, moving)
        one, two, others = Body(piece, still), Body(obstacle, still), [Body(s, still) for s in solids if s.carrier != owner]
        guide.others = others
        room = guide.room(one, two, limit, [c for c in others if c.s is not obstacle])
        if np.isinf(room) or other in free and _carries(obstacle, piece, moving, objects, steps, still, size, solids, limit):
            continue
        if guide.framed(one, two):
            # The edge of a leaf turns into the post at its hinge. The rest of the leaf does not.
            if (parts := guide.outer(piece)) is not None:
                if guide.jamb(one, two):
                    near, depth = depth, np.zeros(len(times))
                    for beyond, more in (through(_like(a, s)) for s in parts):
                        passed += more
                        depth = np.maximum(depth, beyond)
                    # The box around a round or slanted leaf reaches farther than the leaf.
                    depth = np.minimum(depth, near)
                    depth = np.where(near > limit+max(room, min(HINGE[1]*guide.real, guide.edge())), near, depth)
                n = np.arange(len(times))
                seen = b.turn[n if b.s.carrier else 0*n].transpose(0, 2, 1) @ a.turn
                shut = (np.einsum("nij,ij->n", seen, two.turn[1 if b.s.carrier else 0].T @ one.turn[1])-1)/2 > SHUTS
                room = np.where(shut, max(room, guide.rests(one, two, limit)), room)
            else:
                # A wheel that turns is nowhere where it was not before.
                room = max(room, float(deep(one, two, np.array([0]))[0])-limit+CREEPS*size)
        elif (thin := _thin(piece, obstacle, limit, size)) and not guide.mechanism:
            room = min(room, thin-limit-1e-6)
        for n, metres, _ in passed:
            depth[n] = max(depth[n], metres)
        ways = {n: way for n, _, way in passed}
        hits = np.union1d(np.flatnonzero(depth > limit+room+1e-7), np.array(sorted(ways), int))
        if len(hits):
            # Between round shapes the depth is a lower bound that flickers. One crossing is told once.
            apart = np.flatnonzero(np.diff(times[hits]) > GAP)+1
            # A drawer that runs into a chair may go back into its cabinet, and what lies in it goes along.
            rides = {name for name in objects if name != owner and np.ptp(_seen(name, owner, moving)[1][np.unique(np.r_[np.flatnonzero(free[owner]), np.flatnonzero(free[owner])+1])], axis=0).max() < FAILS*size}
            natural = [c.s for c in others if c.s.carrier in rides or c.s.carrier == other and np.isinf(guide.room(one, c, limit, [d for d in others if d is not c]))]
            around = Around(owner, solids, placed, size, natural)
            # Would a mechanism say what this door does here? At first it may be in anything that it turns on, and at the end in a wall.
            hinge = guide.turns and not guide.mechanism and (
                "ends" if guide.framed(one, two) and depth.max() <= deep(one, two, np.array([1]))[0]+CREEPS*size and guide._shuts_in(one, two, [c for c in others if c.s is not obstacle]) else not guide.ajar(one, two) and "starts")
            slider = guide.would(one, two, [c for c in others if c.s is not obstacle])
            written = {key["frame"] for key in objects[owner]["keys"] if "position" in key}
            for group in np.split(hits, apart):
                if not _rides(owner, obstacle, int(times[group[0]]), int(np.ceil(times[group[-1]])), objects, moving, free, solids, size):
                    out.append(_own_way(a, b, times, depth, limit, group, places, rest, guide, size, written, next((ways[n] for n in group.tolist() if n in ways), None), around, hinge and (hinge == "ends" or times[group[0]] == rest[0]), slider))
    return out


def measure(args, tracks, sk):
    """Use scene metres, the delivered hand and the very same object tracks as the body clearance check."""
    import motion_keys_solve as solver
    loaded = {obj["name"] for obj in args.get("objects", ()) if obj.get("held") or motion_rules.rule() >= 64 and obj.get("keys") and "track" not in obj}
    if not loaded or not any(row.get("object") in loaded and not row.get("ghost") for row in args.get("obstacles", ())):
        return []
    count = len(tracks["root_positions"])
    moving = solver.tracks_of(args, count, solver.carried_by(tracks, sk, args.get("characterScale", 1.)))
    return collisions(args, moving, count)
