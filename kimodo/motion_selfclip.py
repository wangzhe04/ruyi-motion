"""One part of the body in another, measured on the skin and also half way between two frames that are far apart. Metres."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import math

import numpy as np

import motion_geometry_cache
import motion_rules as rules
import motion_skin

NEAR = .05                                     # how near two round limbs have to come before the skin is asked
FAST = .05                                     # metres that a limb may move against the other between two looks
# What can get into what. A thigh grows out of the trunk and an upper arm beside it, so only their outer halves count there.
PAIRS = (("left-leg", "right-leg"), ("left-hand", "left-leg"), ("left-hand", "right-leg"), ("right-hand", "left-leg"), ("right-hand", "right-leg"),
         ("left-hand", "right-arm"), ("right-hand", "left-arm"), ("left-arm", "right-arm"), ("left-arm", "left-leg"), ("left-arm", "right-leg"),
         ("right-arm", "left-leg"), ("right-arm", "right-leg"), ("left-leg", "torso"), ("right-leg", "torso"), ("left-arm", "torso"), ("right-arm", "torso"),
         ("left-hand", "torso"), ("right-hand", "torso"), ("left-hand", "head"), ("right-hand", "head"),
         ("left-arm", "head"), ("right-arm", "head"))
SOFT = rules.at("self.gives")
_CHAINS = {"arm": ("Arm", "ForeArm", "Hand"), "hand": ("Hand", "HandMiddle2"), "leg": ("Leg", "Shin", "Foot", "ToeBase")}
_THICK = dict(arm=.05, hand=.035, leg=.085, foot=.05, torso=.17, head=.12)


def _kind(part):
    return part.split("-")[-1]


# A scheduler can supply the complete, standard check for its own request. No device
# library is loaded by this module, and other threads keep their own choice.
_BACKEND = ContextVar("motion_selfclip_backend", default=None)
DIRECTIONS = tuple(direction for a, b in PAIRS for direction in (((a, b), (b, a)) if _kind(a) == _kind(b) else ((a, b),)))
_FIELDS = {"part", "other", "where", "in", "depthMetres", "startFrame", "endFrame", "peakFrame", "moveMetres", "at"}
_WORDS = dict(arm=("upper arm", "forearm", "hand"), hand=("hand", "fingers"), leg=("thigh", "shin", "foot", "toes"), foot=("foot", "toes"))


@contextmanager
def backend(dispatch):
    """dispatch(job) returns JSON rows or None to choose local measurement. Only the current context uses it."""
    token = _BACKEND.set(dispatch)
    try:
        yield
    finally:
        _BACKEND.reset(token)


def valid_job(job):
    """The reference skeleton in metres. Service jobs have no options that might silently be ignored."""
    if type(job) is not dict or job.keys() != {"turned", "xyz"}:
        return False
    t, x = job["turned"], job["xyz"]
    if not all(isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous for a in (t, x)):
        return False
    return (t.ndim == 4 and 0 < len(t) <= 512 and t.shape[1:] == (77, 3, 3) and x.shape == t.shape[:-1]
            and np.isfinite(t).all() and np.isfinite(x).all() and np.max(np.abs(t)) <= 1.001 and np.max(np.abs(x)) <= 1000.)


def _places(part):
    if part == "torso":
        return ("belly", "chest")
    if part == "head":
        return ("head",)
    side, kind = part.split("-")
    return tuple(f"{side} {word}" for word in _WORDS[kind])


def valid_rows(rows, frames):
    """Check the response shape, body parts and frame bounds. No rows means there was no overlap."""
    if type(rows) is not list or type(frames) is not int or frames <= 0 or len(rows) > frames*len(DIRECTIONS):
        return False
    prev = math.inf
    for row in rows:
        if type(row) is not dict or row.keys() != _FIELDS or not all(type(row[k]) is str for k in ("part", "other", "where", "in")):
            return False
        a, b = row["part"], row["other"]
        if a not in motion_skin.PARTS or (a.replace("foot", "leg"), b) not in DIRECTIONS:
            return False
        if row["where"] not in _places(a) or row["in"] not in _places(b):
            return False
        start, peak, end = row["startFrame"], row["peakFrame"], row["endFrame"]
        if not all(type(v) is int for v in (start, peak, end)) or not 0 <= start <= peak < end <= frames:
            return False
        depth = row["depthMetres"]
        if type(depth) is not float or not .02 <= depth <= min(prev, 10.):
            return False
        prev = depth
        for k in ("moveMetres", "at"):
            v = row[k]
            if type(v) is not list or len(v) != 3 or not all(type(n) is float and math.isfinite(n) for n in v):
                return False
    return True


def prefetch(tracks, sk, args, *, published=False):
    """Overlap an optional standard check with the CPU obstacle or trace pass."""
    sender = _BACKEND.get()
    if sender is not None and rules.rule() >= 21:
        from motion_selfclip_prefetch import Prefetch
        if isinstance(sender, Prefetch):
            sender.start(tracks, sk, args, published=published)


def _remote(dispatch, turned, xyz):
    job = dict(turned=np.ascontiguousarray(turned), xyz=np.ascontiguousarray(xyz))
    if not valid_job(job):
        return None
    try:
        with backend(None):
            rows = dispatch(job)
        if valid_rows(rows, len(turned)):
            return rows
    except InterruptedError:
        raise
    except Exception:
        # A failed worker or an unavailable queue must not suppress a collision.
        return None


@lru_cache(maxsize=None)
def _spots(part, against):
    """The spots of one part that can be wrong in another, with their patch and the names of the joints that own them."""
    from motion_surface import Patch, thinned
    data = motion_skin.body()
    names, points = np.array(data["names"]), data["points"]
    keep = np.isin(data["part"], _members(part))
    owner = names[data["owner"]]
    cap = part.split("-")[0].capitalize()
    at = {name: data["bind"][list(names).index(name), :3, 3] for name in names}
    for joint, end, share in ((cap+"Leg", cap+"Shin", .55 if against == "torso" else .3), (cap+"Arm", cap+"ForeArm", .5)):
        if part.endswith(("leg", "arm")) and joint in at and (against == "torso" or joint.endswith("Leg")):
            way = at[end]-at[joint]
            keep &= ~((owner == joint) & ((points-at[joint]) @ way/(way @ way) < share))
    size = dict(hand=.012, arm=.018, leg=.02, foot=.016, torso=.024, head=.02)[_kind(part)]
    ids = thinned(np.flatnonzero(keep), points, size)
    return Patch(ids, *(data[key] for key in ("points", "normals", "joints", "weights", "bind"))), owner[ids]


def _members(part):
    """Numbers of the skin parts that belong to a part here: a leg has its foot."""
    return [k for k, name in enumerate(motion_skin.PARTS) if name == part or part.endswith("leg") and name == part.replace("leg", "foot")]


@lru_cache(maxsize=None)
def _surface(part):
    """The skin of a part and, around its open ends, of what it grows out of: without that an arm that leaves the shoulder looks as if it were in the
    trunk. Numbers of the points, and which of them belong to the part."""
    from scipy.spatial import cKDTree
    from motion_surface import thinned
    data = motion_skin.body()
    points, mine = data["points"], np.isin(data["part"], _members(part))
    size = dict(hand=.012, arm=.018, leg=.02, foot=.016, torso=.024, head=.02)[_kind(part)]
    own = thinned(np.flatnonzero(mine), points, size)
    # Not of the other side: one thigh is near the other where a body stands at rest, and would find itself instead of the leg that it is in.
    other = dict(left="right-", right="left-").get(part.split("-")[0])
    around = np.flatnonzero(~mine & ~np.isin(data["part"], [k for k, name in enumerate(motion_skin.PARTS) if other and name.startswith(other)]))
    away, _ = cKDTree(points[mine]).query(points[around], distance_upper_bound=.14)
    beside = thinned(around[np.isfinite(away)], points, size)
    return np.r_[own, beside], np.arange(len(own)+len(beside)) < len(own)


@lru_cache(maxsize=None)
def shell(part):
    from motion_surface import Patch
    ids, own = _surface(part)
    data = motion_skin.body()
    return Patch(ids, *(data[key] for key in ("points", "normals", "joints", "weights", "bind"))), own


def _lines(names, xyz, part):
    """The bones of a part as segments, (frames, segments, 2, 3)."""
    if part == "torso":
        chain = ["Hips", "Spine2", "Chest", "Neck1"]
    elif part == "head":
        chain = ["Neck2", "HeadEnd"]
    else:
        side, kind = part.split("-")
        chain = [side.capitalize()+name for name in _CHAINS[kind]]
    ids = [names.index(name) for name in chain]
    return np.stack([xyz[:, ids[:-1]], xyz[:, ids[1:]]], axis=2)


def _gap(one, other):
    """Least distance between two sets of segments in every frame."""
    p, q, a, b = one[:, :, None, 0], one[:, :, None, 1], other[:, None, :, 0], other[:, None, :, 1]
    u, v, w = q-p, b-a, p-a
    uu, uv, vv, uw, vw = ((x*y).sum(axis=-1) for x, y in ((u, u), (u, v), (v, v), (u, w), (v, w)))
    s = np.clip((uv*vw-vv*uw)/np.maximum(uu*vv-uv*uv, 1e-12), 0., 1.)
    t = np.clip((uv*s+vw)/np.maximum(vv, 1e-12), 0., 1.)
    s = np.clip((uv*t-uw)/np.maximum(uu, 1e-12), 0., 1.)
    t = np.clip((uv*s+vw)/np.maximum(vv, 1e-12), 0., 1.)
    return np.linalg.norm(w+u*s[..., None]-v*t[..., None], axis=-1).min(axis=(1, 2))


def inside(points, body, ways, own, tree, *, directions=True):
    """Depth and, if requested, the way out. Only the skin of the part itself counts.

    Thin obstacles only need the depths. In that case the second result is None.
    """
    first, one = tree.query(points, k=1)
    depth = -np.maximum(first-.012, 1e-6)
    out = ways[one] if directions else None
    # Only what the nearest spot does not see far outside is worth a closer look.
    some = np.flatnonzero((np.einsum("ni,ni->n", points-body[one], ways[one]) < .008) & (first < .2))
    if len(some):
        away, ids = tree.query(points[some], k=6)
        share = np.exp((away[:, :1]**2-away**2)/(2*.012**2))
        share /= share.sum(axis=1, keepdims=True)
        flat = np.sum(share*np.einsum("nki,nki->nk", points[some][:, None]-body[ids], ways[ids]), axis=1)
        # Far from every spot is not inside, whatever the nearest normal says.
        inside = (flat < 0) & (away[:, 0] < np.maximum(.03, 1.5*-flat)) & (np.sum(share*own[ids], axis=1) > .6)
        depth[some[inside]] = -flat[inside]
        if directions:
            out[some] = np.sum(share[..., None]*ways[ids], axis=1)
    if not directions:
        return depth, None
    return depth, out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class Posed:
    """Skin of the parts in the frames that somebody asks about. Several pairs look at the same trunk."""

    def __init__(self, turned, xyz):
        self.turned, self.xyz, self.names = turned, xyz, list(motion_skin.body()["names"])
        self.known, self.trees = {}, {}

    def at(self, key, patch, frames, normals=False):
        gone = [f for f in frames if (key, f) not in self.known]
        for k in range(0, len(gone), 64):
            some = gone[k:k+64]
            points = patch.points_at(self.turned[some], self.xyz[some])
            ways = patch.normals_at(self.turned[some]) if normals else [None]*len(some)
            self.known.update(((key, f), pair) for f, pair in zip(some, zip(points, ways)))
        return {f: self.known[key, f] for f in frames}

    def tree(self, key, f):
        from scipy.spatial import cKDTree
        if (key, f) not in self.trees:
            self.trees[key, f] = cKDTree(self.known[key, f][0], balanced_tree=False)
        return self.trees[key, f]


COARSE = 3                                     # every third frame first, the others where something can happen between them


def _moments(pair, one, other, result):
    """Both evaluators fill result after each round. A later round may ask about intervening frames."""
    a, b = pair
    near = _gap(one, other)-_THICK[_kind(a)]-_THICK[_kind(b)] < NEAR
    if not near.any():
        return
    way = one[:, -1, 1]-other[:, 0, 0]
    move = np.r_[np.linalg.norm(np.diff(way, axis=0), axis=1), 0.]
    frames = np.flatnonzero(near)
    first = [int(f) for f in frames if f % COARSE == 0 or not near[max(0, f-1)] or f+1 == len(near) or not near[f+1]]
    yield [(f, 0.) for f in first]
    known = sorted(first)
    more = []
    for f, g in zip(known, known[1:]):
        if g-f < 2 or not near[f:g].all():
            continue
        # From one side and from the other: can it be inside on the way?
        if result[f, 0.][0]+result[g, 0.][0]+float(move[f:g].sum()) > 0:
            more.extend((k, 0.) for k in range(f+1, g))
    yield more
    yield [(int(f), k/count) for f in frames if f+1 < len(near) and near[f+1] and move[f] > FAST and max(result.get((f, 0.), (-1,))[0], result.get((f+1, 0.), (-1,))[0]) > -move[f]
           for count in (min(5, int(move[f]/FAST)+1),) for k in range(1, count)]


def depths(posed, pair):
    """Metres of the first part in the second at every moment that matters: moments, depth, spot, way out, owner."""
    from scipy.spatial import cKDTree
    xyz, (a, b), result = posed.xyz, pair, {}
    one, other = _lines(posed.names, xyz, a), _lines(posed.names, xyz, b)
    for moments in _moments(pair, one, other, result):
        if not moments:
            continue
        (mine, owner), (theirs, own) = _spots(a, b), shell(b)
        used = sorted({f for f, _ in moments} | {min(f+1, len(xyz)-1) for f, s in moments if s})
        points, body = posed.at((a, b), mine, used), posed.at(b, theirs, used, True)
        for f, share in moments:
            if share:
                g = min(f+1, len(xyz)-1)
                p, q, n = points[f][0]*(1-share)+points[g][0]*share, *(body[f][k]*(1-share)+body[g][k]*share for k in (0, 1))
                tree = cKDTree(q, balanced_tree=False)
            else:
                p, (q, n), tree = points[f][0], body[f], posed.tree(b, f)
            deep, out = inside(p, q, n, own, tree)
            m = int(deep.argmax())
            result[f, share] = float(deep[m]), p[m], out[m], owner[m]
    if not result:
        return None
    moments = sorted(result)
    return moments, np.array([result[m][0] for m in moments]), *([result[m][k] for m in moments] for k in (1, 2, 3))


def _soft(a, b):
    return SOFT.get("legs" if (a, b) == ("left-leg", "right-leg") else f"{_kind(a)}-{_kind(b)}", SOFT["other"])


@motion_geometry_cache.remember("legs")
def measure(turned, xyz, size=1., *, before=None, least=.02, pairs=PAIRS, window=None):
    """Rows of every part that is in another by more than what gives way, deepest first. xyz is in metres of the scene, size how big the body is.

    before are (rotations, positions) of a clip that was edited: what it did already is not the edit's fault."""
    dispatch = _BACKEND.get()
    # The standard leg-only report measures both directions. An empty result
    # contributes no rows to sorting or deduplication in a full CPU report.
    if (dispatch is None and pairs is PAIRS and PAIRS[0] == ("left-leg", "right-leg")
            and size == 1. and least == .02 and before is None and window is None
            and motion_geometry_cache.legs_clear(measure, turned, xyz, size)):
        pairs = PAIRS[1:]
    turned, small = np.asarray(turned, float), np.asarray(xyz, float)/size
    if (dispatch is not None and rules.rule() >= 21 and size == 1. and before is None and least == .02
            and pairs == (("left-leg", "right-leg"),) and window is None):
        from motion_selfclip_prefetch import Prefetch
        if isinstance(dispatch, Prefetch):
            try:
                found = dispatch.legs(turned, small)
                if found is not None:
                    return found
            except InterruptedError:
                raise
            except Exception:
                pass
    if (dispatch is not None and rules.rule() >= 12 and size == 1. and before is None and least == .02 and pairs is PAIRS and window is None):
        found = _remote(dispatch, turned, small)
        if found is not None:
            return found
    posed, was_posed = Posed(turned, small), None if before is None else Posed(np.asarray(before[0], float), np.asarray(before[1], float))
    return _summary(small, lambda pair: depths(posed, pair), size=size, pairs=pairs, least=least, window=window, before=was_posed)


def _summary(small, read, *, size=1., pairs=PAIRS, least=.02, window=None, before=None):
    """Turn the deepest points into the same report for both evaluators."""
    rows = []
    for pair in pairs:
        a, b = pair
        found = [(pair, read(pair))]
        if _kind(a) == _kind(b):
            found.append(((b, a), read((b, a))))
        for (one, other), row in found:
            if row is None:
                continue
            moments, depth, spots, ways, owner = row
            depth = depth-_soft(a, b)
            frame = np.array([m[0] for m in moments])
            worst = np.zeros(len(small))
            np.maximum.at(worst, frame, depth)
            if before is not None:
                # Comparing to the unedited clip only resets depths to zero. If
                # no frame reaches the report threshold now, none can after it.
                if worst.max(initial=0.) < least:
                    continue
                old = depths(before, (one, other))
                was = np.zeros(max(len(small), len(before.xyz)))
                if old is not None:
                    np.maximum.at(was, np.array([m[0] for m in old[0]]), old[1]-_soft(a, b))
                worst = np.where(worst > was[:len(worst)]+.01, worst, 0.)
            edges = np.flatnonzero(np.diff(np.r_[False, worst > least/2, False])).reshape(-1, 2)
            for lo, hi in edges:
                deep = float(worst[lo:hi].max())
                # Nobody sees what brushes by for a frame or two.
                if deep < least or hi-lo < 3 and deep < 2.2*least:
                    continue
                if window:
                    lo, hi = max(lo, window[0]), min(hi, window[1])
                    if lo >= hi:
                        continue
                    deep = float(worst[lo:hi].max())
                k = max((k for k in np.flatnonzero((frame >= lo) & (frame < hi))), key=lambda k: depth[k])
                rows.append(dict(part=_part(one, owner[k]), other=other, where=motion_skin.spot_of(owner[k]), **{"in": _name(other, spots[k], small, frame[k])},
                                 depthMetres=round(deep*size, 3), startFrame=int(lo), endFrame=int(hi), peakFrame=int(frame[k]),
                                 moveMetres=[round(float(v)*(depth[k]+_soft(a, b))*size, 3) for v in ways[k]], at=[round(float(v)*size, 3) for v in spots[k]]))
    rows.sort(key=lambda row: -row["depthMetres"])
    kept = []
    for row in rows:
        # The left leg in the right one is the right one in the left.
        if not any({row["part"].replace("foot", "leg"), row["other"]} == {old["part"].replace("foot", "leg"), old["other"]} and row["startFrame"] < old["endFrame"]+3
                   and old["startFrame"] < row["endFrame"]+3 for old in kept):
            kept.append(row)
    return kept


def _part(part, owner):
    return part.replace("leg", "foot") if part.endswith("leg") and owner.endswith(("Foot", "ToeBase", "ToeEnd")) else part


def _name(part, spot, xyz, frame):
    """The segment of the other part that is nearest to the spot, in words."""
    names = list(motion_skin.body()["names"])
    if part == "torso":
        chain, words = ["Hips", "Spine1", "Spine2", "Chest"], ["belly", "belly", "chest", "chest"]
    elif part == "head":
        return "head"
    else:
        side, kind = part.split("-")
        chain = [side.capitalize()+name for name in _CHAINS[kind]]
        words = _places(part)
    joints = np.array([xyz[frame, names.index(name)] for name in chain])
    if part == "torso":
        return words[int(np.linalg.norm(joints-spot, axis=1).argmin())]
    best = min(range(len(joints)-1), key=lambda k: np.linalg.norm(spot-(joints[k]+np.clip((spot-joints[k]) @ (joints[k+1]-joints[k])/max(np.sum((joints[k+1]-joints[k])**2), 1e-9), 0, 1)*(joints[k+1]-joints[k]))))
    return words[best]


def within(part, other, points, at, size=1.):
    """Numbers of the skin points of `part` that lie in `other`, near this place, and of those above them that hide them. points are all of one frame."""
    from scipy.spatial import cKDTree
    data = motion_skin.body()
    kinds = np.array(motion_skin.PARTS)[data["part"]]
    mine = np.flatnonzero((kinds == part) | (kinds == part.replace("leg", "foot")) | (kinds == part.replace("foot", "leg")))
    mine = mine[np.linalg.norm(points[mine]-at, axis=1) < .16*size]
    ids, own = _surface(other)
    near = np.linalg.norm(points[ids]-at, axis=1) < .3*size
    theirs, own = ids[near], own[near]
    if not len(mine) or len(theirs) < 8:
        return np.zeros(0, int)
    faces = data["faces"]
    normals = np.zeros_like(points)
    a, b, c = (points[faces[:, k]] for k in range(3))
    for k in range(3):
        np.add.at(normals, faces[:, k], np.cross(b-a, c-a))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    tree = cKDTree(points[theirs]/size)
    deep, _ = inside(points[mine]/size, points[theirs]/size, normals[theirs], own, tree)
    wrong = mine[deep > .003]
    return np.r_[wrong, theirs[np.unique(tree.query(points[wrong]/size, k=1)[1])]] if len(wrong) else wrong
