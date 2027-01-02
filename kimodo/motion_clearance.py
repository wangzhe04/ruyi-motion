"""Where the body runs into solid things: measured on its skin, also between two frames, with a way out.

A quick look with round limbs finds the moments that matter. Only there the skin itself is asked, which costs more.
"""
import copy

import numpy as np

import motion_rules as rules
from motion_solids import Placed, kind_of

# Metres. How near a round limb has to come before the skin is asked, how far anything may move between two looks, and
# how thick a thing has to be so that the skin alone tells how deep a limb is in it.
_NEAR, _STEP, _THICK, _LOOKS = .06, .02, .24, 10
CORE = .75                                     # share of its radius in which a limb is flesh for sure. Farther out the skin itself tells enough
TOUCH, REST, PALM = rules.at("clearance.skin"), rules.at("clearance.cushion"), rules.at("hand.onSurface")          # what each means says motion_rules.json
MARGIN = rules.at("clearance.fade")
_SEATED = "torso", "left-leg", "right-leg"
_SIT_WHERE = ("pelvis", "thigh", "belly", "chest")
STEPS = 9
_FINGERS = "Thumb", "Index", "Middle", "Ring", "Pinky"


class Limbs:
    """The round limbs of every frame and, on demand, the skin of a part."""

    def __init__(self, tracks, sk, lines, scale):
        import motion_skin
        self.xyz, self.sk, self.scale = np.asarray(tracks["posed_joints"], float), sk, scale
        self.turned = np.asarray(tracks["global_rot_mats"], float) if "global_rot_mats" in tracks else None
        self.skin, self.found, self.closed = motion_skin if motion_skin.can(sk, tracks) else None, {}, {}
        names, share = list(sk.bone_order_names), np.linspace(0., 1., STEPS)[None, :, None]
        self.parts, rows, radii = {}, [], []
        for start, end, _, radius, part in lines:
            a, b = (self.xyz[:, None, names.index(name)] for name in (start, end))
            self.parts.setdefault(part, []).extend(range(len(radii), len(radii)+STEPS))
            rows.append(a*(1-share)+b*share)
            radii.extend([radius*scale]*STEPS)
        self.points, self.radii = np.concatenate(rows, axis=1), np.array(radii)
        self.names = names

    def spots(self, part, frames):
        """Skin of this part in these frames, (frames, spots, 3). Every frame is posed once."""
        gone = [f for f in frames if (part, f) not in self.found]
        for k in range(0, len(gone), 64):
            some = gone[k:k+64]
            for f, points in zip(some, (self.skin.all_of if self.whole(part) else self.skin.spots)(part, self.turned[some], self.xyz[some], self.scale)):
                self.found[part, f] = points
        return np.stack([self.found[part, f] for f in frames])

    def whole(self, part):
        """Is every point of the skin of this part asked? Of a hand, because a millimetre counts there and a few spots miss up to two."""
        return part.endswith("hand") and rules.rule() > rules.OLD

    def shells(self, part, frames):
        """The closed skin around a part in these frames, {frame: (spots, ways out of them)}, and which of them belong to the part."""
        from motion_selfclip import shell
        patch, own = shell(part)
        gone = [f for f in frames if (part, f) not in self.closed]
        for k in range(0, len(gone), 64):
            some = gone[k:k+64]
            points, ways = patch.points_at(self.turned[some], self.xyz[some]/self.scale)*self.scale, patch.normals_at(self.turned[some])
            self.closed.update(((part, f), pair) for f, pair in zip(some, zip(points, ways)))
        return {f: self.closed[part, f] for f in frames}, own

    def owner(self, part, k):
        return self.skin.spot_of(self.names[(self.skin.owners(part) if self.whole(part) else self.skin.patches()[part][1])[k]])


def thickness(solid):
    """Twice the radius of the largest ball that fits in: a limb deeper than half of it comes out on the other side."""
    if solid.shape == "box":
        return 2*float(solid.half.min())
    if solid.shape == "ring":
        return 2*solid.rim
    if solid.shape in ("capsule", "cylinder"):
        return 2*solid.radius if solid.shape == "capsule" else min(2*solid.radius, float(np.linalg.norm(solid.b-solid.a)))
    return float(min(np.ptp(solid.points @ way) for way in solid.planes()))


def closes_around(solid, scale=1.):
    """Can fingers close around it? A handle, a wheel, a bar. Not the leaf of a door, however thin it is."""
    return solid.kind in ("handle", "wheel") or solid.slim < rules.at("hand.barThickness")*scale


def _firm_leaf(solid, part, scale):
    """Even one frame through the face of a door matters when fitting the hand to a handle."""
    return (rules.rule() >= 28 and part.endswith("-hand") and solid.kind in ("panel", "glass")
            and not solid.soft and not closes_around(solid, scale))


def hand_room(solid, touched=True, scale=1.):
    """Metres that a hand may be in a solid. The solver, `passed`, the repair of motion_fit, the scores and the tests of the examples all ask here.

    What a fist closes around is as deep in it as the fingers are thick. On a surface only the skin gives way, and a cushion as much as it is soft.
    """
    if rules.rule() > rules.OLD and not closes_around(solid, scale):
        return max(rules.at("hand.onSurface"), solid.soft)
    kind = "hand.aroundHandle" if solid.kind in ("handle", "wheel") else "hand.aroundBar" if closes_around(solid, scale) else "hand.onSurface"
    return max(solid.soft, rules.at(kind if touched else "hand.passing"))


def looks(gap, points, frames):
    """Moments to look at, as (frame, share of the way to the next one). gap is how far each limb point is from the solid."""
    rows, last = [], len(gap)-1
    way = np.linalg.norm(np.diff(points, axis=0), axis=-1) if last else np.zeros((0, gap.shape[1]))
    here = (gap < _NEAR).any(axis=1)
    between = (np.minimum(gap[1:], gap[:-1])-way/2 < _NEAR) if last else np.zeros((0, gap.shape[1]), bool)
    crossing = between.any(axis=1)
    here[:-1] |= crossing
    here[1:] |= crossing
    for f in np.flatnonzero(here).tolist():
        rows.append((f, 0.))
        if f < last and crossing[f]:
            count = min(_LOOKS, int(np.ceil(way[f][between[f]].max()/_STEP)))
            rows.extend((f, k/count) for k in range(1, count))
    return rows


def depths(limbs, solid, placed, part, local, frames=None):
    """How deep the part is in the solid at every moment that matters: moments, metres, the deepest spot (as the solid sees it), its name."""
    ids = limbs.parts[part]
    points, radii = local[:, ids], limbs.radii[ids]
    gap = solid.distance(points)-radii
    moments = looks(gap, points, frames)
    if not moments:
        return None
    f, share = np.array([m[0] for m in moments]), np.array([m[1] for m in moments])[:, None, None]
    after = np.minimum(f+1, len(points)-1)
    axis = points[f]*(1-share)+points[after]*share
    inside = -solid.distance(axis)
    core = np.zeros(len(f), bool)
    if limbs.skin is None:
        # Another skeleton: round limbs are all there is.
        k = (inside+radii).argmax(axis=1)
        rows = np.arange(len(f))
        return moments, (inside+radii)[rows, k], axis[rows, k], [part.replace("-", " ")]*len(f), core
    used = sorted({*f.tolist(), *after.tolist()})
    at = {frame: k for k, frame in enumerate(used)}
    skin = limbs.spots(part, used)
    way = placed.way(solid, len(limbs.xyz))
    if way is not None:
        skin = np.einsum("nji,nmj->nmi", way[0][used], skin-way[1][used][:, None])
    one, other = (skin[[at[t] for t in rows]] for rows in (f.tolist(), after.tolist()))
    skin = one*(1-share)+other*share
    deep = -solid.distance(skin)
    k, rows = deep.argmax(axis=1), np.arange(len(f))
    depth, spot, owner = deep[rows, k], skin[rows, k], [limbs.owner(part, i) for i in k]
    if thickness(solid) < _THICK*limbs.scale:
        # A thin thing cannot be deep in the skin, or passes between two spots of it. There it counts how deep the thing is in the limb.
        near = np.flatnonzero(((inside > -radii*CORE) & (inside+radii > np.maximum(depth, 0.)[:, None])).any(axis=1))
        limbs.shells(part, sorted({moments[i][0] for i in near} | {min(moments[i][0]+1, len(points)-1) for i in near if moments[i][1]}))
        for i in near:
            found = pierced(limbs, solid, placed, part, moments[i], axis[i], radii)
            if found and found[0] > max(depth[i], 0.):
                depth[i], spot[i], owner[i] = found
                core[i] = True
    return moments, depth, spot, owner, core


def pierced(limbs, solid, placed, part, moment, axis, radii, shift=None):
    """The place of a thin solid that is deepest below the skin of a part at one moment: metres, where, and what of the body is there. None if none is."""
    from scipy.spatial import cKDTree
    from motion_selfclip import inside
    aside = np.zeros(3) if shift is None else shift if solid.carrier is None or placed.way(solid, 1) is None else shift @ placed.way(solid, moment[0]+1)[0][-1]
    axis = axis+aside
    places = solid.places(axis, radii+.03*limbs.scale)
    if not len(places):
        return None
    (f, share), way = moment, placed.way(solid, len(limbs.xyz))
    g = min(f+1, len(limbs.xyz)-1) if share else f
    posed, own = limbs.shells(part, sorted({f, g}))
    # As the solid sees both frames, and between them.
    (one, n1), (two, n2) = (posed[k] if way is None else ((posed[k][0]-way[1][k]) @ way[0][k], posed[k][1] @ way[0][k]) for k in (f, g))
    body, ways = one*(1-share)+two*share+aside, n1*(1-share)+n2*share
    size = limbs.scale
    deep, _ = inside(places/size, body/size, ways, own, cKDTree(body/size), directions=False)
    k = int(deep.argmax())
    if deep[k] <= .004:
        return None
    spots = limbs.spots(part, [f])[0]
    spots = spots if way is None else (spots-way[1][f]) @ way[0][f]
    return float(deep[k])*size, places[k], limbs.owner(part, int(np.linalg.norm(spots-places[k], axis=1).argmin()))


class Hand:
    """The bones of a hand from the forearm to every finger tip, as a solid sees them. A solid that is thinner than the hand is never deep in its
    skin, and its nearest side may be the far one. So this asks on which side the hand came in, and whether it comes out on the other."""

    def __init__(self, limbs, side):
        cap, names = side.capitalize(), limbs.names
        fingers = [[k for k, name in enumerate(names) if name.startswith(cap+"Hand"+finger)] for finger in _FINGERS]
        self.arm, self.wrist, self.fingers = names.index(cap+"ForeArm"), names.index(cap+"Hand"), [row for row in fingers if len(row) > 1]
        self.limbs, self.side = limbs, side
        self.middle = next((row for row in self.fingers if "Middle" in names[row[0]]), None)

    def lines(self, x):
        """Every way from the forearm to a finger tip, (points, 3), of one moment."""
        start, wrist = x[self.arm]+.6*(x[self.wrist]-x[self.arm]), x[self.wrist]
        if not self.fingers:
            way = (wrist-x[self.arm])/max(np.linalg.norm(wrist-x[self.arm]), 1e-9)
            return [np.stack((start, wrist, wrist+.17*self.limbs.scale*way))]
        return [np.concatenate(([start, wrist], x[row])) for row in self.fingers]

    def closed(self, x):
        """Degrees that the middle finger is bent from the palm to its tip."""
        if self.middle is None:
            return 0.
        a, b = x[self.middle[0]]-x[self.wrist], x[self.middle[-1]]-x[self.middle[-2]]
        return float(np.degrees(np.arccos(np.clip(a @ b/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-9), -1., 1.))))

    def stuck(self, solid, placed, moments):
        """{moment number: (metres past the side where it came in, is it out on the other, where, the way back, what of it)}."""
        if solid.shape == "ring" or solid.kind in ("handle", "wheel"):
            return {}                              # Hands close around these, and a hole is no wall.
        normals, offsets = halves(solid)
        x, found = placed.local(solid, self.limbs.xyz), {}
        for i, (f, share) in enumerate(moments):
            here = x[f]*(1-share)+x[min(f+1, len(x)-1)]*share
            if closes_around(solid, self.limbs.scale) and self.closed(here) > rules.at("hand.closed"):
                continue
            for line in self.lines(here):
                row = _past(line, normals, offsets)
                if row and (i not in found or (row[1], row[0]) > (found[i][1], found[i][0])):
                    found[i] = *row[:4], f"{self.side} {'hand' if row[4] < 2 else 'fingers'}"
        return found


def _past(line, normals, offsets):
    """How far a line of bones is past the face through which it goes into a convex solid: metres, whether it is out on the other side, the farthest
    place, the way out of that face, and in which piece it went in. None if it stays outside."""
    height, best, face, since = line @ normals.T+offsets, None, None, 0
    # A whole finger strictly outside a common face cannot cross this solid.
    if len(line) < 2 or (height.min(axis=0) > 1.e-8).any():
        return None
    for k in range(len(line)-1):
        speed = height[k+1]-height[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -height[k]/speed
        enter, leave = np.where(speed < -1e-12, t, -np.inf), np.where(speed > 1e-12, t, np.inf)
        first, last = enter.max(), leave.min()
        if ((np.abs(speed) <= 1e-12) & (height[k] > 0)).any() or first >= last or first > 1 or last < 0:
            continue
        if first >= 0:
            face, since = int(enter.argmax()), k
        if face is None:
            continue                               # It begins inside. That is for the arm to tell.
        far = min(1., last)
        place, out = line[k]+far*(line[k+1]-line[k]), False
        deep = -(height[k]+far*speed)[face]
        if last <= 1 and normals[face] @ normals[int(leave.argmin())] < -.7:
            beyond = -height[k+1:, face]
            if beyond.max() > deep+rules.at("hand.through"):
                deep, place, out = beyond.max(), line[k+1+int(beyond.argmax())], True
        if best is None or (out, deep) > (best[1], best[0]):
            best = float(deep), out, place, normals[face], since
        if last <= 1:
            face = None
    return best


def halves(solid):
    """The half spaces whose common part is the solid, or the hull of one that is no hull itself."""
    from scipy.spatial import ConvexHull
    if solid.shape == "convex":
        return solid.hull[:2]
    if solid.shape == "box":
        ways = solid.planes()
        return ways, -(solid.corners @ ways.T).max(axis=0)
    found = ConvexHull(solid.corners)
    return found.equations[:, :3], found.equations[:, 3]


def leave(points, solid, ways):
    """Metres that these points have to go along each of the ways until none of them is in the solid any more."""
    normals, offsets = halves(solid)
    height, speed = points @ normals.T+offsets, ways @ normals.T
    result = []
    for s in speed:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -height/s
        out = np.where(s > 1e-9, t, np.inf).min(axis=1)
        enter = np.where(s < -1e-9, t, -np.inf).max(axis=1)
        never = ((np.abs(s) <= 1e-9) & (height > 0)).any(axis=1)
        result.append(float(np.where(~never & (out > np.maximum(enter, 0.)), out, 0.).max()))
    return np.array(result)


def shed(axis, radii, solid, ways):
    """Metres that a round limb has to go along each of the ways until no place of the solid is in it any more."""
    near = solid.places(axis, radii+.25)
    if not len(near):
        return np.zeros(len(ways))
    apart = near[:, None]-axis[None]
    result = []
    for way in ways:
        along = apart @ way
        room = radii**2-((apart**2).sum(axis=2)-along**2)
        result.append(float(np.where(room > 0, along+np.sqrt(np.maximum(room, 0.)), 0.).max(initial=0.)))
    return np.array(result)


def way_out(limbs, placed, solid, part, moment, ground=None, core=False):
    """The shortest straight move of the whole part that ends outside, does not end in another solid and not in the floor. In scene axes."""
    f, share = moment
    g = min(f+1, len(limbs.xyz)-1)
    ids = np.array(limbs.parts[part])
    points = limbs.skin.all_of(part, limbs.turned[[f, g]], limbs.xyz[[f, g]], limbs.scale) if limbs.skin else [np.concatenate([
        limbs.points[k][ids]+limbs.radii[ids][:, None]*way for way in np.concatenate((np.eye(3), -np.eye(3)))]) for k in (f, g)]
    into, spun = {}, {}
    for other in placed:
        way = placed.way(other, len(limbs.xyz))
        spun[id(other)] = np.eye(3) if way is None else way[0][g if share > .5 else f]
        here, there = points if way is None else ((points[k]-way[1][frame]) @ way[0][frame] for k, frame in enumerate((f, g)))
        into[id(other)] = here*(1-share)+there*share
    ways = solid.planes()
    sizes = leave(into[id(solid)], solid, ways)
    if core:
        # What is stuck in the middle of a limb touches little of its skin. All of the flesh has to come off it.
        axis = placed.local(solid, limbs.points[:, ids])
        sizes = np.maximum(sizes, shed(axis[f]*(1-share)+axis[g]*share, limbs.radii[ids], solid, ways))
    best = None
    for way, size in sorted(zip(ways.tolist(), sizes), key=lambda row: row[1])[:8]:
        move = spun[id(solid)] @ np.array(way)*size
        # Out of one thing and into the next is no way out. It only stays when there is no other.
        worse = 0.
        for other in placed:
            if other is solid or other.ghost:
                continue
            before = float(-other.distance(into[id(other)]).min())
            after = float(-other.distance(into[id(other)]+move @ spun[id(other)]).min())
            worse = max(worse, min(after, after-max(0., before)))
        if ground is not None and move[1] < 0:
            worse = max(worse, 4*float(ground-(points[0][:, 1].min()+move[1])))
        price = size+(4*worse if worse > TOUCH else 0.)
        if best is None or price < best[0]:
            best = price, move
    return best[1]


def allowance(n, solid, part, rests, fists, touches, scale, told=True):
    """Metres that this part may lie in this solid in every frame. Without key poses nobody told what carries the body, and a seat speaks for itself."""
    allowed = np.full(n, max(TOUCH, solid.soft))
    if rules.rule() < 64 and not told and part in _SEATED and kind_of(solid) == "seat":
        allowed[:] = np.maximum(allowed, REST*max(1., scale))
    by_hand = part.endswith("hand") and rules.rule() > rules.OLD
    for who, a, b in rests.get(solid.name, []) if not by_hand and rules.rule() < 64 else ():
        if who == "pelvis" and part in _SEATED or who == part:
            allowed[max(0, a):b] = np.maximum(allowed[max(0, a):b], REST*max(1., scale))        # a bigger body is also thicker
    if part.endswith("hand"):
        # Whoever told what the hands touch gets a hand that only passes measured more closely.
        allowed[:] = np.maximum(allowed, hand_room(solid, touches is None, scale))
        for name, side, a, b in touches or ():
            if side+"-hand" == part and (name == solid.name or name is not None and name == solid.carrier or name is None):
                allowed[max(0, a-MARGIN):b+MARGIN] = np.maximum(allowed[max(0, a-MARGIN):b+MARGIN], hand_room(solid, True, scale))
    if rules.rule() >= 64:
        for name in {solid.name, solid.carrier}:
            for who, a, b in rests.get(name, ()):
                if who == part or who == "pelvis" and part in _SEATED:
                    allowed[max(0, a):b] = max(TOUCH, solid.soft)
    for name, side, a, b in fists:
        # A thing in the fist touches that hand and its forearm, also while the hand comes and goes.
        if name == solid.carrier and part in (side+"-hand", side+"-arm"):
            allowed[max(0, a-MARGIN):b+MARGIN] = np.inf
    return allowed


def measure(tracks, sk, obstacles, lines, runs, poses=(), objects=None, *, homes=None, fists=(), touches=None, scale=1., ground=None, window=None, report_soft=False, brushes=None):
    """Deepest overlap per body part and solid, in the units of the tracks, deepest first. poses None: nobody knows what carries the body."""
    told, poses = poses is not None, poses or ()
    limbs, placed = Limbs(tracks, sk, lines, scale), Placed(obstacles, objects, homes)
    n, rows, rests = len(limbs.xyz), [], {}
    for a, b in zip(poses, [*poses[1:], None]):
        # A part that rests on something may sink into its cushion until the next pose says otherwise.
        for text in a.get("support", ()):
            part, _, place = text.partition("@")
            rests.setdefault(place, []).append((part, a["frame"]-MARGIN, b["frame"]+MARGIN if b else n))
    sinks = {}
    hips = limbs.xyz[:, [limbs.names.index("Hips")]]
    for solid in placed:
        if solid.ghost:
            continue
        local = placed.local(solid, limbs.points)
        low, high = solid.bounds
        seat = placed.local(solid, hips)[:, 0]
        # Sitting or lying on it, not leaning over it from the side.
        above = ((seat > low-.1) & (seat < high+.1))[:, [0, 2]].all(axis=1) & (seat[:, 1] > high[1]-.05)
        supported = np.zeros(n, bool)
        if rules.rule() >= 64 and limbs.skin:
            for name in (solid.name, solid.carrier):
                for who, a, b in rests.get(name, ()):
                    if who == "pelvis":
                        supported[max(0, a):b] = above[max(0, a):b]
            if supported.any():
                import motion_ground
                if not motion_ground._fitted(solid):
                    supported &= motion_ground._astride(solid, placed, limbs.xyz)
        for part in limbs.parts:
            found = depths(limbs, solid, placed, part, local)
            if found is None:
                continue
            moments, depth, spot, owner, core = found
            allowed, frame = allowance(n, solid, part, rests, fists, touches, scale, told), np.array([m[0] for m in moments])
            back, out = {}, np.zeros(len(frame), bool)
            if part.endswith("hand") and thickness(solid) < rules.at("hand.wallThickness")*scale:
                depth, spot, owner = depth.copy(), np.array(spot, float), list(owner)
                for i, (deep, beyond, place, way, name) in Hand(limbs, part.split("-")[0]).stuck(solid, placed, moments).items():
                    if np.isfinite(allowed[frame[i]]) and (beyond or deep > max(allowed[frame[i]], depth[i])):
                        depth[i], spot[i], owner[i], back[i], out[i] = max(deep, depth[i]), place, name, way, beyond
            if report_soft and solid.soft:
                # Flesh gives way on a hard seat as well. Only what goes deeper comes from soft.
                hard = copy.copy(solid)
                hard.soft = 0.
                bare = allowance(n, hard, part, rests, fists, touches, scale, told)
                free = np.isfinite(allowed[frame]) & ~out & (depth > bare[frame])
                deepest = float(depth[free].max(initial=0.))
                if deepest > max(.02, sinks.get(solid.name, 0.)):
                    sinks[solid.name] = deepest
            over, worst = (depth > allowed[frame]) | out, np.zeros(n)
            if part in _SEATED and supported.any():
                # Only contact around the pelvis can wrap a narrow top or
                # settle into a fitted cushion. Check each subframe separately.
                near = np.linalg.norm(spot-seat[frame], axis=1) < .32*scale
                over &= ~(supported[frame] & near & (depth <= REST*scale))
            if brushes is not None:
                light = np.flatnonzero(~over & (allowed[frame] == TOUCH) & (depth >= .005) & (depth <= TOUCH))
                if len(light):
                    k = light[depth[light].argmax()]
                    brushes.append((float(depth[k]), f"the {part.replace('-', ' ')} touches by {100*depth[k]:.1f} cm (allowed) at {solid.name}, frame {frame[k]}"))
            np.maximum.at(worst, frame[over], depth[over])
            for a, b in runs(worst > 0):
                if window and (b <= window[0] or a >= window[1]):
                    continue
                mine = np.flatnonzero(over & (frame >= a) & (frame < b))
                duration = b-a
                if (duration < 2 and not _firm_leaf(solid, part, scale)
                        and worst[a:b].max() < max(rules.at("clearance.brush"), allowed[a]+rules.at("clearance.brushOver")) and not out[mine].any()):
                    continue
                if window:
                    mine = mine[(frame[mine] >= window[0]) & (frame[mine] < window[1])]
                    if not len(mine):
                        continue  # The window covers only a gap between contacts.
                    a, b = frame[mine[0]], frame[mine[-1]]+1
                mine = mine[out[mine]] if out[mine].any() else mine
                k = mine[depth[mine].argmax()]
                rows.append(row(limbs, placed, solid, part, moments[k], depth[k], spot[k], owner[k], (a, b), ground, bool(core[k]), back.get(k)))
                if window:
                    rows[-1]["_duration"] = duration
                if out[k]:
                    rows[-1]["through"] = True
                # Long in the top of a box with the seat or the thighs, and nobody said that it carries the body.
                peak, move = moments[k][0], np.array(rows[-1]["moveMetres"])
                if (part in _SEATED and duration >= 10 and above[peak] and allowed[peak] == TOUCH and depth[k] < REST*max(1., scale)+.04
                        and move[1] > .9*np.linalg.norm(move)):
                    if rules.rule() >= 64 and (any(name == solid.carrier for name, *_ in fists) or
                            any(who == "pelvis" and a <= peak < b for name in (solid.name, solid.carrier)
                                for who, a, b in rests.get(name, ()))):
                        continue
                    rows[-1]["seat"] = True
    rows.sort(key=lambda r: -r["depthMetres"])
    return (rows, sinks) if report_soft else rows


def row(limbs, placed, solid, part, moment, depth, spot, owner, span, ground, core, back=None):
    f, share = moment
    way = placed.way(solid, len(limbs.xyz))
    if way is not None:
        here, there = (way[0][k] @ spot+way[1][k] for k in (f, min(f+1, len(limbs.xyz)-1)))
        spot = here*(1-share)+there*share
    if back is not None:
        # Out the way it came. Straight on would leave it on the wrong side.
        turn = np.eye(3) if way is None else way[0][min(f+1, len(limbs.xyz)-1) if share > .5 else f]
        move, core = turn @ np.asarray(back)*(depth+.01), False
    else:
        move = way_out(limbs, placed, solid, part, moment, ground, core)
    if core and np.linalg.norm(move) > 1e-6:
        ids, g = limbs.parts[part], min(f+1, len(limbs.xyz)-1)
        axis = placed.local(solid, limbs.points[:, ids])
        for _ in range(4):
            # A shoulder is thicker than the bone line in it.
            left = pierced(limbs, solid, placed, part, moment, axis[f]*(1-share)+axis[g]*share, limbs.radii[ids], move)
            if left is None or left[0] <= TOUCH/2:
                break
            move = move*(1+(left[0]+.005)/np.linalg.norm(move))
    result = dict(obstacle=solid.name, part=part, depthMetres=round(float(depth), 3), startFrame=int(span[0]), endFrame=int(span[1]), peakFrame=int(f),
                  moveMetres=(move+0.).round(3).tolist(), where=owner, at=(np.asarray(spot)+0.).round(3).tolist())
    if share:
        result["betweenFrames"] = [int(f), int(f)+1]
    return result
