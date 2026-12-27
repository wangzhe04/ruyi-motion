"""The feet of a motion out of the model: how far they slide, which joints go too far, and a pass that holds a foot where it stands.

Everything here is numpy on the hips and the two legs, in metres, Y up, 30 frames a second. The numbers are in motion_rules.json under `generated`.
Only for the skeletons of SOMA (30 and 77 joints).
"""
import numpy as np

import motion_rules as rules

FPS = 30
SIDES = ("Left", "Right")
LOW, FLAT = rules.generated("slide.low"), rules.generated("slide.flat")
PACE = rules.generated("slide.pace")
LIMITS = rules.generated("limits")
STAND, HIGH = rules.generated("stand"), rules.generated("stand.high")
GLIDE, MOST, EASE = rules.generated("hold.glide"), rules.generated("hold.most"), rules.generated("hold.ease")
SOLE, WOBBLE = rules.generated("hold.flat"), rules.generated("hold.turn")
REACH, LOWER = rules.generated("hold.reach"), rules.generated("hold.lower")
BEND, RISE = rules.generated("heel.ankle"), rules.generated("heel.frames")
APART = rules.generated("choice.legs")
WORSE, SNAP = rules.generated("undo.joint"), rules.generated("undo.knee")
MARGIN = rules.generated("undo.motion")


def fits(sk):
    """Whether this skeleton has the feet that these numbers are for."""
    return sk.name in ("somaskel30", "somaskel77")


class Legs:
    """Both legs of a motion with their world rotations and places. r: frames x joints x 3 x 3, p: frames x 3.

    Each side has a thigh, shin, foot and toe base. On SOMA77 the last place is the toe tip.
    """

    def __init__(self, r, p, sk):
        names, rest = sk.bone_order_names, sk.neutral_joints.numpy().astype(float)
        self.ids = [[names.index(side+part) for part in ("Leg", "Shin", "Foot", "ToeBase")] for side in SIDES]
        self.hips, self.root = np.asarray(r[:, 0], float), np.asarray(p, float)
        self.turns, self.places, self.bones = [], [], []
        for side, chain in zip(SIDES, self.ids):
            world, at, parent = self.hips, self.root, 0
            turns, places, bones = [], [], []
            for joint in chain:
                bone = rest[joint]-rest[parent]
                at = at+world @ bone
                world = world @ np.asarray(r[:, joint], float)
                turns.append(world)
                places.append(at)
                bones.append(bone)
                parent = joint
            self.turns.append(turns)
            if sk.name == "somaskel77":
                tip = names.index(side+"ToeEnd")
                places.append(at+world @ (rest[tip]-rest[parent]))
            self.places.append(places)
            self.bones.append(bones)

    def ankle(self, side):
        return self.places[side][2]

    def toe(self, side):
        return self.places[side][3]


def _step(track):
    """Metres over the ground from every frame to the next."""
    return np.linalg.norm(np.diff(track[:, [0, 2]], axis=0), axis=1)


def _pace(toe):
    """Metres a second over the ground in every frame, the slower of the way there and the way on."""
    step = _step(toe)*FPS
    if not len(step):
        return np.full(len(toe), np.inf)
    return np.minimum(np.r_[step[:1], step], np.r_[step, step[-1:]])


def _level(height, tolerance=HIGH["level"]):
    """Frames in a sustained height plateau. Crossing a height band slowly is not a landing."""
    n = HIGH["frames"]
    if len(height) < n:
        return np.zeros(len(height), bool)
    spans = np.lib.stride_tricks.sliding_window_view(height, n)
    return np.convolve(np.ptp(spans, axis=1) < tolerance, np.ones(n)) > 0


def _support(legs, side):
    """Raised surfaces and frames where the pose alone is ambiguous. A single lifted leg can be held still in midair."""
    toe, rows = legs.toe(side), []
    height = toe[:, 1]
    upright = legs.root[:, 1]-height > HIGH["hips"]
    doubt = ~upright | (len(toe) < STAND["frames"])
    fits = (height >= STAND["toe"]) & (_pace(toe) < STAND["pace"]) & upright & _level(height)
    other = legs.toe(1-side)
    paired = (other[:, 1] >= STAND["toe"]) & (_pace(other) < STAND["pace"])
    paired &= legs.root[:, 1]-np.minimum(height, other[:, 1]) > HIGH["support"]
    for a, b in _runs(fits):
        if b-a >= HIGH["frames"]:
            # On stairs the other foot follows up or comes down from above. A lone raised foot gives no such evidence.
            level = float(np.median(height[a:b]))-HIGH["toe"]
            start = max(0, a-HIGH["frames"]-STAND["gap"])
            landed = level < HIGH["step"] and a and height[start:a].max() > height[a]+HIGH["near"]
            if np.ptp(height[a:b]) < HIGH["near"] and (landed or np.count_nonzero(paired[a:b]) >= HIGH["frames"]):
                rows.append((a, b, level))
            else:
                doubt[a:b] = True
    return rows, doubt


def steps(legs, side):
    return _support(legs, side)[0]


def _ruler(legs, window=None):
    """Intervals to count, selected once on the uncorrected motion. Both ends must be down on the same surface."""
    masks = []
    for side in (0, 1):
        toe, ankle = legs.toe(side), legs.ankle(side)
        ground = np.zeros(len(toe))
        raised, doubt = _support(legs, side)
        for a, b, level in raised:
            ground[a:b] = level
        steps = ground.copy()
        # A sustained glide can waver across the narrow band. Keep the plateau test for brief crossings.
        height = toe[:, 1]
        band = (height >= LOW["toe"]) & (height < STAND["toe"])
        shallow = band & _level(height)
        for a, b in _runs(band):
            if b-a >= 2*HIGH["frames"]:
                shallow[a:b] = True
        ground[shallow] = height[shallow]-HIGH["toe"]
        # Extend a confirmed surface across a fast glide.
        high = (height >= STAND["toe"]) & ~doubt
        for a, b in _runs(high):
            if steps[a:b].any() and np.ptp(height[a:b]) < HIGH["level"]:
                ground[a:b] = np.median(height[a:b])-HIGH["toe"]
        # After an ascent, bridge only the glide between contacts, leaving the approach in the air.
        for (_, a, level), (b, _, _) in zip(raised, raised[1:]):
            if high[a:b].all() and np.ptp(height[a-1:b+1]) < HIGH["level"]:
                ground[a:b] = level
        # Look past the ascent for a wavering contact. A brief crest between a rise and fall is a swing.
        for a, b in _runs(high & (ground == 0)):
            for start, end in _runs(_level(height[a:b], HIGH["near"])):
                if start == 0 or end == b-a or end-start >= 2*HIGH["frames"]:
                    doubt[a+start:a+end] = True
        low = (toe[:, 1]-ground < LOW["toe"]) & (ankle[:, 1]-ground < LOW["ankle"]) & ~doubt
        down = low[1:] & low[:-1] & (np.abs(np.diff(ground)) < HIGH["near"])
        flat = ankle[:, 1]-ground < FLAT
        a, b = window or (0, len(toe))
        toes = down & (_step(toe)*FPS < PACE)
        whole = down & flat[1:] & flat[:-1] & (_step(ankle)*FPS < PACE)
        masks.append((toes[a:b-1], whole[a:b-1], doubt[a:b], steps[a:b]))
    return masks


def sliding(legs, ruler=None):
    """Total toe and whole-foot travel on the selected intervals, in metres."""
    toes = whole = 0.
    for side, (low, flat, doubt, _) in enumerate(ruler or _ruler(legs)):
        if doubt.any():
            return None, None
        toe, ankle = legs.toe(side), legs.ankle(side)
        way, back = _step(toe), _step(ankle)
        toes += way[low].sum()
        whole += np.minimum(way, back)[flat].sum()
    return float(toes), float(whole)


def _on_steps(ruler):
    """What a report says of them, nothing if there are only a few frames."""
    levels = np.stack([row[3] for row in ruler])
    high = levels >= HIGH["step"]
    count = int(high.any(axis=0).sum())
    if count < HIGH["told"]:
        return {}
    return dict(stepFrames=count, stepHeights=[round(float(x), 2) for x in (levels[high].min(), levels[high].max())])


def _past(values, name):
    low, high = LIMITS[name]
    return np.maximum(np.maximum(low-values, values-high), 0.)


def beyond(r, sk):
    """Degrees that every joint goes past its limit: frames x joints, and their names."""
    from scipy.spatial.transform import Rotation
    names = sk.bone_order_names

    def local(*chain):
        turn = np.asarray(r[:, names.index(chain[0])], float)
        for name in chain[1:]:
            turn = turn @ np.asarray(r[:, names.index(name)], float)
        return turn

    def vector(*chain):
        return np.degrees(Rotation.from_matrix(local(*chain)).as_rotvec())

    def angle(y, x):
        return np.degrees(np.arctan2(y, x))

    def side_of(x):
        return np.degrees(np.arcsin(np.clip(x, -1., 1.)))
    rows, told = [], []
    for side, out in (("Left", 1.), ("Right", -1.)):
        arm, shin, thigh = local(side+"ForeArm")[..., 0]*out, -local(side+"Shin")[..., 1], -local(side+"Leg")[..., 1]
        rows += [_past(angle(arm[:, 2], out*arm[:, 0]), "elbow")+_past(side_of(arm[:, 1]), "elbow sideways"),
                 _past(angle(-shin[:, 2], -shin[:, 1]), "knee")+_past(side_of(shin[:, 0]), "knee sideways"),
                 # Which way is forward says nothing about a leg that points to the side.
                 _past(angle(thigh[:, 2], -thigh[:, 1]), "hip")*(np.abs(thigh[:, 0]) < .8)+_past(side_of(out*thigh[:, 0]), "hip sideways"),
                 _past(-(foot := vector(side+"Foot"))[:, 0], "ankle")+_past(foot[:, 1], "ankle sideways")]
        told += [f"{side.lower()} {name}" for name in ("elbow", "knee", "hip", "ankle")]
    for name, chain in (("spine", ("Spine1", "Spine2", "Chest")), ("neck", ("Neck1", "Neck2", "Head"))):
        turn = vector(*chain)
        rows.append(_past(turn[:, 0], name)+_past(turn[:, 1], name+" turned")+_past(turn[:, 2], name+" sideways"))
        told.append(name)
    return np.stack(rows, axis=1), told


def measure(r, p, sk, *, legs=None, ruler=None):
    """What a receipt says about the feet and the joints of a motion. None for a skeleton without these numbers."""
    if not fits(sk):
        return None
    legs = legs or Legs(r, p, sk)
    ruler = ruler or _ruler(legs)
    toes, whole = sliding(legs, ruler)
    past, names = beyond(r, sk)
    frame, joint = np.unravel_index(past.argmax(), past.shape)
    worst = float(past[frame, joint])
    return dict(seconds=round(len(p)/FPS, 2), slideMetres=toes, wholeFootMetres=whole, **_on_steps(ruler), beyondDegrees=worst,
                **(dict(beyondJoint=names[joint], beyondFrame=int(frame)) if worst > 0 else {}))


def gap(legs):
    """Least distance between the bones of the two legs, in metres. Two feet side by side do not count."""
    from motion_selfclip import _gap
    parts = [[np.stack([places[k], places[k+1]], axis=1) for k in (1, 2)] for places in legs.places]
    return float(min(_gap(parts[0][a][:, None], parts[1][b][:, None]).min() for a, b in ((0, 0), (0, 1), (1, 0))))


def pick(rows, free):
    """The number of the result to take, from 0. rows: what is known of each, with slideMetres, beyondDegrees and legsMetres. free: metres of sliding that
    count nothing, because the clip before the edit slid as far.

    fit False puts one behind all others, for the reason that stands in flaw, and missesMetres is how much too far a joint is from the place that somebody gave it.
    """
    fit = [k for k, row in enumerate(rows) if row["legsMetres"] >= APART and row.get("fit", True)] or range(len(rows))

    def cost(k, compare=False):
        row = rows[k]
        slide = row["slideMetres"]
        extra = max(0., slide-free) if compare else 0.
        score = (extra+row.get("missesMetres", 0.))*100+row["beyondDegrees"]
        # Added travel that was flagged breaks ties between failed edits with uncertain totals.
        return score, slide is None, row.get("addedPlantedMetres", 0.), k

    # Compare sliding among measured takes first. Only the other costs are shared with uncertain takes.
    measured = [k for k in fit if rows[k]["slideMetres"] is not None]
    if measured and free is not None:
        best = min(measured, key=lambda k: cost(k, True))
        fit = [best, *(k for k in fit if rows[k]["slideMetres"] is None)]
    return min(fit, key=cost)


def chosen(rows, used):
    """One sentence for whoever asks why it is this one. used counts from 0."""
    def told(row):
        text = f"{row['slideMetres']*100:.0f} cm" if row["slideMetres"] is not None else "an unknown distance (not sure where they stand)"
        if row["beyondDegrees"] >= 1:
            text += f", the {row.get('beyondJoint', 'worst joint')} {row['beyondDegrees']:.0f} degrees past its limit"
        text += ", one leg goes through the other" if row["legsMetres"] < APART else ""
        text += f", {row['flaw']}" if not row.get("fit", True) else ""
        return text+(f", {row['missesMetres']*100:.0f} cm too far from the places that were asked for" if row.get("missesMetres") else "")
    if len(rows) == 1:
        return f"This is the first result: its feet slide {told(rows[0])}."
    return f"Made {len(rows)} and used number {used+1}: its feet slide {told(rows[used])}."+"".join(f" Number {k+1}: {told(row)}." for k, row in enumerate(rows) if k != used)


def _runs(mask):
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [(int(a), int(b)) for a, b in zip(edge[::2], edge[1::2])]


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3-2*t)


def _length(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def stands(toe):
    """[first, end) of every stretch in which a foot stands: its toe is low and slow, and rests at least once.

    The heel does not count. A foot that rolls over its toe stands on it until the toe leaves.
    """
    pace = _pace(toe)
    down = (toe[:, 1] < STAND["toe"]) & (pace < STAND["pace"])
    for a, b in _runs(~down):
        if a > 0 and b < len(down) and b-a <= STAND["gap"] and (toe[a:b, 1] < STAND["toe"]+.01).all():
            down[a:b] = True
    return [(a, b) for a, b in _runs(down) if b-a >= STAND["frames"] and pace[a:b].min() < STAND["rest"]]


def _rests(path, found):
    """The stands of one foot without what glides. path: its toe over the ground.

    A foot that rests, moves on and rests again has two stands, and the way between them stays. One that moves all the time, because the whole body
    glides over the floor, is left as it is: held here and there it would jerk.
    """
    rows = []

    def cut(a, b):
        if b-a < STAND["frames"]:
            return []
        if np.linalg.norm(path[a:b]-np.median(path[a:b], axis=0), axis=1).max() <= GLIDE:
            return [(a, b)]
        if b-a < 3*STAND["frames"]:
            return []
        # Between its rests it is quickest. The way there and back to half of that speed belongs to neither.
        pace = np.convolve(np.pad(np.linalg.norm(np.diff(path[a:b], axis=0), axis=1), 1, mode="edge"), np.ones(3)/3, "valid")
        k = int(np.argmax(pace[3:-3]))+3
        first = last = k
        while first > 0 and pace[first-1] > pace[k]/2:
            first -= 1
        while last < len(pace)-1 and pace[last+1] > pace[k]/2:
            last += 1
        return cut(a, a+first+1)+cut(a+last+1, b)
    for a, b in found:
        parts, hurried = cut(a, b), set()
        for k, ((i, j), (g, h)) in enumerate(zip(parts, parts[1:])):
            # Held at both, the foot has to go from one to the other in the few frames between them.
            way = np.linalg.norm(np.median(path[g:h], axis=0)-np.median(path[i:j], axis=0))
            pace = np.linalg.norm(np.diff(path[j-1:g+1], axis=0), axis=1).max()*FPS
            if way/(g-j+1+2*EASE)*FPS*1.5 > max(1.4*pace, .4):
                hurried |= {k, k+1}
        rows += [part for k, part in enumerate(parts) if k not in hurried]
    return sorted(rows)


def _between(moved, known):
    """Fill the frames that are not known with a curve that leaves with the speed it came with, so that no foot stops within a frame."""
    moved, n = moved.copy(), len(moved)

    def speed(a, b):
        v = moved[b]-moved[a]
        length = np.linalg.norm(v)
        return v*min(1., .015/length) if length > 1e-11 else v
    for a, b in _runs(~known):
        if a == 0 and b == n:
            return np.zeros_like(moved)
        if a == 0 or b == n:
            distance = np.arange(b-a, 0, -1) if a == 0 else np.arange(1, b-a+1)
            moved[a:b] = moved[b if a == 0 else a-1]*_smooth(1-distance[:, None]/RISE)
            continue
        length = b-a+1
        t = ((np.arange(a, b)-a+1)/length)[:, None]
        come = speed(a-2, a-1)*length if a > 1 and known[a-2] else np.zeros(moved.shape[1])
        go = speed(b, b+1)*length if b+1 < n and known[b+1] else np.zeros(moved.shape[1])
        come, go = (m*min(1., .06/max(np.linalg.norm(m), 1e-11)) for m in (come, go))
        moved[a:b] = (2*t**3-3*t**2+1)*moved[a-1]+(t**3-2*t**2+t)*come+(3*t**2-2*t**3)*moved[b]+(t**3-t**2)*go
    return moved


def _soft(moved):
    """No foot goes farther than MOST from where the model put it. From six tenths of that on it follows less and less."""
    far, easy = _length(moved), .6*MOST
    return moved*np.where(far <= easy, 1., (easy+(MOST-easy)*np.tanh((far-easy)/(MOST-easy)))/np.maximum(far, 1e-9))


def _wide(need):
    """Up to what is needed and down again over some frames."""
    wide = need.copy()
    for k in range(1, RISE+1):
        share = float(_smooth(1-k/(RISE+1)))
        wide[k:] = np.maximum(wide[k:], share*need[:-k])
        wide[:-k] = np.maximum(wide[:-k], share*need[k:])
    return np.convolve(np.pad(wide, 2, mode="edge"), np.array([1, 2, 3, 2, 1])/9, "valid")


def _away(mask):
    """Frames to the nearest one that is marked, at least one more than there are if none is."""
    n, marked = len(mask), np.flatnonzero(mask)
    if not len(marked):
        return np.full(n, n+RISE)
    after = np.clip(np.searchsorted(marked, np.arange(n)), 0, len(marked)-1)
    return np.minimum(np.abs(marked[after]-np.arange(n)), np.abs(marked[np.maximum(after-1, 0)]-np.arange(n)))


def _about(axis, radians):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(axis*np.asarray(radians)[..., None]).as_matrix()


def _bent(foot):
    """Degrees that an ankle is bent up. foot: its rotation in the shin."""
    from scipy.spatial.transform import Rotation
    return -np.degrees(Rotation.from_matrix(foot).as_rotvec()[..., 0])


def _knee(r, legs):
    from scipy.spatial.transform import Rotation
    return np.stack([np.degrees(Rotation.from_matrix(np.asarray(r[:, chain[1]], float)).as_rotvec()[:, 0]) for chain in legs.ids], axis=1)


def _reach(legs, side, ankle, foot, lift, at):
    """World rotations of thigh, shin and foot that put the ankle of a foot at its place, in the frames `at`.

    foot is how it is turned in the world, and lift the degrees that its heel is up. Then the ball of the foot stays and the ankle comes higher.
    """
    from motion_edit import _orthogonal, _swing, _unit
    thigh, shin = legs.turns[side][0][at], legs.turns[side][1][at]
    hip, knee, was = (legs.places[side][k][at] for k in range(3))
    long, low = (float(np.linalg.norm(legs.bones[side][k])) for k in (1, 2))
    sole = legs.bones[side][3]
    if np.any(lift):
        ball = ankle+foot @ sole
        foot = _about(foot[..., 0], np.radians(lift)) @ foot
        ankle = ball-foot @ sole
    way = ankle-hip
    far = np.clip(_length(way), abs(long-low)+1e-8, (long+low)*.9999)
    old = _unit(was-hip, -thigh[..., 1])
    axis = _unit(way, old)
    upper = knee-hip
    plane = upper-old*np.sum(upper*old, axis=1, keepdims=True)
    # A nearly straight knee has no plane of its own: it bends the way a knee bends.
    ahead = thigh[..., 2]-old*np.sum(thigh[..., 2]*old, axis=1, keepdims=True)
    ahead = ahead/np.maximum(_length(ahead), 1e-8)
    plane = plane+ahead*.05*_smooth(1-np.sum(plane*ahead, axis=1, keepdims=True)/.08)
    plane = (_swing(old, axis) @ plane[..., None])[..., 0]
    plane = plane-axis*np.sum(plane*axis, axis=1, keepdims=True)
    along = (long**2-low**2+far**2)/(2*far)
    bent = axis*along+_unit(plane, _orthogonal(axis))*np.sqrt(np.maximum(long**2-along**2, 0.))
    return _swing(upper, bent) @ thigh, _swing(was-knee, axis*far-bent) @ shin, foot


def footing(legs, side, support=None):
    """[(first, end)] of every stretch in which a foot stands, on the floor or on a step."""
    toe = legs.toe(side)
    raised, doubt = support or _support(legs, side)
    found = [(a, b) for a, b in stands(toe) if not doubt[a:b].any()]
    found.extend((a, b) for a, b, _ in raised if _pace(toe[a:b]).min() < STAND["rest"])
    return _rests(toe[:, [0, 2]], found)


def _held(r, p, sk, out=(), still=(), still_feet=((), ()), loose=(), scale=None):
    """One attempt of hold(). out: the stands that are not held, as (side, first, end). loose: those that keep their place and not their heading."""
    n, legs = len(p), Legs(r, p, sk)
    fixed = np.zeros(n, bool)
    fixed[list(still)] = True
    stays = np.zeros((2, n), bool)
    for side in (0, 1):
        stays[side, list(still_feet[side])] = True
        fixed |= stays[side]
    for side, a, b in out:
        stays[side, a:b] = True
        fixed[a:b] = True
    rows, ground = [], np.zeros((2, n))
    for side in (0, 1):
        support = _support(legs, side)
        rows.extend((side, a, b) for a, b in footing(legs, side, support) if not stays[side, a:b].all())
        stays[side] |= support[1]
        fixed |= support[1]
        for a, b, high in support[0]:
            ground[side, a:b] = high
    told = dict(rows=rows, movedMetres=0., loweredMetres=0., heelDegrees=0.)
    moved, held = np.zeros((2, n, 2)), np.zeros((2, n), bool)
    heading = np.zeros((2, n))
    strength = np.zeros((2, n))
    for side in (0, 1):
        toe, ankle, mine = legs.toe(side), legs.ankle(side), [(a, b) for one, a, b in rows if one == side]
        path, known = toe[:, [0, 2]], stays[side].copy()
        pace = np.r_[0., _step(toe)]
        for a, b in mine:
            strength[side, a:b] = (scale or {}).get((side, a, b), 1.)
            k = np.arange(b-a)
            # Where it rests longest. What comes and goes counts less, and so does a frame in which it moves.
            weight = np.minimum(1., (np.minimum(k, k[::-1])+1)/3)/(.05+np.r_[0., pace[a+1:b]]*FPS)
            place = np.broadcast_to((path[a:b]*weight[:, None]).sum(axis=0)/weight.sum(), (b-a, 2))
            keys = np.flatnonzero(stays[side, a:b])+a
            if len(keys):
                place = np.stack([np.interp(np.arange(a, b), keys, path[keys, axis]) for axis in (0, 1)], axis=1)
            moved[side, a:b] = place-path[a:b]
            inner = slice(a+(EASE if a > 0 else 0), b-(EASE if b < n else 0))
            known[inner] = held[side, inner] = True
        moved[side, stays[side]] = 0.
        moved[side] = _soft(_between(moved[side], known))
        if mine:
            at = np.flatnonzero(strength[side])
            strength[side] = np.interp(np.arange(n), at, strength[side, at])
        moved[side] *= strength[side, :, None]
        moved[side, stays[side]] = 0.
        # A flat foot that wobbles about its toe would slide with its heel instead.
        ahead = toe-ankle
        yaw = np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 2]))
        flat = _smooth((SOLE[1]+ground[side]-ankle[:, 1])/(SOLE[1]-SOLE[0]))
        known = stays[side].copy()
        for a, b in mine:
            on = np.flatnonzero(flat[a:b] > .5)+a
            if len(on) < 4:
                continue
            known[a:b] = True
            keys = np.flatnonzero(stays[side, a:b])+a
            if (side, a, b) not in loose and np.degrees(np.ptp(yaw[on])) <= WOBBLE:
                heading[side, a:b] = ((yaw[keys].mean() if len(keys) else np.median(yaw[on]))-yaw[a:b])*flat[a:b]
                # In its first and last frames it may turn with the body already. Held there, it would be twisted in the shin.
                near = np.flatnonzero(np.degrees(np.abs(yaw[a:b]-np.median(yaw[on]))) <= WOBBLE/2)
                heading[side, a:a+near[0]] = heading[side, a+near[-1]+1:b] = 0.
                known[a:a+near[0]] = known[a+near[-1]+1:b] = False
        known |= stays[side]
        heading[side, stays[side]] = 0.
        heading[side] = _between(heading[side][:, None]*.2, known)[:, 0]/.2 if known.any() else 0.
        heading[side] *= strength[side]
    # First the hips: how much too short is a leg for its place, also on the way there and from there?
    need, soles, ankles, most = np.zeros(n), [], [], []
    for side in (0, 1):
        sole = _about(np.array([0., 1., 0.]), heading[side]) @ legs.turns[side][2]
        ankle = legs.toe(side)-sole @ legs.bones[side][3]
        hip = legs.places[side][0]
        length = sum(np.linalg.norm(legs.bones[side][k]) for k in (1, 2))
        most.append(np.maximum(REACH*length, _length(hip-legs.ankle(side))[:, 0]))
        high = np.sqrt(np.maximum(most[side]**2-np.sum((ankle[:, [0, 2]]+moved[side]-hip[:, [0, 2]])**2, axis=1), 0.))
        need = np.maximum(need, np.where(held[side] | (_length(moved[side])[:, 0] > 1e-6) | (np.abs(heading[side]) > 1e-6), hip[:, 1]-ankle[:, 1]-high, 0.))
        soles.append(sole)
        ankles.append(ankle)
    need = np.clip(need, 0., LOWER)
    need[fixed] = 0.
    root = np.asarray(p, float).copy()
    if need.max() > 1e-8:
        need = _wide(need)*_smooth(_away(fixed)/RISE)
        root[:, 1] -= need
        told["loweredMetres"] = float(need.max())
        legs = Legs(r, root, sk)
    # Then the feet: one that is still too far away for its leg is moved less.
    for side in (0, 1):
        way = np.zeros((n, 3))
        way[:, [0, 2]] = moved[side]
        from_hip = ankles[side]-legs.places[side][0]
        a, b, c = np.sum(way*way, axis=1), np.sum(from_hip*way, axis=1), np.sum(from_hip*from_hip, axis=1)-most[side]**2
        share = np.clip((np.sqrt(np.maximum(b*b-a*c, 0.))-b)/np.maximum(a, 1e-12), 0., 1.)
        short = np.where((a > 1e-12) & (a+2*b+c > 0), 1-share, 0.)
        if short.max() > 1e-6:
            moved[side] *= (1-np.minimum(_wide(short), 1.))[:, None]
        ankles[side][:, [0, 2]] += moved[side]
    told["movedMetres"] = float(np.linalg.norm(moved, axis=-1).max())
    turned = np.array(r, dtype=float)
    for side in (0, 1):
        free, chain = ~stays[side], legs.ids[side]
        touched = (np.abs(heading[side]) > 1e-6) | (_length(ankles[side]-legs.ankle(side))[:, 0] > 1e-8)
        lift = np.zeros(n)

        def solve(at, degrees):
            return _reach(legs, side, ankles[side][at], soles[side][at], degrees, at)

        def ankle(at, degrees):
            thigh, shin, foot = solve(at, degrees)
            return _bent(shin.swapaxes(-1, -2) @ foot)
        some = np.flatnonzero(free & ((legs.toe(side)[:, 1]-ground[side] < .055) & (_bent(turned[:, chain[2]]) > BEND-3) | held[side] & touched))
        some = some[ankle(some, np.zeros(len(some))) > BEND+.01] if len(some) else some
        if len(some):
            low, high = np.zeros(len(some)), np.full(len(some), 60.)
            for _ in range(13):
                half = (low+high)/2
                far = ankle(some, half) > BEND
                low, high = np.where(far, half, low), np.where(far, high, half)
            lift[some] = high
            lift = np.maximum(_wide(lift), 0.)*_smooth(_away(stays[side])/(RISE-1))
            lift *= strength[side]
            told["heelDegrees"] = max(told["heelDegrees"], float(lift.max()))
        lift[lift <= 1e-3] = 0.
        at = np.flatnonzero(free & (touched | (lift > 0)))
        if not len(at):
            continue
        thigh, shin, foot = solve(at, lift[at])
        up = lift[at] > 0
        turned[at, chain[0]] = legs.hips[at].swapaxes(-1, -2) @ thigh
        turned[at, chain[1]] = thigh.swapaxes(-1, -2) @ shin
        turned[at, chain[2]] = shin.swapaxes(-1, -2) @ foot
        # The toes stay on the ground under a heel that rises.
        turned[at[up], chain[3]] = (foot.swapaxes(-1, -2) @ soles[side][at])[up] @ turned[at[up], chain[3]]
    return turned, root, told


def _excess(old, new):
    """Per frame, largest ratio to a limit on either displacement or added motion. Check each joint against itself."""
    ratio = np.linalg.norm(new-old, axis=-1).max(axis=1)/MOST
    for order in (1, 2):
        a, b = (np.linalg.norm(np.diff(track, order, axis=0), axis=-1) for track in (old, new))
        at = slice(1, None if order == 1 else -1)
        ratio[at] = np.maximum(ratio[at], (b-a).max(axis=1)/MARGIN)
    return ratio


def hold(r, p, sk, *, still=(), still_feet=((), ())):
    """(rotations, root, report) with every foot that stands kept in its place. Knee and hip carry it, over the same way of the hips.

    A toe is held where it rests longest. A flat foot keeps its heading, too. Where a leg is too short for that the hips come down a little, and where
    an ankle on the ground would bend too far the heel rises. still are frames in which the hips stay as they are, and still_feet the same for the
    left and for the right foot, which then name the place of a stand. If a stand would take a joint of its leg further past its limit or let its knee
    jump, its heading is let go first, and if that does not help it is given back. Excess travel or sudden motion reduces the correction of the nearest
    stand and the legs are solved and checked again. Rotations and root come back as float64, or as they were with no report for a skeleton without these feet.
    """
    if not fits(sk):
        return r, p, None
    before, legs = beyond(r, sk)[0], Legs(r, p, sk)
    snap = np.abs(np.diff(_knee(r, legs), 2, axis=0))
    out, loose, scale = set(), set(), {}
    while True:
        turned, root, told = _held(r, p, sk, out, still, still_feet, loose, scale)
        result = Legs(turned.astype(r.dtype, copy=False), root.astype(p.dtype, copy=False), sk)
        worse = beyond(turned, sk)[0]-before > WORSE
        jumps = np.abs(np.diff(_knee(turned, legs), 2, axis=0))-snap > SNAP
        blamed, reduced = set(), False
        for side in (0, 1):
            # Elbow, knee, hip and ankle of the left side, then of the right.
            bad = np.r_[np.flatnonzero(worse[:, side*4+1:side*4+4].any(axis=1)), np.flatnonzero(jumps[:, side])+1]
            mine = [row for row in told["rows"] if row[0] == side]

            def nearest(t):
                return min(mine, key=lambda row: max(row[1]-t, t-row[2]+1, 0)) if mine else None

            blamed.update(nearest(t) for t in bad)
            ratio = _excess(np.stack(legs.places[side], axis=1), np.stack(result.places[side], axis=1))
            peaks = {}
            for t in np.flatnonzero(ratio > 1.):
                row = nearest(t)
                peaks[row] = max(peaks.get(row, 0.), ratio[t])
            for row, peak in peaks.items():
                if row is None or scale.get(row, 1.) < .05:
                    blamed.add(row)
                else:
                    scale[row] = scale.get(row, 1.)*.9/peak
                    reduced = True
        if not blamed and not reduced:
            break
        if None in blamed or len(out) > 200:
            # No stand is to blame, or none is left. The motion was better as it came.
            out.update(told["rows"])
            turned, root, told = np.array(r, dtype=float), np.array(p, dtype=float), dict(rows=[], movedMetres=0., loweredMetres=0., heelDegrees=0.)
            break
        out |= blamed & loose
        loose |= blamed
    return turned, root, dict(stands=len(told.pop("rows")), **told, givenBack=len(out))


def _legs_of(sk):
    """The joints of both legs with their toes."""
    from motion_edit import edited_indices
    return edited_indices(sk, "lower-body")


def finish(data, sk, way="held", *, still=(), still_feet=((), ()), window=None):
    """(channels, report) of a motion out of the model, before it is measured and written.

    held keeps the feet that stand in their places, model leaves everything to the last bit. What does not change is not touched: other joints and
    other frames keep their bytes, and so do the contacts, which are what the model says. window are the [first, end) frames that the report is about,
    if a part of the motion is not new. No report for a skeleton without these feet.
    """
    if not fits(sk):
        return data, None
    r, p = data["local_rot_mats"], data["root_positions"]
    a, b = window or (0, len(p))
    ruler = _ruler(Legs(r, p, sk), (a, b))

    def told_of(r, p):
        said = measure(r[a:b], p[a:b], sk, ruler=ruler)
        if "beyondFrame" in said:
            said["beyondFrame"] += a
        return said
    before, part = told_of(r, p), dict(frames=[a, b]) if window else {}
    report = dict(way=way, rules=rules.TABLE["generated"]["version"])
    if way == "model":
        report.update(**part, **_round(before))
        if report["slideMetres"] is None:
            report["note"] = _say(report)
        return data, report
    turned, root, told = hold(r, p, sk, still=still, still_feet=still_feet)
    changed = _changed(data, turned.astype(r.dtype), root.astype(p.dtype), sk)
    after = before
    if changed is not data:
        after = told_of(changed["local_rot_mats"], changed["root_positions"])
        # Check the delivered coordinates too. Rounding at large world offsets can change a difference.
        ids = _legs_of(sk)
        excess = _excess(*(item["posed_joints"][:, ids].astype(float) for item in (data, changed)))
        if not np.all(excess <= 1.) or (before["slideMetres"] is not None and round(after["slideMetres"], 4) > round(before["slideMetres"], 4)):
            changed, after = data, before
            told = dict(stands=0, givenBack=told["stands"]+told["givenBack"], loweredMetres=0., heelDegrees=0.)
    report = dict(report, **part, **_round(after), slideBeforeMetres=_round(before)["slideMetres"], beyondBeforeDegrees=round(before["beyondDegrees"], 2),
                  stands=told["stands"], givenBack=told["givenBack"], loweredMetres=round(told["loweredMetres"], 4), heelDegrees=round(told["heelDegrees"], 1))
    return changed, dict(report, note=_say(report))


def _round(told):
    return {key: round(value, 4 if key.endswith("Metres") else 2) if isinstance(value, float) else value for key, value in told.items()}


def _say(report):
    where = " in the new part" if "frames" in report else ""
    if report["slideMetres"] is None or report.get("slideBeforeMetres") is None:
        return f"Foot sliding{where} is unknown. We are not sure where the feet stand."
    text = f"The feet slide {report['slideMetres']*100:.0f} cm{where}, compared with {report['slideBeforeMetres']*100:.0f} cm before correction."
    if "stepFrames" in report:
        low, top = (round(height*100) for height in report["stepHeights"])
        text += f" In {report['stepFrames']} frames a foot stands higher than the floor, {low if low == top else f'{low} to {top}'} cm, as on steps."
    if report["beyondBeforeDegrees"] > max(1., report["beyondDegrees"]):
        text += f" The joint that goes farthest past its limit does so by {report['beyondDegrees']:.0f} degrees, and by {report['beyondBeforeDegrees']:.0f} before."
    if report["loweredMetres"] >= .005:
        text += f" The hips are up to {report['loweredMetres']*100:.1f} cm lower."
    return text


def _changed(data, r, p, sk):
    """All channels with these rotations and this root, where they differ."""
    import torch
    old, base = data["local_rot_mats"], data["root_positions"]
    frames = np.flatnonzero((r != old).any(axis=(1, 2, 3)) | (p != base).any(axis=1))
    if not len(frames):
        return data
    out, lower = {key: value.copy() for key, value in data.items()}, p[:, 1]-base[:, 1]
    out["local_rot_mats"][frames], out["root_positions"][frames] = r[frames], p[frames]
    world, places, _ = sk.fk(torch.as_tensor(r[frames]), torch.as_tensor(p[frames]))
    lowered = np.flatnonzero(lower)
    out["posed_joints"][lowered, :, 1] += lower[lowered, None]
    if "smooth_root_pos" in out:                          # Smooth over the ground, and as high as the hips.
        out["smooth_root_pos"][lowered, 1] += lower[lowered]
    if "posed_joints_norootpos" in out:
        from compose import skeleton
        names, inner = sk.bone_order_names, skeleton(out["posed_joints_norootpos"].shape[1])
        rows = r[frames][:, [names.index(name) for name in inner.bone_order_names]]
        local = inner.fk(torch.as_tensor(rows), torch.as_tensor(p[frames]))[2].numpy()
    # Recomputing both sides can change the last bits of a pinned foot.
    from motion_edit import edited_indices
    for part in ("left-leg", "right-leg"):
        leg = edited_indices(sk, part)
        selected = np.ix_(frames, leg)
        rotated = (r[selected] != old[selected]).any(axis=(1, 2, 3))
        where = np.ix_(frames[rotated], leg)
        out["global_rot_mats"][where] = world.numpy()[rotated][:, leg]
        out["posed_joints"][where] = places.numpy()[rotated][:, leg]
        if "posed_joints_norootpos" in out:
            some = edited_indices(inner, part)
            out["posed_joints_norootpos"][np.ix_(frames[rotated], some)] = local[rotated][:, some]
    return out
