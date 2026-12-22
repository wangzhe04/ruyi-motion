"""Loose parts: hair, capes, scarves, ears, tails, ropes and straps that hang on a body, fall, swing and lie on its skin.

Each part is a chain of points of fixed distance, a cape several of them side by side. The solved body drives them and they never move the body.
The result is chains.json beside the motion: a place for every point and a rotation for every piece, in every frame.
"""
import base64
import math

FPS = 30
SCHEMA_ID = "ruyi.motion.chains.v1"
STEPS, ROUNDS = 8, 8                          # steps in a frame, passes over the lengths in a step
WARM = 45                                     # frames before the clip in which everything comes to hang
MAX_POINTS = 480
# Joint of the 77 joint skeleton and the kinds with their usual measures. at is left, up, ahead of the joint as the body stands.
JOINTS = {"head": 6, "neck": 4, "chest": 3, "pelvis": 0, "left-hand": 14, "right-hand": 42, "left-upper-arm": 12, "right-upper-arm": 40,
          "left-forearm": 13, "right-forearm": 41, "left-thigh": 67, "right-thigh": 72}
KINDS = dict(
    hair=dict(joint="head", at=(0., .07, -.09), length=.42, segments=6, radius=.028, stiffness=.10, weight=1., air=1.0, way=(0., -.8, -.6)),
    scarf=dict(joint="neck", at=(.04, .025, -.062), length=.55, segments=7, radius=.02, stiffness=0., weight=1., air=3.2, way=(0., -1., -.1)),
    cape=dict(joint="chest", at=(0., .262, -.098), length=.95, segments=8, radius=.015, stiffness=0., weight=1., air=2.6, way=(0., -1., -.15), width=.44, columns=5),
    ear=dict(joint="head", at=(.055, .155, 0.), length=.2, segments=3, radius=.02, stiffness=.62, weight=.3, air=1.0, way=(.25, 1., -.1)),
    tail=dict(joint="pelvis", at=(0., .04, -.085), length=.75, segments=9, radius=.025, stiffness=.30, weight=.7, air=.8, way=(0., -.75, -1.), bend=75.),
    rope=dict(joint="pelvis", at=(.16, .02, .02), length=.45, segments=6, radius=.012, stiffness=0., weight=1., air=.5, way=(0., -1., 0.)),
    strap=dict(joint="chest", at=(.13, .12, -.13), length=.35, segments=4, radius=.012, stiffness=.05, weight=1., air=.8, way=(0., -1., 0.)))


def _number(low, high, text, kind="number"):
    return dict(type=kind, minimum=low, maximum=high, description=text)


def _xyz(text):
    return dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=-100, maximum=100), description=text)


SCHEMA = dict(
    type="array", minItems=1, maxItems=12, description="Hair, a cape, a scarf, ears, a tail, ropes or straps. They follow the finished body with gravity and air, lie on its skin and never move it. "
    "Written to chains.json. name and kind are enough, the rest has usual values.", items=dict(
        type="object", additionalProperties=False, required=["name", "kind"], properties=dict(
            name=dict(type="string", pattern="^[A-Za-z][A-Za-z0-9_-]{0,31}$"), kind=dict(type="string", enum=list(KINDS)),
            joint=dict(type="string", enum=list(JOINTS), description="Where it hangs. Default: head for hair and ears, neck for a scarf, chest for a cape or strap, pelvis for a tail or rope."),
            at=_xyz("[left, up, ahead] metres from that joint, as the body stands. Hair starts at [0, 0.07, -0.09] from the head joint."),
            end=dict(type="object", additionalProperties=False, required=["joint", "at"], properties=dict(joint=dict(type="string", enum=list(JOINTS)), at=_xyz("[left, up, ahead] metres.")),
                     description="Fixed at both ends, as a bag strap or a chain between the wrists."),
            length=_number(.03, 3, "Metres."), segments=_number(2, 16, "Pieces of the chain.", "integer"), radius=_number(.002, .15, "Half its thickness, metres."),
            stiffness=_number(0, 1, "0 is cloth, .1 hair, .3 a tail, .6 an ear, 1 hardly gives way. Stiff parts return to `direction`."),
            direction=_xyz("Where it points by itself, [left, up, ahead]. A cloth only starts there."),
            weight=_number(0, 2, "Share of gravity. Default 1, .3 for an ear."), air=_number(0, 12, "How much the air holds it back: rope .5, hair 1, cloth 3."),
            width=_number(.05, 2, "Cape only: metres across the shoulders."), columns=_number(2, 9, "Cape only: chains side by side.", "integer"),
            bendDegrees=_number(-360, 360, "How far a stiff part curves up (+) or down (-) along its length. Default 75 for a tail, else 0."),
            wind=dict(_xyz("Metres per second, world axes.")))))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def filled(row):
    """One part with every value that was left out."""
    usual = KINDS[row["kind"]]
    out = dict(dict(usual, bend=usual.get("bend", 0.)), **{dict(direction="way", bendDegrees="bend").get(k, k): v for k, v in row.items()})
    if row.get("at") is None and "right" in row["name"].lower() and usual["at"][0] > 0:
        out["at"] = (-usual["at"][0], *usual["at"][1:])      # the right one of a pair
        if "direction" not in row:
            out["way"] = (-usual["way"][0], *usual["way"][1:])
    if "length" in row and "segments" not in row:
        out["segments"] = int(min(16, max(2, round(usual["segments"]*math.sqrt(row["length"]/usual["length"])))))
    return out


def validate(rows):
    names = [row["name"] for row in rows]
    for i, row in enumerate(rows):
        _require(names.count(row["name"]) == 1, f"chains[{i}].name {row['name']!r} is used twice.")
        _require(row["kind"] == "cape" or not {"width", "columns"} & row.keys(), f"chains[{i}]: width and columns belong to a cape.")
        _require(row["kind"] != "cape" or "end" not in row, f"chains[{i}]: a cape hangs freely. Leave end out.")
        _require("direction" not in row or math.hypot(*row["direction"]) > 1e-6, f"chains[{i}].direction must not be zero.")
    _require(sum((filled(r)["segments"]+1)*filled(r).get("columns", 1) for r in rows) <= MAX_POINTS, f"All chains together have more than {MAX_POINTS} points. Use fewer segments or columns.")


# ---------------------------------------------------------------- numpy from here on

def capsules(xyz, turned, names):
    """The body as thick lines: (points a, points b, radius), each (frames, 3). A trunk is two of them, because it is wider than deep."""
    import numpy as np
    at = lambda name, x=0., y=0., z=0.: xyz[:, names.index(name)]+turned[:, names.index(name)] @ np.array([x, y, z])  # noqa: E731
    rows = [(at("Hips", s*.075, -.02, .012), at("Chest", s*.085, .10, .015), .105) for s in (1, -1)]
    rows += [(at("Hips", s*.09, -.03, -.004), at("Hips", s*.09, -.08, -.004), .105) for s in (1, -1)]
    # Measured on the skin: shoulder blades, spine and seat stand out behind the trunk, and that is where a cape lies.
    rows += [(at("Chest", s*.06, .12, -.036), at("Chest", s*.072, .25, -.018), .066) for s in (1, -1)]
    rows += [(at("Chest", 0, .16, -.032), at("Chest", 0, -.08, -.010), .062), (at("Hips", .05, -.09, -.038), at("Hips", -.05, -.09, -.038), .066)]
    rows += [(at("Neck1", 0, -.05, 0), at("Head", 0, -.02, 0), .058), (at("Head", 0, .05, .015), at("Head", 0, .12, .005), .098)]
    for side in ("Left", "Right"):
        rows += [(at("Chest", 0, .19, -.01), at(side+"Arm"), .062), (at(side+"Arm"), at(side+"ForeArm"), .05), (at(side+"ForeArm"), at(side+"Hand"), .038),
                 (at(side+"Leg"), at(side+"Shin"), .082), (at(side+"Shin"), at(side+"Foot"), .055)]
    return np.stack([a for a, _, _ in rows], axis=1), np.stack([b for _, b, _ in rows], axis=1), np.array([r for *_, r in rows])


def curved(way, bend, pieces):
    """Directions of the pieces of a part that curves upwards by so many degrees from its first to its last one."""
    import numpy as np
    side = np.cross(way, [0., 1., 0.])
    size = np.linalg.norm(side)
    side = side/size if size > 1e-6 else np.array([1., 0., 0.])
    angle = np.radians(bend)*(np.arange(pieces)+.5)/pieces
    return np.cos(angle)[:, None]*way+np.sin(angle)[:, None]*np.cross(side, way)


def closed(xyz):
    """Metres and radians that one round of a loop travels, or None for a clip that is no loop."""
    import numpy as np
    if len(xyz) < 12:
        return None
    way = lambda f: math.atan2(*(np.cross(xyz[f, 12]-xyz[f, 40], [0, 1., 0])[[0, 2]]))  # noqa: E731
    turn = way(-1)-way(0)
    c, s = math.cos(turn), math.sin(turn)
    r = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    move = xyz[-1, 0]-r @ xyz[0, 0]
    move[1] = 0.
    return (r, move) if np.abs(xyz[0] @ r.T+move-xyz[-1]).max() < .012 else None


class Cloth:
    """All parts of one body as points, with what keeps them apart and what they hang on."""

    def __init__(self, rows, xyz, turned):
        import numpy as np
        self.parts, points, start = [], [], 0
        rest, frame, self.pins, self.joint, fixed = [], [], [], [], []
        pairs, across, self.stiff, self.weight, self.air, self.radius, self.wind, self.hold = [], [], [], [], [], [], [], []
        for row in map(filled, rows):
            j, count, step = JOINTS[row["joint"]], row["segments"]+1, row["length"]/row["segments"]
            way = np.array(row["way"], float)/np.linalg.norm(row["way"])
            columns = row.get("columns", 1) if row["kind"] == "cape" else 1
            ids = []
            for c in range(columns):
                off = (c/(columns-1)-.5)*row["width"] if columns > 1 else 0.
                # A cape lies on both shoulders, whose tops are a little farther forward than the back of the neck.
                begin = np.array(row["at"], float)+[off, -.05*abs(off), .2*abs(off)]
                line = begin+np.r_[np.zeros((1, 3)), np.cumsum(curved(way, row["bend"], count-1), axis=0)]*step
                if columns > 1:
                    line[:, 0] += off*.35*np.arange(count)/(count-1)
                if "end" in row:
                    line = None
                mine = list(range(start, start+count))
                rest.append(line if line is not None else np.tile(begin, (count, 1)))
                self.joint += [j]*count
                fixed.append((start, j, begin))
                if "end" in row:
                    fixed.append((start+count-1, JOINTS[row["end"]["joint"]], np.array(row["end"]["at"], float)))
                pairs += [(a, a+1, step) for a in mine[:-1]]
                self.stiff += [0. if "end" in row else row["stiffness"]]*count
                # Hair is held at its root and hangs at its end, a tail is a little softer at its tip.
                self.hold += [1.-dict(hair=.85, tail=.35).get(row["kind"], 0.)*k/(count-1) for k in range(count)]
                self.weight += [row["weight"]]*count
                self.air += [row["air"]]*count
                self.radius += [row["radius"]]*count
                self.wind += [row.get("wind", (0., 0., 0.))]*count
                ids.append(mine)
                start += count
            for left, right in zip(ids, ids[1:]):
                across += [(a, b) for a, b in zip(left[1:], right[1:])]
            self.parts.append(dict(name=row["name"], kind=row["kind"], joint=row["joint"], radius=row["radius"], length=row["length"], ids=ids))
        self.rest, self.joint = np.concatenate(rest), np.array(self.joint)
        self.stiff, self.weight, self.air, self.radius, self.wind, self.hold = (np.array(v, float) for v in (self.stiff, self.weight, self.air, self.radius, self.wind, self.hold))
        self.pin = np.array([i for i, *_ in fixed])
        self.pin_joint, self.pin_at = np.array([j for _, j, _ in fixed]), np.array([at for *_, at in fixed])
        self.free = np.ones(start)
        self.free[self.pin] = 0.
        a, b, length = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]), np.array([p[2] for p in pairs])
        # Neighbouring pieces take turns, so that a whole pass is four steps of arrays.
        self.links = [(a[k::2], b[k::2], length[k::2]) for k in (0, 1) if len(a[k::2])]
        self.pairs = a, b, length
        # The cloth between two columns lies on the body too: half way between them and half way down to the next row.
        self.between = [np.array(across, int).reshape(-1, 2)] if across else []
        if across:
            self.between.append(np.array([(a, b+1) for a, b in across if b+1 < start and self.joint[a] == self.joint[b+1] and (b, b+1) in set((p[0], p[1]) for p in pairs)], int).reshape(-1, 2))
        if across:
            a, b = np.array(across).T
            gap = np.linalg.norm(self.rest[a]-self.rest[b], axis=1)
            self.links += [(a[m], b[m], gap[m]) for m in (np.arange(len(a)) % 2 == k for k in (0, 1)) if m.any()]
        self.xyz, self.turned = xyz, turned

    def goals(self, xyz, turned):
        import numpy as np
        return xyz[self.pin_joint]+np.einsum("nij,nj->ni", turned[self.pin_joint], self.pin_at), xyz[self.joint]+np.einsum("nij,nj->ni", turned[self.joint], self.rest)


def _slide(x, a, b, radius, size):
    """Push points out of the body. Returns how far each one came out."""
    import numpy as np
    way = b-a
    u = np.clip(np.einsum("nki,ki->nk", x[:, None]-a, way)/np.maximum(np.einsum("ki,ki->k", way, way), 1e-9), 0., 1.)
    off = x[:, None]-a-u[..., None]*way
    gap = np.linalg.norm(off, axis=2)
    deep = radius+size[:, None]-gap
    k = deep.argmax(axis=1)
    rows = np.arange(len(x))
    push = np.maximum(0., deep[rows, k])
    return x+off[rows, k]/np.maximum(gap[rows, k], 1e-6)[:, None]*push[:, None], push


def simulate(rows, xyz, turned, names, *, ground=0.):
    """Places (frames, points, 3) of all parts, and what was seen on the way."""
    import numpy as np
    n, cloth, loop = len(xyz), Cloth(rows, xyz, turned), closed(xyz)
    a, b, radius = capsules(xyz, turned, names)
    pinned, goal = (np.stack(v) for v in zip(*(cloth.goals(xyz[f], turned[f]) for f in range(n))))
    # Before the clip the body already travels as in its first frame, or stands.
    speed = (xyz[1, 0]-xyz[0, 0])*(np.linalg.norm(xyz[1, 0]-xyz[0, 0]) < .4) if n > 1 else np.zeros(3)
    x = goal[0]-WARM*speed
    for i, j, length in ((i, j, d) for i, j, d in zip(*cloth.pairs)):
        # A part between two joints starts as a slack line.
        if np.linalg.norm(cloth.rest[j]-cloth.rest[i]) < 1e-6:
            x[j] = x[i]+[0., -length, 0.]
    last, out, deepest = x.copy(), np.zeros((n, *x.shape)), 0.
    dt, free = 1./FPS/STEPS, cloth.free[:, None]
    hertz = np.where(cloth.stiff > 0, (.7+6.5*cloth.stiff**1.3)*cloth.hold, 0.)
    pull, calm = (2*np.pi*hertz)**2, np.where(cloth.stiff > 0, 2*.28*2*np.pi*hertz, 0.)
    fall = np.stack((0*cloth.weight, -9.81*cloth.weight, 0*cloth.weight), axis=1)
    size = cloth.radius*.8
    passes = 3 if loop else 1
    before = goal[0]-WARM*speed
    for turn in range(passes):
        for f in range(-WARM if turn == 0 else 1, n):
            here, there = max(f-1, 0), max(f, 0)
            back0, back1 = min(0, f-1)*speed, min(0, f)*speed
            for s in range(1, STEPS+1):
                w = s/STEPS
                shift = back0+(back1-back0)*w
                pins, want = (track[here]+(track[there]-track[here])*w+shift for track in (pinned, goal))
                v = (x-last)/dt
                carried, before = (want-before)/dt, want
                push = fall-cloth.air[:, None]*(v-cloth.wind)+pull[:, None]*(want-x)-calm[:, None]*(v-carried)
                v = v+push*dt
                fast = np.linalg.norm(v, axis=1, keepdims=True)
                v = v*np.minimum(1., 30./np.maximum(fast, 1e-9))
                last, x = x, x+v*dt*free
                x[cloth.pin] = pins
                ca, cb = (track[here]+(track[there]-track[here])*w+shift for track in (a, b))
                for _ in range(ROUNDS):
                    for i, j, length in cloth.links:
                        gap = x[j]-x[i]
                        far = np.maximum(np.linalg.norm(gap, axis=1), 1e-9)
                        ease = gap*((far-length)/far/np.maximum(cloth.free[i]+cloth.free[j], 1.))[:, None]
                        x[i] += ease*free[i]
                        x[j] -= ease*free[j]
                x, touched = _slide(x, ca, cb, radius, size)
                for pair in cloth.between:
                    middle = x[pair].mean(axis=1)
                    out_, deep = _slide(middle, ca, cb, radius, size[pair[:, 0]])
                    if deep.max(initial=0.) > 0.:
                        move, count = np.zeros_like(x), np.zeros(len(x))
                        np.add.at(move, pair.ravel(), np.repeat(out_-middle, 2, axis=0))
                        np.add.at(count, pair.ravel(), np.repeat(deep > 0, 2))
                        x = x+move/np.maximum(count, 1.)[:, None]*free
                x[:, 1] = np.maximum(x[:, 1], ground+cloth.radius)
                x[cloth.pin] = pins
                # What lies on the skin moves along with it a little instead of sliding like on ice.
                rub = np.where(touched > 0, .06, 0.)[:, None]*free
                last = last+(x-last)*rub
            if f >= 0:
                out[f] = x
                deepest = max(deepest, float(touched[cloth.free > 0].max(initial=0.)))
        if loop and turn+1 < passes:
            # The next round starts where the last one ended, seen from the start of the clip.
            r, move = loop
            x, last, before = ((v-move) @ r for v in (x, last, before))
    if n > 1:
        out[0] = out[0] if not loop else (out[-1]-loop[1]) @ loop[0]
    return exact(out, cloth), cloth, deepest


def exact(places, cloth):
    """The same chains with pieces of exactly their length, seen from where they hang, so that bones can follow by turning alone."""
    import numpy as np
    out, stretch = places.copy(), 0.
    for part in cloth.parts:
        for ids in part["ids"]:
            step = part["length"]/(len(ids)-1)
            both = cloth.free[ids[-1]] == 0.
            for i, j in zip(ids, ids[1:]):
                way = places[:, j]-places[:, i]
                far = np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
                stretch = max(stretch, float(np.abs(far/step-1.).max()))
                if not both:
                    out[:, j] = out[:, i]+way/far*step
    cloth.stretch = stretch
    return out


def rotations(line, turned):
    """World rotation of every piece (frames, pieces, 3, 3): its -Y runs along the piece, and it does not twist against the one before it."""
    import numpy as np
    from motion_edit import _swing
    out, base = [], np.asarray(turned, float)
    for k in range(line.shape[1]-1):
        way = line[:, k+1]-line[:, k]
        way = way/np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        base = _swing(-base[:, :, 1], way) @ base
        out.append(base)
    return np.stack(out, axis=1)


def pack(values):
    import numpy as np
    return base64.b64encode(np.asarray(values, "<f4").tobytes()).decode()


def unpack(text, *shape):
    import numpy as np
    return np.frombuffer(base64.b64decode(text), "<f4").reshape(shape)


def opened(file, frames):
    """The rows of a chains.json with the place of every point, (frames, points, 3) in metres of the scene."""
    import numpy as np
    from plugin import read
    saved = read(file)
    if saved["schema"] != SCHEMA_ID or saved["frames"] != frames:
        raise ValueError("chains.json belongs to another motion")
    rows = [dict({key: row[key] for key in ("name", "kind", "radius", "cloth", "column") if key in row}, at=unpack(row["positions"], frames, row["points"], 3).astype(float))
            for row in saved["chains"]]
    if not all(np.isfinite(row["at"]).all() for row in rows):
        raise ValueError("chains.json has a value that is no number")
    return rows


# What loose parts look like in the pictures of a review.
COLORS = dict(hair=(.36, .23, .16), ear=(.45, .33, .26), tail=(.45, .33, .26), cape=(.50, .22, .30), scarf=(.80, .62, .24), rope=(.62, .54, .40), strap=(.34, .29, .24))


def finer(line, count, axis):
    """The smooth curve through these points along one axis, count pieces for every piece."""
    import numpy as np
    from scipy.interpolate import CubicSpline
    n = line.shape[axis]
    return CubicSpline(np.arange(n), line, axis=axis, bc_type="natural" if n > 2 else "not-a-knot")(np.linspace(0, n-1, (n-1)*count+1)) if n > 2 else line


def surface(rows, *, around=7, pieces=2):
    """What is seen of loose parts: a tube along each chain and one sheet between those of one cloth.
    Returns points (frames, points, 3), triangles, and the kind of every triangle."""
    import numpy as np
    clothes, points, faces, kinds, count = {}, [], [], [], 0
    for row in rows:
        clothes.setdefault(row.get("cloth", row["name"]), []).append(row)
    for group in clothes.values():
        group.sort(key=lambda row: row.get("column", 0))
        if len(group) > 1:
            sheet = finer(finer(np.stack([row["at"] for row in group], axis=1), pieces, 2), pieces, 1)
            n, wide, long = sheet.shape[:3]
            i, k = (v.ravel() for v in np.meshgrid(np.arange(wide-1), np.arange(long-1), indexing="ij"))
            a = i*long+k
            triangles = np.concatenate((np.stack((a, a+long, a+long+1), 1), np.stack((a, a+long+1, a+1), 1)))
            places = sheet.reshape(n, -1, 3)
        else:
            line = finer(group[0]["at"], pieces, 1)
            n, long = line.shape[:2]
            way = np.gradient(line, axis=1)
            way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
            side = np.cross(way, np.where(np.abs(way[..., 1:2]) < .9, [0., 1., 0.], [1., 0., 0.]))
            side /= np.maximum(np.linalg.norm(side, axis=-1, keepdims=True), 1e-9)
            turn = np.arange(around)*2*np.pi/around
            thick = group[0]["radius"]*np.linspace(1., .55, long)[None, :, None, None]
            ring = side[:, :, None]*np.cos(turn)[:, None]+np.cross(way, side)[:, :, None]*np.sin(turn)[:, None]
            places = (line[:, :, None]+ring*thick).reshape(n, -1, 3)
            i, k = (v.ravel() for v in np.meshgrid(np.arange(long-1), np.arange(around), indexing="ij"))
            a, b = i*around+k, i*around+(k+1) % around
            triangles = np.concatenate((np.stack((a, b, b+around), 1), np.stack((a, b+around, a+around), 1),
                                        np.stack((np.zeros(around-2, int), np.arange(2, around), np.arange(1, around-1)), 1)))
        points.append(places)
        faces.append(triangles+count)
        kinds += [group[0]["kind"]]*len(triangles)
        count += places.shape[1]
    return np.concatenate(points, axis=1), np.concatenate(faces), kinds


def report(rows, tracks, sk, *, size=1., ground=0., away=None):
    """chains.json and a short summary. Everything is in metres of the scene. away is a way per frame that the body went only for the parts."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    names, xyz, turned = list(sk.bone_order_names), tracks["posed_joints"].astype(float), tracks["global_rot_mats"].astype(float)
    small = [dict(row, **{k: [v/size for v in row[k]] if isinstance(row[k], (list, tuple)) else row[k]/size for k in ("at", "length", "radius", "width") if k in row}) for row in rows] if size != 1 else rows
    places, cloth, deepest = simulate(small, xyz, turned, names, ground=ground/size)
    chains, told = [], []
    for part in cloth.parts:
        for column, ids in enumerate(part["ids"]):
            line = places[:, ids]
            name = part["name"] if len(part["ids"]) == 1 else f"{part['name']}.{column+1}"
            quats = Rotation.from_matrix(rotations(line, turned[:, JOINTS[part["joint"]]]).reshape(-1, 3, 3)).as_quat()
            line = line if away is None else line-away[:, None]
            chains.append(dict(name=name, kind=part["kind"], joint=part["joint"], points=len(ids), radius=round(part["radius"]*size, 5), pieceMetres=round(part["length"]*size/(len(ids)-1), 6),
                               **(dict(cloth=part["name"], column=column) if len(part["ids"]) > 1 else {}), positions=pack(line*size), quaternions=pack(quats)))
        tip = places[:, part["ids"][len(part["ids"])//2][-1]]
        speed = np.linalg.norm(np.diff(tip, axis=0), axis=1)*FPS*size
        told.append(dict(name=part["name"], kind=part["kind"], chains=len(part["ids"]), points=len(part["ids"][0]), topSpeedOfTip=round(float(speed.max(initial=0.)), 2)))
    return (dict(schema=SCHEMA_ID, fps=FPS, frames=len(xyz), unit="m", up="Y", quaternionOrder="xyzw", encoding="base64 of little-endian float32",
                 layout=dict(positions="frames x points x 3", quaternions="frames x (points-1) x 4, -Y of a piece runs along it"),
                 made=dict(chains=rows, characterScale=size, groundMetres=ground), chains=chains),
            dict(parts=told, maxStretch=round(cloth.stretch, 4), loop=closed(xyz) is not None))
