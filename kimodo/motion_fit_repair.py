"""What is wrong in a solved performance, and the smallest changes of its poses that put it right. Only workers load this."""
import copy
import math

import numpy as np

import motion_fit
import motion_keys
import motion_keys_solve as solver
import motion_kit
import motion_readback
from motion_fit import LIMBS
import motion_rules as rules
from motion_clearance import closes_around
from motion_solids import Solid

NEAR, MARGIN = 12, .012                       # frames over which a change fades, metres that a repair goes beyond the edge
# How much of each change a round may make, and all rounds together. Metres and degrees.
STEP = dict(pelvis=.05, low=.07, tilt=6., lean=9., side=9., nod=10., foot=.07, hand=.08, elbow=22., knee=14., stance=.06)
MOST = dict(pelvis=.16, low=.16, tilt=12., lean=26., side=22., nod=24., foot=.22, hand=.22, elbow=60., knee=40., stance=.18)
UPPER = "head", "torso", "left-arm", "right-arm", "left-hand", "right-hand"
LEAN, SIDE, NOD, TILT = (-20., 72.), (-42., 42.), (-30., 52.), (-40., 20.)
SLIDES, PALM, SLIPS = 12, .03, .008           # centimetres that a hand may slide on a thing, metres of half a palm, and how much nearer or farther its place may get


class Look:
    """One solved request: where the joints are and what is wrong. Not measured, it only tells where the joints are, in a third of the time."""

    def __init__(self, plain, measured=True):
        motion_keys.validate(plain)
        self.plain, self.size = plain, plain.get("characterScale", 1.)
        self.frames = motion_keys.length(plain)
        base, _ = solver.read_base(plain)
        stepped, _, sourced = motion_keys.walked(plain, base, self.frames)
        self.solver = solver.Solver(stepped, base, self.frames, sourced)
        local, origin = self.solver.run()
        sk = self.solver.sk
        turned, xyz = solver.forward(local, origin, sk, self.solver.rest)
        self.tracks = dict(posed_joints=xyz, global_rot_mats=turned, root_positions=origin, local_rot_mats=local)
        self.xyz, self.turned, self.sk, self.names = xyz*self.size, turned, sk, list(sk.bone_order_names)
        self.overlaps, self.sunk = motion_keys.overlaps(plain, self.tracks, sk)+self._legs() if measured else [], []
        self.misses = self._misses() if measured else []

    @property
    def score(self):
        return sum(4.+100.*row["depthMetres"] for row in self.overlaps)+sum(2.+60.*row["miss"] for row in self.misses)

    def patient(self):
        """The same with the hands put aside that are only a little too deep in what they are on."""
        look = copy.copy(self)
        look.overlaps, look.sunk = [], []
        for row in self.sunk+self.overlaps:
            (look.sunk if row["part"].endswith("hand") and row["depthMetres"] < rules.at("hand.aroundBar") and not row.get("through") else look.overlaps).append(row)
        return look

    def strict(self):
        """The same with every overlap."""
        look = copy.copy(self)
        look.overlaps, look.sunk = self.sunk+self.overlaps, []
        return look

    def _legs(self):
        """Legs that go through each other, for both of them: each has half of the way to go."""
        rows = []
        for row in motion_readback.legs_through(self.tracks, self.sk, scale=self.size):
            half = [.5*v for v in row["moveMetres"]]
            rows += [dict(row, moveMetres=half), dict(row, part=row["other"], obstacle=row["part"].replace("foot", "leg"), moveMetres=[-v for v in half])]
        return rows

    def joint(self, name, f):
        return self.xyz[f, self.names.index(name)]

    def _misses(self):
        """Places that a hand or foot does not reach, worst frame of each stretch, and in which direction it is missing."""
        rows = []
        for limb, short in self.solver.clamps.items():
            short, side = np.asarray(short)*self.size, limb.split("-")[0].capitalize()
            start = side+("Arm" if limb.endswith("hand") else "Leg")
            asked = np.zeros(self.frames, bool)
            key = limb.split("-")[0]+limb.split("-")[1].capitalize()
            asked[[pose["frame"] for pose in self.plain["poses"] if "position" in pose.get(key, {})]] = True
            for c in (*self.plain.get("contacts", ()), *motion_keys.implied(self.plain)):
                if c["joint"] == limb:
                    asked[c["startFrame"]:c["endFrame"]] = True
            limit = np.full(self.frames, motion_keys.TARGET*.9 if limb.endswith("hand") else motion_keys.PIN*.9)
            for a, b, _ in solver.ranges(np.where(asked & (short > limit), short, 0.), 1e-6):
                f = a+int(short[a:b].argmax())
                palm = solver.points(self.tracks, self.sk, limb)[f]*self.size
                way = palm-self.joint(start, f)
                rows.append(dict(limb=limb, frame=f, startFrame=a, endFrame=b, miss=float(short[f]), way=way/max(np.linalg.norm(way), 1e-9), at=self.joint(start, f)))
        merged = []
        for row in sorted(rows, key=lambda row: -row["miss"]):
            if not any(row["limb"] == other["limb"] and abs(row["frame"]-other["frame"]) < 10 for other in merged):
                merged.append(row)
        return merged

    @property
    def fine(self):
        return not self.overlaps and not self.misses

    def grave(self):
        """What else fails a take: an arm in the trunk, a hand under the skin, an ankle turned round."""
        texts = [text for found in (motion_readback.tangled, motion_readback.pressed) for text in found(self.tracks, self.sk, scale=self.size)[0]]
        return [text for text in texts if text.endswith(motion_readback.FAILS)]


# ---------------------------------------------------------------- the pose list as channels

class Request:
    """The poses that a repair may change, by channel, with the sum of what was changed."""

    def __init__(self, args):
        self.args, self.total, self.at = copy.deepcopy(args), {}, {}

    @property
    def poses(self):
        return self.args["poses"]

    def frames(self):
        return [pose["frame"] for pose in self.poses]

    def has(self, pose, channel):
        kind = channel[0]
        if kind in ("pelvis", "tilt"):
            return "position" in pose.get("pelvis", {}) or "anchor" in pose.get("pelvis", {})
        if kind == "spine":
            return channel[1] in pose.get("spine", {})
        if kind == "head":
            return "head" in pose
        if kind in ("elbow", "knee"):
            return bool({"position", "anchor"} & pose.get(channel[1], {}).keys())
        return bool({"position", "anchor"} & pose.get(channel[1], {}).keys())

    def value(self, pose, channel):
        kind = channel[0]
        if kind == "pelvis":
            part = pose["pelvis"]
            return part.get("offset", [0., 0., 0.])[channel[1]] if "anchor" in part else part["position"][channel[1]]
        if kind == "tilt":
            part = pose["pelvis"]
            return part.get("pitchDegrees", self.scene.anchors[part["anchor"]][1].get("pitchDegrees", 0.) if "anchor" in part else 0.)
        if kind == "spine":
            return pose["spine"][channel[1]]
        if kind == "head":
            return pose["head"].get("pitchDegrees", 0.)
        if kind in ("elbow", "knee"):
            return pose[channel[1]].get("swivelDegrees", 0.)
        raise KeyError(channel)

    def put(self, pose, channel, value):
        kind = channel[0]
        if kind == "pelvis":
            part, axis = pose["pelvis"], channel[1]
            if "anchor" in part:
                part["offset"] = [value if k == axis else v for k, v in enumerate(part.get("offset", [0., 0., 0.]))]
            else:
                part["position"][axis] = round(value, 4)
        elif kind == "tilt":
            pose["pelvis"]["pitchDegrees"] = round(value, 2)
        elif kind == "spine":
            pose["spine"][channel[1]] = round(value, 2)
        elif kind == "head":
            pose["head"]["pitchDegrees"] = round(value, 2)
        else:
            pose[channel[1]]["swivelDegrees"] = round(value, 1)

    def add(self, channel, frame, change, limits=None, locked=()):
        """Change a channel so that it differs by this much at a frame, softly before and after."""
        mine = [pose for pose in self.poses if self.has(pose, channel) and not (channel[0] == "head" and "lookAt" in pose["head"])]
        if not mine:
            return
        before = [pose for pose in mine if pose["frame"] <= frame]
        after = [pose for pose in mine if pose["frame"] >= frame]
        near = {id(pose): pose for pose in (before[-1:]+after[:1])}
        gaps = {k: abs(pose["frame"]-frame) for k, pose in near.items()}
        if min(gaps.values()) > 6 and channel[0] in ("pelvis", "spine") and before and after:
            pose = self.insert(frame, channel, before[-1], after[0])
            near, gaps, mine = {id(pose): pose}, {id(pose): 0}, [*(p for p in mine if p is not pose), pose]
        elif min(gaps.values()) <= 3:
            least = min(gaps.values())
            near = {k: pose for k, pose in near.items() if gaps[k] <= max(3, least)}
        for pose in mine:
            gap = abs(pose["frame"]-frame)
            share = 1. if id(pose) in near else .3*max(0., 1.-gap/NEAR)
            if share and pose["frame"] not in locked:
                value = self.value(pose, channel)+share*change
                self.put(pose, channel, float(np.clip(value, *limits)) if limits else value)

    def insert(self, frame, channel, before, after):
        """A pose between two others that so far says what the way between them says anyway."""
        found = next((pose for pose in self.poses if pose["frame"] == frame), None)
        share = eased((frame-before["frame"])/(after["frame"]-before["frame"]))
        pose = found if found is not None else self.blank(frame)
        if channel[0] == "pelvis":
            one, two = (self.place(p) for p in (before, after))
            pose["pelvis"] = {**pose.get("pelvis", {}), "position": [round(a+(b-a)*share, 4) for a, b in zip(one, two)]}
        else:
            fields = {k for p in (before, after) for k in p.get("spine", {})}
            pose["spine"] = {k: before["spine"].get(k, 0.)+(after["spine"].get(k, 0.)-before["spine"].get(k, 0.))*share for k in fields}
        return pose

    def place(self, pose):
        part = pose["pelvis"]
        if "position" in part:
            return part["position"]
        _, row = self.scene.anchors[part["anchor"]]
        return [a+b for a, b in zip(row["position"], part.get("offset", (0., 0., 0.)))]

    def blank(self, frame):
        order = self.poses
        k = next((i for i, pose in enumerate(order) if pose["frame"] > frame), len(order))
        one, two = order[k-1], order[min(k, len(order)-1)]
        pose = dict(frame=frame, **({"support": [text for text in one["support"] if text in two.get("support", ())]} if "support" in one else {}))
        order.insert(k, pose)
        return pose

    @property
    def scene(self):
        return motion_kit.Scene(self.args)


def eased(x):
    return x*x*(3.-2.*x)


# ---------------------------------------------------------------- one round of repair

def problems(look, limit=16):
    """What to do something about, as: this point has to go this far in this direction."""
    rows = []
    for row in look.overlaps:
        move = np.array(row["moveMetres"], float)
        size = float(np.linalg.norm(move))
        if size < 1e-3:
            move = _outwards(look, row)
            size = max(.02, .5*row["depthMetres"])
        f = min(look.frames-1, row["peakFrame"])
        point = np.array(row["at"], float) if "at" in row else _middle(look, row["part"], f)
        found = dict(kind="overlap", part=row["part"], frame=f, point=point, way=move/max(np.linalg.norm(move), 1e-9), size=size+MARGIN, weight=1.+20.*row["depthMetres"],
                     span=(row["startFrame"], row["endFrame"]), what=row["obstacle"])
        rows.append(found)
        # What lasts longer than one change reaches is asked about at the poses in it as well.
        near = [f]
        for pose in look.plain["poses"]:
            g = pose["frame"]
            if row["startFrame"] <= g < row["endFrame"] and min(abs(g-h) for h in near) >= NEAR:
                near.append(g)
                rows.append(dict(found, frame=g, size=.7*size+MARGIN, weight=.6*found["weight"], point=point+_middle(look, row["part"], g)-_middle(look, row["part"], f)))
    for row in look.misses:
        rows.append(dict(kind="reach", part=row["limb"], frame=row["frame"], point=row["at"], way=row["way"], size=row["miss"]+.008, weight=1.+20.*row["miss"],
                         span=(row["startFrame"], row["endFrame"]), what=""))
    return sorted(rows, key=lambda row: -row["weight"])[:limit]


def _middle(look, part, f):
    joints = dict(head=("Head", "HeadEnd"), torso=("Spine2", "Chest"), **{f"{s}-{p}": (S+a, S+b) for s, S in (("left", "Left"), ("right", "Right")) for p, a, b in (
        ("arm", "ForeArm", "ForeArm"), ("hand", "Hand", "Hand"), ("leg", "Shin", "Shin"), ("foot", "Foot", "Foot"))})[part]
    return (look.joint(joints[0], f)+look.joint(joints[1], f))/2


def _outwards(look, row):
    """A thin bar in the middle of a limb gives no way out. Away from the middle of the bar it is."""
    f = min(look.frames-1, row["peakFrame"])
    point = np.array(row["at"], float) if "at" in row else _middle(look, row["part"], f)
    solid = next((thing for thing in look.plain.get("obstacles", ()) if thing["name"] == row["obstacle"]), None)
    turned, home = np.eye(3), np.zeros(3)
    if solid and "object" in solid:
        tracks = solver.object_tracks([thing for thing in look.plain["objects"] if thing["name"] == solid["object"]], look.frames)
        turned, at = (track[f] for track in tracks[solid["object"]])
        home = at-turned @ solver.home_of(next(thing for thing in look.plain["objects"] if thing["name"] == solid["object"]))
    local = turned.T @ (point-home)
    way = turned @ (local-_core(solid, local)) if solid else np.zeros(3)
    limb = _middle(look, row["part"], f)
    if np.linalg.norm(way) < 5e-3:
        way = limb-point
    if np.linalg.norm(way) < 5e-3:
        way = np.array([0., -1., 0.])
    return way/np.linalg.norm(way)


def _core(solid, point):
    """The nearest place on the middle line of a bar or a ring, or the middle of anything else."""
    if "from" in solid:
        a, b = np.array(solid["from"], float), np.array(solid["to"], float)
        return a+np.clip((point-a) @ (b-a)/max((b-a) @ (b-a), 1e-9), 0., 1.)*(b-a)
    if "center" in solid:
        middle, axis = np.array(solid["center"], float), np.array(solid["axis"], float)
        flat = point-middle-axis*((point-middle) @ axis)/max(axis @ axis, 1e-9)
        return middle+flat/max(np.linalg.norm(flat), 1e-9)*solid["radius"]
    low, high = motion_fit._bounds(solid)
    return np.clip(point, np.array(low)+.4*np.subtract(high, low), np.array(high)-.4*np.subtract(high, low))


class Lever:
    """What one change of the request does to a point of the body at a frame."""

    def __init__(self, channel, effect, price, step, limits=None):
        self.channel, self.effect, self.price, self.step, self.limits = channel, np.asarray(effect, float), price, step, limits


class TwoBones:
    """A leg or an arm at one frame. Tells where a point of it goes when its root, its end or its bend changes."""

    def __init__(self, look, side, kind, f, point):
        names = dict(leg=("Leg", "Shin", "Foot"), arm=("Arm", "ForeArm", "Hand"))[kind]
        self.root, self.mid, self.end = (look.joint(side.capitalize()+name, f) for name in names)
        self.one, self.two = np.linalg.norm(self.mid-self.root), np.linalg.norm(self.end-self.mid)
        axis = self._unit(self.end-self.root)
        bend = self.mid-self.root
        self.bend = self._unit(bend-axis*(bend @ axis), look.turned[f, 0, :, 2])
        rows = []
        for a, b in ((self.root, self.mid), (self.mid, self.end)):
            t = float(np.clip((point-a) @ (b-a)/max((b-a) @ (b-a), 1e-9), 0., 1.))
            rows.append((float(np.linalg.norm(point-a-t*(b-a))), t))
        self.lower = rows[1][0] < rows[0][0]
        self.t, self.first = rows[self.lower][1], None
        self.first = self.at(np.zeros(3), np.zeros(3), 0.)

    @staticmethod
    def _unit(v, otherwise=(0., 0., 1.)):
        size = np.linalg.norm(v)
        return v/size if size > 1e-6 else np.asarray(otherwise, float)

    def at(self, root, end, turn):
        """The point after these moves of the root and the end, and a turn of the bend in degrees."""
        a, c = self.root+root, self.end+end
        axis = self._unit(c-a)
        d = float(np.clip(np.linalg.norm(c-a), abs(self.one-self.two)+1e-3, (self.one+self.two)*.9995))
        x = (self.one**2-self.two**2+d*d)/(2*d)
        side = self._unit(self.bend-axis*(self.bend @ axis))
        angle = math.radians(turn)
        side = side*math.cos(angle)+np.cross(axis, side)*math.sin(angle)
        b = a+axis*x+side*math.sqrt(max(0., self.one**2-x*x))
        end = a+axis*d
        return b+(end-b)*self.t if self.lower else a+(b-a)*self.t

    def effect(self, root=None, end=None, turn=0.):
        """How far the point goes per metre of these directions, or per degree."""
        none, h = np.zeros(3), .02
        if turn:
            return (self.at(none, none, 5.*turn)-self.first)/5.
        return (self.at(none if root is None else h*np.asarray(root), none if end is None else h*np.asarray(end), 0.)-self.first)/h


def levers(look, request, problem):
    """Every change that moves this point, with its price: standing people shift, seated ones lean, and a held hand stays."""
    f, q, part = problem["frame"], problem["point"], problem["part"]
    seated, side, axes = _supported(look.plain, f, "pelvis"), part.split("-")[0], np.eye(3)
    s = 1. if side == "left" else -1.
    limb = None
    if problem["kind"] == "overlap" and part.endswith(("leg", "foot", "arm", "hand")):
        limb = TwoBones(look, side, "leg" if part.endswith(("leg", "foot")) else "arm", f, q)
    rows = []
    if part.endswith(("leg", "foot")):
        rows = _leg_levers(look, request, f, side, s, limb) if limb else []
        carried = [axes[k] if limb is None else limb.effect(root=axes[k]) for k in range(3)]
    elif part.endswith(("arm", "hand")) and limb:
        held = _held(look.plain, f, side+"-hand")
        rows.append(Lever(("elbow", side+"Hand"), limb.effect(turn=-s), 16., STEP["elbow"], (-80., 100.)))
        if not held:
            rows += [Lever(("limb", side+"Hand", k), limb.effect(end=axes[k]), .06, STEP["hand"]) for k in range(3)]
        carried = [limb.effect(root=axes[k]) for k in range(3)]
    else:
        carried = list(axes)
    cheap = .02 if seated else .05
    for k in range(3):
        price = cheap if k != 1 else (.008 if seated else .045)
        rows.append(Lever(("pelvis", k), carried[k], price, .03 if seated else STEP["low" if k == 1 else "pelvis"]))
    if part in UPPER:
        rows += _trunk_levers(look, f, q, part, limb, seated)
    return rows


def _leg_levers(look, request, f, side, s, limb):
    """The foot in the air goes elsewhere, a planted one stands elsewhere, the knee swings, the heel comes up."""
    key, axes = side+"Foot", np.eye(3)
    rows = [Lever(("knee", key), limb.effect(turn=-s), 14., STEP["knee"], (-40., 60.))]
    if not _held(look.plain, f, side+"-foot"):
        rows += [Lever(("limb", key, k), limb.effect(end=axes[k]), .05 if k == 1 else .06, STEP["foot"]) for k in range(3)]
    elif not _named(request, f, key):
        rows += [Lever(("stance", key, k), limb.effect(end=axes[k]), .08, STEP["stance"]) for k in (0, 2)]
    return rows


def _trunk_levers(look, f, q, part, limb, seated):
    """Bowing, leaning aside, leaning back in the seat and nodding."""
    front, left = look.turned[f, 0, :, 2], look.turned[f, 0, :, 0]
    hips, chest, neck = look.joint("Spine1", f), look.joint("Chest", f), look.joint("Neck1", f)
    shoulder = q if limb is None else limb.root

    def swung(axis, about, degree=math.radians(1.)):
        """What a degree about this axis does to the point, through the shoulder if it is on an arm."""
        height = float(np.clip((shoulder-hips) @ (chest-hips)/max((chest-hips) @ (chest-hips), 1e-9), 0., 1.))
        way = np.cross(axis, shoulder-about)*degree*height
        return way if limb is None else limb.effect(root=way/max(np.linalg.norm(way), 1e-9))*np.linalg.norm(way)
    rows = [Lever(("spine", "leanDegrees"), swung(left, hips), 6. if seated else 7., STEP["lean"], LEAN),
            Lever(("spine", "sideDegrees"), swung(-front, hips), 6. if seated else 8., STEP["side"], SIDE)]
    if seated and part in ("head", "torso"):
        rows.append(Lever(("tilt", "pitchDegrees"), np.cross(left, q-look.tracks["root_positions"][f]*look.size)*math.radians(1.), 5., STEP["tilt"], TILT))
    if part == "head":
        rows.append(Lever(("head", "pitchDegrees"), np.cross(left, q-neck)*math.radians(1.), 8., STEP["nod"], NOD))
    return rows


def _supported(plain, f, part):
    before = [pose for pose in plain["poses"] if pose["frame"] <= f and "support" in pose]
    return bool(before) and any(text.startswith(part) for text in before[-1]["support"])


def _held(plain, f, joint):
    """Is this hand or foot fixed at this frame?"""
    rows = [*plain.get("contacts", ()), *motion_keys.implied(plain)]
    return any(row["joint"] == joint and row["startFrame"]-1 <= f <= row["endFrame"] for row in rows)


def _grasped(request, f, key):
    """The poses in which this hand keeps to one named place around this frame, on its way there too."""
    mine = [pose for pose in request.poses if {"position", "anchor"} & pose.get(key, {}).keys()]
    k = min((i for i, pose in enumerate(mine) if not pose[key].get("hover")), key=lambda i: (abs(mine[i]["frame"]-f), "anchor" not in mine[i][key]), default=None)
    if k is None or "anchor" not in mine[k][key]:
        return []
    a, b, name = k, k+1, mine[k][key]["anchor"]
    while a and mine[a-1][key].get("anchor") == name:
        a -= 1
    while b < len(mine) and mine[b][key].get("anchor") == name:
        b += 1
    return [mine[k], *mine[a:k], *mine[k+1:b]]


def grasp(request, f, key):
    """Where a hand that holds something can slide on it: (name, direction in the axes of its kit, metres back, metres on). Along a bar, over the leaf of
    a door, along an edge. Never off the thing, not around it, and never farther than SLIDES from the place that the kit names."""
    poses = _grasped(request, f, key)
    if not poses:
        return []
    spec, scene = poses[0][key], request.scene
    kit, row = scene.anchors[spec["anchor"]]
    part, flat = row.get("part"), row.get("grip", "flat") in ("flat", "edge")
    base = np.array(kit.place(row["position"]))
    solids = [solid for solid in (Solid(kit.solid(solid)) for solid in kit.solids if solid.get("object") == part) if flat or closes_around(solid)]
    gap = lambda solid, place: float(solid.distance(place[None])[0])  # noqa: E731
    solid = min(solids, key=lambda solid: abs(gap(solid, base)), default=None)
    if solid is None or abs(gap(solid, base)) > PALM:
        return []
    axes = np.array([kit.way(axis) for axis in np.eye(3)])                    # rows: the axes of the kit in the scene
    if flat:
        # Across the way in which the palm presses, or along the thumb where only that is said.
        palm, thumb = motion_kit._palm(row, True), (row.get("thumbs") or [row.get("thumb")])[0]
        ways = [(k, axis) for k, axis in enumerate(axes) if (abs(palm[k]) < .5*np.linalg.norm(palm) if palm else thumb and abs(thumb[k]) > .8*np.linalg.norm(thumb))]
    else:
        ways = [("along", (solid.b-solid.a)/np.linalg.norm(solid.b-solid.a))] if solid.shape in ("capsule", "cylinder") else []
    # All poses of the hold move by as much, so the one with the least room says how far. One that is held off the thing on purpose stays as far off.
    slid = [np.array(pose[key].get("offset", (0., 0., 0.)), float) @ axes for pose in poses if not pose[key].get("hover")]
    away, rows = [gap(solid, base+v) for v in slid], []
    away = [here if abs(here-gap(solid, base)) > SLIPS else gap(solid, base) for here in away]
    for name, way in ways:
        room = []
        for sign in (-1., 1.):
            steps = 0
            while steps < SLIDES and all(sign*(v @ way)+.01*(steps+1) <= .01*SLIDES and all(abs(gap(solid, base+v+sign*(.01*(steps+1)+more)*way)-here) < SLIPS for more in (0., PALM))
                                         for v, here in zip(slid, away)):
                steps += 1
            room.append(.01*steps)
        if sum(room) > .015:
            rows.append((name, axes @ way, *room))
    return rows


def slide_hold(request, key, name, frame, size):
    """The hand takes hold this much farther along the thing, in every pose in which it is there. Returns the metres that it had room for, 0 for none."""
    for found, way, back, on in grasp(request, frame, key):
        if found == name and abs(far := float(np.clip(size, -back, on))) > .005:
            for pose in _grasped(request, frame, key):
                pose[key]["offset"] = [round(float(a+b), 4) for a, b in zip(pose[key].get("offset", (0., 0., 0.)), far*way)]
            return round(far, 4)
    return 0.


# What a hand that has to stay on a thing can do about its wrist, in this order: another elbow, or a place beside. Degrees and metres.
TRIES = tuple(("elbow", v) for v in (-20., 20., -40., 40.))+tuple(("hold", v) for v in (.04, -.04, .08, -.08))


def one_per_hand(found, plain):
    """The worst problem of each hand in this moment, of those where it holds something if there are any: on its way there no other grip helps."""
    rows = {}
    for row in sorted(found, key=lambda row: (_held(plain, row["frame"], row["part"].split("-")[0]+"-hand"), row["weight"])):
        if row["part"].endswith(("hand", "arm")):
            rows[row["part"].split("-")[0]] = row
    return list(rows.values())


def regrip(look, request, found, kind, amount):
    """Try this for the held hand that a problem is about. How far an elbow has to turn until the wrist is easy again, no lever can say: the solver turns
    the hand on what it holds as far as the wrist needs, and that shows only when it is solved. Says whether there is anything to change."""
    side = found["part"].split("-")[0]
    key, f = side+"Hand", found["frame"]
    if not found["part"].endswith(("hand", "arm")) or not _held(look.plain, f, side+"-hand"):
        return False
    channel = ("elbow", key)
    if kind == "hold":
        # Where it has the most room.
        name = max(grasp(request, f, key), key=lambda row: row[2]+row[3], default=(None,))[0]
        channel = ("hold", key, name)
        amount = 0. if name is None else slide_hold(request, key, name, f, amount)
        if not amount:
            return False
    else:
        poses = [pose for pose in _grasped(request, f, key) or request.poses if {"position", "anchor"} & pose.get(key, {}).keys()
                 and found["span"][0]-12 <= pose["frame"] <= found["span"][1]+12]
        for pose in poses:
            pose[key]["swivelDegrees"] = round(float(np.clip(pose[key].get("swivelDegrees", 0.)+amount, -80., 100.)), 1)
        if not poses:
            return False
    place = channel, round(f/12)
    request.total[place] = request.total.get(place, 0.)+amount
    request.at[place] = f, request.total[place]
    return True


def _named(request, f, key):
    near = min((pose for pose in request.poses if key in pose), key=lambda pose: abs(pose["frame"]-f), default=None)
    return near is not None and "anchor" in near[key]


# When a mix of changes made it worse, the next try prefers other ones.
TASTES = {}, dict(lean=3., side=3., tilt=3., nod=2.), dict(pelvis=3., low=3., stance=2., foot=2.), dict(low=4., elbow=.5, knee=.5, side=.6)


def answers(look, request, found, taste=0, kept=()):
    """The cheapest changes that settle all problems of one moment together: (lever, frame, size).

    Two of them may pull the same hip to opposite sides a few frames apart, so every change has its own time. What was settled
    before is asked to stay as it is.
    """
    like, columns, rows = TASTES[taste % len(TASTES)], {}, []
    times = sorted({problem["frame"] for problem in found})
    near = [dict(row, size=0., weight=.5) for row in kept if any(abs(row["frame"]-t) < 10 for t in times)]
    for problem in (*found, *near):
        known = {row.channel: row for row in levers(look, request, problem)}
        rows.append((problem, known))
        for channel, row in known.items() if problem["size"] else ():
            for t in times:
                columns.setdefault((channel, t), row)
    keys = list(columns)
    price = np.array([columns[key].price/like.get(kind_of(key[0]), 1.) for key in keys])
    a, b = np.zeros((len(rows), len(keys))), np.zeros(len(rows))
    for i, (problem, known) in enumerate(rows):
        for j, (channel, t) in enumerate(keys):
            if channel in known:
                a[i, j] = known[channel].effect @ problem["way"]*max(0., 1.-abs(problem["frame"]-t)/10.)*price[j]
        b[i] = problem["size"]
    exact = .15*np.eye(len(rows))/np.array([max(.3, problem["weight"]) for problem, _ in rows])       # how much a problem may stay for the sake of the others
    size = price*(a.T @ np.linalg.solve(a @ a.T+exact*max(1e-9, np.trace(a @ a.T)/len(rows)), b))
    result = []
    for (channel, t), u in zip(keys, size):
        row = columns[channel, t]
        if abs(u) > .05*row.price:
            result.append((row, t, float(np.clip(u, -row.step, row.step))))
    return result


def scenes(look):
    """The problems of one moment belong together. Those of another moment are changed and judged apart from them."""
    groups = []
    for problem in sorted(problems(look), key=lambda row: row["frame"]):
        if groups and problem["frame"]-groups[-1][-1]["frame"] <= 16:
            groups[-1].append(problem)
        else:
            groups.append([problem])
    return groups


def pain(look, a, b):
    """What is wrong between two frames."""
    return (sum(4.+100.*row["depthMetres"] for row in look.overlaps if a <= row["peakFrame"] <= b)
            + sum(2.+60.*row["miss"] for row in look.misses if a <= row["frame"] <= b))


def repair(look, request, groups, kept=()):
    """Changes for groups of (problems, gain, taste). Wishes for the same channel at the same time are met once."""
    wishes, changed = {}, False
    for found, gain, taste in groups:
        for row, frame, size in answers(look, request, found, taste, kept):
            wishes.setdefault(row.channel, []).append((frame, size*gain, row))
    for channel, rows in wishes.items():
        for frame, size, row in _merged(rows):
            kind = kind_of(channel)
            place = channel, round(frame/12)
            so_far = request.total.get(place, 0.)
            size = float(np.clip(so_far+size, -MOST[kind], MOST[kind]))-so_far
            if abs(size) < 1e-4:
                continue
            request.total[place] = so_far+size
            if abs(so_far+size) >= abs(request.at.get(place, (0, 0.))[1]):
                request.at[place] = frame, so_far+size
            changed = True
            if channel[0] == "limb":
                shift_limb(look, request, channel[1], channel[2], frame, size)
            elif channel[0] == "stance":
                shift_stance(request, channel[1], channel[2], frame, size)
            else:
                request.add(channel, frame, size, row.limits)
    return changed


def kind_of(channel):
    """The name under which the size of a change is limited and told."""
    kind, last = channel[0], channel[-1]
    if kind == "limb":
        return "foot" if channel[1].endswith("Foot") else "hand"
    return {"pelvis": "low" if last == 1 else "pelvis", "spine": "lean" if last == "leanDegrees" else "side", "head": "nod"}.get(kind, kind)


def _merged(rows):
    """Wishes of different moments that come to almost the same frame are one wish. Opposite ones meet in the middle."""
    result = []
    for row in sorted(rows, key=lambda row: row[0]):
        if result and row[0]-result[-1][0][0] <= 2:
            result[-1].append(row)
        else:
            result.append([row])
    return [(max(group, key=lambda row: abs(row[1]))[0], max(0., max(row[1] for row in group))+min(0., min(row[1] for row in group)), group[0][2]) for group in result]


def shift_limb(look, request, key, axis, frame, size):
    """A hand or foot in the air goes this much aside at this frame. Without a pose there it gets one where it passes now."""
    poses = [pose for pose in request.poses if {"position", "anchor"} & pose.get(key, {}).keys()]
    near = min(poses, key=lambda pose: abs(pose["frame"]-frame), default=None)
    limb = LIMBS[key]
    if near is not None and abs(near["frame"]-frame) <= 4 and "position" in near[key] and not _held(look.plain, near["frame"], limb):
        spec, change = near[key], size*np.eye(3)[axis]
        space = spec.get("space", "world")
        if space != "world":
            change = _into(look, space, near["frame"]).T @ change
        spec["position"] = [round(float(v+d), 4) for v, d in zip(spec["position"], change)]
        return
    if not 0 < frame < look.frames-1 or any(pose["frame"] == frame for pose in request.poses) and key in next(pose for pose in request.poses if pose["frame"] == frame):
        return
    pose = next((pose for pose in request.poses if pose["frame"] == frame), None) or request.blank(frame)
    at = solver.points(look.tracks, look.sk, limb)[frame]*look.size
    at[axis] += size
    pose[key] = dict(position=[round(float(v), 4) for v in at])
    if key.endswith("Foot"):
        turned = look.turned[frame, solver.SIDES[limb.split("-")[0]]["leg"][2]]
        yaw, pitch, _ = solver.Rotation.from_matrix(turned).as_euler("YXZ", degrees=True)
        pose[key].update(yawDegrees=round(float(yaw), 1), pitchDegrees=round(float(np.clip(pitch, -55., 70.)), 1))


def _into(look, space, frame):
    found = look.solver.space(space)
    return np.eye(3) if found is None else found[0][frame]


def shift_stance(request, key, axis, frame, size):
    """A planted foot stands somewhere else, in every pose that names this place."""
    poses = [pose for pose in request.poses if "position" in pose.get(key, {}) and pose[key].get("space", "world") == "world"]
    if not poses:
        return
    near = min(poses, key=lambda pose: abs(pose["frame"]-frame) if pose["frame"] <= frame else 1000+pose["frame"])
    here = list(near[key]["position"])
    for pose in poses:
        if math.dist(pose[key]["position"], here) < .012:
            pose[key]["position"][axis] = round(pose[key]["position"][axis]+size, 4)
