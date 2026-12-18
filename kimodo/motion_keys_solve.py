"""Key poses to a SOMA 77 clip: monotone curves, two-bone IK, contacts. Y up, +Z forward, +X left, metres."""
import numpy as np
from scipy.spatial.transform import Rotation

from compose import FPS, load_clip, promote, skeleton
from motion_edit import _swing, _unit, edited_indices
from motion_keys import LIMBS, PIN, SCHEMA_ID, TARGET, implied, shared, supports
from motion_quality import contact_mask, pose_tracks

GRAVITY = 9.81
ANKLE = .071                                  # ankle height of a flat foot on Kimodo ground
SOLE = np.array([[0., -ANKLE, -.055], [0., -ANKLE, .132]])              # heel and ball below a level ankle
TOE = np.array([0., -.020, .066])                                       # toe tip from the toe joint
SIDES = dict(left=dict(sign=1., arm=(11, 12, 13, 14), leg=(67, 68, 69), toe=70, hand=range(11, 39),
                       fingers=range(15, 39), palm=np.array([.085, -.02, 0.])),
             right=dict(sign=-1., arm=(39, 40, 41, 42), leg=(72, 73, 74), toe=75, hand=range(39, 67),
                        fingers=range(43, 67), palm=np.array([-.085, -.02, 0.])))
SPINE, NECK = {1: .3, 2: .35, 3: .35}, {4: .25, 5: .25, 6: .5}
EYES = np.array([0., .055, .076])
ARM_HINT, HANG = np.array([.45, -.55, -.5]), np.array([0., -1., 0.])
STEP, MAX_DROP = .04, .08


def turn(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def matrix(vectors):
    v = np.asarray(vectors, float)
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)


def vector(rotations):
    return Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec().reshape(*rotations.shape[:-2], 3)


def inv(rotations):
    return rotations.swapaxes(-1, -2)


def apply(rotations, points):
    return (rotations @ np.asarray(points, float)[..., None])[..., 0]


def body(yaw=0., pitch=0., roll=0.):
    """Positive yaw turns left, pitch tips forward, roll leans to the left. Degrees, any matching shapes."""
    angles = np.stack(np.broadcast_arrays(yaw, pitch, np.negative(roll)), axis=-1).astype(float)
    return Rotation.from_euler("YXZ", angles.reshape(-1, 3), degrees=True).as_matrix().reshape(*angles.shape[:-1], 3, 3)


def ease(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


# ---------------------------------------------------------------- curves

def tangents(frames, leaving, arriving, eases):
    """Monotone cubic slopes. Curves pass through keys without stopping and never overshoot them.

    leaving[i] and arriving[i] are the step of segment i, seen at its first and at its last key.
    They differ only when the two keys live in spaces that move against each other.
    """
    h = np.diff(frames).astype(float)[:, None]
    first, last = leaving/h, arriving/h
    slopes = np.zeros((len(frames), leaving.shape[1]))
    for i in range(1, len(h)):
        a, b = last[i-1], first[i]
        w1, w2 = 2*h[i]+h[i-1], h[i]+2*h[i-1]
        same = a*b > 1e-18
        slopes[i] = np.where(same, (w1+w2)/np.where(same, w1/np.where(same, a, 1.)+w2/np.where(same, b, 1.), 1.), 0.)
    start, stop = slopes[:-1].copy(), slopes[1:].copy()
    for i, mode in enumerate(eases[:len(h)]):
        if mode == "linear":
            start[i], stop[i] = first[i], last[i]
        elif mode == "accelerate":
            start[i], stop[i] = 0., 2*last[i]
        elif mode == "decelerate":
            start[i], stop[i] = 2*first[i], 0.
    return start, stop


def locate(frames, times):
    """Segment index and Hermite weights. Times outside the keys hold the outer keys."""
    t = np.clip(times, frames[0], frames[-1])
    i = np.clip(np.searchsorted(frames, t, side="right")-1, 0, max(0, len(frames)-2))
    if len(frames) == 1:
        zero = np.zeros(len(t))
        return i, zero, zero, zero
    h = np.diff(frames).astype(float)[i]
    u = (t-frames[i])/h
    return i, u*u*(3.-2.*u), h*u*(1.-u)**2, -h*u*u*(1.-u)


def follow(frames, steps, eases, times, slopes=None):
    """Displacement from the key that opens each segment."""
    i, w, a, b = locate(frames, times)
    if len(frames) == 1:
        return i, np.zeros((len(times), steps.shape[1]))
    start, stop = tangents(frames, steps, steps, eases)
    if slopes:
        limit = 3.*np.abs(steps)/np.diff(frames)[:, None]
        for frame, (into, out) in slopes.items():
            k = int(np.searchsorted(frames, frame))
            if k:
                stop[k-1] = np.where(into*steps[k-1] > 0, np.clip(into, -limit[k-1], limit[k-1]), 0.)
            if k < len(steps):
                start[k] = np.where(out*steps[k] > 0, np.clip(out, -limit[k], limit[k]), 0.)
    return i, steps[i]*w[:, None] + start[i]*a[:, None] + stop[i]*b[:, None]


class Keys(dict):
    """frame -> (value, ease). Holds and the fades of a base layer become ordinary keys."""

    def rows(self, args, n, rest=None):
        """rest is the value that means no change. Only a base layer returns to it."""
        rows = dict(self)
        stamps = [row["frame"] for row in args["poses"]]
        for frame, (value, mode) in self.items():
            if mode == "hold":
                rows[frame] = value, "smooth"
                later = [f for f in stamps if f > frame]
                until = frame+int(.6*(later[0]-frame)) if later else frame
                if until > frame:
                    rows.setdefault(until, (value, "smooth"))
        if rest is not None and rows:
            margin = args["base"].get("blendFrames", 10)
            first, last = min(rows), max(rows)
            if first > 0:
                rows[max(0, first-margin)] = rest, "smooth"
            if last < n-1:
                rows[min(n-1, last+margin)] = rest, "smooth"
        order = sorted(rows)
        return np.array(order), [rows[f][0] for f in order], [rows[f][1] for f in order]


def settle(frames, steps, n, ratio=.05, cap=1.5):
    """A damped follow-through after each key where this channel comes to rest."""
    extra = np.zeros((n, steps.shape[1]))
    size = np.abs(steps).max(axis=1)
    for k in range(1, len(frames)):
        moving = [frames[j] for j in range(k, len(steps)) if size[j] > 1e-6]
        until = int(moving[0]) if moving else n
        begin, room = int(frames[k]), until-int(frames[k])
        if size[k-1] < 1e-6 or room < 10:
            continue
        x = np.arange(min(room, n-begin), dtype=float)
        wave = np.sin(x*2*np.pi/16)*np.exp(-x/7)*ease((room-x)/6)
        extra[begin:begin+len(x)] += wave[:, None]*np.clip(steps[k-1]*ratio, -cap, cap)
    return extra


# ---------------------------------------------------------------- inputs

def read_base(args):
    if "base" not in args:
        return None, None
    spec = {k: v for k, v in args["base"].items() if k != "blendFrames"}
    r, p, meta = load_clip(spec)
    if r.shape[1] == 34:
        raise ValueError("base is a G1 robot. Key poses need a human skeleton.")
    return (promote(r), p), meta


def read_poses(args):
    """One joint pose per sourced key, always on SOMA 77 and without its heading."""
    loaded, result = {}, {}
    for i, row in enumerate(args["poses"]):
        pose = row.get("pose", {})
        if "source" not in pose:
            continue
        name, frame = pose["source"], pose.get("frame", 0)
        if name not in loaded:
            r, p, meta = load_clip(dict(source=name), retain_rate=True)
            if r.shape[1] == 34:
                raise ValueError(f"poses[{i}].pose.source is a G1 robot. Use a human clip.")
            loaded[name] = r, p, meta["input"]
        r, p, kind = loaded[name]
        if frame >= len(p):
            raise ValueError(f"poses[{i}].pose.frame is {frame}, the source has {len(p)} frames.")
        result[i] = promote(r[frame:frame+1])[0], p[frame], kind
    return result


def arm_pose(side, out, forward, elbow, inward):
    """Degrees from a hanging arm. The shoulder carries the swing, the elbow only bends."""
    s = SIDES[side]["sign"]
    upper = turn("x", -forward) @ turn("z", -s*(90.-out)) @ turn("x", inward)
    return upper, turn("y", -s*elbow)


def finger_pose(side, shape):
    """Curl about the knuckle axis. The relaxed pose is the skeleton's own non-flat hand."""
    rest = skeleton(77).relaxed_hands_rest_pose.numpy().astype(float)
    ids = list(SIDES[side]["fingers"])
    names = skeleton(77).bone_order_names
    result = rest[ids].copy()
    if shape == "relaxed":
        return result
    s = SIDES[side]["sign"]
    for k, j in enumerate(ids):
        finger = next(f for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") if f in names[j])
        joint = names[j][-1]
        if finger == "Thumb" or joint == "d":
            continue
        curl = (dict(open=2., grip=(0., 38., 62., 42.)[int(joint)-1]).get(shape, 0.) if shape != "point"
                else 2. if finger == "Index" else (0., 45., 70., 50.)[int(joint)-1])
        result[k] = turn("z", -s*curl)
    return result


def preset(name):
    """Joint angles, pelvis height and tilt, and each sole as left, forward, toe-out."""
    rest = skeleton(77).relaxed_hands_rest_pose.numpy().astype(float)
    arms = dict(stand=((9, 3, 14, 18), (9, 3, 14, 18)), relaxed=((11, 6, 22, 22), (8, 1, 13, 18)),
                seated=((10, 26, 62, 24), (12, 23, 66, 26)), crouch=((14, 36, 58, 22), (16, 33, 62, 24)))[name]
    for side, angles in zip(SIDES, arms):
        _, upper, lower, _ = SIDES[side]["arm"]
        rest[upper], rest[lower] = arm_pose(side, *angles)
    bend = dict(stand=(0, 0), relaxed=(1, -2.5), seated=(9, 0), crouch=(14, 0))[name]
    for j, weight in SPINE.items():
        rest[j] = matrix(np.radians([bend[0], 0., -bend[1]])*weight)
    return dict(joints=rest, height=dict(stand=1., relaxed=.995, seated=.55, crouch=.62)[name],
                pitch=dict(seated=-8., crouch=24.).get(name, 0.), roll=2.5 if name == "relaxed" else 0.,
                feet=dict(stand=((.10, .0, 6), (-.10, 0., -6)), relaxed=((.14, .05, 14), (-.07, -.01, -6)),
                          seated=((.13, .43, 6), (-.12, .40, -5)), crouch=((.14, .09, 12), (-.13, .05, -10)))[name])


def object_tracks(objects, n):
    """Rigid transforms per frame. A local point sits at origin + its offset while degrees is 0."""
    result = {}
    for row in objects:
        origin = np.asarray(row.get("origin", (0., 0., 0.)), float)
        axis = np.asarray(row.get("axis", (0., 1., 0.)), float)
        tracks = []
        for key, default in (("position", origin), ("degrees", 0.)):
            rows = [k for k in row["keys"] if key in k]
            if not rows:
                tracks.append(np.tile(np.atleast_1d(default), (n, 1)))
                continue
            frames, modes = np.array([k["frame"] for k in rows]), [k.get("ease", "smooth") for k in rows]
            values = np.array([np.atleast_1d(k[key]) for k in rows], float)
            for i in [i for i, m in enumerate(modes[:-1]) if m == "hold"][::-1]:
                until = frames[i]+int(.6*(frames[i+1]-frames[i]))
                if until > frames[i]:
                    frames, values = np.insert(frames, i+1, until), np.insert(values, i+1, values[i], axis=0)
                    modes.insert(i+1, "smooth")
            i, moved = follow(frames, np.diff(values, axis=0).reshape(-1, values.shape[1]), modes, np.arange(n))
            tracks.append(values[i]+moved)
        result[row["name"]] = matrix(np.radians(tracks[1])*axis/np.linalg.norm(axis)), tracks[0]
    return result


def object_report(objects, frames):
    rows = []
    for name, (r, p) in object_tracks(objects, frames).items():
        rows.append(dict(name=name, positions=p.round(6).tolist(),
                         quaternions=Rotation.from_matrix(r).as_quat().round(8).tolist()))
    return dict(schema="ruyi.motion.objects.v1", fps=FPS, frames=frames, unit="m", up="Y",
                quaternionOrder="xyzw", objects=rows)


# ---------------------------------------------------------------- limbs

def reach(distance, full, low, soft, cap, share):
    """Approach full extension gradually, so a knee or elbow cannot snap straight.

    share fades the rule in from a reference limb that may already be straighter than that.
    """
    near, top = soft*full, cap*full
    gentle = near+(top-near)*(1.-np.exp(-np.maximum(0., distance-near)/(top-near)))
    hard = np.clip(distance, low, .99999*full)
    return hard+(np.maximum(np.where(distance > near, gentle, distance), low)-hard)*share


def signed(axis, a, b):
    return np.arctan2(np.sum(axis*np.cross(a, b), axis=-1), np.sum(a*b, axis=-1))


def frame_of(axis, side):
    return np.stack((axis, side, np.cross(axis, side)), axis=-1)


class Limb:
    """One reference limb per frame. Solving turns it rigidly onto a target, then opens or closes its hinge."""

    def __init__(self, parent, origin, upper, lower, o_mid, o_end, hint, hang, hinge, cap):
        self.parent, self.origin, self.hint, self.cap = parent, origin, hint, cap
        self.top = parent @ upper
        self.mid = self.top @ lower
        self.a, self.b = apply(self.top, o_mid), apply(self.mid, o_end)
        self.l1, self.l2 = np.linalg.norm(o_mid), np.linalg.norm(o_end)
        self.full = self.l1+self.l2
        self.low = np.sqrt(self.l1**2+self.l2**2-2*self.l1*self.l2*np.cos(np.radians(28.)))
        self.hang, self.end = hang, origin+self.a+self.b
        self.axis = _unit(self.a+self.b, _unit(self.a, HANG))
        # A straight limb still knows its hinge. The small constant keeps the plane continuous.
        bend = self.across(self.a, self.axis)+.02*self.across(apply(self.top, hinge), self.axis)
        self.bend = _unit(bend, self.natural(self.axis))
        self.swivel = signed(self.axis, self.natural(self.axis), self.bend)

    @staticmethod
    def across(v, axis):
        return v-axis*np.sum(v*axis, axis=-1, keepdims=True)

    def natural(self, axis):
        """Elbows point down, out and back, knees forward. The carried part covers a parallel hint."""
        carried = apply(_swing(self.hang, axis), _unit(self.across(self.hint, self.hang), self.hint))
        direction = self.across(self.hint, axis)+.35*carried
        return _unit(direction, carried)

    def solve(self, target, swivel, share):
        delta = target-self.origin
        distance = np.linalg.norm(delta, axis=1)
        axis = _unit(delta, self.axis)
        bend = apply(matrix(axis*swivel[:, None]), self.natural(axis))
        d = reach(distance, self.full, self.low, *self.cap, share)[:, None]
        x = (self.l1**2-self.l2**2+d*d)/(2*d)
        upper = axis*x+bend*np.sqrt(np.maximum(0., self.l1**2-x*x))
        lower = axis*d-upper
        rigid = frame_of(axis, bend) @ inv(frame_of(self.axis, self.bend))
        top = _swing(apply(rigid, self.a), upper) @ rigid @ self.top
        mid = _swing(apply(rigid, self.b), lower) @ rigid @ self.mid
        return top, mid, self.origin+axis*d, np.abs(distance-d[:, 0])


def chain(rotation, origin, local, joints, rest):
    """World rotation and position of consecutive joints below a known parent."""
    for j in joints:
        origin = origin+apply(rotation, rest[j])
        rotation = rotation @ local[:, j]
    return rotation, origin


def foot_height(rotation, pitch):
    """Ankle height above the lowest sole point. A raised heel pivots on the ball and leaves the toes flat."""
    return -apply(rotation[:, None], SOLE)[..., 1].min(axis=1)


class State:
    """What one key asks of an effector, as a function of time."""

    def __init__(self, point=None, rotation=None, swivel=None, palm=None, fixed="", free=False):
        self.point, self.rotation, self.swivel = point, rotation, swivel
        self.palm, self.fixed, self.free = palm, fixed, free


# ---------------------------------------------------------------- solver

class Solver:
    def __init__(self, args, base, n, sourced):
        self.args, self.n, self.sourced, self.based = args, n, sourced, base is not None
        self.sk, self.t = skeleton(77), np.arange(n, dtype=float)
        rest = self.sk.neutral_joints.numpy().astype(float)
        parents = self.sk.joint_parents.tolist()
        self.rest = np.array([rest[j]-rest[p] if p >= 0 else rest[j] for j, p in enumerate(parents)])
        self.ground = args.get("groundMetres", 0.)
        self.objects = object_tracks(args.get("objects", ()), n)
        self.flights = [(f["startFrame"], f["endFrame"]) for f in args.get("ballistic", ())]
        self.holds = [dict(joint=c["joint"], object=c.get("object", "world"), startFrame=c["startFrame"],
                           endFrame=c["endFrame"], toleranceMetres=c.get("toleranceMetres", PIN), declared="contact")
                      for c in args.get("contacts", ())]
        self.clamps = {}
        self.presets = {}
        for i, row in enumerate(args["poses"]):
            pose = row.get("pose")
            if pose is None and i == 0 and not self.based:
                pose = dict(preset="stand")
            if pose and "preset" in pose:
                self.presets[i] = preset(pose["preset"])
        if self.based:
            self.r, self.p = base[0][:n].astype(float).copy(), base[1][:n].astype(float).copy()
        else:
            start = preset("stand")
            self.r = np.tile(start["joints"], (n, 1, 1, 1))
            self.p = np.tile([0., start["height"]+self.ground, 0.], (n, 1))
        self.base_r, self.base_p = self.r.copy(), self.p.copy()
        offsets = {row["part"]: row["frames"] for row in args.get("offsets", ())}
        self.delay = {part: self.late(part, count) for part, count in offsets.items()}

    def late(self, part, count):
        """Delayed sample times that meet the original timing at contacts, hand targets and both ends."""
        fixed = [0, self.n-1]
        if part.endswith("arm"):
            side = part.split("-")[0]
            fixed.extend(row["frame"] for row in self.args["poses"] if "position" in row.get(side+"Hand", {}))
            for row in (*self.holds, *implied(self.args)):
                if row["joint"] == side+"-hand":
                    fixed.extend(range(row["startFrame"], row["endFrame"]))
        gap = np.abs(self.t[:, None]-np.array(fixed, float)).min(axis=1)
        return self.t-count*ease(gap/(3.*count))

    def scalar(self, pick, base, *, spin=False, cap=1.5, slopes=None, part=None):
        """Additive change of one number (or vector) over the base. None means the key leaves it alone."""
        keys, last = Keys(), np.zeros_like(np.atleast_1d(base[0]))
        for i, row in enumerate(self.args["poses"]):
            value = pick(i, row)
            if value is None:
                continue
            change = np.atleast_1d(np.asarray(value, float))-base[row["frame"]]
            if spin:
                change -= 360.*np.round((change-last)/360.)
            last = change
            keys[row["frame"]] = change, row.get("ease", "smooth")
        if not keys:
            return np.zeros_like(base)
        for frame in slopes or ():
            if frame not in keys:
                keys[frame] = self.sample(keys, last, frame), "smooth"
        frames, values, modes = keys.rows(self.args, self.n, np.zeros_like(last) if self.based else None)
        values = np.array(values)
        steps = np.diff(values, axis=0)
        i, moved = follow(frames, steps, modes, self.delay.get(part, self.t), slopes)
        track = values[i]+moved
        if self.args.get("layers", {}).get("settle") and len(steps):
            track += settle(frames, steps, self.n, cap=cap)
        return track

    def sample(self, keys, rest, frame):
        frames, values, modes = keys.rows(self.args, self.n, np.zeros_like(rest) if self.based else None)
        values = np.array(values)
        i, moved = follow(frames, np.diff(values, axis=0), modes, np.array([float(frame)]))
        return (values[i]+moved)[0]

    # ---- pelvis and torso

    def pelvis(self):
        angles = Rotation.from_matrix(self.base_r[:, 0]).as_euler("YXZ", degrees=True)*[1., 1., -1.]
        angles[:, 0] = np.degrees(np.unwrap(np.radians(angles[:, 0])))

        def place(axis):
            """A pelvis that keeps its support stays where the previous pose left it. The first pose is complete."""
            def pick(i, row):
                if "position" in row.get("pelvis", {}):
                    return row["pelvis"]["position"][axis]
                if axis == 1 and i in self.presets:
                    return self.presets[i]["height"]+self.ground
                if axis == 1 and self.whole(i):
                    return self.sourced[i][1][1]
                if i == 0:
                    return None if self.based else self.base_p[0, axis]
                return pick(i-1, self.args["poses"][i-1]) if "pelvis" in shared(self.args["poses"], i-1) else None
            return pick

        def tilt(name, column):
            def pick(i, row):
                if name+"Degrees" in row.get("pelvis", {}):
                    return row["pelvis"][name+"Degrees"]
                if i in self.presets:
                    return self.presets[i].get(name, None if i or self.based else 0.)
                if self.whole(i):
                    return (Rotation.from_matrix(self.sourced[i][0][0]).as_euler("YXZ", degrees=True)
                            * [1., 1., -1.])[column]
                return None if i or self.based else 0.
            return pick

        def track(slopes=(None, None, None)):
            return np.concatenate([self.scalar(pick, self.base_p[:, [axis]], cap=.006, slopes=slopes[axis])
                                   for axis, pick in enumerate(map(place, range(3)))], axis=1)
        change = track()
        if self.flights and not self.based:
            # Arrive at the take-off with the launch speed, and leave the landing with the impact speed.
            p, slopes = self.base_p+change, ({}, {}, {})
            for a, b in self.flights:
                speed = (p[b]-p[a])/(b-a)
                launch = GRAVITY*(b-a)/2/FPS**2
                for axis in range(3):
                    slopes[axis][a] = slopes[axis][b] = speed[axis], speed[axis]
                slopes[1][a], slopes[1][b] = (speed[1]+launch,)*2, (speed[1]-launch,)*2
            change = track(slopes)
        self.p = self.base_p+change
        self.arc = np.zeros(self.n)
        for a, b in self.flights:
            x = np.arange(b-a+1)[:, None]
            straight = self.p[a]+(self.p[b]-self.p[a])*x/(b-a)
            self.arc[a:b+1] = GRAVITY/2*(x*(b-a-x))[:, 0]/FPS**2
            self.p[a:b+1] = straight
            self.p[a:b+1, 1] += self.arc[a:b+1]
        turns = [self.scalar(tilt("yaw", 0), angles[:, [0]], spin=True),
                 self.scalar(tilt("pitch", 1), angles[:, [1]]), self.scalar(tilt("roll", 2), angles[:, [2]])]
        edited = np.abs(np.concatenate(turns, axis=1)).max(axis=1) > 1e-9
        goal = angles+np.concatenate(turns, axis=1)
        self.r[edited, 0] = body(*goal[edited].T)
        self.yaw = goal[:, 0]
        self.moved = edited | (np.abs(change).max(axis=1) > 1e-9)
        self.tilted = [turns[1][:, 0], turns[2][:, 0]]

    def whole(self, i):
        return i in self.sourced and self.args["poses"][i]["pose"].get("bodyPart", "fullbody") == "fullbody"

    def covers(self, i, joint):
        """Does the pose of this key decide this joint?"""
        if i in self.presets:
            return True
        return i in self.sourced and joint in edited_indices(
            self.sk, self.args["poses"][i]["pose"].get("bodyPart", "fullbody"))

    def joints(self):
        """Joint angles from presets, approved frames and finger shapes, as rotations on top of the base."""
        groups = {}
        for j in range(1, 77):
            keys = []
            for i, row in enumerate(self.args["poses"]):
                value = None
                if self.covers(i, j):
                    value = (self.presets[i]["joints"] if i in self.presets else self.sourced[i][0])[j]
                for side, spec in SIDES.items():
                    shape = row.get(side+"Hand", {}).get("fingers")
                    if shape and j in spec["fingers"]:
                        value = finger_pose(side, shape)[j-spec["fingers"][0]]
                if value is not None:
                    keys.append((i, value))
            if keys:
                groups.setdefault(tuple(i for i, _ in keys), []).append((j, [v for _, v in keys]))
        part = {**{j: "spine" for j in (1, 2, 3)}, **{j: "head" for j in range(4, 11)},
                **{j: "left-arm" for j in SIDES["left"]["hand"]}, **{j: "right-arm" for j in SIDES["right"]["hand"]}}
        for poses, rows in groups.items():
            for name in dict.fromkeys(part.get(j) for j, _ in rows):
                ids = [j for j, _ in rows if part.get(j) == name]
                values = np.array([v for j, v in rows if part.get(j) == name])
                keys = Keys()
                for k, i in enumerate(poses):
                    row = self.args["poses"][i]
                    keys[row["frame"]] = inv(self.base_r[row["frame"], ids]) @ values[:, k], row.get("ease", "smooth")
                rest = np.tile(np.eye(3), (len(ids), 1, 1))
                frames, values, modes = keys.rows(self.args, self.n, rest if self.based else None)
                values = np.array(values)
                steps = vector(inv(values[:-1]) @ values[1:]).reshape(len(frames)-1, 3*len(ids))
                i, moved = follow(frames, steps, modes, self.delay.get(name, self.t))
                if self.args.get("layers", {}).get("settle") and len(steps):
                    moved = moved+settle(frames, steps, self.n, cap=.03)
                change = values[i] @ matrix(moved.reshape(self.n, len(ids), 3))
                active = np.abs(change-np.eye(3)).max(axis=(1, 2, 3)) > 1e-9
                for c, j in enumerate(ids):
                    self.r[active, j] = self.base_r[active, j] @ change[active, c]

    def spread(self, weights, rotation, active):
        """Share one rotation over consecutive joints, about the same axis."""
        turn_vector = vector(rotation[active])
        for j, weight in weights.items():
            self.r[active, j] = matrix(turn_vector*weight) @ self.r[active, j]

    def torso(self):
        def pick(name):
            def value(i, row):
                if name+"Degrees" in row.get("spine", {}):
                    return row["spine"][name+"Degrees"]
                return 0. if self.covers(i, 2) else None
            return value
        zero = np.zeros((self.n, 1))
        lean, side, twist = (self.scalar(pick(name), zero, part="spine")[:, 0] for name in ("lean", "side", "twist"))
        breath = self.breath()
        active = np.abs(np.stack((lean, side, twist, breath))).max(axis=0) > 1e-9
        if active.any():
            self.spread(SPINE, body(twist, lean-breath, side), active)
        self.chest = chain(self.r[:, 0], self.p, self.r, (1, 2, 3), self.rest)
        self.heading = body(self.yaw)
        self.head(lean, side, breath)

    def breath(self):
        """Faster in than out, quiet while the body travels, and only inside the edited range."""
        spec = self.args.get("layers", {}).get("breath")
        if spec is None:
            return np.zeros(self.n)
        period = spec.get("periodSeconds", 4.)*FPS
        phase, cycle = self.t/period % 1., np.floor(self.t/period)
        wave = np.where(phase < .4, ease(phase/.4), 1.-ease((phase-.4)/.6))
        wave *= spec.get("amplitudeDegrees", 1.)*(1.+.12*np.sin(2.4*cycle+1.))
        speed = np.linalg.norm(np.gradient(self.p, axis=0), axis=1)*FPS if self.n > 1 else np.zeros(self.n)
        calm = 1.-ease(speed/.5)
        calm = np.convolve(np.pad(calm, 6, mode="edge"), np.full(13, 1/13), mode="valid")
        if self.based:
            frames = [row["frame"] for row in self.args["poses"]]
            margin = self.args["base"].get("blendFrames", 10)
            calm *= ease(np.minimum((self.t-min(frames))/margin+1., (max(frames)-self.t)/margin+1.))
        return wave*calm

    def head(self, lean, side, breath):
        """Blend every key's own answer over time, so a gaze stays on its point while the body moves."""
        rotation, origin = self.chest
        neck, eyes = chain(rotation, origin, self.r, (4, 5, 6), self.rest)
        eyes = eyes+apply(neck, EYES)
        facing = apply(inv(rotation) @ neck, [0., 0., 1.])
        looking = np.stack((np.degrees(np.arctan2(facing[:, 0], facing[:, 2])),
                            -np.degrees(np.arcsin(np.clip(facing[:, 1], -1., 1.)))), axis=1)
        keys, self.gaze = Keys(), {}
        for i, row in enumerate(self.args["poses"]):
            spec, frame = row.get("head"), row["frame"]
            if spec is None:
                if self.covers(i, 6):
                    keys[frame] = np.zeros((self.n, 3)), row.get("ease", "smooth")
                continue
            answer = np.zeros((self.n, 3))
            if "lookAt" in spec:
                ray = apply(inv(rotation), np.array(spec["lookAt"])-eyes)
                yaw = np.unwrap(np.arctan2(ray[:, 0], ray[:, 2]))
                yaw -= 2*np.pi*np.round(yaw[frame]/(2*np.pi))
                answer[:, 0] = np.clip(np.degrees(yaw)-looking[:, 0], -78., 78.)
                answer[:, 1] = np.clip(-np.degrees(np.arctan2(ray[:, 1], np.hypot(ray[:, 0], ray[:, 2])))
                                       - looking[:, 1], -55., 55.)
                self.gaze[i] = np.array(spec["lookAt"])
            else:
                answer[:] = [spec.get(k+"Degrees", 0.) for k in ("yaw", "pitch", "roll")]
            keys[frame] = answer, row.get("ease", "smooth")
        angles = np.zeros((self.n, 3))
        if any("head" in row for row in self.args["poses"]):
            angles = self.blend(keys, part="head")
        else:
            # Without head keys the neck takes back half of the tilt, as people do.
            angles[:, 1] = -.5*(lean+self.tilted[0])
            angles[:, 2] = -.5*(side+self.tilted[1])
        angles[:, 1] += .6*breath
        active = np.abs(angles).max(axis=1) > 1e-9
        self.spread(NECK, body(*angles.T), active)

    def blend(self, keys, part=None):
        frames, values, modes = keys.rows(self.args, self.n, np.zeros((self.n, 3)) if self.based else None)
        values = np.array(values)
        return self.travel(frames, values, modes, self.delay.get(part, self.t))[0]

    def travel(self, frames, values, modes, times, fixed=None):
        """Interpolate between moving answers. values[k, t] is key k evaluated at frame t.

        fixed[k] names the resting space of an answer. Between two of those that lie apart, and between
        one and the body, the path belongs to the chest: a hand does not chase a wheel across the
        street while the body is still walking towards it.
        """
        i, w, a, b = locate(frames, times)
        at = np.arange(self.n)
        here = values[i, at]
        if len(frames) == 1:
            return here, i, w
        there = values[i+1, at]
        k = np.arange(len(frames)-1)
        after, before = values[k+1, frames[:-1]], values[k, frames[1:]]
        if fixed is not None:
            rotation, origin = self.chest
            held = apply(inv(rotation[frames]), values[np.arange(len(frames)), frames]-origin[frames])
            near = np.linalg.norm(values[k+1, frames[1:]]-values[k, frames[1:]], axis=1) < .15
            for j in k:
                if near[j] and fixed[j] == fixed[j+1]:
                    continue
                span = np.flatnonzero(i == j)
                margin = min(12., .5*(frames[j+1]-frames[j]))
                if fixed[j]:
                    carried = origin[span]+apply(rotation[span], held[j])
                    here[span] = carried+(here[span]-carried)*ease(1.-(times[span]-frames[j])/margin)[:, None]
                    before[j] = origin[frames[j+1]]+rotation[frames[j+1]] @ held[j]
                if fixed[j+1]:
                    carried = origin[span]+apply(rotation[span], held[j+1])
                    there[span] = carried+(there[span]-carried)*ease(1.-(frames[j+1]-times[span])/margin)[:, None]
                    after[j] = origin[frames[j]]+rotation[frames[j]] @ held[j+1]
        start, stop = tangents(frames, after-values[k, frames[:-1]], values[k+1, frames[1:]]-before, modes)
        return here+(there-here)*w[:, None]+start[i]*a[:, None]+stop[i]*b[:, None], i, w

    # ---- effectors

    def space(self, name):
        if name == "pelvis":
            return self.r[:, 0], self.p
        return self.chest if name == "chest" else self.objects.get(name)

    def place(self, name, point):
        space = self.space(name)
        if space is None:
            return np.tile(np.asarray(point, float), (self.n, 1))
        return apply(space[0], np.asarray(point, float))+space[1]

    def local(self, name, point, frame):
        space = self.space(name)
        return point if space is None else space[0][frame].T @ (point-space[1][frame])

    def windows(self, joint):
        return sorted((c for c in self.holds if c["joint"] == joint), key=lambda row: row["startFrame"])

    def states(self, keys, joint, evaluate):
        """Turn contact windows into keys fixed to their object. Anchors come from a key inside, else the path."""
        original = Keys(keys)

        def anchored(row, at):
            point, rotation, swivel, palm = evaluate(original, at)
            row["anchor"] = self.local(row["object"], point, at)
            space = self.space(row["object"])
            if rotation is not None:
                rotation = (np.tile(rotation, (self.n, 1, 1)) if space is None
                            else space[0] @ (space[0][at].T @ rotation))
            return State(self.place(row["object"], row["anchor"]), rotation, np.full(self.n, swivel),
                         np.tile(palm, (self.n, 1)), row["object"])
        pending = []
        for row in self.windows(joint):
            inside = [f for f in sorted(original) if row["startFrame"] <= f < row["endFrame"] and not original[f][0].free]
            pending.append((row, anchored(row, inside[0] if inside else row["startFrame"])))
        # Matching support holds a part until a pose gives it a new place. That is a step, not a slide.
        last = None
        for row in implied(self.args):
            if row["joint"] != joint:
                continue
            a, b = row["startFrame"], row["endFrame"]-1
            chained = last and last[0]["endFrame"] == a+1 and last[0]["object"] == row["object"]
            row, state = last if chained else (dict(row, toleranceMetres=PIN, declared="support"), None)
            state = state or anchored(row, a)
            if b in original and (original[b][0].free or np.linalg.norm(original[b][0].point[b]-state.point[b]) > 3*PIN):
                last = None
                continue
            if chained:
                row["endFrame"] = b+1
            else:
                pending.append((row, state))
                self.holds.append(row)
            last = row, state
        for row, state in pending:
            a, b = row["startFrame"], row["endFrame"]-1
            mode = next((keys[f][1] for f in sorted(original, reverse=True) if a <= f <= b and f in keys), "smooth")
            for frame in [f for f in keys if a <= f <= b]:
                del keys[frame]
            keys[a], keys[b] = (state, "smooth"), (state, "smooth" if mode == "hold" else mode)
        return keys

    def legs(self):
        poses = self.args["poses"]
        rotation = self.r[:, 0]
        ahead = _unit(rotation[:, :, 2]*[1., 0., 1.], self.heading[:, :, 2])
        plans = {}
        for side, spec in SIDES.items():
            foot, where = chain(self.base_r[:, 0], self.base_p, self.base_r, spec["leg"], self.rest)
            sole = where.copy()
            sole[:, 1] -= foot_height(foot, 0.)
            start = self.limb_leg(side, self.base_r, self.base_r[:, 0], self.base_p, ahead)
            free = State(sole, foot, start.swivel, np.zeros((self.n, 3)), free=True)
            keys = Keys()
            for i, row in enumerate(poses):
                state, frame = self.foot_state(i, row, side, ahead), row["frame"]
                if state is not None:
                    keys[frame] = state, row.get("ease", "smooth")
            if not keys and not self.based:
                keys[0] = free, "smooth"
            plans[side] = keys, free
        for side, (keys, free) in plans.items():
            plans[side] = self.foot_contacts(side, keys, free), free
        self.step(plans)
        still = np.zeros(self.n), np.zeros(self.n)
        plans = {side: self.foot_track(keys, free) if keys else (free.point, free.rotation, free.swivel, *still)
                 for side, (keys, free) in plans.items()}
        self.drop(plans, ahead)
        for side, (point, turned, swivel, grip, pitch) in plans.items():
            hip, knee, ankle = SIDES[side]["leg"]
            active = (grip > 1e-9) | self.moved if self.based else np.ones(self.n, bool)
            if not active.any():
                continue
            limb = self.limb_leg(side, self.base_r, self.r[:, 0], self.p, ahead)
            target = point.copy()
            target[:, 1] += foot_height(turned, pitch)
            top, mid, _, short = limb.solve(target, swivel, grip if self.based else 1.)
            self.clamps[side+"-foot"] = np.where(active, short, 0.)
            self.r[active, hip] = (inv(self.r[:, 0]) @ top)[active]
            self.r[active, knee] = (inv(top) @ mid)[active]
            self.r[active, ankle] = (inv(mid) @ turned)[active]
            toe = SIDES[side]["toe"]
            bent = active & (pitch > .5)
            self.r[bent, toe] = matrix(np.radians(np.minimum(pitch, 50.))[:, None]*[-1., 0., 0.])[bent] @ self.r[bent, toe]

    def limb_leg(self, side, local, rotation, origin, ahead):
        hip, knee, ankle = SIDES[side]["leg"]
        hang = apply(rotation, HANG)
        hint = ahead+[0., .3, 0.]
        return Limb(rotation, origin+apply(rotation, self.rest[hip]), local[:, hip], local[:, knee],
                    self.rest[knee], self.rest[ankle], hint, hang, [0., 0., 1.], (.985, .9995))

    def foot_state(self, i, row, side, ahead):
        spec, frame, s = row.get(side+"Foot"), row["frame"], SIDES[side]["sign"]
        if spec is not None:
            name = spec.get("space", "world")
            point = self.place(name, spec["position"])
            yaw = spec.get("yawDegrees", self.yaw[frame]+5.*s)
            turned = body(yaw, spec.get("pitchDegrees", 0.))
            space = self.space(name)
            turned = np.tile(turned, (self.n, 1, 1)) if space is None else space[0] @ (space[0][frame].T @ turned)
            return State(point, turned, np.full(self.n, -s*np.radians(spec.get("swivelDegrees", 0.))))
        if i in self.presets:
            x, z, yaw = self.presets[i]["feet"][0 if side == "left" else 1]
            point = self.p[frame]+self.heading[frame] @ [x, 0., z]
            point[1] = self.ground
            turned = body(self.yaw[frame]+yaw)
            return State(np.tile(point, (self.n, 1)), np.tile(turned, (self.n, 1, 1)), np.zeros(self.n))
        if i in self.sourced and self.covers(i, SIDES[side]["leg"][0]):
            local, origin, _ = self.sourced[i]
            if self.whole(i):
                turned = Rotation.from_matrix(local[0]).as_euler("YXZ", degrees=True)[0]
                back = body(self.yaw[frame]-turned)
                root = back @ local[0]
            else:
                # Legs alone keep the authored pelvis and take only the joint angles.
                root, origin = self.r[frame, 0], self.p[frame]
            turned, where = chain(root[None], np.zeros((1, 3)), local[None], SIDES[side]["leg"], self.rest)
            point = where[0]+[self.p[frame, 0], origin[1], self.p[frame, 2]]
            point[1] -= foot_height(turned, 0.)[0]
            if abs(point[1]-self.ground) < .03:
                point[1] = self.ground
            limb = self.limb_leg(side, np.tile(local, (self.n, 1, 1, 1)), np.tile(root, (self.n, 1, 1)),
                                 np.zeros((self.n, 3)), np.tile(_unit(root[:, 2]*[1., 0., 1.], ahead[frame]), (self.n, 1)))
            return State(np.tile(point, (self.n, 1)), np.tile(turned[0], (self.n, 1, 1)), limb.swivel)
        return None

    def step(self, plans):
        """A step on the floor takes about half a second. Two feet that share an interval alternate."""
        rows = {side: self.steps(keys) for side, (keys, _) in plans.items()}
        for side, (keys, _) in plans.items():
            other = rows["right" if side == "left" else "left"]
            for (a, b), (size, start, way) in rows[side].items():
                pace, room = int(min(26, 12+14*size)), b-a
                begin = a+(room-pace)//2
                if (a, b) in other:
                    size2, start2, way2 = other[a, b]
                    pace = min(pace, int(.55*room))
                    lead = float((way+way2) @ (start-start2)[[0, 2]])
                    first = lead > 1e-3 or abs(lead) <= 1e-3 and (size, side == "left") > (size2, side != "left")
                    spare = max(0, room-int(1.85*pace))//2
                    begin = a+spare if first else b-spare-pace
                if a < begin:
                    keys[begin] = keys[a][0], "smooth"
                if begin+pace < b:
                    keys[begin+pace] = keys[b][0], "smooth"

    def steps(self, keys):
        """Intervals in which a foot changes place on the floor, with distance, start and direction."""
        result, order = {}, sorted(keys)
        for a, b in zip(order, order[1:]):
            if b-a < 12 or keys[a][1] != "smooth" or any(a < end and start < b for start, end in self.flights):
                continue
            p, q = keys[a][0].point[a], keys[b][0].point[b]
            size = float(np.hypot(*(q-p)[[0, 2]]))
            if size > .04 and max(abs(p[1]-self.ground), abs(q[1]-self.ground)) < .05:
                result[a, b] = size, p, (q-p)[[0, 2]]
        return result

    def foot_contacts(self, side, keys, free):
        def evaluate(rows, frame):
            point, turned, swivel, _, _ = self.foot_track(rows or Keys({0: (free, "smooth")}), free)
            return point[frame], turned[frame], swivel[frame], np.zeros(3)
        return self.states(keys, side+"-foot", evaluate)

    def foot_track(self, keys, free):
        frames, states, modes = keys.rows(self.args, self.n, free if self.based else None)
        points = np.array([s.point for s in states])
        point, i, w = self.travel(frames, points, modes, self.t)
        after = np.minimum(i+1, len(frames)-1)
        swivels = np.array([s.swivel for s in states])
        at = np.arange(self.n)
        turns = np.array([s.rotation for s in states])
        turned = turns[i, at]
        pitch = np.zeros(self.n)
        if len(frames) > 1:
            turned = turned @ matrix(vector(inv(turned) @ turns[after, at])*w[:, None])
            gap = np.angle(np.exp(1j*(swivels[after, at]-swivels[i, at])))
            swivel = swivels[i, at]+gap*w
            size = [np.hypot(*(points[k+1, g]-points[k, g])[[0, 2]]) for k, g in enumerate(frames[1:])]
            # A key in mid-air is neither a lift-off nor a landing.
            rests = [abs(points[k, f, 1]-self.ground) < .05 or k in (0, len(size)) or min(size[k-1], size[k]) < .02
                     for k, f in enumerate(frames)]
            for k in range(len(frames)-1):
                if states[k].free and states[k+1].free:
                    continue
                f, g = frames[k], frames[k+1]
                move = points[k+1, g]-points[k, g]
                flat = float(size[k])
                if flat < .02 or any(a < g and f < b for a, b in self.flights):
                    continue
                # A travelling foot clears the floor, lifts its heel first and lands on it.
                span = np.arange(f, g+1)
                x = w[span] if modes[k] == "smooth" else (span-f)/(g-f)
                x[-1] = 1. if g == frames[-1] or x[-1] == 0. else x[-1]
                lift = .3*abs(move[1])+(.02+.12*flat if rests[k] and rests[k+1] else 0.)
                point[span, 1] += min(.16, lift)*min(1., flat/.12)*np.sin(np.pi*np.clip(x, 0., 1.))**1.5
                swing = np.sin(2*np.pi*x)*min(1., flat/.5)
                pitch[span] += np.where(swing > 0, 24.*rests[k], 10.*rests[k+1])*swing
        else:
            swivel = swivels[0]
        for a, b in self.flights:
            span = np.arange(a, b+1)
            point[span, 1] += self.arc[span]
        turned = turned @ body(0., pitch)
        tilt = np.degrees(np.arcsin(np.clip(-turned[:, 1, 2], -1., 1.)))
        grip = np.array([0. if s.free else 1. for s in states])
        return point, turned, swivel, grip[i]+(grip[after]-grip[i])*w, tilt

    def drop(self, plans, ahead):
        """Lower the pelvis a little where a planted foot would otherwise pull the knee straight."""
        self.lowered = np.zeros(self.n)
        if self.based:
            return
        needed = np.zeros(self.n)
        for side, (point, turned, _, _, pitch) in plans.items():
            hip, knee, ankle = SIDES[side]["leg"]
            target = point.copy()
            target[:, 1] += foot_height(turned, pitch)
            speed = np.linalg.norm(np.gradient(point, axis=0), axis=1)*FPS
            start = self.p+apply(self.r[:, 0], self.rest[hip])
            full = .99*(np.linalg.norm(self.rest[knee])+np.linalg.norm(self.rest[ankle]))
            gap = start-target
            level = np.sqrt(np.maximum(0., full**2-gap[:, 0]**2-gap[:, 2]**2))
            needed = np.maximum(needed, np.where(speed < .1, np.clip(gap[:, 1]-level, 0., MAX_DROP), 0.))
        for a, b in self.flights:
            needed[a:b+1] = 0.
        drop = needed.copy()
        for k in range(1, 8):
            weight = ease(1.-k/8)
            drop[k:] = np.maximum(drop[k:], weight*needed[:-k])
            drop[:-k] = np.maximum(drop[:-k], weight*needed[k:])
        for a, b in self.flights:
            drop[a:b+1] = 0.
        self.p[:, 1] -= drop
        self.lowered = drop

    def arms(self):
        for side, spec in SIDES.items():
            s = spec["sign"]
            clavicle, upper, lower, hand = spec["arm"]
            reference = self.arm(side)
            held = self.hand_point(side, reference)
            keys = Keys()
            for i, row in enumerate(self.args["poses"]):
                hand_spec, frame = row.get(side+"Hand", {}), row["frame"]
                if "position" in hand_spec:
                    way = dict(down=(0, -1, 0), up=(0, 1, 0), inward=(-s, 0, 0), outward=(s, 0, 0),
                               forward=(0, 0, 1), backward=(0, 0, -1)).get(hand_spec.get("palm"), (0, 0, 0))
                    name = hand_spec.get("space", "world")
                    state = State(self.place(name, hand_spec["position"]), None,
                                  np.full(self.n, s*np.radians(hand_spec.get("swivelDegrees", 0.))),
                                  apply(self.heading, way), "" if name in ("pelvis", "chest") else name)
                elif hand_spec.get("relax") or self.covers(i, upper):
                    state = State(held, None, reference.swivel, np.zeros((self.n, 3)), free=True)
                else:
                    continue
                keys[frame] = state, row.get("ease", "smooth")
            free = State(held, None, reference.swivel, np.zeros((self.n, 3)), free=True)
            if not keys:
                keys[0] = free, "smooth"

            def evaluate(rows, frame, side=side, free=free):
                point, swivel, palm, _ = self.hand_track(side, rows, free)
                return point[frame], None, swivel[frame], palm[frame]
            keys = self.states(keys, side+"-hand", evaluate)
            if not all(state.free for state, _ in keys.values()):
                self.reach_hand(side, *self.hand_track(side, keys, free), self.windows(side+"-hand"))

    def arm(self, side):
        """The reference arm under the current chest."""
        clavicle, upper, lower, hand = SIDES[side]["arm"]
        rotation, origin = chain(*self.chest, self.r, (clavicle,), self.rest)
        hint = apply(self.chest[0], ARM_HINT*[SIDES[side]["sign"], 1., 1.])
        return Limb(rotation, origin+apply(rotation, self.rest[upper]), self.r[:, upper], self.r[:, lower],
                    self.rest[lower], self.rest[hand], hint, apply(self.chest[0], HANG), [0., 0., -1.], (.97, .9995))

    def hand_point(self, side, limb):
        return limb.end+apply(limb.mid @ self.r[:, SIDES[side]["arm"][3]], SIDES[side]["palm"])

    def hand_track(self, side, keys, free):
        frames, states, modes = self.patient(keys).rows(self.args, self.n, free if self.based else None)
        times = self.delay.get(side+"-arm", self.t)
        points = np.array([s.point for s in states])
        point, i, w = self.travel(frames, points, modes, times, [s.fixed for s in states])
        after, at = np.minimum(i+1, len(frames)-1), np.arange(self.n)
        swivels, palms = np.array([s.swivel for s in states]), np.array([s.palm for s in states])
        gap = np.angle(np.exp(1j*(swivels[after, at]-swivels[i, at])))
        grip = np.array([0. if s.free else 1. for s in states])
        if len(frames) > 1:
            # Hands swing around the shoulder: half chord, half circle.
            shoulder = self.chest[1]+apply(self.chest[0], [SIDES[side]["sign"]*.165, .232, -.004])
            a, b = points[i, at]-shoulder, points[after, at]-shoulder
            la, lb = np.linalg.norm(a, axis=1, keepdims=True), np.linalg.norm(b, axis=1, keepdims=True)
            angle = vector(_swing(a, b))
            x = w[:, None]
            arc = apply(matrix(angle*x), a/np.maximum(la, 1e-6))*(la+(lb-la)*x)
            point = point+.5*(arc-(a+(b-a)*x))
        return (point, swivels[i, at]+gap*w, palms[i, at]+(palms[after, at]-palms[i, at])*w[:, None],
                grip[i]+(grip[after]-grip[i])*w)

    def patient(self, keys):
        """A hanging hand waits and then reaches in under a second. It also comes back at that pace."""
        result, order = Keys(keys), sorted(keys)
        for a, b in zip(order, order[1:]):
            (first, mode), (last, _) = keys[a], keys[b]
            if first.free == last.free or mode != "smooth":
                continue
            at = b if first.free else a
            pace = int(14+18*min(1., float(np.linalg.norm(first.point[at]-last.point[at]))))
            if b-a > pace+3:
                result[b-pace if first.free else a+pace] = (first if first.free else last), "smooth"
        return result

    def reach_hand(self, side, point, swivel, palm, grip, windows):
        clavicle, upper, lower, hand = SIDES[side]["arm"]
        active = grip > 1e-6
        # The shoulder girdle follows a long reach.
        limb = self.arm(side)
        joint = self.chest[1]+apply(self.chest[0], self.rest[clavicle])
        way = apply(inv(self.chest[0]), point-joint)
        way[:, 1] = np.maximum(way[:, 1], -.15*np.linalg.norm(way, axis=1))
        stretch = np.linalg.norm(point-limb.origin, axis=1)/(limb.full+.07)
        rest = np.tile(self.rest[upper], (self.n, 1))
        full = vector(_swing(rest, way))
        size = np.linalg.norm(full, axis=1)
        share = np.minimum(1., np.radians(20.)*ease((stretch-.6)/.45)*grip/np.maximum(size, 1e-9))
        self.r[active, clavicle] = (matrix(full*share[:, None]) @ self.r[:, clavicle])[active]
        limb = self.arm(side)
        wrist, offset = self.r[:, hand], SIDES[side]["palm"]
        turned = limb.mid @ wrist
        for _ in range(12):
            top, mid, end, short = limb.solve(point-apply(turned, offset), swivel, grip)
            along = _unit(end-limb.origin-apply(top, self.rest[lower]), limb.axis)
            turned = mid @ wrist
            face = Limb.across(apply(turned, [0., -1., 0.]), along)
            wish = Limb.across(palm, along)
            size = np.linalg.norm(wish, axis=1)
            roll = np.clip(signed(along, _unit(face, limb.bend), _unit(wish, _unit(face, limb.bend))), -1.6, 1.6)
            roll *= ease(size/.5)
            mid = matrix(along*(roll*.5)[:, None]) @ mid
            turned = matrix(along*roll[:, None]) @ turned
            turned = self.hold_grip(turned, windows)
        self.clamps[side+"-hand"] = np.where(active, np.linalg.norm(end+apply(turned, offset)-point, axis=1), 0.)
        self.r[active, upper] = (inv(limb.parent) @ top)[active]
        self.r[active, lower] = (inv(top) @ mid)[active]
        self.r[active, hand] = (inv(mid) @ turned)[active]

    def hold_grip(self, natural, windows):
        """A hand in contact keeps its angle to the object while the wrist can still follow."""
        result = natural.copy()
        for spec in windows:
            a, b = spec["startFrame"], spec["endFrame"]-1
            space = self.space(spec["object"])
            fixed = (np.tile(natural[a], (self.n, 1, 1)) if space is None
                     else space[0] @ (space[0][a].T @ natural[a]))
            x = np.maximum(a-self.t, self.t-b)
            weight = ease(1.-np.maximum(0., x)/10.)
            turn_vector = vector(inv(result) @ fixed)
            size = np.linalg.norm(turn_vector, axis=1)
            weight *= np.minimum(1., np.radians(50.)/np.maximum(size, 1e-9))
            result = result @ matrix(turn_vector*weight[:, None])
        return result

    def run(self):
        self.pelvis()
        self.joints()
        self.heading = body(self.yaw)
        # Feet only need the pelvis. They may lower it, so the chest and arms come later.
        self.legs_before_chest()
        self.torso()
        self.arms()
        return self.r, self.p

    def legs_before_chest(self):
        self.chest = chain(self.r[:, 0], self.p, self.r, (1, 2, 3), self.rest)
        self.legs()


def solve(args, base, n, sourced):
    solver = Solver(args, base, n, sourced)
    r, p = solver.run()
    contacts = [dict(c, anchor=np.asarray(c["anchor"]).round(9).tolist()) for c in solver.holds]
    return r, p, dict(contacts=contacts, clamps=solver.clamps, lowered=solver.lowered, gaze=solver.gaze,
                      path=p.copy())


# ---------------------------------------------------------------- evidence

def points(data, sk, joint):
    """Palm centre, or the sole under the ankle, read back from the delivered rotations."""
    side, limb = joint.split("-")
    ids = SIDES[side]["arm"] if limb == "hand" else SIDES[side]["leg"]
    end = ids[-1]
    xyz, turned = data["posed_joints"], data["global_rot_mats"]
    if limb == "hand":
        return xyz[:, end]+apply(turned[:, end], SIDES[side]["palm"])
    toe = SIDES[side]["toe"]
    low = np.concatenate((apply(turned[:, end][:, None], SOLE)[..., 1]+xyz[:, end, 1][:, None],
                          (apply(turned[:, toe], TOE)+xyz[:, toe])[:, 1:2]), axis=1)
    result = xyz[:, end].copy()
    result[:, 1] = low[:, :2].min(axis=1)
    return result


def replay(data, sk):
    return pose_tracks(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), sk, FPS)


def measure(args, data, sk, contacts, tracks=None):
    """Errors of every authored target and contact, on the saved motion."""
    tracks = tracks or replay(data, sk)
    n = len(tracks["root_positions"])
    objects = object_tracks(args.get("objects", ()), n)
    objects["pelvis"] = tracks["global_rot_mats"][:, 0], tracks["root_positions"]
    objects["chest"] = tracks["global_rot_mats"][:, 3], tracks["posed_joints"][:, 3]

    def world(name, point, span):
        point = np.asarray(point, float)
        if name not in objects:
            return np.tile(point, (len(span), 1))
        r, p = objects[name]
        return apply(r[span], point)+p[span]
    track = {joint: points(tracks, sk, joint) for joint in LIMBS.values()}
    rows = []
    for row in args["poses"]:
        for key, joint in LIMBS.items():
            if "position" not in row.get(key, {}):
                continue
            frame = row["frame"]
            goal = world(row[key].get("space", "world"), row[key]["position"], [frame])[0]
            error = float(np.linalg.norm(track[joint][frame]-goal))
            rows.append(dict(frame=frame, joint=joint, errorMetres=round(error, 6), toleranceMetres=TARGET,
                             passed=error <= TARGET))
    pinned = []
    for row in contacts:
        span = np.arange(row["startFrame"], row["endFrame"])
        drift = np.linalg.norm(track[row["joint"]][span]-world(row["object"], row["anchor"], span), axis=1)
        pinned.append(dict({k: row[k] for k in ("joint", "object", "startFrame", "endFrame", "declared", "anchor",
                                                "toleranceMetres")},
                           maxDriftMetres=round(float(drift.max()), 6), driftFrame=int(span[drift.argmax()]),
                           passed=bool(drift.max() <= row["toleranceMetres"])))
    return rows, pinned


def contact_labels(args, values, sk, contacts):
    """Measured support, plus feet pinned to something that stands still even above the floor."""
    labels = values["foot_contacts"].copy()
    tracks = replay(values, sk)
    speed = np.linalg.norm(np.gradient(tracks["posed_joints"], axis=0), axis=-1)*FPS
    objects = object_tracks(args.get("objects", ()), len(speed))
    if args.get("groundMetres"):
        labels = contact_mask(tracks["posed_joints"], sk, FPS, args["groundMetres"])
    half = labels.shape[1]//2
    named = [dict(joint=part, object=place, startFrame=row["frame"], endFrame=row["frame"]+1)
             for row in args["poses"] for part, place in supports(row).items()]
    for row in (*contacts, *named):
        if not row["joint"].endswith("foot"):
            continue
        left = row["joint"].startswith("left")
        span = np.zeros(len(speed), bool)
        span[row["startFrame"]:row["endFrame"]] = True
        if row["object"] in objects:
            r, p = objects[row["object"]]
            moving = np.abs(np.gradient(p, axis=0)).max(axis=1)+np.abs(np.gradient(r, axis=0)).max(axis=(1, 2))
            span &= moving < 1e-5
        ids = list(sk.left_foot_joint_idx if left else sk.right_foot_joint_idx)[:half]
        for c, j in enumerate(ids):
            labels[span & (speed[:, j] < .15), c if left else half+c] = True
    return labels


def ranges(values, limit):
    edges = np.flatnonzero(np.diff(np.r_[False, values > limit, False])).reshape(-1, 2)
    return [(int(a), int(b), int(a+values[a:b].argmax())) for a, b in edges]


def report(args, values, sk, trace):
    """Compact numbers, one-line warnings and the frames worth looking at."""
    tracks = replay(values, sk)
    targets, contacts = measure(args, values, sk, trace["contacts"], tracks)
    ground, names = args.get("groundMetres", 0.), {v: k for k, v in LIMBS.items()}
    n = len(tracks["root_positions"])
    warnings, look, clamped = [], [row["frame"] for row in args["poses"]], []
    for joint, short in trace["clamps"].items():
        for a, b, peak in ranges(short, .005):
            clamped.append(dict(joint=joint, startFrame=a, endFrame=b, maxShortfallMetres=round(float(short[peak]), 4),
                                peakFrame=peak))
            look.append(peak)
            if short[peak] > TARGET:
                warnings.append((-short[peak], f"{names[joint]} is {short[peak]:.2f} m out of reach at frame {peak} "
                                 f"(frames {a} to {b-1}). Move the pelvis or the target."))

    def stretched(joint, frame):
        return any(c["joint"] == joint and c["startFrame"] <= frame < c["endFrame"] and
                   c["maxShortfallMetres"] > TARGET for c in clamped)
    for row in targets:
        if not row["passed"] and not stretched(row["joint"], row["frame"]):
            warnings.append((-1., f"{names[row['joint']]} at frame {row['frame']} misses its position by "
                             f"{row['errorMetres']:.2f} m. A contact window may hold it somewhere else."))
    for row in contacts:
        look.extend((row["startFrame"], row["endFrame"]-1))
        if not row["passed"] and not stretched(row["joint"], row["driftFrame"]):
            warnings.append((-1., f"{row['joint']} drifts {row['maxDriftMetres']:.3f} m at frame {row['driftFrame']} "
                             f"while it should stay on {row['object']}."))
    for i in range(len(args["poses"])-1):
        if "pelvis" in shared(args["poses"], i):
            a, b = args["poses"][i]["frame"], args["poses"][i+1]["frame"]
            slide = float(np.linalg.norm(tracks["root_positions"][b]-tracks["root_positions"][a]))
            if slide > .1:
                warnings.append((-.2, f"The pelvis slides {slide:.2f} m on its support between frames {a} and {b}. "
                                 "Repeat the position if the person should sit still."))
    lowered = trace["lowered"]
    if lowered.max(initial=0.) > .01:
        peak = int(lowered.argmax())
        warnings.append((-.01, f"The pelvis was lowered {lowered[peak]:.2f} m at frame {peak} to keep the planted "
                         "feet in reach. Shorten the step or lower the pelvis key."))
    feet = {side: points(tracks, sk, side+"-foot") for side in SIDES}
    low = np.minimum(feet["left"][:, 1], feet["right"][:, 1])-ground
    if low.min() < -.01:
        warnings.append((-.5, f"A foot is {-low.min():.2f} m below the floor at frame {int(low.argmin())}. "
                         "Raise its position or set groundMetres."))
    for side, foot in feet.items():
        frames = [row["frame"] for i, row in enumerate(args["poses"])
                  if "position" in row.get(side+"Foot", {}) or "pose" in row or i == 0 and "base" not in args]
        for a, b in zip(frames, frames[1:]):
            size = float(np.hypot(*(foot[b]-foot[a])[[0, 2]]))
            if size > .95 and not any(f["startFrame"] < b and a < f["endFrame"] for f in args.get("ballistic", ())):
                warnings.append((-.3, f"The {side} foot travels {size:.2f} m in one step between frames {a} and {b}. "
                                 "Add poses with shorter steps."))
    for i, point in trace["gaze"].items():
        frame = args["poses"][i]["frame"]
        turned = tracks["global_rot_mats"][frame, 6]
        ray = point-tracks["posed_joints"][frame, 6]-turned @ EYES
        error = float(np.degrees(np.arccos(np.clip(turned[:, 2] @ ray/max(np.linalg.norm(ray), 1e-9), -1., 1.))))
        if error > 12.:
            warnings.append((-.1, f"The head stops {error:.0f} degrees short of lookAt at frame {frame}. "
                             "Turn the pelvis or the spine too."))
    flights = []
    for row in args.get("ballistic", ()):
        a, b = row["startFrame"], row["endFrame"]
        path = trace["path"][a:b+1, 1]
        rise = float(path.max()-path[0])
        flights.append(dict(startFrame=a, endFrame=b, riseMetres=round(rise, 4),
                            launchSpeedMetresPerSecond=round(float((path[-1]-path[0])/(b-a)*FPS+GRAVITY*(b-a)/2/FPS), 4)))
        if rise > .6:
            warnings.append((-.2, f"The flight {a} to {b} rises {rise:.2f} m. People reach about 0.3 to 0.5 m. "
                             "Shorten the window."))
    warnings.sort(key=lambda row: row[0])
    look.extend(row["frame"] for row in targets if not row["passed"])
    frames = sorted({int(f) for f in look if 0 <= f < n})
    if len(frames) > 16:
        frames = [frames[round(i*(len(frames)-1)/15)] for i in range(16)]
    named = [{k: row[k] for k in ("frame", "name", "support") if k in row} for row in args["poses"]]
    return dict(schema=SCHEMA_ID, poses=named, passed=all(row["passed"] for row in (*targets, *contacts)),
                warnings=[text for _, text in warnings[:10]], targets=targets, contacts=contacts, reach=clamped[:24],
                ballistic=flights, pelvisLoweredMetres=round(float(lowered.max(initial=0.)), 4),
                minFootHeightMetres=round(float(low.min()), 4), reviewFrames=frames)
