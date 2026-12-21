"""Key poses to a SOMA 77 clip: monotone curves, two-bone IK, contacts. Y up, +Z forward, +X left, metres."""
from copy import copy
from functools import lru_cache
import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from compose import FPS, load_clip, promote, skeleton
from engine import arrays
from motion_edit import _swing, _unit, edited_indices, pronate, roll, wound
import motion_readback
import motion_surface
from motion_keys import DIGITS, LIMBS, PIN, SCHEMA_ID, TARGET, implied, shared, sound, supports
from motion_quality import contact_mask, pose_tracks
from motion_steps import EASY, HEEL, STRIDE, TOE_AHEAD, TOE_UP, rolled
from plugin import source

GRAVITY = 9.81
ANKLE = .071                                  # ankle height of a flat foot on Kimodo ground
SOLE = np.array([[0., -ANKLE, -.055], [0., -ANKLE, .132]])              # heel and ball below a level ankle
TOE = np.array([0., -.020, .066])                                       # toe tip from the toe joint
SIDES = dict(left=dict(sign=1., arm=(11, 12, 13, 14), leg=(67, 68, 69), toe=70, hand=range(11, 39),
                       fingers=range(15, 39), palm=np.array([.085, -.02, 0.])),
             right=dict(sign=-1., arm=(39, 40, 41, 42), leg=(72, 73, 74), toe=75, hand=range(39, 67),
                        fingers=range(43, 67), palm=np.array([-.085, -.02, 0.])))
SPINE, NECK = {1: .3, 2: .35, 3: .35}, {4: .25, 5: .25, 6: .5}
# Degrees of a closed finger at knuckle, middle and end joint, of one bent all the way back per unit, and to the side.
CURL, CURL_BACK = np.array([80., 100., 50.]), np.array([80., 15., 30.])
# The base of the thumb on its way from stretched away over the tip of the index to across the fist, as rotation vectors.
# Fitted to the skin of the reference hand: thumb and index meet at 0.6, and no finger gets into another on the way.
THUMB_OUT, THUMB_OVER = np.array([.622, -.575, .360]), np.array([.127, -.049, -.496])
THUMB_MEET, THUMB_HINGE, THUMB_CURL = np.array([2.071, -.818, -2.080]), np.array([0., .975, .222]), np.array([21., 51.])
FAN = dict(index=18., middle=3., ring=-12., pinky=-27., thumb=30.)
EYES = np.array([0., .055, .076])


def _square(way, bend):
    way = np.array(way)/np.linalg.norm(way)
    bend = bend-way*(way @ bend)
    return way, bend/np.linalg.norm(bend)


# A limb direction and where its elbow or knee points then. Every other direction follows by the shortest swing.
# Any such field has a pole. These lie behind the shoulder blade and above the hip, where no limb goes.
ARM_BEND, LEG_BEND = _square([.2, -.15, 1.], [.577, -.783, -.233]), _square([0., -.93, .36], [0., .36, .93])
STEP, MAX_DROP, SEAM = .04, .08, 60.
SURFACE = 12                                  # rounds in which a hand finds its place on the skin
# Limits that ask for a second look: degrees of a joint per frame, pelvis metres per second on the ground and at
# all, degrees between the pelvis and a planted foot, degrees a palm may face away, height that still is the floor.
SNAP, RUN, SPRINT, TWIST, PALM, FLOOR = 45., 3., 10., 75., 60., .05
NECK_YAW, NECK_PITCH, WRIST = 78., 55., 15.
# Degrees that a forearm turns about itself, and how far an elbow may then seem to bend sideways.
PRONE, ASIDE = 85., 6.
ROLL = 1.6                                    # radians that forearm and hand turn together to bring a palm round
# Degrees that a foot turns about its shin before the knee goes along, that a bent knee turns about the shin, and the farthest that
# the solver swings a knee by itself.
SPLAY, SCREW, OUT = 35., 15., 40.
# A held foot turns from here on. A support that moves less than this is rather a slip of the author than a step.
TURNED, SHUFFLE = 3., .12
THUMB = np.array([0., 0., 1.])                 # the thumb side of either hand: where a blade leaves the fist
# Degrees that a handle lies diagonally in the fist, its tip towards the fingers. A sword that points on along the arm does so.
LEAN = -10., 50.
GRIP, AIM = 30., 20.                          # degrees that a handle may lie askew in the fist, and that an aimed fist may miss
ASTRAY = 45.                                  # beyond this the thing points somewhere else, and the pose is not met
AT_EASE = 15.                                 # what an ankle does without any help
HIP = 55.                                     # degrees that a thigh turns about itself on film, the most that a knee may ask of it
AROUND, AWAY = .14, 8                         # metres that a foot in the air goes around the other leg, frames to get there
GIVE = .003                                   # metres that such a change may cost in reach or in an obstacle
SEEN = .01                                     # metres of one leg in the other that nobody sees
KNEE = .05                                     # radius of a knee
FOOT = .3                                     # metres beyond the ankle in which a leg can touch anything, with room to spare
PARTED = {}                                   # the legs of the last request, kept apart
BODY = [j for j in range(77) if not any(j in SIDES[side]["fingers"] for side in SIDES)]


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


def attitude(rotations):
    """Yaw, pitch and roll for body(). Pitch beyond 90 reads as a heading, a roll and a pitch that all jump half around, so
    a body on its way over the head keeps counting. Upright bodies always read the plain way."""
    plain = Rotation.from_matrix(rotations).as_euler("YXZ", degrees=True)*[1., 1., -1.]
    away = np.abs((np.diff(plain, axis=0)+180.) % 360.-180.) > 90.
    low, flip = np.flatnonzero(rotations[:, 1, 1] < .5), away[:, 0] & away[:, 2]
    other = np.zeros(len(plain), bool)
    for span in np.split(low, np.flatnonzero(np.diff(low) > 1)+1) if len(low) and (flip.any() or len(low) == len(plain)) else ():
        a, b = span[0], span[-1]
        if len(span) == len(plain):
            # Never upright, so nothing to count from but the upright body itself.
            other[:] = (np.cumsum(np.r_[False, flip]) % 2 == 1) ^ turns_over(plain[0])
            break
        # Counted from the upright frame before, or back from the one after.
        turned = np.cumsum(np.r_[a > 0 and flip[a-1], flip[a:b]]) % 2 == 1
        other[span] = turned ^ (turned[-1] ^ flip[b]) if not a and b+1 < len(plain) else turned
    if not other.any():
        return plain, other
    plain[other] = over(plain[other])
    plain = np.degrees(np.unwrap(np.radians(plain), axis=0))
    # A whole turn of heading or roll in front of the first frame says nothing.
    return plain-360.*np.round(plain[0]/360.)*[1., 0., 1.], other


def over(angles):
    """The other yaw, pitch and roll of the same rotation."""
    return np.stack((angles[..., 0]+180., 180.-angles[..., 1], angles[..., 2]-180.), axis=-1)


def turns_over(angles, near=(0., 0.)):
    """Is the other reading of this rotation nearer to a pitch and roll? If both are as near, the one that rolls less to the
    side: a body goes over its head rather than around its side."""
    plain, other = (np.abs((v[1:]-np.asarray(near, float)+180.) % 360.-180.) @ [1., 1.001] for v in (np.asarray(angles), over(np.asarray(angles))))
    return bool(other < plain-1e-6)


def along(lean, turned):
    """From where the sole of a foot is taken in the world to where it is for a body that leans like this."""
    up = np.zeros((len(lean), 3))
    up[:, 1] = foot_height(inv(lean) @ turned, 0.)
    offset = apply(lean, up)
    offset[:, 1] -= foot_height(turned, 0.)
    return offset


def nod(tilt):
    """The tilt that a neck without keys answers. Nobody holds the head up against a body that is upside down."""
    near = tilt-360.*np.round(tilt/360.)
    far = np.sign(near)*100.*(1.-ease((np.abs(near)-100.)/80.))
    return np.where(np.abs(tilt) <= 100., tilt, np.where(np.abs(near) <= 100., near, far))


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

    def rows(self, args, n, rest=None, after=None):
        """rest is the value that means no change. Only a base layer returns to it, after the edit to `after`."""
        rows = dict(self)
        stamps = [row["frame"] for row in args["poses"]]
        for frame, (value, mode) in self.items():
            if mode == "hold":
                rows[frame] = value, "smooth"
                later = [f for f in stamps if f > frame]
                until = frame+int(.6*(later[0]-frame)) if later else frame
                # Nothing waits on the ground beyond the take-off.
                until = min([until]+[f["startFrame"] for f in args.get("ballistic", ())
                                     if frame <= f["startFrame"] < until])
                if until > frame:
                    rows.setdefault(until, (value, "smooth"))
        if rest is not None and rows:
            margin = args["base"].get("blendFrames", 10)
            first, last = min(rows), max(rows)
            # Without room for the whole fade the edit holds up to the end of the clip instead of snapping back.
            if first >= margin:
                rows[first-margin] = rest, "smooth"
            if last+margin < n:
                rows[last+margin] = (rest if after is None else after), "smooth"
        order = sorted(rows)
        return np.array(order), [rows[f][0] for f in order], [rows[f][1] for f in order]


def winding(step):
    """Degrees to turn between two authored headings. Larger differences than 180 turn as written.
    Only a pair that meets across the seam, like 350 and 10 or -179 and 179, takes the short way."""
    short = step-360.*np.round(step/360.)
    return short if abs(step) < 360. and abs(short) <= SEAM else step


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

def read_base(args, native=None):
    if "base" not in args:
        return None, None
    spec = {k: v for k, v in args["base"].items() if k != "blendFrames"}
    r, p, meta = load_clip(spec, native=native)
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


@lru_cache(maxsize=16)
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


def finger_joints(side, spec):
    """Finger rotations of one key: a named shape, or a curl per finger and a spread on top of such a shape."""
    if isinstance(spec, str):
        return finger_pose(side, spec)
    result, names = finger_pose(side, spec.get("shape", "relaxed")).copy(), skeleton(77).bone_order_names
    s, mirror = SIDES[side]["sign"], np.array([1., SIDES[side]["sign"], SIDES[side]["sign"]])
    first = SIDES[side]["fingers"][0]
    for name in DIGITS:
        at = names.index(f"{side.capitalize()}Hand{name.capitalize()}1")-first
        curl = np.array(np.broadcast_to(spec.get(name, 0.), 3), float)
        if name == "thumb":
            if name in spec:
                # The base swings the thumb across the palm and turns its pad towards the fingers. The others are hinges.
                base = max(0., curl[0])
                result[at] = matrix((THUMB_OUT*(1.-base)+THUMB_OVER*base+THUMB_MEET*base*(1.-base))*mirror)
                result[at+1:at+3] = matrix(THUMB_HINGE*mirror*np.radians(THUMB_CURL*curl[1:])[:, None])
            fan, bent = FAN[name]*(spec.get("spread", 0.)-2.*min(0., curl[0])), curl[0]
        else:
            at += 1
            if name in spec:
                result[at-1] = np.eye(3)
                result[at:at+3] = [turn("z", -s*degrees) for degrees in curl*np.where(curl < 0., CURL_BACK, CURL)]
            fan, bent = FAN[name]*spec.get("spread", 0.), -s*math.degrees(vector(result[at])[2])/CURL[0]
        # A bent finger has no room to the side.
        result[at] = turn("y", -s*fan*(1.-min(1., max(0., bent)))) @ result[at]
    return result


def uses(args, side):
    """The objects that this hand is placed on or touches, each with the last frame of it."""
    return ({(row[side+"Hand"].get("space"), row["frame"]) for row in args["poses"] if side+"Hand" in row}
            | {(c.get("object"), c["endFrame"]-1) for c in args.get("contacts", ()) if c["joint"] == side+"-hand"}
            | {(place, row["frame"]) for row in args["poses"] for part, _, place in (v.partition("@") for v in row.get("support", ())) if part == side+"-hand"})


def waits(args, side, other):
    """This hand goes onto a thing that the other one, or itself, has moved by then. Gives these holds."""
    return [(hold["startFrame"], hold["endFrame"], name, frame) for name, frame in uses(args, side) for row in args.get("objects", ()) if row["name"] == name
            for hold in row.get("held", ()) if hold["joint"] == other+"-hand" and hold["startFrame"] < frame]


def home_of(row):
    """Where an object stands at 0 degrees in its first place, the frame in which its boxes are written."""
    return np.array(next((key["position"] for key in row.get("keys", ()) if "position" in key), row.get("origin", (0., 0., 0.))), float)


def named(way):
    """A direction in words, seen from a person that faces +Z."""
    k = int(np.abs(way).argmax())
    return (("left", "right"), ("up", "down"), ("forward", "backward"))[k][int(way[k] < 0)]


def palm_way(side, name):
    """Where a palm should face, seen from the pelvis heading. No name gives no wish."""
    s = SIDES[side]["sign"]
    return np.array(dict(down=(0., -1., 0.), up=(0., 1., 0.), inward=(-s, 0., 0.), outward=(s, 0., 0.),
                         forward=(0., 0., 1.), backward=(0., 0., -1.)).get(name, (0., 0., 0.)))


def wrist_bend(side, flex, aside):
    """A hand bent towards its palm and then towards its thumb, seen from the forearm. Degrees, any matching shapes."""
    s = SIDES[side]["sign"]
    angles = np.stack(np.broadcast_arrays(np.multiply(-s, aside), np.multiply(-s, flex)), axis=-1).astype(float)
    return Rotation.from_euler("YZ", angles.reshape(-1, 2), degrees=True).as_matrix().reshape(*angles.shape[:-1], 3, 3)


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


def leaning(side, degrees):
    """How a handle that lies this far askew is turned in the fist. Degrees, any shape."""
    return matrix(np.radians(np.asarray(degrees, float))[..., None]*[0., SIDES[side]["sign"], 0.])


def lean_of(hold):
    """How far what this hold carries may lean in the fist. A pistol cannot, its barrel has one angle to the grip."""
    return (hold["leanDegrees"],)*2 if hold and "leanDegrees" in hold else LEAN


def leant(side, turned, way, limits=LEAN):
    """How far a handle in this fist has to lean to point that way, and the degrees that are missing then."""
    x, _, z = turned.T @ (way/np.linalg.norm(way))
    lean = float(np.clip(np.degrees(np.arctan2(x*SIDES[side]["sign"], z)), *limits))
    return lean, float(np.degrees(np.arccos(np.clip(turned @ leaning(side, lean) @ THUMB @ way/np.linalg.norm(way), -1., 1.))))


def laid(side, turned, way, limits=LEAN):
    """How a thing that points this way lies in this fist: its lean, 1 or -1 for a tip at the thumb or at the little finger,
    and whether a fist holds it like a handle. A phone or a tray lies across the hand, and that is how it stays."""
    x, y, z = turned.T @ (way/np.linalg.norm(way))
    ways = [(float(np.degrees(np.arctan2(tip*x*SIDES[side]["sign"], tip*z))), tip) for tip in (1., -1.)]
    short, (lean, tip) = min((max(limits[0]-lean, lean-limits[1], 0.), (lean, tip)) for lean, tip in ways)
    return lean, tip, bool(np.hypot(short, np.degrees(np.arcsin(min(1., abs(y))))) <= GRIP)


def slides(rows, frames):
    """Degrees the thing leans in the fist in these frames, from rows of a frame and its degrees."""
    rows = np.array(rows, float)
    i = np.clip(np.searchsorted(rows[:, 0], frames, side="right")-1, 0, max(0, len(rows)-2))
    j = np.minimum(i+1, len(rows)-1)
    return rows[i, 1]+(rows[j, 1]-rows[i, 1])*ease((frames-rows[i, 0])/np.maximum(1., rows[j, 0]-rows[i, 0]))


def heading(way):
    """Compass heading of directions over time, carried on where they point up or down, and slow like a thing with some weight."""
    flat = np.hypot(way[:, 0], way[:, 2]) > .35
    if not flat.any():
        return np.zeros(len(way))
    yaw = np.interp(np.arange(len(way)), np.flatnonzero(flat), np.unwrap(np.arctan2(way[flat, 0], way[flat, 2])))
    return np.convolve(np.pad(yaw, 4, mode="edge"), np.full(9, 1/9), mode="valid")


def object_tracks(objects, n, carrier=None):
    """Rigid transforms per frame. A local point sits at origin + its offset while degrees is 0.

    carrier tells where a hand, the chest or the pelvis is, or None while nobody knows yet. What such a part holds stays
    where it was taken until then.
    """
    result = {}
    for row in objects:
        origin = np.asarray(row.get("origin", (0., 0., 0.)), float)
        axis = np.asarray(row.get("axis", (0., 1., 0.)), float)
        tracks = []
        for key, default in (("position", origin), ("degrees", 0.)):
            rows = [k for k in row.get("keys", ()) if key in k]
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
        turned, at = matrix(np.radians(tracks[1])*axis/np.linalg.norm(axis)), tracks[0].copy()
        held = row.get("held", ())
        for k, hold in enumerate(held):
            a, b = hold["startFrame"], min(hold["endFrame"], n)
            # The next one takes it where this one has it in that very frame.
            b += b < n and k+1 < len(held) and held[k+1]["startFrame"] == b
            by = carrier(hold["joint"]) if carrier else None
            turned[a:], at[a:] = turned[a], at[a]
            if by is None:
                break
            r, p = by
            side, limits, asked = hold["joint"][:-5], lean_of(hold), hold.get("lean") or []
            long = np.array(row["points"], float)/np.linalg.norm(row["points"]) if "points" in row else None
            if hold.get("hangs"):
                # Its weight keeps it as it stood. Only the direction of the handle across the palm turns it.
                yaw = heading(r[a:b] @ THUMB)
                if hold.get("snap"):
                    turned[a], at[a] = matrix(np.array([0., yaw[0], 0.])), p[a]
                spin, spot = matrix((yaw-yaw[0])[:, None]*[0., 1., 0.]), at[a]-p[a]
                turned[a:b], at[a:b] = spin @ turned[a], p[a:b]+spin @ spot
                turned[b:], at[b:] = turned[b-1], at[b-1]
                continue
            if hold.get("snap"):
                # The origin lies in the palm and the long side leaves the fist at the thumb.
                lean = slides(asked, a) if asked else hold.get("leanDegrees", 0.)
                turned[a], at[a] = _swing((turned[a] @ long)[None], (r[a] @ leaning(side, lean) @ THUMB)[None])[0] @ turned[a], p[a]
            own, spot = r[a].T @ turned[a], r[a].T @ (at[a]-p[a])
            lean, _, fits = laid(side, r[a], turned[a] @ long, limits) if asked else (0., 0., False)
            if fits:
                # The handle turns in the fist, about the middle of the palm, from how it was taken to where it is asked to point.
                way = [[a, lean], *([f, v] for f, v in asked if f > a)]
                shift = leaning(side, slides(way, np.arange(a, b))-lean)
                own, spot = shift @ own, apply(shift, np.broadcast_to(spot, (b-a, 3)))
            turned[a:b], at[a:b] = r[a:b] @ own, apply(r[a:b], spot)+p[a:b]
            turned[b:], at[b:] = turned[b-1], at[b-1]
        late = [k["frame"] for k in row.get("keys", ()) if held and k["frame"] >= held[-1]["endFrame"]]
        if late and late[0] < n and (carrier or not held):
            # Keys after the last hold lead it on from where it was let go, with the speed that the hand gave it.
            b, c = held[-1]["endFrame"]-1, late[0]
            t = np.arange(1, c-b+1)/(c-b)
            w = t*t*(3.-2.*t)
            gone, comes = at[b]-at[max(0, b-1)], tracks[0][min(n-1, c+1)]-tracks[0][c]
            bend = (c-b)*((t*(1.-t)**2)[:, None]*gone-(t*t*(1.-t))[:, None]*comes)
            for k, (key, track) in enumerate((("position", at), ("degrees", turned))):
                if not any(key in row_key for row_key in row["keys"] if row_key["frame"] >= c):
                    continue
                goal = tracks[0] if k == 0 else matrix(np.radians(tracks[1])*axis/np.linalg.norm(axis))
                track[b+1:c+1] = (track[b]+(goal[c]-track[b])*w[:, None]+bend if k == 0 else
                                  track[b] @ matrix(Rotation.from_matrix(track[b].T @ goal[c]).as_rotvec()*w[:, None]))
                track[c:] = goal[c:]
        result[row["name"]] = turned, at
    return result


def carried_by(tracks, sk, size=1.):
    """Where the parts that can hold a thing are in delivered tracks. size turns them into the metres of the scene."""
    def carrier(joint):
        if joint.endswith("hand"):
            return tracks["global_rot_mats"][:, SIDES[joint.split("-")[0]]["arm"][3]], points(tracks, sk, joint)*size
        return ((tracks["global_rot_mats"][:, 0], tracks["root_positions"]*size) if joint == "pelvis"
                else (tracks["global_rot_mats"][:, 3], tracks["posed_joints"][:, 3]*size))
    return carrier


def gripped(args, side, frame):
    """The long things in this hand at that frame with their holds. One that it passes on just there is still in it and comes last."""
    rows = [(row, hold) for row in args.get("objects", ()) if "points" in row for hold in row.get("held", ())
            if not hold.get("hangs") and hold["joint"] == side+"-hand" and hold["startFrame"] <= frame and (
                frame < hold["endFrame"] or frame == hold["endFrame"] and any(h["startFrame"] == frame for h in row["held"]))]
    return sorted(rows, key=lambda row: frame == row[1]["endFrame"])


def leans_at(args, side, turned, space):
    """Every hold of this hand with how far the thing has to lean in the poses that say where it points. A direction in the
    space of the thing itself says how the hand takes it."""
    rows = {}
    for pose in args["poses"]:
        spec, f = pose.get(side+"Hand", {}), pose["frame"]
        for row, hold in gripped(args, side, f) if "thumb" in spec else ():
            if spec.get("space") == row["name"]:
                continue
            base, way = space(spec.get("space", "world")), np.array(spec["thumb"], float)
            lean, _ = leant(side, turned[f], way if base is None else base[0][f] @ way, lean_of(hold))
            rows.setdefault(id(hold), (hold, []))[1].append([f, round(lean, 2)])
    return list(rows.values())


def object_report(objects, frames, carrier=None):
    rows = []
    for name, (r, p) in object_tracks(objects, frames, carrier).items():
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

    def __init__(self, parent, origin, upper, lower, o_mid, o_end, field, hinge, cap):
        self.parent, self.origin, self.cap = parent, origin, cap
        self.field, self.lead = (apply(parent, v) for v in field)
        self.top = parent @ upper
        self.mid = self.top @ lower
        self.a, self.b = apply(self.top, o_mid), apply(self.mid, o_end)
        self.l1, self.l2 = np.linalg.norm(o_mid), np.linalg.norm(o_end)
        self.full = self.l1+self.l2
        self.low = np.sqrt(self.l1**2+self.l2**2-2*self.l1*self.l2*np.cos(np.radians(28.)))
        self.end = origin+self.a+self.b
        self.axis = _unit(self.a+self.b, _unit(self.a, self.field))
        # A straight limb still knows its hinge. The small constant keeps the plane continuous.
        bend = self.across(self.a, self.axis)+.02*self.across(apply(self.top, hinge), self.axis)
        self.bend = _unit(bend, self.natural(self.axis))
        self.swivel = signed(self.axis, self.natural(self.axis), self.bend)

    def at(self, span):
        """The same limb in these frames only."""
        part = copy(self)
        for name in ("parent", "origin", "field", "lead", "top", "mid", "a", "b", "end", "axis", "bend", "swivel"):
            setattr(part, name, getattr(self, name)[span])
        return part

    @staticmethod
    def across(v, axis):
        return v-axis*np.sum(v*axis, axis=-1, keepdims=True)

    def natural(self, axis):
        """Elbows point down, out and back, knees forward. Continuous everywhere a limb can reach."""
        return apply(_swing(self.field, axis), self.lead)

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


def branches(angle, goals):
    """Whole turns to add, so that an angle comes close to its goal at these frames. It changes sides between two of them."""
    if not goals:
        return 0.
    frames = sorted(goals)
    turns = [2*np.pi*np.round((goals[f]-angle[f])/(2*np.pi)) for f in frames]
    result, t = np.full(len(angle), turns[0]), np.arange(len(angle))
    for a, b, x, y in zip(frames, frames[1:], turns, turns[1:]):
        result += (y-x)*ease((t-a)/(b-a))
    return result


def steady(angle, weight, before=None):
    """Follow an angle through a half turn instead of flipping sides. A vanishing weight starts over."""
    result = angle.copy()
    if before is not None:
        return result+2*np.pi*np.round((before-result)/(2*np.pi))
    for k in range(1, len(angle)):
        if min(weight[k-1], weight[k]) > .1:
            result[k] += 2*np.pi*np.round((result[k-1]-angle[k])/(2*np.pi))
    return result


def unwound(gap, segment):
    """The same for the angle between two keys, which starts over at every key."""
    turns = np.cumsum(np.r_[0., -np.round(np.diff(gap)/(2*np.pi))])
    return gap+2*np.pi*(turns-turns[np.searchsorted(segment, segment)])


def one_way(vectors, segment):
    """The same for a rotation vector: keep turning about one side when two directions pass opposition."""
    result = vectors.copy()
    for k in range(1, len(result)):
        size = np.linalg.norm(result[k])
        if segment[k] == segment[k-1] and size > np.pi/2 and result[k] @ result[k-1] < 0:
            result[k] *= 1.-2*np.pi/size
    return result


def angles(rotations):
    """Degrees from each frame to the next, (frames-1, ...)."""
    return np.degrees(np.linalg.norm(vector(inv(rotations[:-1]) @ rotations[1:]), axis=-1))


def legs_deep(left, right):
    """How deep one leg is in the other in every frame."""
    return np.maximum(0., motion_readback.legs_inside(left, right).max(axis=(1, 2)))


def smooth(values, mode="edge", **ends):
    """Over eleven frames, so that what is asked for in one frame does not jump."""
    return np.convolve(np.pad(values, 5, mode=mode, **ends), np.r_[1.:7., 5.:0.:-1.]/36., mode="valid")


def yielding(size, limit):
    """Share of a correction that stays within limit, and lets go where its direction becomes ambiguous."""
    return np.minimum(1., limit/np.maximum(size, 1e-9))*ease((np.pi-size)/(np.pi/3))


def chain(rotation, origin, local, joints, rest):
    """World rotation and position of consecutive joints below a known parent."""
    for j in joints:
        origin = origin+apply(rotation, rest[j])
        rotation = rotation @ local[:, j]
    return rotation, origin


def forward(local, origin, sk, rest, joints=None, known=None):
    """World rotation and position of every joint, or of these joints once more."""
    world, xyz = known or (np.empty_like(local), np.empty(local.shape[:3]))
    parents = sk.joint_parents.tolist()
    for j in range(len(parents)) if joints is None else joints:
        parent = parents[j]
        world[:, j] = local[:, j] if parent < 0 else world[:, parent] @ local[:, j]
        xyz[:, j] = origin if parent < 0 else xyz[:, parent]+apply(world[:, parent], rest[j])
    return world, xyz


def foot_height(rotation, pitch):
    """Ankle height above the lowest sole point. A raised heel pivots on the ball and leaves the toes flat."""
    return -apply(rotation[:, None], SOLE)[..., 1].min(axis=1)


class State:
    """What one key asks of an effector, as a function of time."""

    def __init__(self, point=None, rotation=None, swivel=None, palm=None, fixed="", free=False, body=False, swings=False, wrist=(0., 0.)):
        self.point, self.rotation, self.swivel, self.wrist = point, rotation, swivel, wrist
        self.palm, self.fixed, self.free, self.body, self.swings, self.tips = palm, fixed, free, body, swings, False
        self.loose = 1.                           # 0 where the request says how the knee turns, 1 where it leaves that open.


# ---------------------------------------------------------------- solver

class Solver:
    def __init__(self, args, base, n, sourced, seen=None, detours=()):
        """seen are the tracks of a delivered file. Then no limb is solved, its distance to the wish is measured."""
        self.seen, self.detours, self.confirmed, self.given, self.again = seen, list(detours), [], base, None
        if any("held" in row for row in args.get("objects", ())):
            # How things lie in the fist is noted in them. The request of the caller stays as it is.
            args = dict(args, objects=[dict(row, held=[dict(hold) for hold in row["held"]]) if "held" in row else row for row in args["objects"]])
        self.args, self.n, self.sourced, self.based = args, n, sourced, base is not None
        # The scene is in real metres, the solver works in those of the reference skeleton.
        self.size = args.get("characterScale", 1.)
        self.sk, self.t = skeleton(77), np.arange(n, dtype=float)
        rest = self.sk.neutral_joints.numpy().astype(float)
        parents = self.sk.joint_parents.tolist()
        self.rest = np.array([rest[j]-rest[p] if p >= 0 else rest[j] for j, p in enumerate(parents)])
        self.ground = args.get("groundMetres", 0.)
        self.objects = object_tracks(args.get("objects", ()), n)
        self.flights = sorted((f["startFrame"], f["endFrame"]) for f in args.get("ballistic", ()))
        self.shuffles = {}
        self.holds = [dict(joint=c["joint"], object=c.get("object", "world"), startFrame=c["startFrame"],
                           endFrame=c["endFrame"], toleranceMetres=c.get("toleranceMetres", PIN), declared="contact")
                      for c in args.get("contacts", ())]
        self.held = {row["name"] for row in args.get("objects", ()) if "held" in row}
        self.clamps, self.presets, self.gaits, self.rolls, self.surfaced, self.ways = {}, {}, args.get("gait", ()), {}, {}, {}
        self.loose = {}                           # How open the request leaves each knee, over time.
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

    def scalar(self, pick, base, *, spin=None, cap=1.5, slopes=None, part=None, gait=None):
        """Additive change of one number (or vector) over the base. None means the key leaves it alone.

        spin marks a heading. It tells whether the author wrote the angle of a key, or a clip supplied it.
        gait reads this channel from a planned journey, which decides every frame between its two poses.
        """
        keys, last, wrote = Keys(), np.zeros_like(np.atleast_1d(base[0])), None
        for i, row in enumerate(self.args["poses"]):
            value = pick(i, row)
            if value is None:
                continue
            change = np.atleast_1d(np.asarray(value, float))-base[row["frame"]]
            if spin:
                aim = last
                if wrote and spin(i):
                    aim = last+base[wrote[1]]-base[row["frame"]]+winding(value-wrote[0])
                change -= 360.*np.round((change-aim)/360.)
                wrote = (value, row["frame"]) if spin(i) else None
            last = change
            keys[row["frame"]] = change, row.get("ease", "smooth")
        for journey in self.gaits if gait else ():
            for frame, value in enumerate(gait(journey), journey["startFrame"]):
                change = np.atleast_1d(np.asarray(value, float))-base[frame]
                keys[frame] = change, keys[frame][1] if frame == journey["endFrame"] and frame in keys else "smooth"
        if not keys:
            return np.zeros_like(base)
        for frame in slopes or ():
            if frame not in keys:
                keys[frame] = self.sample(keys, last, frame), "smooth"
        # A whole turn on top of the base is the base again.
        rest, after = (np.zeros_like(last), 360.*np.round(last/360.) if spin else None) if self.based else (None, None)
        frames, values, modes = keys.rows(self.args, self.n, rest, after)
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
        angles, self.flipped = attitude(self.base_r[:, 0])
        self.tips, self.read = angles, {}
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
                    return self.lent(i)[column]
                return None if i or self.based else 0.
            return pick

        def track(slopes=(None, None, None)):
            return np.concatenate([self.scalar(pick, self.base_p[:, [axis]], cap=.006, slopes=slopes[axis],
                                               gait=lambda journey, axis=axis: [row[axis] for row in journey["pelvis"]])
                                   for axis, pick in enumerate(map(place, range(3)))], axis=1)
        change = track()
        if self.flights:
            # Arrive at the take-off with the launch speed, and leave the landing with the impact speed.
            p, slopes = self.base_p+change, ({}, {}, {})
            own = np.gradient(self.base_p, axis=0)
            for a, b in self.flights:
                speed = (p[b]-p[a])/(b-a)
                launch = GRAVITY/self.size*(b-a)/2/FPS**2
                for axis in range(3):
                    slopes[axis][a], slopes[axis][b] = (speed[axis]-own[a, axis],)*2, (speed[axis]-own[b, axis],)*2
                slopes[1][a], slopes[1][b] = (slopes[1][a][0]+launch,)*2, (slopes[1][b][0]-launch,)*2
            change = track(slopes)
        self.p = self.base_p+change
        self.arc = np.zeros(self.n)
        for a, b in self.flights:
            x = np.arange(b-a+1)[:, None]
            straight = self.p[a]+(self.p[b]-self.p[a])*x/(b-a)
            self.arc[a:b+1] = GRAVITY/self.size/2*(x*(b-a-x))[:, 0]/FPS**2
            self.p[a:b+1] = straight
            self.p[a:b+1, 1] += self.arc[a:b+1]
        turns = [self.scalar(tilt("yaw", 0), angles[:, [0]], gait=lambda journey: journey["heading"],
                             spin=lambda i: (not self.whole(i)
                                             or "yawDegrees" in self.args["poses"][i].get("pelvis", {}))),
                 # A first pose that does not mention the tilt stands upright, and a roll counts on from there.
                 *(self.scalar(tilt(name, column), angles[:, [column]], spin=lambda i, name=name: (
                     name+"Degrees" in self.args["poses"][i].get("pelvis", {}) or i == 0 and i in self.presets))
                   for column, name in ((1, "pitch"), (2, "roll")))]
        real = np.concatenate([change-360.*np.round(change/360.) for change in turns], axis=1)
        edited = np.abs(real).max(axis=1) > 1e-9
        goal = angles+np.concatenate(turns, axis=1)
        self.r[edited, 0] = body(*goal[edited].T)
        self.goal, self.yaw = goal, goal[:, 0]
        self.moved = edited | (np.abs(self.p-self.base_p).max(axis=1) > 1e-9)
        self.tilted = [nod(turns[1][:, 0]), nod(turns[2][:, 0])]
        # What the body itself carries through the air leaves the world once it tips over: not up to 30 degrees, all from 60.
        tipped = vector(self.r[:, 0] @ inv(body(self.yaw)))
        self.share = ease(np.degrees(np.linalg.norm(tipped, axis=1))/30.-1.)
        self.lean = matrix(tipped*self.share[:, None])

    def lent(self, i):
        """Yaw, pitch and roll of a whole sourced pose. Of its two readings the one nearer to the pose before counts."""
        if i not in self.read:
            row, near = Rotation.from_matrix(self.sourced[i][0][0]).as_euler("YXZ", degrees=True)*[1., 1., -1.], [0., 0.]
            for j, pose in enumerate(self.args["poses"][:i]):
                lent = self.lent(j) if self.whole(j) else (0., 0., 0.) if j in self.presets else (None, None, None)
                near = [pose.get("pelvis", {}).get(name, near[k] if lent[k+1] is None else lent[k+1])
                        for k, name in enumerate(("pitchDegrees", "rollDegrees"))]
            if self.based:
                near = self.tips[self.args["poses"][i]["frame"], 1:]
            self.read[i] = over(row) if turns_over(row, near) else row
        return self.read[i]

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
        shaped = {(i, side): finger_joints(side, row[side+"Hand"]["fingers"]) for i, row in enumerate(self.args["poses"])
                  for side in SIDES if "fingers" in row.get(side+"Hand", {})}
        for j in range(1, 77):
            keys = []
            for i, row in enumerate(self.args["poses"]):
                value = None
                if self.covers(i, j):
                    value = (self.presets[i]["joints"] if i in self.presets else self.sourced[i][0])[j]
                for side, spec in SIDES.items():
                    if (i, side) in shaped and j in spec["fingers"]:
                        value = shaped[i, side][j-spec["fingers"][0]]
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
            margin, first, last = self.args["base"].get("blendFrames", 10), min(frames), max(frames)
            calm *= ease((self.t-first)/margin+1.) if first >= margin else 1.
            calm *= ease((last-self.t)/margin+1.) if last+margin < self.n else 1.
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
                answer[:, 0] = np.clip(np.degrees(yaw)-looking[:, 0], -NECK_YAW, NECK_YAW)
                answer[:, 1] = np.clip(-np.degrees(np.arctan2(ray[:, 1], np.hypot(ray[:, 0], ray[:, 2])))
                                       - looking[:, 1], -NECK_PITCH, NECK_PITCH)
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
        original, seen = Keys(keys), []

        def anchored(row, at):
            # All windows are read from the one path that the keys alone give.
            if not seen:
                seen.extend(evaluate(original))
            point, rotation, swivel, palm = (None if track is None else track[at] for track in seen[:4])
            row["anchor"] = self.local(row["object"], point, at)
            space = self.space(row["object"])
            if rotation is not None:
                rotation = (np.tile(rotation, (self.n, 1, 1)) if space is None
                            else space[0] @ (space[0][at].T @ rotation))
            palm = np.tile(palm, (self.n, 1)) if space is None else apply(self.together(space[0], at), palm)
            state = State(self.place(row["object"], row["anchor"]), rotation, np.full(self.n, swivel),
                          palm, row["object"], wrist=seen[4][at] if len(seen) > 4 else (0., 0.))
            if joint.endswith("foot"):
                state.at, state.stands = at, self.standing(point, rotation[at], row["object"])
                state.loose = self.loose[joint.split("-")[0]][at]
            return state
        pending = []
        for row in self.windows(joint):
            inside = [f for f in sorted(original) if row["startFrame"] <= f < row["endFrame"] and not original[f][0].free]
            at = inside[0] if inside else row["startFrame"]
            if joint.endswith("foot"):
                # What begins during planned steps and outlasts them is meant for the place where they arrive.
                at = next((g["endFrame"] for g in self.gaits if g["startFrame"] < row["startFrame"] < g["endFrame"] < row["endFrame"]-1), at)
            pending.append((row, anchored(row, at)))
        # Matching support holds a part until a pose gives it a new place. That is a step, not a slide.
        last = None
        for row in implied(self.args):
            if row["joint"] != joint:
                continue
            a, b = row["startFrame"], row["endFrame"]-1
            chained = last and last[0]["endFrame"] == a+1 and last[0]["object"] == row["object"]
            row, state = last if chained else (dict(row, toleranceMetres=PIN, declared="support"), None)
            state = state or anchored(row, a)
            if b in original and (original[b][0].free or
                                  np.linalg.norm(original[b][0].point[b]-state.point[b])*self.size > 3*PIN
                                  and not self.tipped(joint, state, original, b)):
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
            # A held foot or hand keeps its place. The knee or elbow still goes where the poses inside ask.
            inside = [f for f in sorted(original) if a <= f <= b and not original[f][0].free]
            if len(inside) > 1:
                state.swivel = seen[2][np.clip(np.arange(self.n), inside[0], inside[-1])]
                if joint.endswith("foot"):
                    state.loose = self.loose[joint.split("-")[0]][np.clip(np.arange(self.n), inside[0], inside[-1])]
                if len(seen) > 4:
                    state.wrist = seen[4][np.clip(np.arange(self.n), inside[0], inside[-1])]
            met = [g for g in self.gaits if g["startFrame"] < b and a < g["endFrame"]] if joint.endswith("foot") else ()
            if joint.endswith("foot") and (not met or row["declared"] == "support"):
                # Planned steps decide until they arrive. A foot that stands on from there is flat at that moment.
                self.tip(joint, row, state, original, [f for f in inside if not any(g["startFrame"] <= f <= g["endFrame"] for g in met)],
                         [f for g in met for f in (g["startFrame"], g["endFrame"]) if a <= f <= b])
            for frame in [f for f in keys if a <= f <= b]:
                del keys[frame]
            keys[a], keys[b] = (state, "smooth"), (state, "smooth" if mode == "hold" else mode)
            for journey in self.gaits if joint.endswith("foot") and row["declared"] == "contact" else ():
                # Planned steps go on through a contact. After them the foot stands where they left it.
                first, final = journey["startFrame"], journey["endFrame"]
                if a < final <= b:
                    if first > a:
                        keys[first] = state, "smooth"
                    state = self.arrived(journey, joint, state, row["object"])
                    keys[final], keys[b] = (state, "smooth"), (state, keys[b][1])
        return keys

    def together(self, turned, at):
        """How far the heading of a thing and that of the body went the same way since a frame. Who carries a box around goes with it,
        who pulls a door open stays and lets the handle turn in the hand."""
        ahead = (turned @ turned[at].T)
        thing = np.unwrap(np.arctan2(ahead[:, 0, 2]-ahead[:, 2, 0], ahead[:, 0, 0]+ahead[:, 2, 2]))
        own = np.radians(self.yaw-self.yaw[at])
        return body(np.degrees(np.where(thing*own > 0, np.sign(own)*np.minimum(np.abs(thing-thing[at]), np.abs(own)), 0.)))

    def standing(self, point, rotation, name):
        """The flat foot that this one is when its heel or toes come down where it stands."""
        yaw, pitch, _ = Rotation.from_matrix(rotation).as_euler("YXZ", degrees=True)
        x, y, z = rolled(0., 0., 0., yaw, pitch)
        low = point[1]-y
        # Who writes a raised heel with a sole at floor height means toes on the floor, not below it.
        if name == "world" and pitch > 0 and abs(point[1]-self.ground) < .005:
            low = self.ground
        return np.array([point[0]-x, low, point[2]-z, yaw, pitch])

    def tipped(self, joint, state, keys, frame):
        """Pitch and yaw that a pose writes for a held foot, if it names the place where the foot stands or the one that its
        sole has when the foot tips over the ball or the heel there. Otherwise it is a step."""
        spec = next((row.get(joint.split("-")[0]+"Foot", {}) for row in self.args["poses"] if row["frame"] == frame and "auto" not in row), {})
        if not joint.endswith("foot") or "position" not in spec or keys[frame][0].body:
            return None
        key, space = keys[frame][0], self.space(state.fixed)
        point, turned = key.point[frame], key.rotation[frame]
        if space is not None:
            back = space[0][state.at] @ space[0][frame].T
            point, turned = space[1][state.at]+back @ (point-space[1][frame]), back @ turned
        yaw, pitch, _ = Rotation.from_matrix(turned).as_euler("YXZ", degrees=True)
        x, y, z, facing, was = state.stands
        # Without yawDegrees the direction only follows the pelvis. A foot that stands does not turn along with it.
        yaw = facing+(yaw-facing+180.) % 360.-180. if "yawDegrees" in spec else facing
        ahead = TOE_AHEAD if pitch >= 0 else -HEEL
        flat = np.array([x, y, z])+ahead*(body(facing)[:, 2]-body(yaw)[:, 2])
        goals = rolled(x, y, z, facing, pitch), rolled(*flat, yaw, pitch)
        if not any(frame in (g["startFrame"], g["endFrame"]) for g in self.gaits):
            # Planned steps take a foot from where the pose puts it, so there only the turned sole itself is the same place.
            goals = state.point[state.at], (x, y, z), *goals
        for goal in goals:
            # The height of the sole under a raised heel is a matter of millimetres that nobody writes.
            if math.hypot(goal[0]-point[0], .5*(goal[1]-point[1]), goal[2]-point[2])*self.size <= 3*PIN:
                return pitch, yaw
        # Close to the place where it stands, yet not on it: hardly a step that somebody wants.
        near = rolled(*flat, yaw, pitch)
        gap = math.hypot(near[0]-point[0], near[1]-point[1], near[2]-point[2])*self.size
        if space is None and gap <= SHUFFLE:
            self.shuffles[joint, frame] = gap, [v*self.size for v in near[:3]]
        return None

    def tip(self, joint, row, state, keys, inside, flat=()):
        """A held foot follows the pitch of the poses inside its hold. It turns over the ball or the heel, which stays."""
        _, _, _, facing, was = state.stands
        asked = {frame: turn for frame in inside if frame != state.at and (turn := self.tipped(joint, state, keys, frame))}
        if not any(abs(pitch-was) > .5 or abs(yaw-facing) > TURNED for pitch, yaw in asked.values()):
            return
        asked.update({frame: (was, facing) for frame in (state.at, *flat)})
        # Its heading goes on from pose to pose, also past half a turn.
        order = sorted(asked)
        asked = {f: (asked[f][0], yaw) for f, yaw in zip(order, np.unwrap([asked[f][1] for f in order], period=360.))}
        level, rocks = min(pitch for pitch, _ in asked.values()) >= -.5, max(pitch for pitch, _ in asked.values()) > .5
        frames, values, modes = Keys({f: (np.array([pitch, facing if rocks and not level else yaw]), keys[f][1] if f in keys else "smooth")
                                      for f, (pitch, yaw) in asked.items()}).rows(self.args, self.n)
        values = np.array(values)
        i, moved = follow(frames, np.diff(values, axis=0), modes, self.t)
        pitch, yaw = (values[i]+moved).T
        flat, turned, ahead = np.array(state.stands[:3]), body(yaw, pitch), body(yaw)[:, :, 2]
        # It also turns on what stands. A foot that rocks from the ball to the heel keeps its heading.
        ball, pivot = flat+TOE_AHEAD*body(facing)[:, 2], TOE_AHEAD if level else -HEEL
        places = flat+pivot*(body(facing)[:, 2]-ahead)
        point = np.array([rolled(*place, y, p) for place, y, p in zip(places, yaw, pitch)])
        # The joint of the toes carries a raised heel, the edge of the heel carries raised toes.
        heel = pitch < 0. if level or rocks else np.ones(self.n, bool)
        stands = np.where(heel[:, None], places-HEEL*ahead, ball+[0., TOE_UP, 0.])
        space = self.space(row["object"])
        if space is not None:
            carry, at = space[0] @ space[0][state.at].T, space[1][state.at]
            point, stands, turned = apply(carry, point-at)+space[1], apply(carry, stands-at)+space[1], carry @ turned
        state.point, state.rotation, state.tips = point, turned, True
        row["pivot"], row["stands"], row["heel"] = "ball" if level else "ball and heel" if rocks else "heel", stands, heel
        self.rolls.setdefault(joint, []).append((row["startFrame"], row["endFrame"], {f: point[f] for f in asked}))

    def arrived(self, journey, joint, state, name):
        """Where a journey leaves this foot. On an object it rides along from there."""
        x, low, z, yaw, roll = journey["feet"][joint.split("-")[0]][-1]
        at, turned, space = journey["endFrame"], body(yaw, roll), self.space(name)
        turned = np.tile(turned, (self.n, 1, 1)) if space is None else space[0] @ (space[0][at].T @ turned)
        there = State(self.place(name, self.local(name, np.array([x, low, z]), at)), turned, state.swivel, fixed=name)
        there.loose = state.loose
        return there

    def legs(self):
        poses = self.args["poses"]
        plans = {}
        for side, spec in SIDES.items():
            foot, where = chain(self.base_r[:, 0], self.base_p, self.base_r, spec["leg"], self.rest)
            sole = where.copy()
            sole[:, 1] -= foot_height(foot, 0.)
            start = self.limb_leg(side, self.base_r, self.base_r[:, 0], self.base_p)
            free = State(sole, foot, start.swivel, np.zeros((self.n, 3)), free=True)
            keys = Keys()
            for i, row in enumerate(poses):
                state, frame = self.foot_state(i, row, side), row["frame"]
                if state is not None:
                    keys[frame] = state, row.get("ease", "smooth")
            if not keys and not self.based:
                keys[0] = free, "smooth"
            plans[side] = keys, free
        self.lands = {side: {*keys, *(row["startFrame"] for row in self.windows(side+"-foot"))}
                      for side, (keys, _) in plans.items()}
        for side, (keys, free) in plans.items():
            plans[side] = self.foot_contacts(side, keys, free), free
        self.step(plans)
        self.leg_keys = {side: keys for side, (keys, _) in plans.items()}
        self.loose = {side: np.ones(self.n) for side in plans}
        still = np.zeros(self.n), np.zeros(self.n)
        plans = {side: self.foot_track(side, keys, free) if keys or self.flights
                 else (free.point, free.rotation, free.swivel, *still) for side, (keys, free) in plans.items()}
        self.drop(plans)
        if not self.based:
            self.wished = dict(plans)                 # Every change of these legs is held against what the request alone gives.
            self.follow_feet(plans)
            self.part_legs(plans)
        for side, (point, turned, swivel, grip, pitch) in plans.items():
            hip, knee, ankle = SIDES[side]["leg"]
            active = (grip > 1e-9) | self.moved if self.based else np.ones(self.n, bool)
            if not active.any():
                continue
            target = point.copy()
            target[:, 1] += foot_height(turned, pitch)
            if self.seen:
                short = np.linalg.norm(self.seen["posed_joints"][:, ankle]-target, axis=1)
                self.clamps[side+"-foot"] = np.where(active, short, 0.)
                continue
            limb = self.limb_leg(side, self.base_r, self.r[:, 0], self.p)
            top, mid, _, short = limb.solve(target, swivel, grip if self.based else 1.)
            self.clamps[side+"-foot"] = np.where(active, short, 0.)
            self.r[active, hip] = (inv(self.r[:, 0]) @ top)[active]
            self.r[active, knee] = (inv(top) @ mid)[active]
            self.r[active, ankle] = (inv(mid) @ turned)[active]
            if not self.based:
                self.screw(side)
            toe = SIDES[side]["toe"]
            bent = active & (pitch > .5)
            self.r[bent, toe] = self.flat_toes(side, pitch)[bent] @ self.r[bent, toe]

    def flat_toes(self, side, pitch, span=slice(None)):
        """How the toes turn against a raised heel, in these frames."""
        most = np.full(self.n, 68.)
        for a, b, _ in self.rolls.get(side+"-foot", ()):
            most[a:b] = 75.                      # Toes that carry the body stay flat on the floor.
        return matrix(np.radians(np.clip(pitch, 0., most)[span])[:, None]*[-1., 0., 0.])

    def screw(self, side):
        """A bent knee takes some of the turn of the foot about the shin. No joint changes its place."""
        _, knee, ankle = SIDES[side]["leg"]
        along = self.rest[ankle]/np.linalg.norm(self.rest[ankle])
        bent = np.degrees(np.arccos(np.clip(self.r[:, knee] @ along @ along, -1., 1.)))
        most = np.radians(SCREW)*ease(bent/60.)
        wrung, ease_at = wound(self.r[:, ankle], along), np.radians(AT_EASE)
        share = np.clip(wrung-np.clip(wrung, -ease_at, ease_at), -most, most)
        self.r[:, knee], self.r[:, ankle] = pronate(self.r[:, knee], self.r[:, ankle], along, share)

    def own_choice(self, side, point=None):
        """0 where the request itself decides about a knee, 1 where it is the solver's. The same for the foot if its track is given:
        that is also decided where it stands. It changes over some frames, so that no limb jumps where the choice begins or ends."""
        if point is None:
            room, near = self.loose[side].copy(), 8.
            for journey in self.gaits:
                # Planned steps turn the knees themselves. They take over while the first foot leaves, until the last one lands.
                a, b = journey["startFrame"], journey["endFrame"]
                room = np.minimum(room, 1.-np.clip(np.minimum(self.t-a, b-self.t)/12., 0., 1.))
        else:
            slow = np.linalg.norm(np.gradient(point, axis=0), axis=1)*FPS < .1
            room, near = np.ones(self.n), 4.
            room[[0, -1, *self.leg_keys[side], *(row["frame"] for row in self.args["poses"] if side+"Foot" in row),
                  *(f for flight in self.flights for f in flight), *np.flatnonzero(slow)]] = 0.
            for row in (*self.windows(side+"-foot"), *self.gaits):
                room[row["startFrame"]:row["endFrame"]+1] = 0.
        room = np.minimum.accumulate(room-self.t/near)+self.t/near
        return ease(np.minimum.accumulate((room+self.t/near)[::-1])[::-1]-self.t/near)

    def follow_feet(self, plans):
        """A foot cannot turn far about its shin. Where a key turns it out and says nothing about the knee, the knee goes along."""
        for side, (point, turned, swivel, grip, pitch) in plans.items():
            room, target, out = self.own_choice(side), point.copy(), np.zeros(self.n)
            target[:, 1] += foot_height(turned, pitch)
            limb, (_, knee, ankle) = self.limb_leg(side, self.base_r, self.r[:, 0], self.p), SIDES[side]["leg"]
            along = self.rest[ankle]/np.linalg.norm(self.rest[ankle])
            for _ in range(4):
                top, mid, end, _ = limb.solve(target, swivel+out*room, 1.)
                wrung = wound(inv(mid) @ turned, along)
                left = wrung-np.clip(wrung, -np.radians(SPLAY), np.radians(SPLAY))
                if np.abs(left*room).max() < .01:
                    break
                # The knee swings about the line from hip to ankle, the foot turns about the shin.
                shin = apply(mid, along)
                gain = np.sum(_unit(end-limb.origin, shin)*shin, axis=1)
                out = np.clip(out+left/np.maximum(gain, .5), -np.radians(OUT), np.radians(OUT))
            # Ends that are alike stay alike, so that a loop has no seam.
            out = np.clip(smooth(out, mode="reflect", reflect_type="odd"), -np.radians(OUT), np.radians(OUT))*room
            for a, b, _ in ranges(np.abs(out), 1e-4):
                out[a:b] *= self.leeway(plans, side, limb, slice(a, b), out[a:b])
            if np.abs(out).max() > 0:
                plans[side] = point, turned, swivel+out, grip, pitch

    def leeway(self, plans, side, limb, span, out):
        """Which share of a swing the rest of the scene leaves a knee: seat, door, floor, the other leg, and as far as a hip turns."""
        shares, count, frames = np.array([0., .1, .25, .4, .55, .7, .85, 1.]), len(out), np.arange(self.n)[span]
        part, other = limb.at(span), "right" if side == "left" else "left"
        boxes, beside = self.near_boxes(part, span), self.limb_leg(other, self.base_r, self.r[:, 0], self.p).at(span)
        first, there, now = (self.leg_pieces(who, leg, plan, span) for who, leg, plan in (
            (side, part, self.wished[side]), (other, beside, self.wished[other]), (other, beside, plans[other])))
        walls, apart = self.in_boxes(first[4], boxes), legs_deep(first[0], there[0])

        def fits(share):
            each = np.tile(frames, len(share))
            found = self.leg_pieces(side, limb.at(each), self.wished[side], each, (share*out).ravel())
            return np.array([self.no_worse(first, walls, leg, self.in_boxes(leg[4], boxes)) & (
                legs_deep(leg[0], now[0]) <= np.maximum(apart, SEEN)) for leg in zip(*(np.split(row, len(share)) for row in found))])
        # The largest share up to which all fit.
        most = np.max(shares[:, None]*np.logical_and.accumulate(fits(shares[:, None]), axis=0), axis=0)
        # Less also a few frames before and after, and never more than what fits.
        low = np.pad(most, 5, mode="edge")
        share = smooth(np.lib.stride_tricks.sliding_window_view(low, 11).min(axis=1))
        while not fits(share[None]).all():
            if share.max() < .05:
                return np.zeros(count)
            share = .7*share
        return share

    def no_worse(self, first, walls, found, now):
        """Frames in which a changed leg reaches as far as the one that was asked for, stays as far out of obstacles and off the floor, and
        turns its hip no farther than people do. A few millimetres may go, but never so many that a check fails for them."""
        def most(before, limit):
            return np.maximum(before, np.minimum(before+GIVE, limit/self.size-.0005))
        before, after = first[4][:, 1, 1], found[4][:, 1, 1]
        return ((found[1] <= most(first[1], TARGET)) & (now <= most(walls, motion_readback._TOUCH)).all(axis=(0, 2))
                & (found[3] <= np.maximum(first[3], np.radians(HIP))+1e-6) & (after >= np.minimum(before, self.ground+KNEE)-1e-6))

    def leg_pieces(self, side, limb, plan, span, aside=0., away=0.):
        """The round pieces of one leg in these frames, how short it falls of its place, how far the foot turns about the shin and the
        thigh about itself, and its joints. The knee may swing aside of the plan, and the foot go away from it."""
        (_, knee, ankle), toe = SIDES[side]["leg"], SIDES[side]["toe"]
        point, turned, swivel, _, pitch = (track[span] for track in plan)
        target = point+away
        target[:, 1] += foot_height(turned, pitch)
        top, mid, end, short = limb.solve(target, swivel+aside, 1.)
        middle, toes = limb.origin+apply(top, self.rest[knee]), turned @ self.flat_toes(side, plan[4], span) @ self.r[span, toe]
        ball = end+apply(turned, self.rest[toe])
        pieces = motion_readback.leg_points(limb.origin, middle, end, turned, ball, toes)
        about = lambda turns, joint: np.abs(roll(turns, self.rest[joint]/np.linalg.norm(self.rest[joint])))  # noqa: E731
        return (pieces, short, about(inv(mid) @ turned, ankle), about(inv(self.r[span, 0]) @ top, knee),
                np.stack((limb.origin, middle, end, ball), axis=1))

    def near_boxes(self, limb, span):
        """The obstacles that this leg can touch in these frames: corners, and how the object that carries them moves."""
        rows = []
        for box in self.args.get("obstacles", ()):
            if box.get("object") in self.held:
                continue                          # It moves with the body, which nobody knows yet.
            low, high = np.array(box["boxMin"])/self.size, np.array(box["boxMax"])/self.size
            turned, at = self.objects[box["object"]] if "object" in box else (None, None)
            move = None if turned is None else (inv(turned[span]), at[span], at[0])
            hip = limb.origin if move is None else apply(move[0], limb.origin-move[1])+move[2]
            if (np.linalg.norm(np.maximum(np.maximum(low-hip, hip-high), 0.), axis=1) < limb.full+FOOT).any():
                rows.append((low, high, move))
        return rows

    def in_boxes(self, joints, boxes):
        """How deep every place of a leg is in every one of these obstacles, (boxes, frames, places), where the report measures it too.
        The deepest place alone would hide another."""
        rows, places = [], motion_readback.leg_lines(*joints.transpose(1, 0, 2)) if boxes else None
        for low, high, move in boxes:
            p = places if move is None else apply(move[0][:, None], places-move[1][:, None])+move[2]
            outside = np.linalg.norm(np.maximum(np.maximum(low-p, p-high), 0.), axis=-1)
            inside = np.minimum(p-low, high-p).min(axis=-1)
            rows.append(np.maximum(0., motion_readback.LEG_LINES+np.where(inside > 0, inside, -outside)))
        return np.array(rows) if rows else np.zeros((1, 1, 1))

    def part_legs(self, plans):
        """Keep the legs out of each other where the request leaves it open: a knee swings aside, a foot in the air goes around.

        What a key or a contact names stays. Legs that cross there are left to the report.
        """
        room = {side: (self.own_choice(side), self.own_choice(side, plans[side][0])) for side in plans}
        # The report asks for the same legs again. The answer depends on nothing but this, so it is looked up.
        known = hashlib.sha256(json.dumps([self.args.get("obstacles"), list(self.objects), self.size, self.ground,
                                           [(g["startFrame"], g["endFrame"]) for g in self.gaits],
                                           [[a, b] for side in SIDES for a, b, _ in self.rolls.get(side+"-foot", ())]]).encode())
        for track in (self.p, self.r, self.base_r, *(part for pair in self.objects.values() for part in pair),
                      *(part for side in SIDES for part in (*self.wished[side], *plans[side], *room[side]))):
            known.update(np.ascontiguousarray(track).tobytes())
        found = PARTED.get(known.digest())
        if found is None:
            found = self.parted(dict(plans), room)
            PARTED.clear()
            PARTED[known.digest()] = found
        plans.update(found)

    def parted(self, plans, room):
        limbs = {side: self.limb_leg(side, self.base_r, self.r[:, 0], self.p) for side in plans}
        everywhere, changed = slice(0, self.n), None
        for _ in range(2):
            left, right = (self.leg_pieces(side, limbs[side], plans[side], everywhere)[0] for side in SIDES)
            deep = legs_deep(left, right)
            for journey in self.gaits:
                deep[journey["startFrame"]:journey["endFrame"]+1] = 0.           # Planned steps keep their legs apart themselves.
            spans = []
            for a, b, _ in ranges(deep, .003):
                if spans and a-spans[-1][1] <= 4:
                    spans[-1][1] = b
                else:
                    spans.append([a, b])
            before, changed = changed, np.zeros(self.n, int)
            for a, b in spans:
                near = slice(max(0, a-AWAY), b+AWAY)
                # The second time only what a neighbour has changed as well.
                if (before is None or before[near].max() > 1) and self.go_around(plans, limbs, room, a, b):
                    changed[near] += 1
            if changed.max() < 2:
                break
        self.close(plans, limbs, room)
        return plans

    def close(self, plans, limbs, room):
        """Where the legs of a request end as they begin, they still do with everything that was changed: a loop has no seam."""
        wished = {side: self.leg_pieces(side, limbs[side], self.wished[side], slice(0, self.n)) for side in SIDES}
        ends = [apply(inv(self.r[[0, -1], 0])[:, None], leg[4][[0, -1]]-self.p[[0, -1], None]) for leg in wished.values()]
        if self.n < 2*AWAY or max(np.abs(first-last).max() for first, last in ends) > 1e-3:
            return
        apart, fade = np.maximum(legs_deep(wished["left"][0], wished["right"][0]), SEEN), ease(1.-self.t/AWAY)
        for side, other in (("left", "right"), ("right", "left")):
            (point, turned, swivel, grip, pitch), knee = plans[side], room[side][0]
            gap = np.diff((swivel-self.wished[side][2])[[0, -1]])[0]
            if abs(gap) < 1e-4 or min(knee[0], knee[-1]) < .999:
                continue
            trial = point, turned, swivel+.5*gap*(fade-fade[::-1])*knee, grip, pitch
            found, beside = (self.leg_pieces(who, limbs[who], plan, slice(0, self.n)) for who, plan in ((side, trial), (other, plans[other])))
            boxes = self.near_boxes(limbs[side], slice(0, self.n))
            if (self.no_worse(wished[side], self.in_boxes(wished[side][4], boxes), found, self.in_boxes(found[4], boxes))
                    & (legs_deep(found[0], beside[0]) <= apart)).all():
                plans[side] = trial

    def go_around(self, plans, limbs, room, a, b):
        """Try small turns of both knees and small detours of both feet for one crossing, and keep what parts the legs best."""
        span = slice(max(0, a-AWAY), min(self.n, b+AWAY))
        t = self.t[span]
        shape = ease((t-a+AWAY)/AWAY)*ease((b-1+AWAY-t)/AWAY)
        room = {side: [part[span]*shape for part in parts] for side, parts in room.items()}
        boxes, seen, frames = {side: self.near_boxes(limb.at(span), span) for side, limb in limbs.items()}, {}, np.arange(self.n)[span]

        def look(side, changes):
            """What these changes make of one leg. All at once, because one by one takes much longer."""
            changes = [change for change in changes if (side, *change) not in seen]
            if changes:
                each, ways = np.tile(frames, len(changes)), [total(side, change) for change in changes]
                found = self.leg_pieces(side, limbs[side].at(each), self.wished[side], each, *(np.concatenate(part) for part in zip(*ways)))
                for change, *leg in zip(changes, *(np.split(part, len(changes)) for part in found)):
                    seen[side, *change] = leg, self.no_worse(*first[side], leg, self.in_boxes(leg[4], boxes[side])).all()

        def total(side, change):
            """How far this takes a knee and a foot from what was asked, together with all that came before. That has its limits."""
            (knee, foot), was, plan = room[side], self.wished[side], plans[side]
            return (np.clip(plan[2][span]-was[2][span]+change[0]*knee, -most[0], most[0]),
                    np.clip(plan[0][span]-was[0][span]+change[1:]*foot[:, None], -most[1:], most[1:]))
        most = np.array([np.radians(OUT), AROUND, AROUND, AROUND])
        asked = {side: self.leg_pieces(side, limbs[side].at(span), self.wished[side], span) for side in SIDES}
        first = {side: (asked[side], self.in_boxes(asked[side][4], boxes[side])) for side in SIDES}
        apart = np.maximum(legs_deep(asked["left"][0], asked["right"][0]), SEEN)
        now = {side: np.zeros(4) for side in SIDES}
        for side in SIDES:
            look(side, [now[side]])
        begin = legs = {side: seen[side, *now[side]] for side in SIDES}

        def cost(legs, now):
            """Centimetres of legs in each other, squared, against how far they go out of their way and turn an ankle."""
            if not all(fits for _, fits in legs.values()):
                return math.inf
            deep = legs_deep(legs["left"][0][0], legs["right"][0][0])
            if (deep > apart).any():
                return math.inf
            value = np.sum((deep/.01)**2)
            for side in SIDES:
                value += (now[side][0]/np.radians(15.))**2+2.*np.sum((now[side][1:]/.05)**2)
                value += np.sum((np.maximum(0., legs[side][0][2]-np.maximum(begin[side][0][2], np.radians(SPLAY)))/np.radians(20.))**2)
            return value
        start = best = cost(legs, now)
        ways = [(side, k) for side in SIDES for k in range(4) if room[side][min(k, 1)].max() > .05]
        step = np.array([np.radians(12.), .05, .05, .05])
        for _ in range(40):
            found, trials = None, []
            for side, k in ways:
                for way in (step[k], -step[k]):
                    change = now[side].copy()
                    change[k] = np.clip(change[k]+way, 0. if k == 2 else -most[k], most[k])     # Nothing goes down to the floor.
                    if change[k] == now[side][k]:
                        continue
                    trials.append((side, change))
            for side in SIDES:
                look(side, [change for s, change in trials if s == side])
            for side, change in trials:
                trial = dict(legs, **{side: seen[side, *change]})
                value = cost(trial, dict(now, **{side: change}))
                if value < best-1e-3 and (found is None or value < found[0]):
                    found = value, side, change, trial
            if found:
                best, side, change, legs = found
                now[side] = change
            elif step[0] < np.radians(4.):
                break
            else:
                step = step/2
        if best >= .8*start:
            return False
        for side in SIDES:
            point, turned, swivel, grip, pitch = plans[side]
            aside, away = total(side, now[side])
            point, swivel = point.copy(), swivel.copy()
            point[span], swivel[span] = self.wished[side][0][span]+away, self.wished[side][2][span]+aside
            plans[side] = point, turned, swivel, grip, pitch
        return True

    def limb_leg(self, side, local, rotation, origin):
        hip, knee, ankle = SIDES[side]["leg"]
        return Limb(rotation, origin+apply(rotation, self.rest[hip]), local[:, hip], local[:, knee],
                    self.rest[knee], self.rest[ankle], LEG_BEND, [0., 0., 1.], (.985, .9995))

    def own_foot(self, side, frame):
        """Sole and rotation of a foot that no key has placed yet."""
        foot, where = chain(self.base_r[[frame], 0], self.base_p[[frame]], self.base_r[[frame]], SIDES[side]["leg"], self.rest)
        return where[0]-[0., foot_height(foot, 0.)[0], 0.], foot[0]

    def foot_state(self, i, row, side):
        spec, frame, s = row.get(side+"Foot"), row["frame"], SIDES[side]["sign"]
        if spec is not None:
            name = spec.get("space", "world")
            point = self.place(name, spec["position"])
            yaw = spec.get("yawDegrees", self.yaw[frame]+5.*s)
            turned = body(yaw, spec.get("pitchDegrees", 0.))
            if name in ("pelvis", "chest") and self.share[frame]:
                turned = self.lean[frame] @ turned
            space = self.space(name)
            turned = np.tile(turned, (self.n, 1, 1)) if space is None else space[0] @ (space[0][frame].T @ turned)
            state = State(point, turned, np.full(self.n, -s*np.radians(spec.get("swivelDegrees", 0.))),
                          body=name in ("pelvis", "chest"))
            state.loose = 0. if "swivelDegrees" in spec else 1.
            return state
        legs = i in self.sourced and self.covers(i, SIDES[side]["leg"][0])
        if i in self.presets or not (i or self.based or legs):
            # Without a base, a first pose that says nothing about the legs stands.
            x, z, yaw = self.presets.get(i, preset("stand"))["feet"][0 if side == "left" else 1]
            point = self.p[frame]+self.heading[frame] @ [x, 0., z]
            point[1] = self.ground
            turned = body(self.yaw[frame]+yaw)
            return State(np.tile(point, (self.n, 1)), np.tile(turned, (self.n, 1, 1)), np.zeros(self.n))
        if legs:
            local, origin, _ = self.sourced[i]
            if self.whole(i):
                back = body(self.yaw[frame]-self.lent(i)[0])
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
                                 np.zeros((self.n, 3)))
            state = State(np.tile(point, (self.n, 1)), np.tile(turned[0], (self.n, 1, 1)), limb.swivel)
            state.loose = 0.
            return state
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
            if b-a < 12 or keys[a][1] != "smooth" or keys[a][0] is keys[b][0] and keys[a][0].tips or any(a < end and start < b for start, end in self.flights):
                continue
            p, q = keys[a][0].point[a], keys[b][0].point[b]
            size = float(np.hypot(*(q-p)[[0, 2]]))
            if size > .04 and max(abs(p[1]-self.ground), abs(q[1]-self.ground)) < .05:
                result[a, b] = size, p, (q-p)[[0, 2]]
        return result

    def foot_contacts(self, side, keys, free):
        def evaluate(rows):
            point, turned, swivel, _, _ = self.foot_track(side, rows or Keys({0: (free, "smooth")}), free)
            return point, turned, swivel, np.zeros((self.n, 3))
        return self.states(keys, side+"-foot", evaluate)

    def carried(self, state, frame, span):
        """Where a foot is in the air: it keeps the place it has at `frame`, seen from the flying pelvis."""
        turned = self.heading[span] @ self.heading[frame].T
        offset, rotation = turned @ (state.point[frame]-self.p[frame]), turned @ state.rotation[frame]
        if state.free:
            # An unedited leg keeps the motion it has in the base.
            own = inv(body(Rotation.from_matrix(self.base_r[:, 0]).as_euler("YXZ", degrees=True)[:, 0]+180.*self.flipped))
            path, facing = apply(own, state.point-self.base_p), own @ state.rotation
            offset = offset+apply(self.heading[span], path[span]-path[frame])
            rotation = rotation @ (facing[frame].T @ facing[span])
        return self.p[span]+offset, rotation

    def aloft(self, side, frames, states, modes):
        """Give both ends of every flight a key: feet stay down until the take-off and are down at the landing.

        A foot that could not reach its neighbouring key there is in mid-stride. It just keeps swinging.
        """
        frames, states, modes = list(frames), list(states), list(modes)
        hip, knee, ankle = SIDES[side]["leg"]
        full = np.linalg.norm(self.rest[knee])+np.linalg.norm(self.rest[ankle])+ANKLE
        other = self.lands["right" if side == "left" else "left"]

        def near(state, frame, slack=.05):
            joint = self.p[frame]+self.r[frame, 0] @ self.rest[hip]
            return state.body or np.linalg.norm(state.point[frame]-joint) < full+slack

        def put(frame, state, mode="smooth"):
            at = int(np.searchsorted(frames, frame))
            if at < len(frames) and frames[at] == frame:
                del frames[at], states[at], modes[at]
            frames.insert(at, frame), states.insert(at, state), modes.insert(at, mode)

        def place(state, frame, to, level=False):
            point, rotation = self.carried(state, frame, np.array([to]))
            if level:
                point[0, 1] = state.point[frame, 1]
            there = State(np.tile(point, (self.n, 1)), np.tile(rotation, (self.n, 1, 1)), state.swivel)
            there.loose = state.loose
            return there
        for a, b in self.flights:
            # The fade to and from the base belongs on the ground.
            for frame in [f for f, state in zip(frames, states) if a < f < b and state.free]:
                at = frames.index(frame)
                state = states[at]
                if at == len(frames)-1:
                    put(b, state)
                elif not at:
                    put(a, state)
                at = frames.index(frame)
                del frames[at], states[at], modes[at]
        for k, (a, b) in enumerate(self.flights):
            if a not in frames:
                at = int(np.searchsorted(frames, a))
                if at and (states[at-1].free or near(states[at-1], a)):
                    put(a, states[at-1], modes[at-1])
                elif not at:
                    put(a, states[0] if frames[0] >= b else place(states[0], frames[0], a))
            at = int(np.searchsorted(frames, b))
            until = self.flights[k+1][0] if k+1 < len(self.flights) else self.n-1
            goal = states[at] if at < len(frames) and (frames[at] <= until or states[at].free) else None
            if goal and (b == frames[at] and not goal.free or near(goal, b, 0. if goal.free else .05)):
                if b != frames[at] and (goal.free or not {b, b+1} & other):
                    put(b, goal)
            elif a in frames and (goal is None or goal.free):
                # Nothing says where this foot lands, so it comes down as it took off.
                state = states[frames.index(a)]
                there = state if state.body else place(state, a, b, level=True)
                flying = [s for f, s in zip(frames, states) if a < f < b]
                if flying:
                    # A knee that was written in the air is still not the solver's when the foot comes down.
                    there = copy(there)
                    there.loose = np.minimum(there.loose, flying[-1].loose)
                put(b, there)
                if goal:
                    margin = self.args["base"].get("blendFrames", 10)
                    back = next((f for f in range(b+margin, until+1) if near(goal, f, 0.)), None)
                    if back:
                        put(back, goal)
        return np.array(frames), states, modes

    def foot_track(self, side, keys, free):
        frames, states, modes = (keys.rows(self.args, self.n, free if self.based else None) if keys else
                                 (np.array([0, self.n-1]), [free, free], ["smooth", "smooth"]))
        if self.flights:
            frames, states, modes = self.aloft(side, frames, states, modes)
        points, turns = np.array([s.point for s in states]), np.array([s.rotation for s in states])
        point, i, w = self.travel(frames, points, modes, self.t)
        after = np.minimum(i+1, len(frames)-1)
        swivels, loose = np.array([s.swivel for s in states]), np.array([np.broadcast_to(s.loose, self.n) for s in states])
        at = np.arange(self.n)

        def facing(turns):
            turned = turns[i, at]
            return turned @ matrix(vector(inv(turned) @ turns[after, at])*w[:, None])
        turned, pitch = facing(turns), np.zeros(self.n)
        self.loose[side] = loose[i, at]+(loose[after, at]-loose[i, at])*w
        air = np.zeros(len(frames), bool)
        if self.flights:
            flown, spun = points.copy(), turns.copy()
            for k, state in enumerate(states):
                for a, b in self.flights:
                    if a <= frames[k] <= b and not state.body:
                        flown[k, a:b+1], spun[k, a:b+1] = self.carried(state, frames[k], np.arange(a, b+1))
            for k in range(len(frames)-1):
                air[k] = (any(a <= frames[k] and frames[k+1] <= b for a, b in self.flights)
                          and not (states[k] is states[k+1] and states[k].fixed))
            up = air[i, None]
            point = np.where(up, self.travel(frames, flown, modes, self.t)[0], point)
            turned = np.where(up[..., None], facing(spun), turned)
        if len(frames) > 1:
            swivel = swivels[i, at]+unwound(np.angle(np.exp(1j*(swivels[after, at]-swivels[i, at]))), i)*w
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
                if flat < .02 or air[k]:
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
        for k in range(len(frames)-1) if self.flights else ():
            # A foot in mid-stride rises with the body, except where a key already says how high it is.
            if not air[k] and states[k] is not states[k+1]:
                span = np.arange(frames[k], frames[k+1])
                for share, key in ((1.-w[span], k), (w[span], k+1)):
                    if not states[key].body:
                        point[span, 1] += share*(self.arc[span]-self.arc[frames[key]])
        turned = turned @ body(0., pitch)
        tilt = np.degrees(np.arcsin(np.clip(-turned[:, 1, 2], -1., 1.)))
        mine = np.array([1. if s.body else 0. for s in states])
        mine = mine[i]+(mine[after]-mine[i])*w
        mine[self.share == 0.] = 0.
        if mine.any():
            own = (inv(self.lean) @ turned)[:, 1, 2]
            tilt = tilt+(np.degrees(np.arcsin(np.clip(-own, -1., 1.)))-tilt)*mine
            point = point+along(self.lean, turned)*mine[:, None]
        for journey in self.gaits:
            # Planned steps know how the foot rolls. A contact that they cannot keep is measured and fails, the foot never
            # jumps back and forth between the two.
            x, low, z, yaw, roll = np.array(journey["feet"][side]).T
            span = slice(journey["startFrame"], journey["endFrame"]+1)
            point[span], turned[span], tilt[span] = np.stack((x, low, z), axis=1), body(yaw, roll), roll
        grip = np.array([0. if s.free else 1. for s in states])
        return point, turned, swivel, grip[i]+(grip[after]-grip[i])*w, tilt

    def drop(self, plans):
        """Lower the pelvis a little where a planted foot would otherwise pull the knee straight."""
        self.lowered, self.pulled, self.stepped = np.zeros(self.n), ("", 0), np.zeros(self.n)
        for journey in self.gaits:
            first, final, lowered = journey["startFrame"], journey["endFrame"], journey["lowered"]
            self.stepped[first:final+1] = np.maximum(self.stepped[first:final+1], lowered)
            # The body sinks towards the height at which the steps begin, and rises again from the one at which they end.
            frames = [0, *(row["frame"] for row in self.args["poses"]), self.n-1]
            before, after = max(f for f in frames if f <= first), min(f for f in frames if f >= final)
            before = max((f for f in frames if f < first), default=before)
            after = min((f for f in frames if f > final), default=after)
            for far, near, depth in ((before, first, lowered[0]), (after, final, lowered[-1])):
                span = np.arange(min(far, near), max(far, near)+1)
                if len(span) > 1:
                    self.stepped[span] = np.maximum(self.stepped[span], depth*ease(np.abs(span-far)/abs(near-far)))
        if self.based:
            return
        # The steps have already taken their part of what a body may give up.
        needed, room = np.zeros(self.n), MAX_DROP-self.stepped
        for side, (point, turned, _, _, pitch) in plans.items():
            hip, knee, ankle = SIDES[side]["leg"]
            target = point.copy()
            target[:, 1] += foot_height(turned, pitch)
            speed = np.linalg.norm(np.gradient(point, axis=0), axis=1)*FPS
            # A foot in support stands up to its last frame, also while it turns on its ball.
            for row in self.windows(side+"-foot"):
                speed[row["startFrame"]:row["endFrame"]] = 0.
            start = self.p+apply(self.r[:, 0], self.rest[hip])
            full = .99*(np.linalg.norm(self.rest[knee])+np.linalg.norm(self.rest[ankle]))
            gap = start-target
            level = np.sqrt(np.maximum(0., full**2-gap[:, 0]**2-gap[:, 2]**2))
            pull = np.where(speed < .1, np.clip(gap[:, 1]-level, 0., room), 0.)
            for a, b in self.flights:
                pull[a:b+1] = 0.
            if pull.max() > needed.max():
                self.pulled = side+"-foot", int(pull.argmax())
            needed = np.maximum(needed, pull)
        drop = needed.copy()
        for k in range(1, 8):
            weight = ease(1.-k/8)
            drop[k:] = np.maximum(drop[k:], weight*needed[:-k])
            drop[:-k] = np.maximum(drop[:-k], weight*needed[k:])
        for a, b in self.flights:
            drop[a:b+1] = 0.
        drop = np.minimum(drop, room)
        self.p[:, 1] -= drop
        self.lowered = drop

    def holders(self):
        """Both sides, first the hand that holds what the other one reaches for."""
        first = {side: min((row[0] for row in waits(self.args, side, "left" if side == "right" else "right")), default=self.n) for side in SIDES}
        return sorted(SIDES, key=lambda side: -first[side])

    def hold(self, ready):
        """What the body carries follows it as soon as that part of the body is known."""
        if not self.held:
            return

        def carrier(joint):
            if not joint.endswith("hand"):
                return self.space(joint)
            side = joint.split("-")[0]
            if side not in ready:
                return None
            if self.seen:
                return carried_by(self.seen, self.sk)(joint)
            turned, at = chain(*self.chest, self.r, SIDES[side]["arm"], self.rest)
            return turned, at+apply(turned, SIDES[side]["palm"])
        self.objects = object_tracks(self.args["objects"], self.n, carrier)

    def before_taking(self, side):
        """The objects as this hand reaches for them: one that it has taken stays where it took it, or the hand would chase itself."""
        view = dict(self.objects)
        for row in self.args.get("objects", ()):
            for hold in row.get("held", ()):
                if hold["joint"] == side+"-hand":
                    a, b = hold["startFrame"], hold["endFrame"]
                    turned, at = (track.copy() for track in view[row["name"]])
                    turned[a:b], at[a:b] = turned[a], at[a]
                    view[row["name"]] = turned, at
        return view

    def aim(self, side):
        """Elbow, palm and wrist for every key that says where the thumb side of the fist points, the way a blade leaves it.

        The hand has its place, and one direction is asked of it. What is left is how far it turns about that direction and
        where the elbow goes. All of that is tried, judged by how far elbow, forearm and wrist leave their ease, and the keys
        are chosen together, so that the arm does not turn over between two of them.
        """
        spec, s, chosen = SIDES[side], SIDES[side]["sign"], {}
        _, _, _, hand = spec["arm"]
        rows = [(i, row["frame"], row[side+"Hand"]) for i, row in enumerate(self.args["poses"]) if "thumb" in row.get(side+"Hand", {})]
        if not rows:
            return chosen
        spins, elbows, tilts = (np.radians(np.arange(*v)) for v in ((0, 360, 10), (-120, 121, 15), (-20, 21, 10)))
        whole, options = self.arm(side), []
        for _, f, row in rows:
            # An elbow that is asked for is tried as it is asked.
            near = np.radians(s*row["swivelDegrees"]+np.arange(-45, 46, 15)) if "swivelDegrees" in row else elbows
            spin, elbow, tilt = (v.ravel() for v in np.meshgrid(spins, near, tilts, indexing="ij"))
            name = row.get("space", "world")
            space = self.space(name)
            turned = np.eye(3) if space is None else space[0][f]
            way = turned @ (np.array(row["thumb"], float)/np.linalg.norm(row["thumb"]))
            point = self.place(name, row["position"])[f]
            # A hand frame with its z along the way, then every turn about it and a handle that lies askew in the palm.
            first = _swing(THUMB[None], way[None])[0]
            # What lies in this fist may lean towards the fingers. The bare thumb side has to point there itself.
            loose, limits = self.grasped(side, f, name), lean_of(next((hold for _, hold in gripped(self.args, side, f)), None))
            lean = np.radians(np.linspace(*limits, len(tilts)))[np.searchsorted(tilts, tilt)]*s if loose else tilt
            hands = matrix(way*spin[:, None]) @ first @ matrix(np.array([0., -1. if loose else 1., 0.])*lean[:, None])
            limb = whole.at(np.full(len(spin), f))
            _, mid, end, miss = limb.solve(point-apply(hands, spec["palm"]), elbow, np.ones(len(spin)))
            lower = apply(mid, self.rest[hand])
            fore = _unit(lower, limb.axis)
            rest, now = self.r[f, hand].T @ self.rest[hand], apply(inv(hands), fore)
            rest = rest/np.linalg.norm(rest)
            flex, aside = (np.degrees(np.arctan2(sign*now[:, k], np.abs(now[:, 0]))-np.arctan2(sign*rest[k], abs(rest[0])))
                           for sign, k in ((1, 1), (-1, 2)))
            palms = -hands[:, :, 1]
            flex, aside = np.clip(flex, -70., 80.), np.clip(aside, -35., 25.)
            bent = mid @ wrist_bend(side, flex, aside) @ self.r[f, hand]
            rolled = signed(fore, Limb.across(-bent[:, :, 1], fore), Limb.across(palms, fore))
            # What comes out once the forearm has turned as far as it goes.
            points_to = apply(matrix(fore*np.clip(rolled, -ROLL, ROLL)[:, None]) @ bent, np.where(
                loose, np.stack((np.sin(lean), 0.*lean, np.cos(lean)), axis=1), THUMB))
            askew = (np.degrees(lean)*s-np.clip(10., *limits))/25. if loose else np.degrees(tilt)/15.
            off = np.degrees(np.arccos(np.clip(points_to @ way, -1., 1.)))
            rolled = np.degrees(rolled)
            over = lambda v, low, high: np.maximum(0., low-v)+np.maximum(0., v-high)  # noqa: E731
            spot = apply(inv(self.chest[0][f]), end-lower-self.chest[1][f])          # the elbow, seen from the chest
            inside = np.maximum(0., .18-spot[:, 0]*s)*(np.abs(spot[:, 2]) < .13)*(spot[:, 1] < .25)
            cost = ((flex/50.)**2+((aside+5.)/22.)**2+.6*(rolled/70.)**2+.5*(np.degrees(elbow)/70.)**2+askew**2
                    + .4*(over(flex, -60., 70.)+over(aside, -30., 22.)+over(rolled, -PRONE, PRONE))
                    + 200.*miss+30.*inside+50.*(now[:, 0]*rest[0] < 0)+(off/10.)**2)
            if "palm" in row:
                wish = apply(self.heading[f], palm_way(side, row["palm"]))
                cost = cost+(np.degrees(np.arccos(np.clip(palms @ wish, -1., 1.)))/40.)**2
            if "swivelDegrees" in row:
                cost = cost+(np.degrees(elbow)-s*row["swivelDegrees"])**2/100.
            best = np.argsort(cost, kind="stable")[:80]
            options.append([v[best] for v in (cost, np.degrees(elbow), rolled, flex, aside, palms @ turned)])
        total, back = options[0][0], []
        for k in range(1, len(rows)):
            a, b, frames = options[k-1], options[k], rows[k][1]-rows[k-1][1]
            change = sum(((b[j][None]-a[j][:, None])/size)**2 for j, size in ((1, 60.), (2, 60.), (3, 50.), (4, 30.)))
            step = total[:, None]+change*12./max(6, frames)
            back.append(step.argmin(axis=0))
            total = step.min(axis=0)+b[0]
        k = int(total.argmin())
        for at in range(len(rows)-1, -1, -1):
            _, elbow_at, roll, flex, aside, palms = (v[k] for v in options[at])
            chosen[rows[at][0]] = math.radians(elbow_at), palms, (float(flex), float(aside)), math.radians(roll)
            k = int(back[at-1][k]) if at else k
        return chosen

    def grasped(self, side, frame, space):
        """Does this hand have a long thing in it at that frame, its own or the one that the other hand holds too?"""
        rows = [row for row in self.args.get("objects", ()) if "points" in row]
        own = gripped(self.args, side, frame)
        return bool(own) and not own[0][1].get("rigid") or any(row["name"] == space for row in rows)

    def settle(self, side, placed=True):
        """Note how far what this hand holds leans in the fist, wherever the request says which way it points."""
        if self.seen:
            return False
        turned, _ = chain(*self.chest, self.r, SIDES[side]["arm"], self.rest)
        for hold, lean in leans_at(self.args, side, turned, self.space):
            hold["lean"] = lean
        news = False
        for row in self.args.get("objects", ()) if placed else ():
            for hold in row.get("held", ()) if "points" in row else ():
                a = hold["startFrame"]
                if hold["joint"] == side+"-hand" and not any(hold.get(k) for k in ("snap", "rigid", "hangs")):
                    # Something that lies across the hand goes on like that, and the thumb side itself points where it is asked to.
                    fits = laid(side, turned[a], self.objects[row["name"]][0][a] @ np.array(row["points"], float), lean_of(hold))[2]
                    if not fits:
                        hold["rigid"], news = True, True
        return news

    def arms(self):
        """A thing that goes from hand to hand, or is taken twice, is where the arms put it, and they go where it is. Solving
        them again with what is known by now settles that, one hand-over more each time."""
        ready, sides = set(SIDES if self.seen else ()), self.holders()       # a delivered file tells where both hands are
        self.hold(ready)
        again = not self.seen and (any(waits(self.args, side, side) for side in SIDES) or
                                   all(waits(self.args, side, other) for side, other in (SIDES, tuple(SIDES)[::-1])))
        start = {side: self.r[:, list(SIDES[side]["arm"])].copy() for side in SIDES}
        rounds, k = 2+sum(len(row.get("held", ())) for row in self.args.get("objects", ())) if again else 1, 0
        while k < rounds:
            before, news = self.objects, False        # as the round before left them
            for side in sides:
                if k:
                    self.r[:, list(SIDES[side]["arm"])] = start[side]
                    self.detours = [row for row in self.detours if row["joint"] != side+"-hand"]
                    self.surfaced.pop(side+"-hand", None)
                self.objects = self.before_taking(side)
                self.reach_out(side, SIDES[side])
                news |= self.settle(side, bool(k) or not again)
                ready.add(side)
                self.hold(ready)
            if news:
                rounds = max(rounds, k+2)
            k += 1
            if k > 1 and not news and max(np.abs(self.objects[name][1]-before[name][1]).max() for name in before) < 1e-4:
                break

    def reach_out(self, side, spec):
        s = spec["sign"]
        clavicle, upper, lower, hand = spec["arm"]
        reference = self.arm(side)
        held = self.hand_point(side, reference)
        keys, aimed = Keys(), self.aim(side)
        for i, row in enumerate(self.args["poses"]):
            hand_spec, frame = row.get(side+"Hand", {}), row["frame"]
            if "position" in hand_spec:
                name = hand_spec.get("space", "world")
                palm = apply(self.heading, palm_way(side, hand_spec.get("palm")))
                if name in ("pelvis", "chest") and self.share.any():
                    palm = apply(self.lean, palm)
                state = State(self.place(name, hand_spec["position"]), None,
                              np.full(self.n, s*np.radians(hand_spec.get("swivelDegrees", 0.))),
                              palm,
                              "" if name in ("pelvis", "chest") else name, swings=hand_spec.get("swings", False),
                              wrist=(hand_spec.get("wristDegrees", 0.), hand_spec.get("wristSideDegrees", 0.)))
                if i in aimed:
                    elbow, palm, state.wrist, _ = aimed[i]
                    space = self.space(name)
                    state.swivel = np.full(self.n, elbow)
                    state.palm = np.tile(palm, (self.n, 1)) if space is None else apply(space[0], palm)
            elif hand_spec.get("relax") or self.covers(i, upper):
                state = State(held, None, reference.swivel, np.zeros((self.n, 3)), free=True)
            else:
                continue
            keys[frame] = state, row.get("ease", "smooth")
        free = State(held, None, reference.swivel, np.zeros((self.n, 3)), free=True)
        if not keys:
            keys[0] = free, "smooth"

        def evaluate(rows, side=side, free=free):
            point, swivel, palm, _, _, wrist = self.hand_track(side, rows, free)
            return point, None, swivel, palm, wrist
        keys = self.states(keys, side+"-hand", evaluate)
        if not all(state.free for state, _ in keys.values()):
            track = self.hand_track(side, keys, free)
            active = track[3] > 1e-6
            asked = self.asked(side, active, keys)
            if self.seen:
                there = points(self.seen, self.sk, side+"-hand")
                miss = np.linalg.norm(there-track[0], axis=1)
                if (self.on_body(keys, free, side) > 0).any() and miss[active].max() > 1e-4:
                    # Solving the request again tells where the skin kept the hand out.
                    self.surfaced[side+"-hand"] = moved = self.solved_again().surfaced.get(side+"-hand", np.zeros((self.n, 3)))
                    miss = np.linalg.norm(there-track[0]-moved, axis=1)
                self.clamps[side+"-hand"] = np.where(active & (track[4] > 1e-6) & ~(self.detoured(side) & ~asked), miss, 0.)
                return
            free_joints = self.r[:, list(spec["arm"])].copy()
            self.ways = {self.args["poses"][i]["frame"]: v[3] for i, v in aimed.items()}
            self.reach_hand(side, *track, self.windows(side+"-hand"))
            # Keeping the arm out of the body solves it again, with the forearm turned the way that was chosen.
            self.surface(side, track, free_joints, self.on_body(keys, free, side), self.on_body(keys, free, side, loose=True))
            self.ways = {}
            self.untangle(side, asked)
            self.unwring(side, track[3], free_joints[:, 3])

    def unwring(self, side, grip, free):
        """A wrist hardly turns about the forearm, the two bones of the forearm do. They take that part over, and a nearly straight
        arm gives the upper arm what is too much for them. No joint changes its place and no hand its attitude.

        free is the wrist of the arm that nobody moves. It keeps the roll that its clip gave it, and the two fade into each other.
        """
        _, upper, lower, hand = SIDES[side]["arm"]
        active = np.flatnonzero(grip > 1e-6)
        along, above = (self.rest[j]/np.linalg.norm(self.rest[j]) for j in (hand, lower))
        share = wound(self.r[active, hand], along)-(1.-grip[active])*roll(free[active], along)
        self.r[active, lower], self.r[active, hand] = pronate(self.r[active, lower], self.r[active, hand], along, share)
        turned = np.degrees(wound(self.r[active, lower], along))
        spare = np.sign(turned)*np.maximum(0., np.abs(turned)-PRONE)*grip[active]
        bent = np.degrees(np.arccos(np.clip(self.r[active, lower] @ along @ along, -1., 1.)))
        # A bent elbow shows where the upper arm points, so it only gives what nobody sees.
        most = np.degrees(np.arcsin(np.minimum(1., ASIDE/np.maximum(bent, ASIDE))))
        spare = np.clip(spare, -most, most)
        if np.abs(spare).max(initial=0.) > 0:
            self.r[active, upper], self.r[active, lower] = pronate(self.r[active, upper], self.r[active, lower], above, np.radians(spare))

    def on_body(self, keys, free, side, loose=False):
        """How far each frame belongs to a place on the body. Near a place in the scene and near a free arm it fades out.

        With loose a free arm counts as well: what is left over there are the places in the scene.
        """
        if not self.args.get("surface", True):
            return np.zeros(self.n)
        frames, states, _ = self.patient(keys).rows(self.args, self.n, free if self.based else None)
        i, w, _, _ = locate(frames, self.delay.get(side+"-arm", self.t))
        mine = np.array([0. if s.fixed or s.swings or s.free and not loose else 1. for s in states])
        return ease(3.*(mine[i]+(mine[np.minimum(i+1, len(frames)-1)]-mine[i])*w))

    def surface(self, side, track, joints, share, loose):
        """Put a hand that would end inside the trunk onto its skin, and turn the elbow until the forearm is out as well.

        Authors place a palm from the joints and cannot see how thick the body is. A hand outside keeps its place to the bit,
        and so does one at a place in the scene, where loose is 0.
        """
        if not (share > 0).any():
            return
        ids, (point, swivel, *rest), lifts = list(SIDES[side]["arm"]), track, np.ones(self.n, bool)
        world, xyz = forward(self.r, self.p, self.sk, self.rest)
        trunk = motion_surface.Trunk(world, xyz)
        while True:
            busy, moved, turned, deep = np.flatnonzero(share > 0), np.zeros((self.n, 3)), np.zeros(self.n), np.zeros(self.n)
            before = None
            for _ in range(SURFACE+1):
                rows = motion_surface.arm_gaps(trunk, world[busy], xyz[busy], side, busy)
                deep[busy] = motion_surface.excess(-rows[1][0], motion_surface.FOREARM)*share[busy]
                before = deep.copy() if before is None else before
                shift, turn_by = self.way_out(side, rows, world, xyz, busy, share[busy])
                if shift is None or _ == SURFACE:
                    break
                shift, turn_by = shift*loose[:, None], turn_by*loose
                moved, turned = moved+shift, turned+turn_by*lifts
                self.r[:, ids] = joints
                self.reach_hand(side, point+moved, swivel+turned, *rest, self.windows(side+"-hand"))
                forward(self.r, self.p, self.sk, self.rest, SIDES[side]["hand"], (world, xyz))
                # What was outside and did not move is still there.
                busy = np.flatnonzero((share > 0) & ((np.abs(shift).max(axis=1) > 0) | (turn_by != 0)))
                if not len(busy):
                    break
            # An elbow that cannot bring the forearm out, as of a straight arm, stays where it is.
            vain = np.zeros(self.n, bool)
            for a, b, _ in ranges(np.abs(turned), 1e-3):
                vain[a:b] = deep[a:b].max() > max(.01, .6*before[a:b].max())
            if not vain.any():
                break
            lifts &= ~vain
            self.r[:, ids] = joints
            self.reach_hand(side, *track, self.windows(side+"-hand"))
            forward(self.r, self.p, self.sk, self.rest, SIDES[side]["hand"], (world, xyz))
        if moved.any():
            self.surfaced[side+"-hand"] = moved

    def way_out(self, side, rows, world, xyz, busy, share):
        """How a hand and its elbow have to move for the skin of the arm to leave the trunk, or nothing if it is out."""
        _, upper, _, hand = SIDES[side]["arm"]
        (palm, out, _), (fore, away, spot) = rows
        # A forearm deep in the trunk comes out in front, where arms pass, unless its hand is behind the back.
        ahead = world[busy, 0, :, 2]
        behind = np.sum((xyz[busy, hand]-xyz[busy, 0])*ahead, axis=1)
        front = 2.*ease((-fore-.025)/.03)*ease((behind+.08)/.06)
        away = _unit(away+ahead*front[:, None], away)
        push = motion_surface.excess(-palm, motion_surface.HAND)*share
        left = motion_surface.excess(-fore, motion_surface.FOREARM)*share
        if max(push.max(), left.max()) < 5e-4:
            return None, None
        shift, turn_by = np.zeros((self.n, 3)), np.zeros(self.n)
        shift[busy] = out*push[:, None]
        # The elbow runs on a circle around the line from the shoulder to the wrist.
        start, line = xyz[busy, upper], _unit(xyz[busy, hand]-xyz[busy, upper], away)
        gain = np.sum(np.cross(line, spot-start)*away, axis=1)
        # What the hand takes along needs no turn.
        left = np.maximum(0., left-np.sum(shift[busy]*away, axis=1))
        turn_by[busy] = np.clip(gain*left/(gain**2+.03**2), -.15, .15)
        # A hand whose way led through the body has farther to go around it, so it starts early and takes its time.
        return np.stack([smooth(v) for v in shift.T], axis=1), smooth(turn_by)

    def solved_again(self):
        if self.again is None:
            self.again = Solver(self.args, self.given, self.n, self.sourced)
            self.again.run()
        return self.again

    def arm(self, side):
        """The reference arm under the current chest."""
        clavicle, upper, lower, hand = SIDES[side]["arm"]
        rotation, origin = chain(*self.chest, self.r, (clavicle,), self.rest)
        field = [apply(inv(rotation) @ self.chest[0], v*[SIDES[side]["sign"], 1., 1.]) for v in ARM_BEND]
        return Limb(rotation, origin+apply(rotation, self.rest[upper]), self.r[:, upper], self.r[:, lower],
                    self.rest[lower], self.rest[hand], field, [0., 0., -1.], (.97, .9995))

    def hand_point(self, side, limb):
        return limb.end+apply(limb.mid @ self.r[:, SIDES[side]["arm"][3]], SIDES[side]["palm"])

    def hand_track(self, side, keys, free):
        frames, states, modes = self.patient(keys).rows(self.args, self.n, free if self.based else None)
        times = self.delay.get(side+"-arm", self.t)
        points = np.array([s.point for s in states])
        point, i, w = self.travel(frames, points, modes, times, [s.fixed for s in states])
        after, at = np.minimum(i+1, len(frames)-1), np.arange(self.n)
        swivels, palms = np.array([s.swivel for s in states]), np.array([s.palm for s in states])
        gap = unwound(np.angle(np.exp(1j*(swivels[after, at]-swivels[i, at]))), i)
        grip, loose = np.array([0. if s.free else 1. for s in states]), np.array([s.swings for s in states])
        if len(frames) > 1:
            # Hands swing around the shoulder: half chord, half circle. An arm that only swings along keeps its length.
            shoulder = self.chest[1]+apply(self.chest[0], [SIDES[side]["sign"]*.165, .232, -.004])
            a, b = points[i, at]-shoulder, points[after, at]-shoulder
            la, lb = np.linalg.norm(a, axis=1, keepdims=True), np.linalg.norm(b, axis=1, keepdims=True)
            angle = one_way(vector(_swing(a, b)), i)
            x = w[:, None]
            arc = apply(matrix(angle*x), a/np.maximum(la, 1e-6))*(la+(lb-la)*x)
            point = point+np.where(loose[i] & loose[after], 1., .5)[:, None]*(arc-(a+(b-a)*x))
        pull = grip*~loose
        wrists = np.array([np.broadcast_to(s.wrist, (self.n, 2)) for s in states], float)
        return (point, swivels[i, at]+gap*w, self.between(palms[i, at], palms[after, at], w, i),
                grip[i]+(grip[after]-grip[i])*w, pull[i]+(pull[after]-pull[i])*w,
                wrists[i, at]+(wrists[after, at]-wrists[i, at])*w[:, None])

    def between(self, a, b, w, segment):
        """Directions that turn evenly from one to the other. Straight across, two opposite ones would swap in a single frame."""
        la, lb = np.linalg.norm(a, axis=1, keepdims=True), np.linalg.norm(b, axis=1, keepdims=True)
        x, both = w[:, None], (la > 1e-6) & (lb > 1e-6)
        angle = one_way(vector(_swing(np.where(both, a, [0., 0., 1.]), np.where(both, b, [0., 0., 1.]))), segment)
        return np.where(both, apply(matrix(angle*x), a/np.maximum(la, 1e-6))*(la+(lb-la)*x), a+(b-a)*x)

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

    def reach_hand(self, side, point, swivel, palm, grip, pull, wrist, windows):
        clavicle, upper, lower, hand = SIDES[side]["arm"]
        active = grip > 1e-6
        bent, self.bending = active & (np.abs(wrist).max(axis=1) > 1e-9), None
        if bent.any():
            # The palm stays where it is asked to be. The forearm makes room for the bent wrist.
            straight = self.r[:, hand].copy()
            self.r[bent, hand] = (wrist_bend(side, *wrist.T) @ straight)[bent]
            self.bending = wrist, straight, wrist_bend(side, *wrist.T)
        # The shoulder girdle follows a long reach.
        limb = self.arm(side)
        joint = self.chest[1]+apply(self.chest[0], self.rest[clavicle])
        way = apply(inv(self.chest[0]), point-joint)
        way[:, 1] = np.maximum(way[:, 1], -.15*np.linalg.norm(way, axis=1))
        stretch = np.linalg.norm(point-limb.origin, axis=1)/(limb.full+.07)
        full = vector(_swing(np.tile(self.rest[upper], (self.n, 1)), way))
        share = yielding(np.linalg.norm(full, axis=1), np.radians(20.)*ease((stretch-.6)/.45)*pull)
        self.r[active, clavicle] = (matrix(full*share[:, None]) @ self.r[:, clavicle])[active]
        limb = self.arm(side)
        top, mid, turned, miss = self.grasp(side, limb, point, swivel, palm, grip, windows)
        if np.abs(palm).max() > 0 and (miss[active] > .002).any():
            # The place comes first. A palm direction that would pull the hand away is given up around there.
            plain = self.grasp(side, limb, point, swivel, palm*0., grip, windows)[3]
            wish = np.ones(self.n)
            for _ in range(4):
                lost = np.flatnonzero(active & (miss > plain+.002))
                if not len(lost):
                    break
                wish = np.minimum(wish, ease((np.abs(self.t[:, None]-lost).min(axis=1)-1.)/12.))
                top, mid, turned, miss = self.grasp(side, limb, point, swivel, palm*wish[:, None], grip, windows)
        # An arm that only swings along has no place to reach.
        self.clamps[side+"-hand"] = np.where(active & (pull > 1e-6), miss, 0.)
        self.r[active, upper] = (inv(limb.parent) @ top)[active]
        self.r[active, lower] = (inv(top) @ mid)[active]
        self.r[active, hand] = (inv(mid) @ turned)[active]

    def asked(self, side, active, keys):
        """Frames in which the request itself decides where this hand is."""
        asked = np.zeros(self.n, bool)
        for frame, (state, mode) in keys.items():
            asked[frame] = not state.free
        for row in self.windows(side+"-hand"):
            asked[row["startFrame"]:row["endFrame"]] = True
        asked[[0, -1]] = True
        return asked | ~active

    def detoured(self, side):
        """Frames in which the arm swings over directly, as the report says. Solving the request again decides it: there the
        straight way has to whirl the arm by the same rule, and the delivered arm has to take the very same way over."""
        frames, claims = np.zeros(self.n, bool), [row for row in self.detours if row["joint"] == side+"-hand"]
        if not claims:
            return frames
        ids = list(SIDES[side]["arm"])
        for row in self.solved_again().detours:
            span = slice(row["startFrame"], row["endFrame"])
            if row in claims and np.abs(self.seen["local_rot_mats"][span][:, ids]-self.again.r[span][:, ids]).max() < 1e-3:
                frames[span] = True
                self.confirmed.append(dict(row))
        return frames

    def over(self, local, a, b):
        """The joints on the direct way from frame a to frame b, leaving and arriving at their own speed."""
        whole = vector(inv(local[a]) @ local[b])
        into = vector(inv(local[a-1]) @ local[a]) if a else 0.*whole
        out = vector(inv(local[b]) @ local[b+1]) if b+1 < self.n else 0.*whole
        into, out = (v*np.minimum(1., 8./np.maximum(np.degrees(np.linalg.norm(v, axis=1, keepdims=True)), 1e-9))
                     for v in (into, out))
        u = np.arange(b-a+1)[:, None, None]/(b-a)
        way = local[a] @ matrix(whole*(u*u*(3.-2.*u))+(into*(u*(1.-u)**2)-out*(u*u*(1.-u)))*(b-a))
        way[-1] = local[b]
        return way

    def untangle(self, side, asked):
        """A straight hand path may run through the shoulder while the body walks past it, and the arm whirls.

        Between keys the path is ours, so the joints then swing over directly. A fast move that the keys
        ask for stays: the detour has to be at least twice as fast as the direct way.
        """
        ids = list(SIDES[side]["arm"])
        for _ in range(16):
            local = self.r[:, ids]
            speed = angles(local).max(axis=1)
            speed[asked[:-1] & asked[1:]] = 0.
            spike = int(speed.argmax())
            if speed[spike] <= .8*SNAP:
                return
            low = int(np.flatnonzero(asked[:spike+1])[-1])
            high = spike+1+int(np.flatnonzero(asked[spike+1:])[0])
            best = None
            a, b = spike, spike+1
            while a > low or b < high:
                a, b = max(low, a-1), min(high, b+1)
                way = self.over(local, a, b)
                peak = float(angles(way).max())
                if best is None or peak < best[0]:
                    best = peak, a, b, way
                if peak <= 25.:
                    break
            if best is None or best[0] > .5*speed[spike]:
                asked[[spike, spike+1]] = True
                continue
            _, a, b, way = best
            # Where the hand cannot follow its straight way either, the arm is on the way over already.
            short, wide = self.clamps.get(side+"-hand", np.zeros(self.n)) > .005, (a, b)
            while a > low and short[a]:
                a -= 1
            while b < high and short[b]:
                b += 1
            if (a, b) != wide:
                way = self.over(local, a, b)
            # One way over instead of several that cut into each other.
            cut = [row for row in self.detours if row["joint"] == side+"-hand" and row["startFrame"] <= b and a < row["endFrame"]]
            if cut:
                a = min(a, *(row["startFrame"]-1 for row in cut))
                b = max(b, *(row["endFrame"] for row in cut))
                way = self.over(local, a, b)
                self.detours = [row for row in self.detours if row not in cut]
            self.r[a+1:b, ids] = way[1:-1]
            if b > a+1:
                self.detours.append(dict(joint=side+"-hand", startFrame=a+1, endFrame=b))

    def grasp(self, side, limb, point, swivel, palm, grip, windows):
        """The wrist depends on where the palm faces and the palm on the forearm, so this repeats until both agree."""
        _, _, lower, hand = SIDES[side]["arm"]
        wrist, offset, last, sides = self.r[:, hand], SIDES[side]["palm"], None, 0.
        turned, before = limb.mid @ wrist, 0.
        for k in range(16):
            top, mid, end, _ = limb.solve(point-apply(turned, offset), swivel, grip)
            along = _unit(end-limb.origin-apply(top, self.rest[lower]), limb.axis)
            turned = mid @ wrist
            face = _unit(Limb.across(apply(turned, [0., -1., 0.]), along), limb.bend)
            wish = Limb.across(palm, along)
            size = np.linalg.norm(wish, axis=1)
            if last is None:
                last = steady(signed(along, face, _unit(wish, face)), size)
                sides = branches(last, self.ways)
            else:
                last = steady(signed(along, face, _unit(wish, face)), size, last)
            roll = np.clip(last+sides, -ROLL, ROLL)*ease(size/.5)
            if k > 5:
                # Where place and palm chase each other they meet half way.
                roll = (roll+before)/2
            before = roll
            mid = matrix(along*(roll*.5)[:, None]) @ mid
            turned = self.hold_grip(matrix(along*roll[:, None]) @ turned, windows)
        return top, mid, turned, np.linalg.norm(end+apply(turned, offset)-point, axis=1)

    def hold_grip(self, natural, windows):
        """A hand in contact keeps its angle to the object while the wrist can still follow."""
        result = natural.copy()
        for spec in windows:
            a, b = spec["startFrame"], spec["endFrame"]-1
            space = self.space(spec["object"])
            fixed = (np.tile(natural[a], (self.n, 1, 1)) if space is None
                     else space[0] @ (space[0][a].T @ natural[a]))
            if self.bending and np.ptp(self.bending[0][a:b+1], axis=0).max() > 1e-6:
                # A wrist that the poses inside bend further turns the hand on what it holds.
                _, straight, bend = self.bending
                fixed = fixed @ (inv(straight[a]) @ inv(bend[a]) @ bend @ straight[a])
            x = np.maximum(a-self.t, self.t-b)
            weight = ease(1.-np.maximum(0., x)/10.)
            turn_vector = vector(inv(result) @ fixed)
            weight *= yielding(np.linalg.norm(turn_vector, axis=1), np.radians(50.))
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

    def contacts(self):
        return [dict(c, anchor=np.asarray(c["anchor"]).round(9).tolist()) for c in self.holds]

    def legs_before_chest(self):
        self.chest = chain(self.r[:, 0], self.p, self.r, (1, 2, 3), self.rest)
        self.legs()


def scene(args, base=None, n=None, sourced=None):
    """The request up to its pelvis. Enough to ask where a foot stands and where the body faces at any frame."""
    solver = Solver(args, base, n or max(args.get("frames", 0), args["poses"][-1]["frame"]+1), sourced or {})
    solver.pelvis()
    solver.heading = body(solver.yaw)
    solver.chest = chain(solver.r[:, 0], solver.p, solver.r, (1, 2, 3), solver.rest)
    return solver


def solve(args, base, n, sourced):
    """Rotations and pelvis, the contacts in them, and the frames in which an arm swings over directly."""
    solver = Solver(args, base, n, sourced)
    r, p = solver.run()
    # No degrees at all: it lies across the hand and stays like that.
    leans = [dict(object=row["name"], startFrame=hold["startFrame"], lean=[] if hold.get("rigid") else hold["lean"])
             for row in solver.args.get("objects", ()) for hold in row.get("held", ()) if hold.get("lean")]
    return r, p, solver.contacts(), solver.detours, leans


def trace(args, base, n, sourced, tracks, detours=()):
    """What the request wished for and how far the delivered file stays from it. Quick, because nothing is solved,
    unless the report claims that an arm took a detour."""
    solver = Solver(args, base, n, sourced, tracks, detours)
    _, p = solver.run()
    return dict(contacts=solver.contacts(), clamps=solver.clamps, surfaced=solver.surfaced, lowered=solver.lowered, stepped=solver.stepped, gaze=solver.gaze, path=p,
                yaw=solver.yaw, lean=solver.lean, share=solver.share, rolls=solver.rolls, shuffles=solver.shuffles,
                pulled=solver.pulled, moved=solver.moved if solver.based else np.ones(n, bool), detours=solver.confirmed,
                base=(solver.base_r, solver.base_p) if solver.based else None)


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


def wrist_angles(tracks, sk, side, frame):
    """Degrees this hand is bent towards its palm and towards its thumb, measured against a straight one."""
    _, _, lower, hand = SIDES[side]["arm"]
    straight, offset = sk.relaxed_hands_rest_pose.numpy()[hand].astype(float), (sk.neutral_joints[hand]-sk.neutral_joints[lower]).numpy().astype(float)
    arm = tracks["posed_joints"][frame, hand]-tracks["posed_joints"][frame, lower]
    # The forearm as the hand sees it, now and with a straight wrist.
    now, rest = (v/np.linalg.norm(v) for v in (tracks["global_rot_mats"][frame, hand].T @ arm, straight.T @ offset))
    return [float(np.degrees(np.arctan2(sign*now[k], abs(now[0]))-np.arctan2(sign*rest[k], abs(rest[0])))) for sign, k in ((1, 1), (-1, 2))]


def replay(data, sk):
    return pose_tracks(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), sk, FPS)


def measure(args, data, sk, contacts, tracks=None, trace=None):
    """Errors of every authored target and contact, on the saved motion, in real metres of the scene."""
    tracks = tracks or replay(data, sk)
    n, size = len(tracks["root_positions"]), args.get("characterScale", 1.)
    objects = object_tracks(args.get("objects", ()), n, carried_by(tracks, sk))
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
        # Footsteps the engine placed itself are its own means, not something the caller asked for.
        for key, joint in LIMBS.items() if "auto" not in row else ():
            if "position" not in row.get(key, {}):
                continue
            frame = row["frame"]
            goal = world(row[key].get("space", "world"), row[key]["position"], [frame])[0]
            # A held foot with a raised heel is asked for by the place where it stands.
            goal = next((at[frame] for a, b, at in (trace["rolls"].get(joint, ()) if trace else ()) if a <= frame < b and frame in at), goal)
            # A body that tips over takes the feet and palms of its own space along.
            leans = trace is not None and row[key].get("space") in ("pelvis", "chest") and trace["share"][frame] > 0
            if leans and key.endswith("Foot"):
                goal = goal+along(trace["lean"][[frame]], tracks["global_rot_mats"][[frame], SIDES[joint.split("-")[0]]["leg"][2]])[0]
            out = trace["surfaced"][joint][frame] if trace and joint in trace["surfaced"] else np.zeros(3)
            error = float(np.linalg.norm(track[joint][frame]-goal-out))*size
            rows.append(dict(frame=frame, joint=joint, errorMetres=round(error, 6), toleranceMetres=TARGET,
                             passed=error <= TARGET))
            if (moved := round(float(np.linalg.norm(out))*size, 3)) > 0:
                rows[-1]["movedToSkinMetres"] = moved
            if "palm" in row[key]:
                turned, side = tracks["global_rot_mats"][frame], joint.split("-")[0]
                yaw = Rotation.from_matrix(turned[0]).as_euler("YXZ", degrees=True)[0]
                if trace is not None and abs((yaw-trace["yaw"][frame]+180.) % 360.-180.) > 1.:
                    yaw = trace["yaw"][frame]         # Upside down or lying, the angles alone do not tell the heading.
                way = body(yaw) @ palm_way(side, row[key]["palm"])
                facing = -turned[SIDES[side]["arm"][3]][:, 1] @ (trace["lean"][frame] @ way if leans else way)
                rows[-1]["palmDegrees"] = round(float(np.degrees(np.arccos(np.clip(facing, -1., 1.)))), 1)
                rows[-1]["palmFaces"] = named(-(body(yaw).T @ turned[SIDES[side]["arm"][3]])[:, 1])
            if "thumb" in row[key]:
                side, name = joint.split("-")[0], row[key].get("space", "world")
                turned, wish = tracks["global_rot_mats"][frame, SIDES[side]["arm"][3]], np.array(row[key]["thumb"], float)
                base, wish = objects[name][0][frame] if name in objects else np.eye(3), wish/np.linalg.norm(wish)
                thing, hold = next(iter(gripped(args, side, frame)), (None, None))
                if hold and hold.get("lean") and name != thing["name"]:
                    # What the hand holds is there to be measured.
                    way = objects[thing["name"]][0][frame] @ np.array(thing["points"], float)
                    lean, tip, _ = laid(side, turned, way)
                    points_to, rows[-1]["leansInFist"] = base.T @ way*tip/np.linalg.norm(way), round(lean)
                    if frame > hold["startFrame"]:
                        # Where the hand takes it, it points as it stood there. An askew grip is told on its own.
                        rows[-1]["passed"] = rows[-1]["passed"] and bool(points_to @ wish >= np.cos(np.radians(ASTRAY)))
                elif any("points" in o and o["name"] == name for o in args.get("objects", ())):
                    # The hand that closes around it. A handle may lie askew in the fist.
                    lean, _ = leant(side, base.T @ turned, wish, lean_of(hold))
                    points_to, rows[-1]["leansInFist"] = base.T @ turned @ leaning(side, lean) @ THUMB, round(lean)
                else:
                    points_to = base.T @ turned @ THUMB
                rows[-1]["thumbDegrees"] = round(float(np.degrees(np.arccos(np.clip(points_to @ wish, -1., 1.)))), 1)
                rows[-1]["thumbPoints"] = points_to.round(2).tolist()
                if thing and "leansInFist" in rows[-1]:
                    rows[-1]["tipMissMetres"] = round(float(np.linalg.norm(points_to-wish)*np.linalg.norm(thing["points"])), 2)
            for k, name in enumerate(("wristDegrees", "wristSideDegrees")):
                if name in row[key]:
                    rows[-1][name] = round(float(wrist_angles(tracks, sk, joint.split("-")[0], frame)[k]), 1)
    pinned = []
    for row in contacts:
        span = np.arange(row["startFrame"], row["endFrame"])
        if "stands" in row:
            # What stands is the ball under a raised heel, the heel under raised toes.
            spec = SIDES[row["joint"].split("-")[0]]
            heel = tracks["posed_joints"][:, spec["leg"][2]]+apply(tracks["global_rot_mats"][:, spec["leg"][2]], SOLE[0])
            stood = np.where(row["heel"][:, None], heel, tracks["posed_joints"][:, spec["toe"]])
            drift = np.linalg.norm(stood[span]-row["stands"][span], axis=1)*size
        else:
            drift = np.linalg.norm(track[row["joint"]][span]-world(row["object"], row["anchor"], span), axis=1)*size
        pinned.append(dict({k: row[k] for k in ("joint", "object", "startFrame", "endFrame", "declared", "toleranceMetres", "pivot") if k in row},
                           anchor=[round(v*size, 9) for v in row["anchor"]],
                           maxDriftMetres=round(float(drift.max()), 6), driftFrame=int(span[drift.argmax()]),
                           passed=bool(drift.max() <= row["toleranceMetres"])))
    return rows, pinned


def contact_labels(args, values, sk, contacts):
    """Measured support, plus held feet that are on the floor or on a named object that stands still."""
    labels = values["foot_contacts"].copy()
    tracks = replay(values, sk)
    speed = np.linalg.norm(np.gradient(tracks["posed_joints"], axis=0), axis=-1)*FPS
    objects = object_tracks([row for row in args.get("objects", ()) if "held" not in row], len(speed))
    if args.get("groundMetres"):
        labels = contact_mask(tracks["posed_joints"], sk, FPS, args["groundMetres"])
    half = labels.shape[1]//2
    air = np.zeros(len(speed), bool)
    for row in args.get("ballistic", ()):
        air[row["startFrame"]+1:row["endFrame"]] = True
    labels[air] = False
    named = [dict(joint=part, object="world", startFrame=row["frame"], endFrame=row["frame"]+1)
             for row in args["poses"] for part in supports(row)]
    held = [row for row in measure(args, values, sk, contacts, tracks)[1] if row["passed"]]
    for row in (*held, *named):
        if not row["joint"].endswith("foot"):
            continue
        left = row["joint"].startswith("left")
        span = np.zeros(len(speed), bool)
        span[row["startFrame"]:row["endFrame"]] = True
        span &= ~air
        if row["object"] not in objects:
            span &= np.abs(points(tracks, sk, row["joint"])[:, 1]-args.get("groundMetres", 0.)) < FLOOR
        else:
            r, p = objects[row["object"]]
            moving = np.abs(np.gradient(p, axis=0)).max(axis=1)+np.abs(np.gradient(r, axis=0)).max(axis=(1, 2))
            span &= moving < 1e-5
        ids = list(sk.left_foot_joint_idx if left else sk.right_foot_joint_idx)[:half]
        for c, j in enumerate(ids):
            labels[span & (speed[:, j] < .15), c if left else half+c] = True
    return labels


def kept_labels(labels, xyz, clip):
    """The support that the base clip had, in every frame in which the edit moved nothing."""
    if clip["sourceFps"] != FPS or not clip["source"].endswith(".npz"):
        return labels
    data = arrays(source(clip["source"], {".npz"}))
    old, joints = data.get("foot_contacts"), data.get("posed_joints")
    if old is None or joints is None or old.shape != (len(joints), labels.shape[1]) or joints.shape[1:] != xyz.shape[1:]:
        return labels
    part = slice(clip["startFrame"], clip["startFrame"]+len(xyz))
    old, joints = old[part], joints[part]
    if len(old) != len(labels):
        return labels
    same = np.abs(joints-xyz).max(axis=(1, 2)) < 1e-5
    return np.where(same[:, None], old.astype(labels.dtype), labels)


def ranges(values, limit):
    edges = np.flatnonzero(np.diff(np.r_[False, values > limit, False])).reshape(-1, 2)
    return [(int(a), int(b), int(a+values[a:b].argmax())) for a, b in edges]


def pace(args, root):
    """Pelvis speed per frame, seen from whatever moves along with it, such as the car it sits in."""
    step = np.linalg.norm(np.diff(root, axis=0), axis=1)
    for r, p in object_tracks([row for row in args.get("objects", ()) if "held" not in row], len(root)).values():
        carried = p[1:]+apply(r[1:] @ inv(r[:-1]), root[:-1]-p[:-1])
        step = np.minimum(step, np.linalg.norm(root[1:]-carried, axis=1))
    step = np.r_[step, step[-1:]]*FPS
    return np.convolve(np.pad(step, 1, mode="edge"), np.full(3, 1/3), mode="valid")


def suspicious(args, tracks, sk, trace):
    """Moves that meet every number and still look broken: snapping joints, twisted legs, a flying pelvis."""
    root, turned = tracks["root_positions"], tracks["global_rot_mats"]
    n, flights = len(root), [(row["startFrame"], row["endFrame"]) for row in args.get("ballistic", ())]
    size = args.get("characterScale", 1.)                     # Speeds are judged by leg length and told in real metres.
    snap, speed = angles(tracks["local_rot_mats"][:, BODY]), pace(args, root)
    if trace["base"] is not None:
        # Only the edit is judged here, not what the base already does.
        snap = np.where(snap > angles(trace["base"][0][:, BODY])+10., snap, 0.)
        speed = np.where(speed > pace(args, trace["base"][1])+.5, speed, 0.)
    told = []
    for _, _, peak in sorted(ranges(snap.max(axis=1), SNAP), key=lambda row: -snap[row[2]].max()):
        bone = int(snap[peak].argmax())
        if len(told) == 3 or any(bone == other and abs(peak-frame) < 10 for other, frame in told):
            continue                                   # One joint in one move is one thing to look at.
        told.append((bone, peak))
        yield -.9, peak, (f"{sk.bone_order_names[BODY[int(snap[peak].argmax())]]} turns {snap[peak].max():.0f} degrees "
                          f"from frame {peak} to {peak+1}. Look at it. Give the move more frames or a pose between.")
    near = np.array([any(a-15 <= t <= b+15 for a, b in flights) for t in range(n)])
    fast = np.where(near & (speed < SPRINT), 0., speed)
    if fast.max() > RUN:
        peak = int(fast.argmax())
        yield -.8, peak, f"The pelvis moves at {fast[peak]*size:.1f} m/s at frame {peak}. " + (
            "No person is that fast. Use more frames." if fast[peak] > SPRINT else
            f"A fast walk reaches {2*size:.2g}. Use more frames, or mark the flights of a run, jump or fall in ballistic.")
    for name, on in (("pitchDegrees", "to carry on over the head"), ("rollDegrees", "to carry on the same way round")):
        keys = [(row["frame"], row["pelvis"][name]) for row in args["poses"] if name in row.get("pelvis", {})]
        for (a, first), (b, last) in zip(keys, keys[1:]):
            step, up = last-first, 360.*round((first+last)/720.)
            if 180 < abs(step) < 360 and winding(step) == step and (first-up)*(last-up) < 0 and min(abs(first-up), abs(last-up)) > SEAM:
                yield -.4, (a+b)//2, (f"pitchDegrees goes from {first:g} back to {last:g} through upright between frames {a} and {b}, "
                                      f"as written. Write {last-math.copysign(360, step):g} {on}.").replace("pitchDegrees", name)
    ahead, air = turned[:, 0, :, 2], np.zeros(n, bool)
    for a, b in flights:
        air[a:b+1] = True
    for side, spec in SIDES.items():
        foot = spec["leg"][2]
        toes = turned[:, foot, :, 2]
        planted = np.linalg.norm(np.gradient(tracks["posed_joints"][:, foot], axis=0), axis=1)*FPS < .1
        planted &= trace["moved"] & ~air & (turned[:, 0, 1, 1] > .6) & (np.hypot(toes[:, 0], toes[:, 2]) > .5)
        apart = np.degrees(np.arctan2(ahead[:, 0]*toes[:, 2]-ahead[:, 2]*toes[:, 0],
                                      ahead[:, 0]*toes[:, 0]+ahead[:, 2]*toes[:, 2]))
        apart = np.where(planted, np.abs(apart), 0.)
        if apart.max() > TWIST:
            peak = int(apart.argmax())
            yield -.7, peak, (f"The {side} foot stays planted while the pelvis faces {apart[peak]:.0f} degrees away "
                              f"from it at frame {peak}. Add a {side}Foot key with a new place and yawDegrees.")


def holder(args, contacts, joint, frame):
    """What keeps a hand or foot where it is at this frame, and how to let go."""
    for row in contacts:
        if row["joint"] == joint and row["startFrame"] <= frame < row["endFrame"]:
            a, b = row["startFrame"], row["endFrame"]
            if row["declared"] == "contact":
                return f"Its contact window {a} to {b} holds it there. End the window before it moves"
            return (f"The poses {a} to {b-1} list {joint} in support at the same place, which holds it there. "
                    "Leave it out of the pose where it lifts")
    return ""


def grips(args, tracks, sk):
    """How each thing lies in the hand that takes it: how far its handle is from the palm, and how far askew in the fist."""
    carrier, size, n = carried_by(tracks, sk), args.get("characterScale", 1.), len(tracks["root_positions"])
    objects, rows = object_tracks(args.get("objects", ()), n, carrier), []
    for row in args.get("objects", ()):
        for hold in row.get("held", ()):
            if not hold["joint"].endswith("hand"):
                continue
            f, (turned, at) = hold["startFrame"], objects[row["name"]]
            r, p = carrier(hold["joint"])
            rows.append(dict(object=row["name"], joint=hold["joint"], startFrame=f, endFrame=min(hold["endFrame"], n),
                             handleToPalmMetres=round(float(np.linalg.norm(p[f]-at[f]))*size, 3)))
            spot = turned[f].T @ (p[f]-at[f])*size+home_of(row)
            if "points" in row:
                # A long handle may be taken anywhere along it.
                long, gap = np.array(row["points"], float), turned[f].T @ (p[f]-at[f])*size
                along = float(np.clip(gap @ long/(long @ long), 0., 1.))
                rows[-1]["handleToPalmMetres"] = round(float(np.linalg.norm(gap-along*long)), 3)
                if along*np.linalg.norm(long) > .05:
                    rows[-1]["alongHandleMetres"] = round(along*float(np.linalg.norm(long)), 2)
            boxes = [np.array([box["boxMin"], box["boxMax"]], float) for box in args.get("obstacles", ()) if box.get("object") == row["name"]]
            if any(np.linalg.norm(np.maximum(np.maximum(low-spot, spot-high), 0.)) < .06 for low, high in boxes):
                rows[-1]["onItsSide"] = True
            if hold.get("snap") and f:
                jump = float(np.linalg.norm((at[f]-at[f-1])-(p[f]-p[f-1])))*size
                if jump > .05:
                    rows[-1]["snapMetres"] = round(jump, 3)
            if hold.get("hangs"):
                rows[-1]["hangs"] = True
            elif "points" in row:
                # Where it points and where its tip is, in every pose that it is held in.
                long = np.array(row["points"], float)
                rows[-1]["poses"] = [dict(frame=k, points=(turned[k] @ long/np.linalg.norm(long)).round(2).tolist(), tip=(at[k]*size+turned[k] @ long).round(2).tolist())
                                     for k in [p["frame"] for p in args["poses"] if f <= p["frame"] < hold["endFrame"]][:40]]
                way = turned[f] @ np.array(row["points"], float)
                _, tip, fits = laid(hold["joint"][:-5], r[f], way, lean_of(hold))
                if fits and tip < 0:
                    rows[-1]["tipAt"] = "little finger"
                rows[-1]["askewDegrees"] = round(min(leant(hold["joint"][:-5], r[f], v, lean_of(hold))[1] for v in (way, -way)), 1)
    return rows


def swung(args, tracks, sk):
    """Long things that go much farther round between two poses than those poses are apart: the hand took the long way."""
    n, rows = len(tracks["root_positions"]), []
    moving = object_tracks(args.get("objects", ()), n, carried_by(tracks, sk))
    for row in args.get("objects", ()):
        for hold in row.get("held", ()) if "points" in row else ():
            frames = [p["frame"] for p in args["poses"] if hold["startFrame"] <= p["frame"] < min(hold["endFrame"], n)]
            if not hold["joint"].endswith("hand") or hold.get("hangs"):
                continue
            way = moving[row["name"]][0] @ (np.array(row["points"], float)/np.linalg.norm(row["points"]))
            step = np.degrees(np.arccos(np.clip((way[1:]*way[:-1]).sum(axis=1), -1., 1.)))
            for a, b in zip(frames, frames[1:]):
                went, apart = float(step[a:b].sum()), float(np.degrees(np.arccos(np.clip(way[a] @ way[b], -1., 1.))))
                if went > 190. and went > apart+100.:
                    rows.append((-.5, f"{row['name']!r} swings {went:.0f} degrees round between frames {a} and {b}, though it points only {apart:.0f} degrees "
                                 "further there. If that is not meant, the hand took the long way: add a pose between them with thumb on the short way, or turn palm or swivelDegrees."))
    return sorted(rows)[:2]


def report(args, values, sk, trace):
    """Compact numbers, one-line warnings and the frames worth looking at."""
    tracks, size = replay(values, sk), args.get("characterScale", 1.)
    targets, contacts = measure(args, values, sk, trace["contacts"], tracks, trace)
    ground, names = args.get("groundMetres", 0.), {v: k for k, v in LIMBS.items()}
    n = len(tracks["root_positions"])
    placed = {row["frame"] for row in args["poses"] if "auto" in row}
    warnings, look, clamped, vital = [], [row["frame"] for row in args["poses"] if "auto" not in row], [], []
    for joint, short in trace["clamps"].items():
        short = short*size
        for a, b, peak in ranges(short, .005):
            clamped.append(dict(joint=joint, startFrame=a, endFrame=b, maxShortfallMetres=round(float(short[peak]), 4),
                                peakFrame=peak))
            look.append(peak)
            if clamped[-1]["maxShortfallMetres"] > TARGET:
                vital.append(peak)
                held = holder(args, contacts, joint, peak)
                side, limb = joint.split("-")
                top, mid, end = tracks["posed_joints"][peak, list(SIDES[side]["arm" if limb == "hand" else "leg"])[-3:]]
                folded = (top-mid) @ (end-mid)/(np.linalg.norm(top-mid)*np.linalg.norm(end-mid)) > .34
                held_at = tracks["posed_joints"][peak, SIDES[side]["arm"][1]]-points(tracks, sk, joint)[peak] if limb == "hand" else end-top
                where = (f"too close to the {'shoulder' if limb == 'hand' else 'hip'} by {short[peak]:.2f} m: the "
                         f"{'elbow' if limb == 'hand' else 'knee'} cannot fold further, so it stops {np.linalg.norm(held_at)*size:.2f} m from it" if folded else
                         f"{short[peak]:.2f} m out of reach")
                thing = next((row["name"] for row in args.get("objects", ()) for hold in row.get("held", ())
                              if hold["joint"] == joint and hold["startFrame"] <= peak < hold["endFrame"]), None)
                if thing:
                    # Only a hand that the body leaves behind. One that was sent too far is told so.
                    last = max((row["frame"] for row in args["poses"] if row["frame"] <= peak and "position" in row.get(names[joint], {})), default=peak)
                    thing = float(np.linalg.norm(tracks["root_positions"][peak]-tracks["root_positions"][last]))*size > .15 and thing
                warnings.append((-short[peak], f"{names[joint]} is {where} at frame {peak} "
                                 f"(frames {a} to {b-1}). "+(held+", or move the pelvis." if held else f"It holds {thing!r} and stays at its last place "
                                                             "while the body goes on. Give it a position with space chest or pelvis there, so that it comes along."
                                                             if thing else "Move the pelvis or the target.")))

    def stretched(joint, frame):
        return any(c["joint"] == joint and c["startFrame"] <= frame < c["endFrame"] and
                   c["maxShortfallMetres"] > TARGET for c in clamped)

    def alike(row, name, limit):
        return [r for r in targets if r["joint"] == row["joint"] and r.get(name, 0.) > limit]

    def turned_off(row, name, limit):
        """The same shortfall in many poses is told once, at the worst of them."""
        rows = alike(row, name, limit)
        return bool(rows) and row is max(rows, key=lambda r: r[name])

    def others(row, name, limit):
        rows = [r for r in alike(row, name, limit) if r is not row]
        told = ", ".join(f"{r['frame']} ({r[name]:.0f})" for r in rows[:6])
        return f" (and at {told}{' and more' if len(rows) > 6 else ''})" if rows else ""
    for row in targets:
        if row["errorMetres"] > TARGET and not stretched(row["joint"], row["frame"]):
            warnings.append((-1., f"{names[row['joint']]} at frame {row['frame']} misses its position by "
                             f"{row['errorMetres']:.2f} m." + (
                                 " Its contact window holds it somewhere else." if any(
                                     c["joint"] == row["joint"] and c["startFrame"] <= row["frame"] < c["endFrame"]
                                     for c in contacts) else "")))
        spec = next(p for p in args["poses"] if p["frame"] == row["frame"]).get(names[row["joint"]], {})
        for name in ("wristDegrees", "wristSideDegrees"):
            if name in row and abs(row[name]-spec[name]) > WRIST:
                warnings.append((-.05, f"The {names[row['joint']]} wrist is at {name} {row[name]:.0f} at frame {row['frame']}, not at "
                                 f"{spec[name]:.0f}. What the hand holds or a fast move keeps it. Ask for less, or let go first."))
        if turned_off(row, "palmDegrees", PALM):
            warnings.append((-.05, f"The {names[row['joint']]} palm faces {row['palmDegrees']:.0f} degrees away from the "
                             f"asked direction at frame {row['frame']}{others(row, 'palmDegrees', PALM)}, it faces {row['palmFaces']}. Its place comes first, and a forearm "
                             "turns about 85 degrees. Take what it faces, another swivelDegrees, or turn the body."))
        if turned_off(row, "thumbDegrees", AIM):
            thing = next((r["name"] for r, hold in gripped(args, row["joint"].split("-")[0], row["frame"]) if hold["startFrame"] == row["frame"]), None)
            warnings.append((-.06 if row["passed"] else -1., f"{'What' if 'leansInFist' in row else 'The thumb side of'} the {names[row['joint']]}{' holds' if 'leansInFist' in row else ''} misses the asked direction by {row['thumbDegrees']:.0f} degrees at "
                             f"frame {row['frame']}{others(row, 'thumbDegrees', AIM)}, it points to {row['thumbPoints']}. " + (
                                 f"It lies as it stood when the hand took it at frame {row['frame']}. Turn it there with its keys, let the hold snap, or "
                                 f"take it with space {thing!r} and thumb = its points." if thing and "leansInFist" in row else
                                 "That is the nearest that elbow, forearm and wrist come to it at this "
                                 "place. Move the hand away from the shoulder or to the side that it points to, or turn the body.")))
        elif row.get("tipMissMetres", 0.) > .15:
            warnings.append((-.1, f"What the {names[row['joint']]} holds points {row['thumbDegrees']:.0f} degrees off at frame {row['frame']}, and its tip is {row['tipMissMetres']:.2f} m "
                             "from where that direction puts it. If the tip has to hit something there, move or turn the hand until tipMissMetres is small."))
    warnings.extend(swung(args, tracks, sk))
    held = grips(args, tracks, sk)
    for row in held:
        look.append(row["startFrame"])
        side, thing = row["joint"].split("-")[0]+"Hand", row["object"]
        if "snapMetres" in row:
            warnings.append((-.5, f"snap pulls {thing!r} {row['snapMetres']:.2f} m into the {side} within frame {row['startFrame']}. Start the hold where the "
                             f"clip starts, or leave snap out and put the hand on the thing: {{\"position\": [0,0,0], \"space\": \"{thing}\"}}."))
        if row["handleToPalmMetres"] > .05 and not row.get("onItsSide"):
            warnings.append((-.5, f"The {side} takes {thing!r} at frame {row['startFrame']} from {row['handleToPalmMetres']:.2f} m away, and it floats "
                             f"beside the palm from then on. Put the hand on it in that pose: {{\"position\": [0,0,0], \"space\": \"{thing}\"}}, or let "
                             "the hold start when the hand is there. A big thing that is held at its side is fine: give it a box in obstacles."))
        elif row.get("askewDegrees", 0.) > GRIP:
            warnings.append((-.45, f"{thing!r} lies {row['askewDegrees']:.0f} degrees askew in the {side} from frame {row['startFrame']} on. In the pose "
                             f"that takes it give the hand space {thing!r} and thumb = its points, or the opposite for a reversed grip."))
        elif "tipAt" in row:
            warnings.append((-.2, f"{thing!r} lies the other way round in the {side} from frame {row['startFrame']} on: its tip leaves the fist at the little finger, "
                             f"so thumb points its other end. That is right for a reversed grip. If it is not meant, turn {thing!r} around where it is taken, "
                             f"or take it with space {thing!r} and thumb = its points."))
    for row in contacts:
        look.extend((row["startFrame"], row["endFrame"]-1))
        if not row["passed"] and not stretched(row["joint"], row["driftFrame"]):
            warnings.append((-1., f"{row['joint']} drifts {row['maxDriftMetres']:.3f} m at frame {row['driftFrame']} "
                             f"while it should stay on {row['object']}."))
    for row in args["poses"]:
        goal = row.get("pelvis", {}).get("position")
        if goal and any(f["startFrame"] < row["frame"] < f["endFrame"] for f in args.get("ballistic", ())):
            gap = float(np.linalg.norm(tracks["root_positions"][row["frame"]]-goal))*size
            if gap > TARGET:
                warnings.append((-.6, f"The pelvis position at frame {row['frame']} is {gap:.2f} m off, because "
                                 "gravity decides the path inside a flight. Move the take-off, the landing or their frames."))
    for weight, peak, text in suspicious(args, tracks, sk, trace):
        warnings.append((weight, text))
        vital.extend((peak, min(n-1, peak+1)))
    for i in range(len(args["poses"])-1):
        if "pelvis" in shared(args["poses"], i):
            a, b = args["poses"][i]["frame"], args["poses"][i+1]["frame"]
            slide = float(np.linalg.norm(tracks["root_positions"][b]-tracks["root_positions"][a]))*size
            if slide > .1:
                warnings.append((-.2, f"The pelvis slides {slide:.2f} m on its support between frames {a} and {b}. "
                                 "Repeat the position if the person should sit still."))
    moved = [row for row in trace["shuffles"].items() if any(
        row[0] == (part["joint"], part["endFrame"]-1) for part in implied(args))]
    for (joint, frame), (gap, near) in sorted(moved, key=lambda row: -row[1][0])[:2]:
        warnings.append((-.35, f"The {joint.replace('-', ' ')} is in support up to frame {frame}, but its place there is {gap:.2f} m away from where "
                         f"it stands, so it slides or hops. To keep it, write position [{near[0]:.3f}, {near[1]:.3f}, {near[2]:.3f}] there: a foot turns over "
                         "its ball, so a raised heel or a new yawDegrees moves the place under the ankle. If it should step, leave it out of support while it moves."))
    lowered = trace["lowered"]*size
    if lowered.max(initial=0.) > .01:
        peak = int(lowered.argmax())
        joint, frame = trace["pulled"]
        stands = holder(args, contacts, joint, frame)
        warnings.append((-.01, f"The pelvis was lowered {lowered[peak]:.2f} m at frame {peak}, because the body moves on "
                         f"while the {joint.replace('-', ' ')} still stands at frame {frame}. " + (
                             stands+", or lower the pelvis key." if stands else
                             "Let it step earlier, shorten the step or lower the pelvis key.")))
    stepped = trace["stepped"]*size
    if stepped.max(initial=0.) > EASY*size:
        peak = int(stepped.argmax())
        warnings.append((-.15, f"The pelvis sinks {stepped[peak]:.2f} m at frame {peak}, because the planned steps reach far "
                         f"there. An ordinary walk takes {.02*size:.2f} to {.05*size:.2f} m. Place the feet nearer to the body, or give the way more frames."))
        vital.append(peak)
    feet = {side: points(tracks, sk, side+"-foot") for side in SIDES}
    low = (np.minimum(feet["left"][:, 1], feet["right"][:, 1])-ground)*size
    toes = np.min([tracks["posed_joints"][:, s["toe"], 1]+apply(tracks["global_rot_mats"][:, s["toe"]], TOE)[:, 1]
                   for s in SIDES.values()], axis=0)*size-ground*size
    if low.min() < -.01:
        warnings.append((-.5, f"A foot is {-low.min():.2f} m below the floor at frame {int(low.argmin())}. "
                         "Raise its position or set groundMetres."))
    elif toes.min() < -.01:
        peak = int(toes.argmin())
        warnings.append((-.5, f"The toes are {-toes.min():.3f} m below the floor at frame {peak}, because a raised heel turns over the "
                         f"ball. Raise that foot position by {-toes.min():.3f} m, or list the foot in support with its flat place in "
                         "the poses around it and change only pitchDegrees."))
    low = np.minimum(low, toes)
    for side in SIDES:
        rows = [(row["frame"], row[side+"Foot"]) for row in args["poses"] if "position" in row.get(side+"Foot", {}) and "auto" not in row]
        for (a, one), (b, other) in zip(rows, rows[1:]):
            turn = one.get("swivelDegrees", 0.)
            if "swivelDegrees" not in other and abs(turn) >= 20 and abs(turn) > 3*(b-a):
                warnings.append((-.2, f"The {side} knee turns back by {abs(turn):.0f} degrees between frames {a} and {b}, because the "
                                 f"{side}Foot key at frame {b} has no swivelDegrees, which means 0. Repeat {turn:g} to keep the knee."))
                break
    for side, foot in feet.items():
        frames = [row["frame"] for i, row in enumerate(args["poses"])
                  if "position" in row.get(side+"Foot", {}) or "pose" in row or i == 0 and "base" not in args]
        for a, b in zip(frames, frames[1:]):
            far = float(np.hypot(*(foot[b]-foot[a])[[0, 2]]))
            # A foot passes the other one, so in planned steps it travels twice the length of a step.
            if far > (2*STRIDE+.1 if {a, b} & placed else .95) and not any(f["startFrame"] < b and a < f["endFrame"] for f in args.get("ballistic", ())):
                warnings.append((-.3, f"The {side} foot travels {far*size:.2f} m in one step between frames {a} and {b}. "
                                 "Add poses with shorter steps."))
    for i, point in trace["gaze"].items():
        frame = args["poses"][i]["frame"]
        turned = tracks["global_rot_mats"][frame, 6]
        ray = point-tracks["posed_joints"][frame, 6]-turned @ EYES
        error = float(np.degrees(np.arccos(np.clip(turned[:, 2] @ ray/max(np.linalg.norm(ray), 1e-9), -1., 1.))))
        if error > 12.:
            x, y, z = tracks["global_rot_mats"][frame, 3].T @ ray
            side, tilt = np.degrees(np.arctan2(x, z)), np.degrees(np.arctan2(y, np.hypot(x, z)))
            where, limit, way = ((f"{abs(side):.0f} degrees to the {'left' if side > 0 else 'right'}", NECK_YAW, "Turn")
                                 if abs(side) > NECK_YAW or abs(tilt) <= NECK_PITCH else
                                 (f"{abs(tilt):.0f} degrees {'up' if tilt > 0 else 'down'}", NECK_PITCH, "Tilt"))
            warnings.append((-.1, f"The head stops {error:.0f} degrees short of lookAt at frame {frame}. The point lies "
                             f"{where} of the chest, the neck reaches {limit:.0f}. {way} the pelvis or spine {error:.0f} "
                             "degrees towards it, or choose a point nearer to where the chest faces."))
    flights = []
    for row in args.get("ballistic", ()):
        a, b = row["startFrame"], row["endFrame"]
        path = trace["path"][a:b+1, 1]*size
        rise = float(path.max()-path[0])
        flights.append(dict(startFrame=a, endFrame=b, riseMetres=round(rise, 4),
                            launchSpeedMetresPerSecond=round(float((path[-1]-path[0])/(b-a)*FPS+GRAVITY*(b-a)/2/FPS), 4)))
        if rise > .6:
            warnings.append((-.2, f"The flight {a} to {b} rises {rise:.2f} m. People reach about 0.3 to 0.5 m. "
                             "Shorten the window."))
    warnings.sort(key=lambda row: row[0])
    look.extend(row["frame"] for row in targets if not row["passed"])
    frames, room = sorted({int(f) for f in look if 0 <= f < n}-set(vital)), 16-len(set(vital))
    if len(frames) > room:
        frames = [frames[round(i*(len(frames)-1)/max(1, room-1))] for i in range(room)]
    frames = sorted({*frames, *vital})
    clamped = sorted(clamped, key=lambda row: -row["maxShortfallMetres"])[:24]
    clamped.sort(key=lambda row: row["startFrame"])
    surfaced = []
    for joint, out in trace["surfaced"].items():
        moved = np.linalg.norm(out, axis=1)*size
        surfaced.extend(dict(joint=joint, startFrame=a, endFrame=b, maxMovedMetres=round(float(moved[peak]), 3), peakFrame=peak)
                        for a, b, peak in ranges(moved, .005))
    named = [{k: row[k] for k in ("frame", "name", "support") if k in row} for row in args["poses"] if "auto" not in row]
    return dict(schema=SCHEMA_ID, poses=named, passed=sound(targets, contacts, clamped), **(dict(held=held) if held else {}),
                warnings=[text for _, text in warnings[:10]], targets=targets, contacts=contacts, reach=clamped,
                **(dict(surface=surfaced) if surfaced else {}), ballistic=flights, pelvisLoweredMetres=round(float((lowered+stepped).max(initial=0.)), 4),
                minFootHeightMetres=round(float(low.min()), 4), reviewFrames=frames)
