"""Key poses to a SOMA 77 clip: monotone curves, two-bone IK, contacts. Y up, +Z forward, +X left, metres."""
from copy import copy
from functools import lru_cache
import hashlib
import json
import math
import pickle
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from compose import FPS, load_clip, promote, skeleton
from engine import arrays
from motion_edit import _swing, _unit, edited_indices, pronate, roll, wound
import motion_alive
import motion_cpu_placement
import motion_flight
import motion_geometry_cache
import motion_hits
import motion_lean
from motion_library import real
import motion_on_clip
import motion_readback
import motion_rules
import motion_surface
from motion_keys import DIGITS, LIMBS, PIN, SCHEMA_ID, SPACES, TARGET, implied, relative, shared, sound, supports
from motion_quality import PALM as PALM_OFFSET, contact_mask, pose_tracks
from motion_solids import Solid, known
from motion_steps import EASY, HEEL, STRIDE, TOE_AHEAD, TOE_UP, leaps, rolled
from motion_throw import home_of, waits
from plugin import source

GRAVITY = 9.81
ANKLE = .071                                  # ankle height of a flat foot on Kimodo ground
SOLE = np.array([[0., -ANKLE, -.055], [0., -ANKLE, .132]])              # heel and ball below a level ankle
TOE = np.array([0., -.020, .066])                                       # toe tip from the toe joint
SIDES = dict(left=dict(sign=1., arm=(11, 12, 13, 14), leg=(67, 68, 69), toe=70, hand=range(11, 39),
                       fingers=range(15, 39), palm=np.array(PALM_OFFSET["left"])),
             right=dict(sign=-1., arm=(39, 40, 41, 42), leg=(72, 73, 74), toe=75, hand=range(39, 67),
                        fingers=range(43, 67), palm=np.array(PALM_OFFSET["right"])))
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
# A look down, degrees below the front of the chest: so far the neck goes alone, of the rest it takes this share, and so much the eyes add at most. The chest helps
# from `bow` on, by this share and no more than that, where no pose says how far it leans. Recorded people who look at the floor have the head 21 degrees below the
# chest (39 in one of twenty), and the chest 26 degrees down. So at `stops` the neck waits until the eyes are `near` degrees short of the place, and only then goes on.
GAZE = dict(neck=20., share=.43, eyes=25., bow=25., bows=.45, most=20., stops=38., near=12.)
# Degrees that a forearm turns about itself, and how far an elbow may then seem to bend sideways.
PRONE, ASIDE = 85., 6.
ROLL = 1.6                                    # radians that forearm and hand turn together to bring a palm round
# Degrees that a foot turns about its shin before the knee goes along, that a bent knee turns about the shin, and the farthest that
# the solver swings a knee by itself.
SPLAY, SCREW, OUT = 35., 15., 40.
# A held foot turns from here on. A support that moves less than this is rather a slip of the author than a step.
TURNED, SHUFFLE = 3., .12
SAME = .005                                    # metres within which two poses write the same place for a foot
WEAPON = .2                                   # metres from the handle to the tip of what strikes instead of the hand that holds it
GIRDLE = 3.                                   # degrees per frame that a collarbone moves to help a reach
REACH_FRAMES = 14, 32                         # time for a hanging hand to reach, up to a metre
THUMB = np.array([0., 0., 1.])                 # the thumb side of either hand: where a blade leaves the fist
FACE = np.array([0., -1., 0.])                 # where the palm of either hand looks
# Degrees that a handle lies diagonally in the fist, its tip towards the fingers. A sword that points on along the arm does so.
LEAN = -10., 50.
LINGER = 8                                    # frames
TOES = 68.                                    # degrees that toes bend against a raised heel
LANDS = 3                                     # frames in which a hand that a pose only names comes down to the place that the next one writes
GRIP, AIM = 30., 20.                          # degrees that a handle may lie askew in the fist, and that an aimed fist may miss
ASTRAY = 45.                                  # beyond this the thing points somewhere else, and the pose is not met
AT_EASE = 15.                                 # what an ankle does without any help
HIP = 55.                                     # degrees that a thigh turns about itself on film, the most that a knee may ask of it
AROUND, AWAY = .14, 8                         # metres that a foot in the air goes around the other leg, frames to get there
GIVE = .003                                   # metres that such a change may cost in reach or in an obstacle
SEEN = .01                                     # metres of one leg in the other that nobody sees
KNEE = .05                                     # radius of a knee
FOOT = .3                                     # metres beyond the ankle in which a leg can touch anything, with room to spare
PARTED = {}                                   # the legs of the last requests, kept apart
# The fields of a pose that decide a joint.
PART_FIELDS = {**{j: ("spine",) for j in SPINE}, **{j: ("head",) for j in range(4, 11)},
               **{j: (side+"Hand",) for side in SIDES for j in SIDES[side]["arm"]}, **{SIDES[side]["toe"]: (side+"Foot",) for side in SIDES}}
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

def tangents(frames, leaving, arriving, eases, flow=(False, False), struck=None):
    """Monotone cubic slopes. Curves pass through keys without stopping and never overshoot them.

    leaving[i] and arriving[i] are the step of segment i, seen at its first and at its last key.
    They differ only when the two keys live in spaces that move against each other.
    flow says of the first and the last key whether the movement is under way there. Otherwise it begins and ends at rest.
    struck tells for the keys at which a blow lands how much faster than on the whole way it arrives, and what of that it keeps.
    """
    h = np.diff(frames).astype(float)[:, None]
    first, last = leaving/h, arriving/h
    slopes = np.zeros((len(frames), leaving.shape[1]))
    for i in range(1, len(h)):
        a, b = last[i-1], first[i]
        w1, w2 = 2*h[i]+h[i-1], h[i]+2*h[i-1]
        same = a*b > 1e-18
        slopes[i] = np.where(same, (w1+w2)/np.where(same, w1/np.where(same, a, 1.)+w2/np.where(same, b, 1.), 1.), 0.)
    for open_end, outer, inner, way in ((flow[0], 0, 1, first), (flow[1], -1, -2, last)):
        if open_end and len(h):
            # As if the curve went on evenly beyond this key.
            slopes[outer] = np.sign(way[outer])*np.clip(1.5*np.abs(way[outer])-.5*np.abs(slopes[inner]), 0., 3.*np.abs(way[outer]))
    start, stop = slopes[:-1].copy(), slopes[1:].copy()
    for i, mode in enumerate(eases[:len(h)]):
        if mode == "linear":
            start[i], stop[i] = first[i], last[i]
        elif mode == "accelerate":
            start[i], stop[i] = 0., 2*last[i]
        elif mode == "decelerate":
            start[i], stop[i] = 2*first[i], 0.
        elif mode == "strike":
            # A blow does not slow down before it meets what it hits.
            stop[i] = 1.8*last[i]
    for i, blow in (struck or {}).items():
        if not isinstance(blow, tuple):
            # This key has a speed of its own, as long as the way on either side is long enough for it.
            if len(blow) == leaving.shape[1]:
                for side, way in ((stop, last[i-1:i]), (start, first[i:i+1])):
                    if len(way):
                        side[i-1 if side is stop else i] = blow*min(1., 3.*np.linalg.norm(way)/max(np.linalg.norm(blow), 1e-9))
            continue
        gain, keep = blow
        if i:
            stop[i-1] = gain*last[i-1]
        if i < len(h):
            into = stop[i-1] if i else 0.*first[i]
            start[i] = np.where(into*first[i] > 0, np.sign(into)*np.minimum(keep*np.abs(into), 2.5*np.abs(first[i])), 0.)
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


def follow(frames, steps, eases, times, slopes=None, flow=(False, False)):
    """Displacement from the key that opens each segment."""
    i, w, a, b = locate(frames, times)
    if len(frames) == 1:
        return i, np.zeros((len(times), steps.shape[1]))
    start, stop = tangents(frames, steps, steps, eases, flow)
    if slopes:
        limit = 3.*np.abs(steps)/np.diff(frames)[:, None]
        for frame, (into, out) in slopes.items():
            k = int(np.searchsorted(frames, frame))
            if k:
                stop[k-1] = np.where(into*steps[k-1] > 0, np.clip(into, -limit[k-1], limit[k-1]), 0.)
            if k < len(steps):
                start[k] = np.where(out*steps[k] > 0, np.clip(out, -limit[k], limit[k]), 0.)
    return i, steps[i]*w[:, None] + start[i]*a[:, None] + stop[i]*b[:, None]


def unrolled(way, speed):
    """How fast a rotation vector `way` has to change for the thing to turn with this speed, both in the axes of the world."""
    size = np.linalg.norm(way)
    if size < 1e-6:
        return speed
    axis, half = way/size, size/2.
    part = max(0., half/np.tan(half)) if half < 1.57 else 0.
    return part*speed+(1.-part)*axis*(axis @ speed)-half*np.cross(axis, speed)


def through(frames, eases, times, way, turns=0, flow=(False, False), struck=None):
    """What is done of the way from key to key in every frame, (frames, channels).

    way(k, t) is all of segment k as the frames t see it. Like a place it goes on through a key with its speed, so that nothing
    rests there unless the ease says so. turns is 1 for rotation vectors in the axes of the world, -1 in those of the turning thing.
    """
    i, w, a, b = locate(frames, times)
    whole, leaving, arriving = [None]*len(times), [], []
    for k in range(len(frames)-1):
        span = np.flatnonzero(i == k)
        at = np.unique(np.r_[frames[k], span, frames[k+1]])
        rows = way(k, at)
        leaving.append(rows[np.searchsorted(at, frames[k])])
        arriving.append(rows[np.searchsorted(at, frames[k+1])])
        for t, row in zip(span, rows[np.searchsorted(at, span)]):
            whole[t] = row
    whole, leaving, arriving = np.array(whole), np.array(leaving), np.array(arriving)
    start, stop = tangents(frames, leaving, arriving, eases, flow, struck)
    if turns:
        for k, step in enumerate(arriving):
            most = 3.*np.linalg.norm(step)/(frames[k+1]-frames[k])
            stop[k] = unrolled(turns*step, stop[k])
            stop[k] *= min(1., most/max(np.linalg.norm(stop[k]), 1e-12))
    return whole*w[:, None]+start[i]*a[:, None]+stop[i]*b[:, None]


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


def settle(frames, steps, n, ratio=.05, cap=1.5, stop=None):
    """A damped follow-through after each key where this channel comes to rest."""
    extra = np.zeros((n, steps.shape[1]))
    size = np.abs(steps).max(axis=1)
    for k in range(1, len(frames)):
        moving = [frames[j] for j in range(k, len(steps)) if size[j] > 1e-6]
        until = int(moving[0]) if moving else n
        if stop is not None:
            until = min(until, stop)
        begin, room = int(frames[k]), until-int(frames[k])
        if size[k-1] < 1e-6 or room < 10:
            continue
        x = np.arange(min(room, n-begin), dtype=float)
        wave = np.sin(x*2*np.pi/16)*np.exp(-x/7)*ease((room-x)/6)
        extra[begin:begin+len(x)] += wave[:, None]*np.clip(steps[k-1]*ratio, -cap, cap)
    return extra


# ---------------------------------------------------------------- inputs

def read_base(args, native=None, *, selection=None):
    if "base" not in args:
        return None, None
    spec = {k: v for k, v in args["base"].items() if k != "blendFrames"}
    r, p, meta = load_clip(spec, native=native, selection=selection)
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


def reach_frames(here, there):
    """Frames a hanging hand needs to reach a target, both points in reference metres."""
    least, most = REACH_FRAMES
    return int(least+(most-least)*min(1., float(np.linalg.norm(here-there))))


def named(way):
    """A direction in words, seen from a person that faces +Z."""
    k = int(np.abs(way).argmax())
    return (("left", "right"), ("up", "down"), ("forward", "backward"))[k][int(way[k] < 0)]


def directed(palm):
    """Is this palm asked for as a direction, the way it lies on a door, and not as a word?"""
    return isinstance(palm, (list, tuple))


def palm_way(side, name):
    """Where a palm should face, seen from the pelvis heading. No name gives no wish, and a direction is worked out by Solver.aim."""
    s, name = SIDES[side]["sign"], None if directed(name) else name
    return np.array(dict(down=(0., -1., 0.), up=(0., 1., 0.), inward=(-s, 0., 0.), outward=(s, 0., 0.),
                         forward=(0., 0., 1.), backward=(0., 0., -1.)).get(name, (0., 0., 0.)))


def wrist_bend(side, flex, aside):
    """A hand bent towards its palm and then towards its thumb, seen from the forearm. Degrees, any matching shapes."""
    s = SIDES[side]["sign"]
    angles = np.stack(np.broadcast_arrays(np.multiply(-s, aside), np.multiply(-s, flex)), axis=-1).astype(float)
    return Rotation.from_euler("YZ", angles.reshape(-1, 2), degrees=True).as_matrix().reshape(*angles.shape[:-1], 3, 3)


def bent(side, hands, along, straight):
    """Degrees that these hands are bent to the palm and to the thumb, the forearm pointing along. As motion_interaction measures a wrist."""
    return bent_to(side, apply(inv(hands), along), straight)


def bent_to(side, now, straight):
    """The same for forearms that point along now, as the hand sees them."""
    s = SIDES[side]["sign"]
    turned = lambda v: np.degrees(np.arctan2(v[..., 1], s*v[..., 0]))  # noqa: E731
    raised = lambda v: np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))  # noqa: E731
    return turned(now)-turned(straight), raised(straight)-raised(now)


def stretched(flex, aside, ranges, power):
    """How far a bend is out of a rounded region around the straight wrist: 1 on its edge. ranges are its ends to the back and the palm, the little finger
    and the thumb. A wrist that is bent both ways at once reaches less far in each of them."""
    parts = [np.abs(v)/np.where(v < 0, -np.minimum(low, -1.), np.maximum(high, 1.)) for v, (low, high) in zip((flex, aside), ranges)]
    return (parts[0]**power+parts[1]**power)**(1./power)


def initial_height(spec, ground=0.):
    """World height of an implicit first pelvis. A whole borrowed pose carries its own height."""
    pose = spec["poses"][0].get("pose", {})
    size = spec.get("characterScale", 1.)
    if "source" in pose and pose.get("bodyPart", "fullbody") == "fullbody":
        return float(read_poses(dict(poses=[spec["poses"][0]]))[0][1][1])*size
    return preset(pose.get("preset", "stand"))["height"]*size+ground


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


def tracks_of(args, n, carrier=None):
    """Where every thing of a request is, over time. What flies needs to know the floor and what stands in its way."""
    return object_tracks(args.get("objects", ()), n, carrier, motion_flight.floors(args))


def object_tracks(objects, n, carrier=None, world=None):
    """Rigid transforms per frame. A local point sits at origin + its offset while degrees is 0.

    carrier tells where a hand, the chest or the pelvis is, or None while nobody knows yet. What such a part holds stays
    where it was taken until then. world has the floors for things that fly.
    """
    result = {}
    for row in objects:
        origin = np.asarray(row.get("origin", (0., 0., 0.)), float)
        axis = np.asarray(row.get("axis", (0., 1., 0.)), float)
        tracks, ends = [], [e["startFrame"] for e in (*row.get("held", ()), *row.get("flights", ()))]
        for key, default in (("position", origin), ("degrees", 0.)):
            rows = [k for k in row.get("keys", ()) if key in k]
            # A thing stays where it is until somebody takes it. Keys for later say nothing about the time before.
            before = [k for k in rows if ends and k["frame"] <= min(ends)]
            if rows and ends and not before:
                rows = [{"frame": min(ends), key: default}, *rows]
            elif before and len(before) < len(rows):
                rows = [*before, *([dict(before[-1], frame=min(ends))] if before[-1]["frame"] < min(ends) else []), *rows[len(before):]]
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
        known = row.get("track")
        if known:
            # A partner, or a thing that others move as well. Where it is while nobody here holds it has been found already.
            turned, at = (part.copy() for part in known)
        held = row.get("held", ())

        def thrown(first, until):
            """The flights that begin in these frames."""
            for flight in row.get("flights", ()):
                if first <= flight["startFrame"] < until:
                    catch = next((h["joint"] for h in held if h["startFrame"] == flight.get("endFrame")), None)
                    grip = carrier(catch) if carrier and catch else None
                    palm = None if grip is None else lambda f, grip=grip, open_=catch.endswith("hand"): (grip[1][f], -grip[0][f][:, 1]*open_)
                    if not carrier and any(h["endFrame"] == flight["startFrame"] for h in held):
                        continue                  # Nobody knows yet from where it is thrown.
                    motion_flight.launch(row, flight, turned, at, n, world, palm)
        thrown(-1, held[0]["startFrame"] if held else 10**9)
        for k, hold in enumerate(held):
            if k and carrier:
                thrown(held[k-1]["endFrame"], hold["startFrame"])
            a, b = hold["startFrame"], min(hold["endFrame"], n)
            # The next one takes it where this one has it in that very frame, and a throw leaves from there.
            b += b < n and (k+1 < len(held) and held[k+1]["startFrame"] == b or any(flight["startFrame"] == b for flight in row.get("flights", ())))
            by = carrier(hold["joint"]) if carrier else None
            turned[a:], at[a:] = turned[a], at[a]
            if by is None:
                if known:
                    turned[b:], at[b:] = (part[b:] for part in known)
                break
            r, p = by
            side, limits, asked = hold["joint"].split(".")[-1][:-5], lean_of(hold), hold.get("lean") or []
            long = np.array(row["points"], float)/np.linalg.norm(row["points"]) if "points" in row else None
            if hold.get("hangs"):
                # Its weight keeps it as it stood. Only the direction of the handle across the palm turns it.
                yaw = heading(r[a:b] @ THUMB)
                if hold.get("snap"):
                    turned[a], at[a] = matrix(np.array([0., yaw[0], 0.])), p[a]
                spin, spot = matrix((yaw-yaw[0])[:, None]*[0., 1., 0.]), at[a]-p[a]
                turned[a:b], at[a:b] = spin @ turned[a], p[a:b]+spin @ spot
                turned[b:], at[b:] = (part[b:] for part in known) if known else (turned[b-1], at[b-1])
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
            turned[b:], at[b:] = (part[b:] for part in known) if known else (turned[b-1], at[b-1])
        if held and carrier:
            thrown(held[-1]["endFrame"], 10**9)
        if held and carrier and "flights" not in row:
            # Keys after the last hold lead it on from where it was let go, with the speed that the hand gave it.
            b = held[-1]["endFrame"]-1
            for k, (key, track) in enumerate((("position", at), ("degrees", turned))):
                c = next((item["frame"] for item in row.get("keys", ()) if key in item and item["frame"] > b), n)
                if c >= n:
                    continue
                t = np.arange(1, c-b+1)/(c-b)
                w = t*t*(3.-2.*t)
                if k == 0:
                    gone, comes = at[b]-at[max(0, b-1)], tracks[0][min(n-1, c+1)]-tracks[0][c]
                    bend = (c-b)*((t*(1.-t)**2)[:, None]*gone-(t*t*(1.-t))[:, None]*comes)
                    goal = tracks[0]
                    track[b+1:c+1] = track[b]+(goal[c]-track[b])*w[:, None]+bend
                else:
                    goal = matrix(np.radians(tracks[1])*axis/np.linalg.norm(axis))
                    track[b+1:c+1] = track[b] @ matrix(Rotation.from_matrix(track[b].T @ goal[c]).as_rotvec()*w[:, None])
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
    """The long things in this hand at that frame with their holds. One that it passes on or throws just there is still in it and comes last."""
    rows = [(row, hold) for row in args.get("objects", ()) if "points" in row for hold in row.get("held", ())
            if not hold.get("hangs") and hold["joint"] == side+"-hand" and hold["startFrame"] <= frame and (
                frame < hold["endFrame"] or frame == hold["endFrame"] and any(h["startFrame"] == frame for h in (*row["held"], *row.get("flights", ()))))]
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


def object_report(objects, frames, carrier=None, world=None):
    rows = []
    for name, (r, p) in object_tracks(objects, frames, carrier, world).items():
        rows.append(dict(name=name, positions=p.round(6).tolist(),
                         quaternions=Rotation.from_matrix(r).as_quat().round(8).tolist()))
    return dict(schema="ruyi.motion.objects.v1", fps=FPS, frames=frames, unit="m", up="Y",
                quaternionOrder="xyzw", objects=rows)


# ---------------------------------------------------------------- limbs

APART = .08                        # metres from the right ankle to the left one from where on two legs do not cross


def straight(pace=0., carries=1.):
    """How long a leg may get, as a share of its full length: where a planted foot pulls the pelvis down, and from where on the knee opens more slowly.
    People stand with the straighter knee bent by about 5 degrees. Up to rules 63 nobody got below 16.
    pace: metres a second that the hip goes over that foot. A leg that somebody passes over quickly keeps its bend, or the knee would snap.
    carries: 1 for a foot that stands, 0 for one in the air or across the other. A kick that got straighter would flick, and straight legs that cross meet in the thighs."""
    if motion_rules.rule() < 64:
        return .99, .985
    share = carries*(1.-ease((pace-.1)/.3))
    return .99+.008*share, .985+.01*share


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
        if np.ndim(self.cap[0]):
            part.cap = self.cap[0][span], self.cap[1]
        return part

    @staticmethod
    def across(v, axis):
        return v-axis*np.sum(v*axis, axis=-1, keepdims=True)

    def natural(self, axis):
        """Elbows point down, out and back, knees forward. Continuous everywhere a limb can reach."""
        return apply(_swing(self.field, axis), self.lead)

    def solve(self, target, swivel, share):
        motion_cpu_placement.recheck()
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


def round_one_axis(rotations, inside=slice(None)):
    """Rotations as an angle about the axis that they turn about most, whole turns included, and that axis. inside: the frames that say which it is."""
    turn = Rotation.from_matrix(rotations).as_quat()
    axis = np.linalg.eigh(turn[inside, :3].T @ turn[inside, :3])[1][:, -1]
    return np.unwrap(2.*np.arctan2(turn[:, :3] @ axis, turn[:, 3])), axis


def changes_sides(first, last):
    """Whether two rotations turn away from each other by more than half a turn: the short way from one to the other changes sides in one frame then."""
    way = vector(inv(first) @ last)
    return bool(((np.linalg.norm(way[1:], axis=1) > np.pi/2) & ((way[1:]*way[:-1]).sum(1) < 0.)).any())


def apart(first, last, inside):
    """The turn from one rotation to another that both go on turning: an axis in the axes of `first`, the same one in the world, how far to turn about it as a
    rotation vector of the world, and the rotation vector of the rest, which comes after it. inside: the frames from the one key to the other.

    One rotation vector for all of it changes sides after half a turn. It cannot go on beyond a whole turn either: unless the axis is met to a hair, the
    foot tips over there. So what the two turn against each other is counted as an angle about one axis, whole turns included, from the key whose side
    turns less, and what else lies between them stays short."""
    # Not how much a side moves, but how far it gets: what rocks to and fro stands still.
    far = [np.abs(np.ptp(round_one_axis(own[inside] @ own[inside[0]].T)[0][[0, -1]])) for own in (first, last)]
    k = inside[-1 if far[0] > far[1] else 0]
    angle, axis = round_one_axis(first[k] @ inv(first) @ last @ last[k].T, inside)
    angle, own, same = angle-2*np.pi*np.round(angle[k]/(2*np.pi)), first[k].T @ axis, np.zeros(len(first), int)
    rest = vector(matrix(-angle[:, None]*own) @ inv(first) @ last)
    return own, axis, angle[:, None]*axis, np.concatenate((one_way(rest[k::-1], same)[:0:-1], one_way(rest[k:], same)))


def way_round(a, b):
    """The turn from one direction to another in consecutive frames, always round the same side. None where one of them has no length."""
    both = np.minimum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))[:, None] > 1e-6
    return one_way(vector(_swing(np.where(both, a, [0., 0., 1.]), np.where(both, b, [0., 0., 1.]))), np.zeros(len(a), int))


def angles(rotations):
    """Degrees from each frame to the next, (frames-1, ...)."""
    return np.degrees(np.linalg.norm(vector(inv(rotations[:-1]) @ rotations[1:]), axis=-1))


def legs_deep(left, right):
    """How deep one leg is in the other in every frame."""
    return np.maximum(0., motion_readback.legs_inside(left, right).max(axis=(1, 2)))


def smooth(values, mode="edge", **ends):
    """Over eleven frames, so that what is asked for in one frame does not jump."""
    return np.convolve(np.pad(values, 5, mode=mode, **ends), np.r_[1.:7., 5.:0.:-1.]/36., mode="valid")


def _refine_arm_give(give, near, blocked):
    """Keep a proven clear upper bound. A single obstacle graze can cost a whole 5-degree step."""
    edge = near & (give == 5.)
    edge[1:-1] &= (give[:-2] == 0.) | (give[2:] == 0.)
    edge[0] = edge[-1] = False
    if not edge.any():
        return give
    low, high = np.where(edge, 0., give), give.copy()
    for _ in range(5):
        mid = .5*(low+high)
        hit = blocked(mid)
        high[edge & ~hit] = mid[edge & ~hit]
        low[edge & hit] = mid[edge & hit]
    return high


def unhurried(values, most):
    """The least track that is nowhere below values and changes by no more than `most` from one frame to the next. What is slow stays as it is."""
    held = values.copy()
    for k in range(1, min(len(values), int(np.ptp(values)/most)+2)):
        held[k:] = np.maximum(held[k:], values[:-k]-k*most)
        held[:-k] = np.maximum(held[:-k], values[k:]-k*most)
    return held


def held_down(track, frames, most):
    """This track with no more than `most` in these frames, and only slowly more around them, so that it does not go up, down and up again."""
    return np.minimum(track, -unhurried(np.where(frames, -most, -180.), .5))


def calmly(room, t, near):
    """Tracks between 0 and 1 that are no higher than these and change over so many frames, so that nothing jumps where a choice begins or ends."""
    room = np.minimum.accumulate(room-t/near)+t/near
    return ease(np.minimum.accumulate((room+t/near)[::-1])[::-1]-t/near)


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


def offsets_of(sk):
    """Every joint seen from its parent, in the rest pose."""
    rest = sk.neutral_joints.numpy().astype(float)
    return np.array([rest[j]-rest[p] if p >= 0 else rest[j] for j, p in enumerate(sk.joint_parents.tolist())])


def heel_up(rotations):
    """Degrees by which the heel of these feet is higher than the ball, 0 for toes that are up, as far as toes can bend for it."""
    return np.clip(np.degrees(np.arcsin(np.clip(-rotations[:, 1, 2], -1., 1.))), 0., TOES)


def bent_up(shin):
    """Degrees by which an ankle bends the toes up towards the shin, below 0 where it points them. shin is the way from the knee to the ankle as the foot sees
    it: straight down over a flat foot is 0. What the foot tips to its side is no part of it."""
    horizontal = np.hypot(shin[..., 0], shin[..., 2])
    far = np.degrees(np.arctan2(horizontal, -shin[..., 1]))
    return -far*shin[..., 2]/np.maximum(horizontal, 1e-9)


def foot_height(rotation, pitch):
    """Ankle height above the lowest sole point. A raised heel pivots on the ball and leaves the toes flat."""
    return -apply(rotation[:, None], SOLE)[..., 1].min(axis=1)


class State:
    """What one key asks of an effector, as a function of time."""

    def __init__(self, point=None, rotation=None, swivel=None, palm=None, fixed="", free=False, body=False, swings=False, wrist=(0., 0.)):
        self.point, self.rotation, self.swivel, self.wrist = point, rotation, swivel, wrist
        self.palm, self.fixed, self.free, self.body, self.swings, self.tips = palm, fixed, free, body, swings, False
        self.space = fixed                        # A placed foot can follow an object even outside a contact.
        self.placed = False                       # Whether a pose or a contact names the place of this foot itself, not a borrowed pose of the whole leg.
        self.loose = 1.                           # 0 where the request says how the knee turns, 1 where it leaves that open.


def folded(down):
    """Degrees that the neck goes down for a look so far below the front of the chest. The eyes have the rest."""
    if motion_rules.rule() < 64:
        return down
    neck = np.maximum(GAZE["neck"]+GAZE["share"]*(down-GAZE["neck"]), down-GAZE["eyes"])
    # Nineteen of twenty recorded people stop there. What lies before the own feet is seen a little above its middle, before the neck goes farther.
    neck = np.where(neck <= GAZE["stops"], neck, np.maximum(GAZE["stops"], neck-GAZE["near"]))
    return np.where(down <= GAZE["neck"], down, neck)


# ---------------------------------------------------------------- solver

class Solver:
    def __init__(self, args, base, n, sourced, seen=None, detours=(), flown=None):
        """seen are the tracks of a delivered file. Then no limb is solved, its distance to the wish is measured."""
        self.seen, self.detours, self.confirmed, self.given, self.again = seen, list(detours), [], base, None
        if any("held" in row for row in args.get("objects", ())):
            # How things lie in the fist is noted in them. The request of the caller stays as it is.
            args = dict(args, objects=[dict(row, held=[dict(hold) for hold in row["held"]]) if "held" in row else row for row in args["objects"]])
        self.args, self.n, self.sourced, self.based = args, n, sourced, base is not None
        self.soft_arms = None
        # An unmarked saved request uses additive rotations and its original limb paths.
        self.degrees = args.get("base", {}).get("degrees") if self.based else None
        self.stepped_in_clip = {}                 # What each foot does in the clip, its steps there, and how high the higher end of its sole is.
        self.hits = motion_hits.rows(args)
        self.clock = motion_hits.clock(self.hits, n)   # The frame of the request that each delivered frame shows.
        # The scene is in real metres, the solver works in those of the reference skeleton.
        self.size = args.get("characterScale", 1.)
        self.sk, self.t = skeleton(77), np.arange(n, dtype=float)
        rest = self.sk.neutral_joints.numpy().astype(float)
        parents = self.sk.joint_parents.tolist()
        self.rest = np.array([rest[j]-rest[p] if p >= 0 else rest[j] for j, p in enumerate(parents)])
        self.ground = args.get("groundMetres", 0.)
        self.objects = tracks_of(args, n)
        self.flights = sorted((f["startFrame"], f["endFrame"]) for f in args.get("ballistic", ()))
        self.flown = motion_flight.of_file(args, seen) if seen and self.flights else flown
        self.shuffles = {}
        self.holds = [dict(joint=c["joint"], object=c.get("object", "world"), startFrame=c["startFrame"],
                           endFrame=c["endFrame"], toleranceMetres=c.get("toleranceMetres", PIN), declared="contact",
                           **{k: c[k] for k in ("anchor", "turned", "strike", "palm", "swivelDegrees") if k in c})
                      for c in args.get("contacts", ())]
        self.stays = set()                        # Where a foot stands on although one window ends and the next begins: (joint, frame).
        self.stand_through()
        self.held = {row["name"] for row in args.get("objects", ()) if "held" in row}
        self.clamps, self.presets, self.gaits, self.rolls, self.surfaced, self.ways = {}, {}, args.get("gait", ()), {}, {}, {}
        self.astray = {}                          # From where each limb of a delivered file ends to the place that is asked of it.
        self.lead = {}                            # Frames in which hips and chest go ahead of a blow.
        self.wound = slice(None)                  # The frame that tells how far a forearm is turned, for frames in which nobody asks.
        self.asks = ()                            # Frames in which a key says where a palm faces.
        self.loose = {}                           # How open the request leaves each knee, over time.
        self.owned = {}                           # How far each foot is written from the body, over time.
        self.soft = {}                            # From which share of its length on each leg opens more slowly, over time.
        # A scene with partners adds these: a pelvis that another body carries, and how a blow moves this one on top of its poses.
        self.rides, self.impulse, self.pushed = args.get("rides", ()), args.get("impulse", {}), {}
        for i, row in enumerate(args["poses"]):
            pose = row.get("pose")
            if pose is None and i == 0 and not self.based:
                pose = dict(preset="stand")
            if pose and "preset" in pose:
                self.presets[i] = preset(pose["preset"])
                if "standing" in row:
                    self.presets[i]["height"] = row["standing"]
        if self.based:
            self.r, self.p = base[0][:n].astype(float).copy(), base[1][:n].astype(float).copy()
        else:
            start = preset("stand")
            self.r = np.tile(start["joints"], (n, 1, 1, 1))
            self.p = np.tile([0., start["height"]+self.ground, 0.], (n, 1))
        self.base_r, self.base_p = self.r.copy(), self.p.copy()
        # Breath, sway, trailing parts, hits and style. The clock is the frames as the body lives them: it stops on a hit.
        self.life = motion_alive.Life(args, n, self.clock)
        self.clock = self.life.clock
        offsets = {row["part"]: row["frames"] for row in args.get("offsets", ())}
        self.delay = {part: self.late(part, count) for part, count in offsets.items()}

    def under_way(self, frames):
        """Whether these keys begin and end in the middle of a movement, because the request says so of the clip."""
        flow = self.args.get("flow", {})
        return flow.get("start", False) and frames[0] == 0, flow.get("end", False) and frames[-1] >= self.n-1

    def arrival(self, part, frame):
        """When a part that arrives late shows what the pose at this frame asks of it."""
        times = self.delay.get(part)
        return frame if times is None else min(self.n-1, frame+int(np.argmax(times[frame:] >= frame-1e-3))) if (times[frame:] >= frame-1e-3).any() else self.n-1

    def strikes(self, joint):
        """The blows that this hand or foot deals."""
        return [row for row in self.hits if joint in self.dealt(row)]

    def dealt(self, row):
        """What deals a blow: the limbs that move it, and the thing in the hand if it is one."""
        if "by" not in row:
            pose, before = (self.args["poses"][i] for i in (row["pose"], row["pose"]-1))
            things = {o["name"]: [h["joint"] for h in o.get("held", ()) if h["startFrame"] <= row["frame"] < h["endFrame"]] for o in self.args.get("objects", ())}
            if row["part"] is None:
                carried = [o["name"] for o in self.args.get("objects", ()) if np.linalg.norm(o.get("points", 0.)) >= WEAPON and any(j.endswith("hand") for j in things[o["name"]])]
                row["part"] = carried[0] if carried else self.farthest(pose, before)
            row["by"] = [j for j in things.get(row["part"], ()) if j.endswith("hand")] or [row["part"]]
        return row["by"]

    def farthest(self, pose, before):
        """The hand or foot that the pose of a blow moves the farthest way, seen from the pelvis."""
        ways = {}
        for key, joint in LIMBS.items():
            if "position" not in pose.get(key, {}):
                continue
            seen = [self.r[row["frame"], 0].T @ (self.place(row[key].get("space", "world"), row[key]["position"])[row["frame"]]-self.p[row["frame"]])
                    if "position" in row.get(key, {}) else None for row in (pose, before)]
            ways[joint] = .3 if seen[1] is None else float(np.linalg.norm(seen[0]-seen[1]))
        return max(ways, key=ways.get) if ways else "right-hand"

    def struck(self, joint, frames):
        """The keys of this limb at which a blow lands, for its curves."""
        order = {int(f): i for i, f in enumerate(frames)}
        return {order[row["frame"]]: motion_hits.struck(row["kind"]) for row in self.strikes(joint) if row["frame"] in order}

    def throws(self, side, frames, point, struck):
        """Hand keys at which a thing leaves for a known place. There the hand has the speed that the thing needs."""
        for row in self.args.get("objects", ()):
            for flight in row.get("flights", ()):
                hold = next((h for h in row.get("held", ()) if h["endFrame"] == flight["startFrame"] and h["joint"] == side+"-hand"), None)
                if not hold or "endFrame" not in flight:
                    continue
                catch = next((h["joint"] for h in row["held"] if h["startFrame"] == flight["endFrame"]), None)
                goal = flight.get("to")
                if goal is None and catch:
                    # The place that the pose of the catch writes for that hand.
                    spec = next((p.get(catch.split("-")[0]+"Hand", {}) for p in self.args["poses"] if p["frame"] == flight["endFrame"]), {}) if catch.endswith("hand") else {}
                    goal = self.place(spec.get("space", "world"), spec["position"])[flight["endFrame"]]*self.size if "position" in spec and spec.get("space") != row["name"] else None
                if goal is None:
                    continue
                for k, frame in enumerate(frames):
                    if frame == flight["startFrame"] and k:
                        speed = motion_flight.push(flight, point[k, frame]*self.size, goal, flight["endFrame"]-frame)/FPS/self.size
                        a, b = max(0, frame-1), min(self.n-1, frame+1)
                        own = self.chest[0][frame].T @ (point[k, frame]-self.chest[1][frame])
                        carried = (self.chest[1][b]+self.chest[0][b] @ own-self.chest[1][a]-self.chest[0][a] @ own)/(b-a)
                        struck[k] = speed-carried
        return struck

    def recoiled(self, joint, point):
        """A limb that springs back from what it hit, against the way it came."""
        for row in self.strikes(joint):
            if row["recoil"]:
                came = point[row["frame"]]-point[max(0, row["frame"]-1)]
                point = point-motion_hits.spring(row, self.n)[:, None]*row["recoil"]/self.size*came/max(np.linalg.norm(came), 1e-9)
        return point

    def punctual(self, joint):
        """The clock of a hand or foot. Whatever a hit or an accent does to the time between two poses, a contact that begins or
        ends there finds the limb in its place in the very frame that the request names."""
        away = self.clock-self.t
        edges = [f for row in self.holds if row["joint"] == joint for f in (row["startFrame"], min(row["endFrame"], self.n)-1) if abs(away[f]) > 1e-9]
        if not edges:
            return self.clock
        room = np.min([ease(np.abs(self.t-f)/max(4., 2.*abs(away[f]))) for f in edges], axis=0)
        return np.maximum.accumulate(self.t+away*room)

    def late(self, part, count):
        """Delayed sample times that meet the original timing at contacts, hand targets and both ends."""
        fixed = [0, self.n-1]
        if part.endswith("arm"):
            side = part.split("-")[0]
            # A hand that goes to a place in the scene is there when the pose says so. One that is placed on the body swings with the arm.
            fixed.extend(row["frame"] for row in self.args["poses"] if "position" in row.get(side+"Hand", {})
                         and row[side+"Hand"].get("space", "world") not in ("pelvis", "chest"))
            for row in (*self.holds, *implied(self.args)):
                if row["joint"] == side+"-hand":
                    fixed.extend(range(row["startFrame"], row["endFrame"]))
        gap = np.abs(self.t[:, None]-np.array(fixed, float)).min(axis=1)
        return (self.punctual(part[:-3]+"hand") if part.endswith("arm") else self.clock)-count*ease(gap/(3.*count))

    def scalar(self, pick, base, *, spin=None, cap=1.5, slopes=None, part=None, gait=None, ride=None, flips=()):
        """Additive change of one number (or vector) over the base. None means the key leaves it alone.

        spin marks a heading. It tells whether the author wrote the angle of a key, or a clip supplied it.
        gait reads this channel from a planned journey, which decides every frame between its two poses.
        flips are the flights in which a body turns free: a tilt goes as far there as its two ends say, and never the short way.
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
                    whole = any(a < row["frame"] and wrote[1] < b for a, b in flips)
                    aim = last+base[wrote[1]]-base[row["frame"]]+(value-wrote[0] if whole else winding(value-wrote[0]))
                change -= 360.*np.round((change-aim)/360.)
                wrote = (value, row["frame"]) if spin(i) else None
            last = change
            keys[row["frame"]] = change, row.get("ease", "smooth")
        for journey in self.gaits if gait else ():
            for frame, value in enumerate(gait(journey) or (), journey["startFrame"]):
                change = np.atleast_1d(np.asarray(value, float))-base[frame]
                keys[frame] = change, keys[frame][1] if frame == journey["endFrame"] and frame in keys else "smooth"
        for journey in self.rides if ride else ():
            for frame, value in enumerate(ride(journey), journey["startFrame"]):
                keys[frame] = np.atleast_1d(np.asarray(value, float))-base[frame], "smooth"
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
        i, moved = follow(frames, steps, modes, self.delay.get(part, self.lead.get(part, self.clock)), slopes, self.under_way(frames))
        track = values[i]+moved
        if self.args.get("layers", {}).get("settle") and len(steps):
            track += settle(frames, steps, self.n, cap=cap, stop=frames[-1] if self.degrees and frames[-1] not in keys else None)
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
                if self.whole(i) and (axis == 1 or row["pose"].get("place")):
                    return self.sourced[i][1][axis]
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
                                               gait=lambda journey, axis=axis: [row[axis] for row in journey["pelvis"]],
                                               ride=lambda journey, axis=axis: journey["pelvis"][:, axis])
                                   for axis, pick in enumerate(map(place, range(3)))], axis=1)
        change = track()
        if self.flights:
            # Arrive at the take-off with the launch speed, and leave the landing with the impact speed.
            # Gravity takes the mass along its curve. The hips are where the body, folded as it is, puts them then.
            off = self.flown.off if self.flown else np.zeros((self.n, 3))
            p, slopes = self.base_p+change, ({}, {}, {})
            own = np.gradient(self.base_p, axis=0)
            for a, b in self.flights:
                speed = (p[b]+off[b]-p[a]-off[a])/(b-a)
                launch, leave, land = GRAVITY/self.size*(b-a)/2/FPS**2, off[a+1]-off[a], off[b]-off[b-1]
                for axis in range(3):
                    slopes[axis][a], slopes[axis][b] = (speed[axis]-leave[axis]-own[a, axis],)*2, (speed[axis]-land[axis]-own[b, axis],)*2
                slopes[1][a], slopes[1][b] = (slopes[1][a][0]+launch,)*2, (slopes[1][b][0]-launch,)*2
            change = track(slopes)
        self.p = self.base_p+change
        self.arc = np.zeros(self.n)
        for a, b in self.flights:
            x = self.clock[a:b+1, None]-a
            straight = self.p[a]+off[a]+(self.p[b]+off[b]-self.p[a]-off[a])*x/(b-a)-off[a:b+1]
            self.arc[a:b+1] = GRAVITY/self.size/2*(x*(b-a-x))[:, 0]/FPS**2
            self.p[a:b+1] = straight
            self.p[a:b+1, 1] += self.arc[a:b+1]
        if "pelvis" in self.impulse:
            self.p = self.p+self.impulse["pelvis"]
        self.lead = {part: self.clock+motion_hits.ahead(self.hits, self.n, share) for part, share in (("hips", 1.), ("spine", .5))} if self.hits else {}
        def turned(slopes=(None, None, None)):
            return [self.scalar(tilt("yaw", 0), angles[:, [0]], part="hips", slopes=slopes[0], gait=lambda journey: journey["heading"], ride=lambda journey: journey["angles"][:, 0],
                                spin=lambda i: (not self.whole(i)
                                                or "yawDegrees" in self.args["poses"][i].get("pelvis", {}))),
                    # A first pose that does not mention the tilt stands upright, and a roll counts on from there.
                    *(self.scalar(tilt(name, column), angles[:, [column]], slopes=slopes[column], flips=motion_flight.free(self.args), gait=lambda journey, name=name: journey.get(name),
                                  ride=lambda journey, column=column: journey["angles"][:, column], spin=lambda i, name=name: (
                        name+"Degrees" in self.args["poses"][i].get("pelvis", {}) or i == 0 and i in self.presets))
                      for column, name in ((1, "pitch"), (2, "roll")))]
        turns = turned()
        if self.flown and self.flown.turns:
            # A body that turns free leaves the ground with that turn and brings it to the landing.
            asked, slopes, free = angles+np.concatenate(turns, axis=1), ({}, {}, {}), {}
            for (a, b), path in self.flown.turns.items():
                free[a, b] = way = motion_flight.closest(path, asked[a:b+1])
                for axis in range(3):
                    slopes[axis][a], slopes[axis][b] = (way[1, axis]-way[0, axis],)*2, (way[-1, axis]-way[-2, axis],)*2
            turns = turned(slopes)
            for (a, b), way in free.items():
                for axis, track in enumerate(turns):
                    track[a:b+1, 0] = way[:, axis]-angles[a:b+1, axis]
        if "turn" in self.impulse:
            turns = [change+self.impulse["turn"][:, [k]] for k, change in enumerate(turns)]
        real = np.concatenate([change-360.*np.round(change/360.) for change in turns], axis=1)
        edited = np.abs(real).max(axis=1) > 1e-9
        goal = angles+np.concatenate(turns, axis=1)
        if self.life.on:
            goal, self.p = self.life.pelvis(goal, self.p)
            edited[:] = True
        if "pelvisShift" in self.args:
            self.p += self.args["pelvisShift"]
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

    def exact(self, i):
        """Whether the degrees of this pose are those of the body afterwards, whatever the clip or the borrowed pose under them has."""
        return i not in self.presets and self.args["poses"][i].get("pose", {}).get("degrees", self.degrees) == "written"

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
            keys, lent = [], False
            for i, row in enumerate(self.args["poses"]):
                value = None
                if self.covers(i, j):
                    value, lent = (self.presets[i]["joints"] if i in self.presets else self.sourced[i][0])[j], i in self.sourced
                    if side := next((side for side, spec in SIDES.items() if spec["toe"] == j), None):
                        value = self.unbent(i, side, value) @ value
                elif lent and not self.based and any(k in row for k in PART_FIELDS.get(j, ())):
                    # From here on the request says itself how this part is. What a clip lent it is over.
                    value, lent = preset("stand")["joints"][j], False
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
                i, moved = follow(frames, steps, modes, self.delay.get(name, self.clock), flow=self.under_way(frames))
                if self.args.get("layers", {}).get("settle") and len(steps):
                    moved = moved+settle(frames, steps, self.n, cap=.03, stop=frames[-1] if self.degrees and frames[-1] not in keys else None)
                change = values[i] @ matrix(moved.reshape(self.n, len(ids), 3))
                active = np.abs(change-np.eye(3)).max(axis=(1, 2, 3)) > 1e-9
                for c, j in enumerate(ids):
                    self.r[active, j] = self.base_r[active, j] @ change[active, c]
        for row in self.args.get("clasps", ()):
            # A hand that a scene puts on a partner closes as it arrives.
            fade, ids = ease(1.-np.maximum(np.maximum(row["startFrame"]-self.t, self.t-row["endFrame"]+1), 0.)/8.), list(SIDES[row["side"]]["fingers"])
            goal = finger_joints(row["side"], row["fingers"])
            self.r[:, ids] = self.r[:, ids] @ matrix(vector(inv(self.r[:, ids]) @ goal)*fade[:, None, None])

    def unbent(self, i, side, toes):
        """Takes out of the toes of this pose what legs() puts in: against the raised heel of a pose from a clip, whose toes are bent already, and what the
        base clip has. The toes of a preset are straight, their heel counts in legs() only. Never more than these toes are bent: toes that hang straight
        in a swing would point down for good once the foot is flat, in this pose or a later one, and go through the floor."""
        frame, up = self.args["poses"][i]["frame"], 0.
        if i in self.sourced:
            local = self.sourced[i][0]
            root = local[0] if self.whole(i) else self.r[frame, 0]
            up = heel_up(chain(root[None], np.zeros((1, 3)), local[None], SIDES[side]["leg"], self.rest)[0])[0]
        across = np.array([1., 0., 0.])
        up = min(np.radians(up-self.raised(side)[frame]), max(0., -float(roll(toes[None], across)[0])))
        return matrix(up*across)

    def spread(self, weights, turn_vector, active):
        """Share the rotation vectors of the active frames over consecutive joints."""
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
        if (turned := self.straightened()) is None:
            lean, side, twist = (self.scalar(pick(name), zero, part="spine")[:, 0] for name in ("lean", "side", "twist"))
        else:
            lean, twist, side = np.degrees(turned).T*[[1.], [1.], [-1.]]
        asked = lean, side, twist
        for row in self.hits:
            lean = lean-row["jolt"]*motion_hits.spring(row, self.n)
        if "spine" in self.impulse:
            lean, side, twist = (track+self.impulse["spine"][:, k] for k, track in enumerate((lean, side, twist)))
        breath = self.breath()
        if self.life.on:
            lean, side, twist = self.life.torso(lean, side, twist)
            breath = breath+self.life.inhale
        self.bent = np.stack((lean, side, twist), axis=1)
        active = np.abs(np.stack((lean, side, twist, breath))).max(axis=0) > 1e-9
        own = self.r[:, 1:4].copy()
        if active.any():
            if turned is None:
                turn = vector(body(twist, lean-breath, side)[active])
            else:
                turn = turned[active]
                extra = np.stack((twist-asked[2], lean-asked[0]-breath, side-asked[1]), axis=1)[active]
                changed = extra.any(axis=1)
                if changed.any():
                    turn[changed] = motion_on_clip.layered(turn[changed], body(*extra[changed].T))
            self.spread(SPINE, turn, active)
        self.chest = chain(self.r[:, 0], self.p, self.r, (1, 2, 3), self.rest)
        if turned is None and (bow := self.bowed()) is not None:
            lean, active, self.r[:, 1:4] = lean+bow, active | (bow > 1e-9), own
            self.bent[:, 0] = lean
            self.spread(SPINE, vector(body(twist, lean-breath, side)[active]), active)
            self.chest = chain(self.r[:, 0], self.p, self.r, (1, 2, 3), self.rest)
        self.heading = body(self.yaw)
        self.unmoved = self.r[:, 4:11].copy(), (lean, side, breath)
        self.head(lean, side, breath)

    def straightened(self):
        """The turn that brings the trunk to the degrees that the poses write, shared by its joints, as a rotation vector in every frame. The trunk of the clip, or of a
        borrowed pose, goes on moving under it. None where no pose says how the trunk is, but only how much farther it bends."""
        poses, names = self.args["poses"], ("twist", "lean", "side")
        rows = [i for i, row in enumerate(poses) if row.get("spine") or self.covers(i, 2)]
        if not any(self.exact(i) and poses[i].get("spine") for i in rows):
            return None
        # On a straight spine the ordinary angle curves already give the requested rotation.
        if np.array_equal(self.r[:, 1:4], np.broadcast_to(np.eye(3), self.r[:, 1:4].shape)):
            return None
        clock = self.delay.get("spine", self.lead.get("spine", self.clock))
        added = {poses[i]["frame"] for i in rows if not self.exact(i)}

        @lru_cache(None)
        def spine(f):
            local = self.r[self.arrival("spine", f), 1:4]
            return local, motion_on_clip.reading(local[0] @ local[1] @ local[2])[0]
        # Each of the three goes its own way between the poses that write it, and what no pose writes stays as in the clip.
        more, knots = np.zeros((self.n, 3)), {}
        for k, name in enumerate(names):
            keys = Keys()
            for i in rows:
                row, frame = poses[i], poses[i]["frame"]
                if name+"Degrees" in row.get("spine", {}):
                    keys[frame] = np.array([row["spine"][name+"Degrees"]-(0. if frame in added else spine(frame)[1][k])]), row.get("ease", "smooth")
                elif self.covers(i, 2):
                    keys[frame] = np.zeros(1), row.get("ease", "smooth")
            if keys:
                frames, values, modes = keys.rows(self.args, self.n, np.zeros(1) if self.based else None)
                j, moved = follow(frames, np.diff(np.array(values), axis=0), modes, self.t, flow=self.under_way(frames))
                more[:, k] = (np.array(values)[j]+moved)[:, 0]
                knots.update({f: mode for f, mode in zip(frames.tolist(), modes) if f not in knots or f in keys})
        order, turned = sorted(knots), []
        for f in order:
            if np.abs(more[f]).max() < 1e-9:
                turned.append(np.zeros(3))
            elif f in added:
                turned.append(vector(body(*more[f])))
            else:
                local, own = spine(f)
                turned.append(motion_on_clip.on_top(SPINE.values(), local, body(*(own+more[f]))))
        frames, turned = np.array(order), np.array(turned)
        j, moved = follow(frames, np.diff(turned, axis=0), [knots[f] for f in order], clock, flow=self.under_way(frames))
        track = turned[j]+moved
        if self.args.get("layers", {}).get("settle") and len(order) > 1:
            fade = self.based and order[-1] > poses[rows[-1]]["frame"]
            track += settle(frames, np.diff(turned, axis=0), self.n, cap=.026, stop=order[-1] if fade else None)
        return track

    def nodding(self, i, spec):
        """Degrees that a head has to turn on top of its own in this pose, for it to be as the pose writes it against the chest."""
        now, still = self.r[self.arrival("head", self.args["poses"][i]["frame"]), 4:7], preset("stand")["joints"][4:7]
        still = still[0] @ still[1] @ still[2]
        own = motion_on_clip.reading(now[0] @ now[1] @ now[2] @ still.T)[0]
        goal = [spec.get(k+"Degrees", v) for k, v in zip(("yaw", "pitch", "roll"), own)]
        return motion_on_clip.least_twist(matrix(motion_on_clip.on_top(NECK.values(), now, body(*goal) @ still)))[0]

    def watch(self):
        """Eyes on a thing that a hand carries or throws. Where that is, is known once the arms are."""
        names = {row["head"]["lookAt"] for row in self.args["poses"] if isinstance(row.get("head", {}).get("lookAt"), str)}
        if any({"held", "flights"} & row.keys() for row in self.args.get("objects", ()) if row["name"] in names):
            neck, bent = self.unmoved
            self.r[:, 4:11] = neck
            self.head(*bent)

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

    def bowed(self):
        """Degrees that the chest goes down with a look far below it, in every frame. None where no pose needs that, or all of them say how far it leans."""
        rows = self.args["poses"]
        # A lean that is written anywhere stays until the next one, and before the first the chest is on its way to it. All of that is the author's.
        free = {i for i, row in enumerate(rows) if "lookAt" in row.get("head", {}) and "source" not in row.get("pose", {})}
        if motion_rules.rule() < 64 or self.based or not free or any("leanDegrees" in row.get("spine", {}) for row in rows):
            return None
        rotation, origin = self.chest
        neck, eyes = chain(rotation, origin, self.r, (4, 5, 6), self.rest)
        eyes, facing, keys = eyes+apply(neck, EYES), apply(inv(rotation) @ neck, [0., 0., 1.]), Keys()
        own = -np.degrees(np.arcsin(np.clip(facing[:, 1], -1., 1.)))
        for i, row in enumerate(rows):
            if "head" not in row and not self.covers(i, 6):
                continue
            answer = np.zeros((self.n, 1))
            if i in free:
                look = row["head"]["lookAt"]
                ray = apply(inv(rotation), (self.watched(look) if isinstance(look, str) else np.array(look))-eyes)
                down = -np.degrees(np.arctan2(ray[:, 1], np.hypot(ray[:, 0], ray[:, 2])))-own
                answer[:, 0] = np.clip(GAZE["bows"]*(down-GAZE["bow"]), 0., GAZE["most"])
            keys[row["frame"]] = answer, row.get("ease", "smooth")
        bow = np.maximum(0., self.blend(keys, part="head")[:, 0])
        return bow if bow.max() > 1e-9 else None

    def head(self, lean, side, breath):
        """Blend every key's own answer over time, so a gaze stays on its point while the body moves."""
        rotation, origin = self.chest
        neck, eyes = chain(rotation, origin, self.r, (4, 5, 6), self.rest)
        eyes = eyes+apply(neck, EYES)
        facing = apply(inv(rotation) @ neck, [0., 0., 1.])
        looking = np.stack((np.degrees(np.arctan2(facing[:, 0], facing[:, 2])),
                            -np.degrees(np.arcsin(np.clip(facing[:, 1], -1., 1.)))), axis=1)
        keys, glance, self.gaze = Keys(), Keys(), {}
        face = self.args.get("face")
        sees = face is not False and (not isinstance(face, dict) or face.get("eyes", True))   # Who switches the eyes off has them still.
        for i, row in enumerate(self.args["poses"]):
            spec, frame = row.get("head"), row["frame"]
            if spec is None:
                if self.covers(i, 6):
                    keys[frame] = np.zeros((self.n, 3)), row.get("ease", "smooth")
                    glance[frame] = keys[frame]
                continue
            answer, aside = np.zeros((self.n, 3)), np.zeros((self.n, 3))
            if "lookAt" in spec:
                look = self.watched(spec["lookAt"]) if isinstance(spec["lookAt"], str) else np.array(spec["lookAt"])
                ray = apply(inv(rotation), look-eyes)
                drop = -np.degrees(np.arctan2(ray[:, 1], np.hypot(ray[:, 0], ray[:, 2])))
                if isinstance(spec["lookAt"], str):
                    # Something that moves may pass straight above or below. There the head tips and does not spin round.
                    far = np.linalg.norm(ray, axis=1)
                    ray[:, 2] += 1.6*np.maximum(0., np.abs(ray[:, 1])-.6*far)
                yaw = np.unwrap(np.arctan2(ray[:, 0], ray[:, 2]))
                yaw -= 2*np.pi*np.round(yaw[frame]/(2*np.pi))
                answer[:, 0] = np.clip(np.degrees(yaw)-looking[:, 0], -NECK_YAW, NECK_YAW)
                # That is only about turning. It also made every look at a thing on the floor end 15 degrees too high.
                down = (drop if motion_rules.rule() >= 64 else -np.degrees(np.arctan2(ray[:, 1], np.hypot(ray[:, 0], ray[:, 2]))))-looking[:, 1]
                neck = folded(down) if sees else down
                answer[:, 1] = np.clip(neck, -NECK_PITCH, NECK_PITCH)
                aside[:, 1] = np.clip(down-neck, 0., GAZE["eyes"])
                self.gaze[i] = look[frame] if look.ndim > 1 else look
            else:
                answer[:] = self.nodding(i, spec) if self.exact(i) else [spec.get(k+"Degrees", 0.) for k in ("yaw", "pitch", "roll")]
            keys[frame], glance[frame] = (answer, row.get("ease", "smooth")), (aside, row.get("ease", "smooth"))
        if any(aside.any() for aside, _ in glance.values()):
            # The eyes have their part, and those of a clip may look down already.
            lower, own = self.blend(glance, part="head")[:, 1], -np.degrees(np.arcsin(np.clip(self.r[:, 9, 1, 2], -1., 1.)))
            self.r[:, 9:11] = body(0., np.clip(lower, 0., np.maximum(0., GAZE["eyes"]-own)))[:, None] @ self.r[:, 9:11]
        keyed = any("head" in row for row in self.args["poses"])
        angles = np.zeros((self.n, 3))
        if keyed:
            angles = self.blend(keys, part="head")
        elif self.degrees != "written":
            # An unkeyed neck on a written base keeps its own local rotation.
            angles[:, 1] = -.5*(lean+self.tilted[0])
            angles[:, 2] = -.5*(side+self.tilted[1])
        if self.life.on:
            free = None
            if keyed and motion_rules.rule() >= 6 and self.life.spec["head"] and not self.based:
                # Keep the entire interpolation, including delayed keys. A final lookAt keeps tracking its target.
                poses = self.args["poses"]
                last = max(i for i, row in enumerate(poses) if row["frame"] in keys)
                if "head" in poses[last] and last not in self.gaze:
                    after = next((p["frame"] for p in poses[last+1:] if "auto" not in p or "gesture" in p), self.n-1)
                    free = self.delay.get("head", self.clock)-after
            angles = self.life.head(angles, keyed, bool(self.gaze), self.chest, free)
        angles[:, 1] += .6*breath
        if "head" in self.impulse:
            angles = angles+self.impulse["head"]
        self.nodded = angles
        active = np.abs(angles).max(axis=1) > 1e-9
        self.spread(NECK, vector(body(*angles.T)[active]), active)

    def watched(self, name):
        """Where something is that the eyes follow. What the own hand holds is known from the round before."""
        known = next((row["track"] for row in self.args.get("objects", ()) if row["name"] == name and "track" in row), None)
        return self.place(name, [0., 0., 0.]) if known is None else known[1]

    def blend(self, keys, part=None):
        frames, values, modes = keys.rows(self.args, self.n, np.zeros((self.n, 3)) if self.based else None)
        values = np.array(values)
        return self.travel(frames, values, modes, self.delay.get(part, self.clock))[0]

    def travel(self, frames, values, modes, times, fixed=None, struck=None):
        """Interpolate between moving answers. values[k, t] is key k evaluated at frame t.

        fixed[k] names the resting space of an answer. Between two of those that lie apart, and between
        one and the body, the path belongs to the chest: a hand does not chase a wheel across the
        street while the body is still walking towards it. It comes to rest at a thing, at its first and last
        place and where a key beside it names the same one. Any other place in the world it passes with the body.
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
            stays = near & [a == b for a, b in zip(fixed, fixed[1:])]
            begun, going = self.under_way(frames)
            rests = np.r_[not begun, stays] | np.r_[stays, not going] | [name not in ("", "world") for name in fixed]
            for j in k:
                if stays[j]:
                    continue
                span = np.flatnonzero(i == j)
                margin = min(12., .5*(frames[j+1]-frames[j]))
                if fixed[j]:
                    carried = origin[span]+apply(rotation[span], held[j])
                    here[span] = carried+(here[span]-carried)*(ease(1.-(times[span]-frames[j])/margin)*rests[j])[:, None]
                    before[j] = origin[frames[j+1]]+rotation[frames[j+1]] @ held[j]
                if fixed[j+1]:
                    carried = origin[span]+apply(rotation[span], held[j+1])
                    there[span] = carried+(there[span]-carried)*(ease(1.-(frames[j+1]-times[span])/margin)*rests[j+1])[:, None]
                    after[j] = origin[frames[j]]+rotation[frames[j]] @ held[j+1]
        start, stop = tangents(frames, after-values[k, frames[:-1]], values[k+1, frames[1:]]-before, modes, self.under_way(frames), struck)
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

    def stands_on(self, row):
        """Does the pose at the frame in which this foot contact ends write the place where the foot stands already? Then it belongs to the contact (rules 64). Left
        out, whatever else it says of the leg, a knee direction or a raised heel, would come about in the single frame before it."""
        end, key = row["endFrame"], row["joint"].split("-")[0]+"Foot"
        if (motion_rules.rule() < 64 or not row["joint"].endswith("foot") or end >= self.n or any(a < end <= b for a, b in self.flights)
                or any(g["startFrame"] < end <= g["endFrame"] for g in self.args.get("gait", ()))):
            return False
        specs = {pose["frame"]: pose[key] for pose in self.args["poses"] if key in pose and "auto" not in pose}
        # The foot stands where the first pose of the window puts it. Without one it came down before, and stays there if the next pose says the same.
        first = min((f for f in specs if row["startFrame"] <= f < end), default=None)
        first = max((f for f in specs if f < row["startFrame"]), default=None) if first is None else first
        if first is None or end not in specs or any({"swings", "by"} & spec.keys() for f, spec in specs.items() if first <= f <= end):
            return False
        here, there = specs[first], specs[end]
        return "position" in here and "position" in there and here.get("space", "world") == row["object"] and self.stays_at(here, there, end)

    def stays_at(self, here, there, frame, within=SAME):
        """Do two poses write the same place for a foot, or the one where it stands after it has turned on its ball? A place may be written on something else."""
        name, other = here.get("space", "world"), there.get("space", "world")
        if any(space != "world" and space not in self.objects for space in (name, other)):
            return name == other and math.dist(here["position"], there["position"]) <= within
        spot = np.array(there["position"], float) if name == other else self.local(name, self.place(other, there["position"])[frame], frame)
        if math.dist(here["position"], spot) <= within:
            return True
        if name != other or "yawDegrees" not in here or "yawDegrees" not in there:
            return False
        ahead = self.size*(TOE_AHEAD if there.get("pitchDegrees", 0.) >= 0. else -HEEL)
        first, last = (np.radians(spec["yawDegrees"]) for spec in (here, there))
        turned = np.array([np.sin(first)-np.sin(last), 0., np.cos(first)-np.cos(last)])*ahead
        return math.dist(here["position"]+turned, spot) <= max(within, 2*SAME)

    def stand_through(self):
        """Lengthen each foot contact by the pose at its end. Where the next contact or support goes on from there, joined() makes one stand of the two."""
        ends = [row for row in self.holds if self.stands_on(row)]
        specs = {pose["frame"]: pose for pose in self.args["poses"]} if ends else {}
        for row in ends:
            joint, end = row["joint"], row["endFrame"]
            key = joint.split("-")[0]+"Foot"

            def goes_on(after):
                # A support that ends in another place was a step, and nothing holds the foot from here on.
                last = specs.get(after["endFrame"]-1, {}).get(key, {})
                return "position" not in last or self.stays_at(specs[end][key], last, after["endFrame"]-1, 4*PIN)
            after = [r for r in self.holds if r["joint"] == joint and r["startFrame"] == end]
            after += [r for r in implied(self.args) if r["joint"] == joint and r["startFrame"] == end and goes_on(r)]
            if any(r["object"] == row["object"] for r in after):
                self.stays.add((joint, end))
            elif not after:                       # What is on something else from here on begins with that pose, as ever.
                row["endFrame"] += 1

    def joined(self, joint, pending):
        """A foot that stands on where one window ends and the next one begins has one place and one ball to turn on for both of them."""
        if not any(name == joint for name, _ in self.stays):
            return pending
        rows = []
        for row, state in sorted(pending, key=lambda one: one[0]["startFrame"]):
            if rows and (joint, row["startFrame"]) in self.stays:
                last, stand = rows[-1]
                if last["endFrame"] == row["startFrame"] and last["object"] == row["object"] and not any(
                        g["startFrame"] < row["endFrame"] and last["startFrame"] <= g["endFrame"] for g in self.gaits):
                    rows[-1] = dict(last, endFrame=row["endFrame"], parts=[*last.get("parts", [last]), row]), stand
                    continue
            rows.append((row, state))
        return rows

    def windows(self, joint):
        return sorted((c for c in self.holds if c["joint"] == joint), key=lambda row: row["startFrame"])

    def states(self, keys, joint, evaluate, free):
        """Turn contact windows into keys fixed to their object. Anchors come from a key inside, else the path."""
        original, seen = Keys(keys), []

        def anchored(row, at):
            # All windows are read from the one path that the keys alone give.
            if not seen:
                seen.extend(evaluate(original))
            point, rotation, swivel, palm = (None if track is None else track[at] for track in seen[:4])
            space = self.space(row["object"])
            if "anchor" in row:
                point = self.place(row["object"], row["anchor"])[at]
            if "turned" in row:
                palm = -(space[0][at] @ row["turned"])[:, 1]
            palm = row.get("palm", palm)
            if "swivelDegrees" in row:
                swivel = np.radians(row["swivelDegrees"])*SIDES[joint.split("-")[0]]["sign"]*(1. if joint.endswith("hand") else -1.)
            row["anchor"] = self.local(row["object"], point, at)
            if rotation is not None:
                rotation = (np.tile(rotation, (self.n, 1, 1)) if space is None
                            else space[0] @ (space[0][at].T @ rotation))
            palm = np.tile(palm, (self.n, 1)) if space is None else apply(self.together(space[0], at), palm)
            state = State(self.place(row["object"], row["anchor"]), rotation, np.full(self.n, swivel),
                          palm, row["object"], wrist=seen[4][at] if len(seen) > 4 else (0., 0.))
            if joint.endswith("foot"):
                state.at, state.stands, state.placed = at, self.standing(point, rotation[at], row["object"]), True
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
            # A pose that only names the support means the place that the next one writes for it.
            written = [f for f in (a, b) if f in original and not original[f][0].free]
            state = state or anchored(row, written[0] if written else a)
            # Named a moment before it is placed, it is only just coming down: the hold begins where it arrives.
            if joint.endswith("hand") and not chained and written == [b] and b-a <= LANDS and np.linalg.norm(seen[0][a]-state.point[a])*self.size > PIN/2:
                last = None
                continue
            # A hand that is still on its way when the support begins stands where the next pose puts it, not where its way led at that moment.
            near = PIN/4 if joint.endswith("hand") and not chained and a not in original else 3*PIN
            if b in original and (original[b][0].free or
                                  np.linalg.norm(original[b][0].point[b]-state.point[b])*self.size > near
                                  and not self.tipped(joint, state, original, b)):
                last = None
                continue
            if chained:
                row["endFrame"] = b+1
            else:
                pending.append((row, state))
                self.holds.append(row)
            last = row, state
        for row, state in self.joined(joint, pending):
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
            if self.degrees and "swivelDegrees" not in row:
                if all(original[f][0].swivel is free.swivel for f in inside):
                    state.swivel = free.swivel
                elif len(inside) > 1:
                    # Outside the written turns the joint follows the clip for the rest of the hold.
                    if original[inside[0]][0].swivel is free.swivel:
                        state.swivel[:inside[0]] = free.swivel[:inside[0]]
                    if original[inside[-1]][0].swivel is free.swivel:
                        state.swivel[inside[-1]:] = free.swivel[inside[-1]:]
            met = [g for g in self.gaits if g["startFrame"] < b and a < g["endFrame"]] if joint.endswith("foot") else ()
            if joint.endswith("foot") and (not met or row["declared"] == "support"):
                # Planned steps decide until they arrive. A foot that stands on from there is flat at that moment.
                self.tip(joint, row, state, original, [f for f in inside if not any(g["startFrame"] <= f <= g["endFrame"] for g in met)],
                         [f for g in met for f in (g["startFrame"], g["endFrame"]) if a <= f <= b])
            for frame in [f for f in keys if a <= f <= b]:
                del keys[frame]
            before = max((f for f in keys if f < a), default=None) if row.get("strike") else None
            if before is not None and keys[before][1] == "smooth":
                keys[before] = keys[before][0], "strike"
            keys[a], keys[b] = (state, "smooth"), (state, "smooth" if mode == "hold" else mode)
            for journey in self.gaits if joint.endswith("foot") and row["declared"] == "contact" else ():
                # Planned steps go on through a contact. After them the foot stands where they left it.
                first, final = journey["startFrame"], journey["endFrame"]
                if a < final <= b:
                    if first > a:
                        keys[first] = state, "smooth"
                    state = self.arrived(journey, joint, state, row["object"])
                    keys[final], keys[b] = (state, "smooth"), (state, keys[b][1])
            for part in row.get("parts", ()):
                part.update({k: row[k] for k in ("anchor", "pivot", "stands", "heel") if k in row})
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
        turns_on = next((spec["pivot"] for row in self.args["poses"] if row["frame"] in inside and "pivot" in (spec := row.get(joint.split("-")[0]+"Foot", {}))), "ball")
        level, rocks = min(pitch for pitch, _ in asked.values()) >= -.5, max(pitch for pitch, _ in asked.values()) > .5
        frames, values, modes = Keys({f: (np.array([pitch, facing if rocks and not level else yaw]), keys[f][1] if f in keys else "smooth")
                                      for f, (pitch, yaw) in asked.items()}).rows(self.args, self.n)
        values = np.array(values)
        i, moved = follow(frames, np.diff(values, axis=0), modes, self.clock)
        pitch, yaw = (values[i]+moved).T
        flat, turned, ahead = np.array(state.stands[:3]), body(yaw, pitch), body(yaw)[:, :, 2]
        # It also turns on what stands. A foot that rocks from the ball to the heel keeps its heading.
        on_heel = turns_on == "heel" and level and not rocks
        ball, pivot = flat+TOE_AHEAD*body(facing)[:, 2], TOE_AHEAD if level and not on_heel else -HEEL
        places = flat+pivot*(body(facing)[:, 2]-ahead)
        point = np.array([rolled(*place, y, p) for place, y, p in zip(places, yaw, pitch)])
        # The joint of the toes carries a raised heel, the edge of the heel carries raised toes.
        heel = pitch < 0. if (level or rocks) and not on_heel else np.ones(self.n, bool)
        stands = np.where(heel[:, None], places-HEEL*ahead, ball+[0., TOE_UP, 0.])
        space = self.space(row["object"])
        if space is not None:
            carry, at = space[0] @ space[0][state.at].T, space[1][state.at]
            point, stands, turned = apply(carry, point-at)+space[1], apply(carry, stands-at)+space[1], carry @ turned
        state.point, state.rotation, state.tips = point, turned, True
        row["pivot"], row["stands"], row["heel"] = "heel" if on_heel else "ball" if level else "ball and heel" if rocks else "heel", stands, heel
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
                state, frame = self.foot_state(i, row, side, free), row["frame"]
                if state is not None:
                    keys[frame] = state, row.get("ease", "smooth")
            if self.degrees:
                tips = sole[:, 1]+np.ptp(apply(foot[:, None], SOLE)[..., 1], axis=1)
                self.stepped_in_clip[side] = free, motion_on_clip.steps(sole, self.ground), tips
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
        self.owned = {side: np.zeros(self.n) for side in plans}
        # A foot that nobody mentions keeps the heel of the clip where it is, or its toes would lose the bend that goes with it.
        plans = {side: self.foot_track(side, keys, free) if keys or self.flights
                 else (free.point, free.rotation, free.swivel, np.zeros(self.n), self.raised(side)) for side, (keys, free) in plans.items()}
        if "feet" in self.impulse:
            self.catch(plans)
        self.drop(plans)
        self.flat, self.heels = dict(plans), {}
        room = {side: self.free_heel(side, plan) for side, plan in plans.items()} if motion_rules.rule() >= 4 else {}
        for left in range(8, -1, -1):
            if not self.based:
                self.wished = dict(plans)                 # Every change of these legs is held against what the request alone gives.
                self.follow_feet(plans)
                self.part_legs(plans)
            if left == 8:
                self.before = dict(plans)
            # The knees are where they stay, so it shows how far the ankles bend. A heel that comes up moves the knees once more.
            if not room or not left or not self.spare_ankles(plans, room, left == 1):
                break
        self.heels_told()
        if motion_rules.rule() >= 64 and not self.based:
            import motion_ground
            motion_ground.kneel(self, plans)
        for side, (point, turned, swivel, grip, pitch) in plans.items():
            hip, knee, ankle = SIDES[side]["leg"]
            active = (grip > 1e-9) | self.moved if self.based else np.ones(self.n, bool)
            if not active.any():
                continue
            target = point.copy()
            target[:, 1] += foot_height(turned, pitch)
            if self.seen:
                self.astray[side+"-foot"] = target-self.seen["posed_joints"][:, ankle]
                short = np.linalg.norm(self.seen["posed_joints"][:, ankle]-target, axis=1)
                self.clamps[side+"-foot"] = np.where(active, short, 0.)
                continue
            limb = self.limb_leg(side, self.base_r, self.r[:, 0], self.p)
            if self.degrees:
                limb.low = np.minimum(limb.low, np.linalg.norm(limb.end-limb.origin, axis=1))     # Who kneels in the clip folds the knee that far.
            top, mid, _, short = limb.solve(target, swivel, grip if self.based else 1.)
            self.clamps[side+"-foot"] = np.where(active, short, 0.)
            self.r[active, hip] = (inv(self.r[:, 0]) @ top)[active]
            self.r[active, knee] = (inv(top) @ mid)[active]
            self.r[active, ankle] = (inv(mid) @ turned)[active]
            if not self.based:
                self.screw(side)
            toe = SIDES[side]["toe"]
            if self.based:
                # The toes of the clip are bent against its own heel already. Only what the heel does beyond that counts, and toes that hang straight in a
                # swing are not curled when the foot is set down flat.
                more = np.clip(pitch, 0., self.give(side))-self.raised(side)
                more = np.maximum(more, np.minimum(0., np.degrees(roll(self.r[:, toe], np.array([1., 0., 0.])))))
                self.r[active, toe] = (matrix(np.radians(more)[:, None]*[-1., 0., 0.]) @ self.r[:, toe])[active]
                bent = active & (grip > 1e-9) & ((over := self.hanging(side, target, turned, grip)) > 1e-6)      # Not a foot that only goes along with the hips.
                self.r[bent, toe] = (matrix(over[:, None]*[-1., 0., 0.]) @ self.r[:, toe])[bent]
                continue
            bent = active & (pitch > .5)
            self.r[bent, toe] = self.flat_toes(side, pitch)[bent] @ self.r[bent, toe]

    def spare_ankles(self, plans, free, last):
        """Lift the heels of feet whose ankles would bend up farther than people can. The joint of the toes stays where it is and the toes stay flat, on the
        floor as on the way from one place to another. No more than it takes, up and down over some frames, and not where a pose says how far the heel is up.

        A heel takes the knee along. Where that brings the leg into the other one or into a thing, it comes up less, or not at all if less than half would be left.
        plans are the legs as they are now. Says whether a heel moved, so that they have to be looked at again."""
        flat, moved = self.flat, False
        crowded = self.crowded(plans) if self.heels else {}
        for side, plan in plans.items():
            joint, room = side+"-foot", free[side]
            if not room.any():
                continue
            least, lift, most = self.heels.get(joint, (np.zeros(self.n), np.zeros(self.n), np.full(self.n, 180.)))
            close = crowded.get(side, False) & (lift > 0.)
            if close.any():
                most = held_down(most, close, .75*lift)
                for a, b, _ in ranges(lift, 0.):
                    if close[a:b].any() and (last or np.minimum(lift, most)[a:b].max() < .5*least[a:b].max()):
                        most[a:b] = 0.
            more = self.bent_too_far(side, plan, np.flatnonzero(room > 0.))
            if not more.any() and not close.any():
                continue
            # Never less than it takes in any frame: the most within five frames of it, evened out over as many.
            least = np.where(more > 0., np.maximum(least, lift+more), least)
            higher = smooth(np.lib.stride_tricks.sliding_window_view(np.pad(least, 5, mode="edge"), 11).max(axis=1))
            for end in (0, -1):
                # The first and the last frame have what they need themselves. So ends that are alike stay alike, and a loop has no seam.
                higher = least[end]+(higher-least[end])*ease(np.abs(self.t-self.t[end])/LINGER)
            higher = np.minimum(np.minimum(higher*room, most), np.maximum(0., self.give(side)-flat[side][4]))
            higher = self.within_reach(side, flat[side], higher)
            if np.abs(higher-lift).max() > .1:
                moved, self.heels[joint] = True, (least, higher, most)
        if moved:
            plans.update({side: self.on_the_ball(side, plan, self.heels[side+"-foot"][1]) if side+"-foot" in self.heels else plan for side, plan in flat.items()})
        return moved

    def crowded(self, plans):
        """Frames in which a leg is in the other one or in a thing, and more so than before a heel came up by what somebody can see."""
        span, limbs = np.arange(self.n), {side: self.limb_leg(side, self.base_r, self.r[:, 0], self.p) for side in plans}
        was, now = ({side: self.leg_pieces(side, limbs[side], plan, span) for side, plan in legs.items()} for legs in (self.before, plans))
        crossed = legs_deep(now["left"][0], now["right"][0]) > legs_deep(was["left"][0], was["right"][0])+SEEN
        result = {}
        for side, limb in limbs.items():
            boxes = self.near_boxes(limb, span)
            before, after = (self.in_boxes(legs[side][4], boxes).max(axis=2) for legs in (was, now))
            result[side] = crossed | (after > np.maximum(before+SEEN, motion_readback._TOUCH/self.size)).any(axis=0)
        return result

    def on_the_ball(self, side, plan, lift):
        """This foot with its heel so many degrees higher, over the joint of the toes."""
        point, turned, swivel, grip, pitch = plan
        toe, raised = self.rest[SIDES[side]["toe"]], turned @ body(0., lift)
        way = apply(turned, toe)-apply(raised, toe)
        way[:, 1] += foot_height(turned, pitch)-foot_height(raised, pitch)
        return point+way, raised, swivel, grip, pitch+lift

    def bent_too_far(self, side, plan, frames):
        """Degrees by which the heel has to come up farther, 0 in all but these frames. Where a clip bends the ankle as far already it is not the edit that does it."""
        ankle = SIDES[side]["leg"][2]
        limb, most = self.limb_leg(side, self.base_r, self.r[:, 0], self.p), np.full(self.n, float(motion_rules.JOINTS["ankle"]["limit"][1]))
        if self.based:
            shin, foot = (chain(self.base_r[:, 0], self.base_p, self.base_r, SIDES[side]["leg"][:k], self.rest)[0] for k in (2, 3))
            most = np.maximum(most, bent_up(apply(inv(foot), apply(shin, self.rest[ankle])))+.5)

        def bend(lift):
            mid, short, turned = self.leg_on_the_ball(side, limb, plan, lift, frames)
            return bent_up(apply(inv(turned), apply(mid, self.rest[ankle]))), short

        needed = np.zeros(self.n)
        angle, short = bend(np.zeros(len(frames)))
        over = angle > most[frames]
        if not over.any():
            return needed
        frames, allowed = frames[over], np.maximum(short[over], GIVE)
        low, high = np.zeros(len(frames)), np.full(len(frames), TOES)
        for _ in range(11):
            half = (low+high)/2
            angle, short = bend(half)
            much = (angle > most[frames]) & (short <= allowed)
            low, high = np.where(much, half, low), np.where(much, high, half)
        needed[frames] = high
        return needed

    def leg_on_the_ball(self, side, limb, plan, lift, span):
        """Shin, what the leg lacks to its place, and foot in these frames, with the heel so much higher."""
        point, turned, swivel, grip, pitch = self.on_the_ball(side, [track[span] for track in plan], lift)
        _, mid, _, short = limb.at(span).solve(point+foot_height(turned, pitch)[:, None]*[0., 1., 0.], swivel, grip if self.based else 1.)
        return mid, short, turned

    def within_reach(self, side, plan, lift):
        """As much of this as a knee that is folded already leaves room for. The heel does not push the hips up."""
        limb, span = self.limb_leg(side, self.base_r, self.r[:, 0], self.p), np.arange(self.n)
        lacks = lambda lift: self.leg_on_the_ball(side, limb, plan, lift, span)[1]  # noqa: E731
        allowed = np.maximum(lacks(np.zeros(self.n)), GIVE)
        fits, high = lacks(lift) <= allowed, lift
        low = np.where(fits, lift, 0.)
        for _ in range(0 if fits.all() else 9):
            half = (low+high)/2
            fits = lacks(half) <= allowed
            low, high = np.where(fits, half, low), np.where(fits, high, half)
        return held_down(low, low < lift-.05, low)

    def free_heel(self, side, plan):
        """Fade the lift to zero at protected frames, including after smoothing the neighbouring lifts."""
        joint = side+"-foot"
        point, _, _, grip, pitch = plan
        low, rows = np.abs(point[:, 1]-self.ground) < FLOOR, [(row["frame"], joint in supports(row)) for row in self.args["poses"]]
        for (a, one), (b, other) in zip(rows, [*rows[1:], (self.n-1, False)]):
            low[a:b+1] |= one or other
        stands = low & (np.linalg.norm(np.gradient(point, axis=0), axis=1)*FPS < .1)
        room = (self.owned[side] < .5).astype(float)
        for row in self.windows(joint):
            span = slice(row["startFrame"], row["endFrame"])
            stands[span] = True
            if "heel" in row:
                room[span] *= ~row["heel"][span]
        room[stands & (pitch <= -.5)] = 0.
        for a, b in self.flights:
            room[a+1:b] = 0.
        rows = []
        for i, row in enumerate(self.args["poses"]):
            if side+"Foot" in row:
                foot = row[side+"Foot"]
                rows.append((row["frame"], "pitchDegrees" in foot or foot.get("space") in ("pelvis", "chest") or foot.get("pivot") == "heel"))
            elif i in self.sourced and self.covers(i, SIDES[side]["leg"][0]):
                rows.append((row["frame"], True))             # An approved frame brings its ankles along.
            elif i in self.presets:
                rows.append((row["frame"], False))
        for (a, one), (b, other) in zip(rows, [*rows[1:], (self.n-1, True)]):
            if one:
                room[a:b+1 if other else a+1] = 0.
        for journey in self.gaits:
            room[journey["startFrame"]:journey["endFrame"]+1] = 0.       # Planned steps roll their feet themselves.
        if self.based:
            room[~((grip > 1e-9) | self.moved)] = 0.                     # What the edit does not touch stays as it is.
        return calmly(room, self.t, LINGER)

    def heels_told(self):
        """What the report has to know: how far each heel came up, and how that moved the place under its ankle. What stands is the ball then."""
        for joint, (_, lift, _) in self.heels.items():
            side = joint.split("-")[0]
            point, turned, _, _, pitch = self.flat[side]
            for row in self.windows(joint):
                if "stands" in row or not (lift[row["startFrame"]:row["endFrame"]] > .05).any():
                    continue
                # Measure from the requested anchor. The planned foot can already have stepped away.
                anchor = self.place(row["object"], row["anchor"])
                ball = anchor+foot_height(turned, pitch)[:, None]*[0., 1., 0.]+apply(turned, self.rest[SIDES[side]["toe"]])
                row["pivot"], row["stands"], row["heel"] = "ball", ball, np.zeros(self.n, bool)
            self.heels[joint] = lift, self.on_the_ball(side, self.flat[side], lift)[0]-point

    def hanging(self, side, ankle, turned, grip):
        """How much too far the toes point down on a clip, in radians. Their tip may be as low as in the clip or as low as flat toes at the ball of this foot,
        whichever is lower. Toes that hang in a swing would go through the floor when the request puts that foot there on its ball."""
        toe, (_, rise, reach) = SIDES[side]["toe"], self.rest[SIDES[side]["toe"]+1]
        _, clip = chain(self.base_r[:, 0], self.base_p, self.base_r, [*SIDES[side]["leg"], toe, toe+1], self.rest)
        ball, toes = (ankle+apply(turned, self.rest[toe]))[:, 1], turned @ self.r[:, toe]
        least = np.minimum(clip[:, 1]-ball, rise)      # Measured from the ball of the foot.
        most = np.arccos(np.clip(least/np.hypot(rise, reach), -1., 1.))-np.arctan2(reach, rise)
        down = np.arcsin(np.clip(-toes[:, 1, 2], -1., 1.))
        over = np.maximum(0., np.where(apply(toes, self.rest[toe+1])[:, 1] < least-1e-6, down-most, 0.))
        # Beyond 76 degrees the tip rises again, and all of it would come or go in the frame in which it passes that height. So it sets in and ends over some
        # frames, as far as the edit has a hold of the foot already. The toes never go up beyond flat for that.
        soft = over.copy()
        for k in range(1, LINGER):
            soft[k:] = np.maximum(soft[k:], ease(1.-k/LINGER)*over[:-k])
            soft[:-k] = np.maximum(soft[:-k], ease(1.-k/LINGER)*over[k:])
        return over+(np.maximum(over, np.minimum(soft, down))-over)*grip

    def raised(self, side):
        """Degrees by which the heel of the base clip is up in every frame, as far as toes can bend for it. 0 without a base."""
        if not self.based:
            return np.zeros(self.n)
        return heel_up(chain(self.base_r[:, 0], self.base_p, self.base_r, SIDES[side]["leg"], self.rest)[0])

    def catch(self, plans):
        """A body that is thrown off its place steps after it, on top of what the poses ask of the feet. A foot on a thing stays there."""
        for side, (point, turned, swivel, grip, pitch) in plans.items():
            step, free = self.impulse["feet"][side], np.ones(self.n)
            for row in self.windows(side+"-foot"):
                if row["object"] != "world":
                    free = np.minimum(free, ease(np.maximum(row["startFrame"]-self.t, self.t-row["endFrame"]+1)/8.))
            offset, roll = step[:, :3]*free[:, None], step[:, 3]*free
            self.pushed[side+"-foot"] = offset
            plans[side] = point+offset, turned @ body(0., roll), swivel, grip, pitch+roll

    def fling(self, side, keys, free, point):
        """Hands without a place in the scene lag behind a body that is thrown, and catch up again."""
        frames, states, _ = self.patient(keys).rows(self.args, self.n, free if self.based else None)
        i, w, _, _ = locate(frames, self.t)
        loose = np.array([0. if s.fixed else 1. for s in states])
        loose = ease(2.*(loose[i]+(loose[np.minimum(i+1, len(frames)-1)]-loose[i])*w)-1.)
        self.pushed[side+"-hand"] = self.impulse["hands"][side]*loose[:, None]
        return point+self.pushed[side+"-hand"]

    def fling_free(self, side, share):
        """The same for an arm that only hangs: it swings in the shoulder, and the elbow gives."""
        _, upper, lower, _ = SIDES[side]["arm"]
        way, limb = self.impulse["hands"][side]*share[:, None], self.arm(side)
        long = limb.end-limb.origin
        size = np.maximum(np.linalg.norm(long, axis=1, keepdims=True), 1e-6)
        swing = matrix(np.cross(long/size, way/size))
        self.r[:, upper] = inv(limb.parent) @ swing @ limb.parent @ self.r[:, upper]
        self.r[:, lower] = self.r[:, lower] @ matrix(np.minimum(.6, 1.6*np.linalg.norm(way, axis=1))[:, None]*[0., -SIDES[side]["sign"], 0.])

    def flat_toes(self, side, pitch, span=slice(None)):
        """How the toes turn against a raised heel, in these frames."""
        return matrix(np.radians(np.clip(pitch, 0., self.give(side))[span])[:, None]*[-1., 0., 0.])

    def give(self, side):
        """How far the toes bend in every frame at most."""
        most = np.full(self.n, TOES)
        for a, b, _ in self.rolls.get(side+"-foot", ()):
            most[a:b] = 75.                      # Toes that carry the body stay flat on the floor.
        return most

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
        return calmly(room, self.t, near)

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
        """The obstacles that this leg can touch in these frames, and how the object that carries them moves."""
        rows = []
        for box in self.args.get("obstacles", ()):
            if box.get("object") in self.held or box.get("ghost"):
                continue                          # It moves with the body, which nobody knows yet, or is only drawn.
            solid = known(box)
            low, high = (corner/self.size for corner in solid.bounds)
            turned, at = self.objects[box["object"]] if "object" in box else (None, None)
            move = None if turned is None else (inv(turned[span]), at[span], at[0])
            hip = limb.origin if move is None else apply(move[0], limb.origin-move[1])+move[2]
            if (np.linalg.norm(np.maximum(np.maximum(low-hip, hip-high), 0.), axis=1) < limb.full+FOOT).any():
                rows.append((solid, move))
        return rows

    def in_boxes(self, joints, boxes):
        """How deep every place of a leg is in every one of these obstacles, (boxes, frames, places), where the report measures it too.
        The deepest place alone would hide another."""
        if not boxes:
            return np.zeros((1, 1, 1))
        return np.maximum(0., motion_readback.LEG_LINES-self.room_beside(
            motion_readback.leg_lines(*joints.transpose(1, 0, 2)), boxes, float(np.max(motion_readback.LEG_LINES))))

    def room_beside(self, places, boxes, within):
        """How far places (frames, places, 3) are outside each of these obstacles, below 0 inside, (boxes, frames, places). Exact as far as
        `within` metres, beyond that only known to be farther."""
        rows = []
        for solid, move in boxes:
            p = places if move is None else apply(move[0][:, None], places-move[1][:, None])+move[2]
            rows.append(solid.distance(p*self.size, 1.001*within*self.size)/self.size)
        return np.array(rows)

    def arm_in_boxes(self, limb, elbow, wrist, boxes):
        """Metres that an upper arm and a forearm are in the obstacles, deepest place, for many elbows of one frame. The end of the forearm
        belongs to the hand, and that is where it has to be."""
        if not boxes:
            return np.zeros(len(elbow))
        x = np.array([.25, .5, .75, 1.])[:, None]
        upper, fore = (a[:, None]+(b-a)[:, None]*x*share for a, b, share in ((limb.origin, elbow, 1.), (elbow, wrist, .8)))
        return np.maximum(0., .045-self.room_beside(np.concatenate((upper, fore), axis=1), boxes, .045)).max(axis=(0, 2))

    def free_elbows(self, side, whole, keys, fixed):
        """Elbows of which the request says nothing, turned out of the obstacles beside them. They are chosen together, so that the arm does
        not swing to and fro between two keys. fixed are the elbows of the other keys. Says nothing where all are out anyway."""
        s, hand = SIDES[side]["sign"], SIDES[side]["arm"][3]
        ways, options, worst = np.radians(np.arange(-90, 91, 15))*s, [], 0.
        none = len(ways)//2
        for f in sorted({*keys, *fixed}):
            if f in fixed:
                options.append((np.array([0.]), np.array([fixed[f]])))
                continue
            state, limb = keys[f], whole.at(np.full(len(ways), f))
            boxes = self.near_boxes(limb, np.full(len(ways), f))
            # The wrist is a hand behind the palm.
            top, mid, wrist, _ = limb.solve(state.point[f]-_unit(state.point[f]-limb.origin, limb.axis)*.085, ways, np.ones(len(ways)))
            elbow = limb.origin+apply(top, self.rest[SIDES[side]["arm"][2]])
            deep = self.arm_in_boxes(limb, elbow, wrist, boxes)
            worst = max(worst, deep[none])
            cost = 60.*np.maximum(0., deep-.005)+(np.degrees(ways)/50.)**2
            seen = apply(self.chest[0][f].T, .5*(elbow+wrist)-self.chest[1][f])
            cost += 40.*np.maximum(0., .17-seen[:, 0]*s)*(np.abs(seen[:, 2]) < .12)*(seen[:, 1] < .25)
            if np.linalg.norm(state.palm[f]) > 1e-6:
                fore = _unit(wrist-elbow, limb.axis)
                wish, now = (Limb.across(np.broadcast_to(v, fore.shape), fore) for v in (state.palm[f], -(mid @ self.r[f, hand])[:, :, 1]))
                rolled = np.abs(np.degrees(signed(fore, now, wish)))*ease(np.linalg.norm(wish, axis=1)/.5)
                cost += .5*(rolled/70.)**2+.3*np.maximum(0., rolled-PRONE)
            options.append((cost, ways))
        if worst < .01:
            return {}
        frames, (total, _), back = sorted({*keys, *fixed}), options[0], []
        for (_, a), (cost, b), first, last in zip(options, options[1:], frames, frames[1:]):
            step = total[:, None]+(np.degrees(b[None]-a[:, None])/35.)**2*12./max(6, last-first)
            back.append(step.argmin(axis=0))
            total = step.min(axis=0)+cost
        k, result = int(total.argmin()), {}
        for at in range(len(frames)-1, -1, -1):
            if frames[at] in keys:
                result[frames[at]] = float(options[at][1][k])
            k = int(back[at-1][k]) if at else k
        return result

    def part_legs(self, plans):
        """Keep the legs out of each other where the request leaves it open: a knee swings aside, a foot in the air goes around.

        What a key or a contact names stays. Legs that cross there are left to the report.
        """
        # Whether a foot stands is seen before its heel comes up, for that moves the place under the ankle.
        room = {side: (self.own_choice(side), self.own_choice(side, self.flat[side][0])) for side in plans}
        # The report asks for the same legs again. The answer depends on nothing but this, so it is looked up.
        known = hashlib.sha256(json.dumps([motion_rules.rule(), self.args.get("obstacles"), list(self.objects), self.size, self.ground,
                                           [(g["startFrame"], g["endFrame"]) for g in self.gaits],
                                           [[a, b] for side in SIDES for a, b, _ in self.rolls.get(side+"-foot", ())]]).encode())
        for track in (self.p, self.r, self.base_r, *(part for pair in self.objects.values() for part in pair),
                      *(part for side in SIDES for part in (*self.wished[side], *plans[side], *room[side])), *(self.soft[side] for side in SIDES if side in self.soft)):
            known.update(np.ascontiguousarray(track).tobytes())
        found = PARTED.get(known.digest())
        if found is None:
            found = self.parted(dict(plans), room)
            while len(PARTED) > 8:                   # Partners are solved in turns.
                del PARTED[next(iter(PARTED))]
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

    def limb_leg(self, side, local, rotation, origin, span=slice(None)):
        """The leg in all frames of the take, or in those of span. drop() has found out when it stands."""
        hip, knee, ankle = SIDES[side]["leg"]
        soft = self.soft.get(side, .985)
        soft = soft[span] if np.ndim(soft) else soft
        return Limb(rotation, origin+apply(rotation, self.rest[hip]), local[:, hip], local[:, knee],
                    self.rest[knee], self.rest[ankle], LEG_BEND, [0., 0., 1.], (soft, .9995))

    def own_foot(self, side, frame):
        """Sole and rotation of a foot that no key has placed yet."""
        foot, where = chain(self.base_r[[frame], 0], self.base_p[[frame]], self.base_r[[frame]], SIDES[side]["leg"], self.rest)
        return where[0]-[0., foot_height(foot, 0.)[0], 0.], foot[0]

    def toes_out(self, side, frame):
        """Degrees by which a foot that a pose says nothing more of points away from the pelvis: as in the clip, else a little outwards."""
        if not self.degrees:
            return 5.*SIDES[side]["sign"]
        ahead = chain(self.base_r[[frame], 0], self.base_p[[frame]], self.base_r[[frame]], SIDES[side]["leg"], self.rest)[0][0, :, 2]
        if np.hypot(ahead[0], ahead[2]) < .5 or self.base_r[frame, 0, 1, 1] < .5:
            return 5.*SIDES[side]["sign"]
        out = np.degrees(np.arctan2(ahead[0], ahead[2]))-self.tips[frame, 0]
        return out-360.*np.round(out/360.)

    def foot_state(self, i, row, side, free=None):
        spec, frame, s = row.get(side+"Foot"), row["frame"], SIDES[side]["sign"]
        if spec is not None and "by" not in spec:
            name = spec.get("space", "world")
            point = self.place(name, spec["position"])
            yaw = spec["yawDegrees"] if "yawDegrees" in spec else self.yaw[frame]+self.toes_out(side, frame)
            turned = body(yaw, spec.get("pitchDegrees", 0.))
            if name in ("pelvis", "chest") and self.share[frame]:
                turned = self.lean[frame] @ turned
            space = self.space(name)
            turned = np.tile(turned, (self.n, 1, 1)) if space is None else space[0] @ (space[0][frame].T @ turned)
            state = State(point, turned, np.full(self.n, -s*np.radians(spec.get("swivelDegrees", 0.))),
                          body=name in ("pelvis", "chest"))
            state.space = name
            state.loose, state.placed = 0. if "swivelDegrees" in spec else 1., not self.covers(i, SIDES[side]["leg"][0])
            # Step planning needs only the sole. The full solve also supplies the knee track.
            if self.degrees and free is not None and "swivelDegrees" not in spec and state.placed:
                state.swivel = free.swivel
            return state
        legs = i in self.sourced and self.covers(i, SIDES[side]["leg"][0])
        if i in self.presets or not (i or self.based or legs):
            # Without a base, a first pose that says nothing about the legs stands.
            pin = row.get("presetFeet", {}).get(side) if self.gaits and motion_rules.rule() >= 35 else None
            if pin:
                point, turned = np.array(pin["position"]), body(pin["yawDegrees"])
            else:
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
        rows = {side: self.steps(keys, side) for side, (keys, _) in plans.items()}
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

    def steps(self, keys, side):
        """Intervals in which a foot changes place on the floor, with distance, start and direction. Where the clip has a step, that one counts."""
        result, order = {}, sorted(keys)
        for a, b in zip(order, order[1:]):
            if self.strides(side, keys[a][0], a, keys[b][0], b):
                continue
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
        return self.states(keys, side+"-foot", evaluate, free)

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

    def raised_path(self, a, b, height):
        """Pelvis-relative keys can already describe the arc of a raised foot."""
        if (motion_rules.rule() < 36 or self.based or self.gaits or self.flights or self.args.get("obstacles")
                or not a.placed or not b.placed or a.fixed or b.fixed):
            return False
        return ("pelvis" in (a.space, b.space) and a.space in ("pelvis", "world") and b.space in ("pelvis", "world")
                and np.min(height) >= self.ground+.05)

    def foot_track(self, side, keys, free):
        frames, states, modes = (keys.rows(self.args, self.n, free if self.based else None) if keys else
                                 (np.array([0, self.n-1]), [free, free], ["smooth", "smooth"]))
        if self.flights:
            frames, states, modes = self.aloft(side, frames, states, modes)
        points, turns, struck = np.array([s.point for s in states]), np.array([s.rotation for s in states]), self.struck(side+"-foot", frames)
        times = self.punctual(side+"-foot")
        point, i, w = self.travel(frames, points, modes, times, struck=struck)
        after = np.minimum(i+1, len(frames)-1)
        swivels, loose = np.array([s.swivel for s in states]), np.array([np.broadcast_to(s.loose, self.n) for s in states])
        at = np.arange(self.n)

        def facing(turns):
            if len(frames) == 1:
                return turns[0]
            flow, spans = self.under_way(frames), [np.arange(a, b+1) for a, b in zip(frames, frames[1:])]
            if not any(changes_sides(turns[k, span], turns[k+1, span]) for k, span in enumerate(spans)):
                return turns[i, at] @ matrix(through(frames, modes, times, lambda k, t: vector(inv(turns[k, t]) @ turns[k+1, t]), -1, flow, struck))
            # One way for the whole track, or the foot would brake at a key between two of them. A key passes its speed on in the world: two turns about
            # different axes have little to do with each other.
            parts = {}

            def part(k, t):
                if k not in parts:
                    parts[k] = apart(turns[k, t], turns[k+1, t], np.flatnonzero((t >= frames[k]) & (t <= frames[k+1])))
                return parts[k]
            rest = through(frames, modes, times, lambda k, t: part(k, t)[3], -1, flow, struck)
            spun = through(frames, modes, times, lambda k, t: part(k, t)[2], 0, flow, struck)
            own, world = (np.array([parts[k][j] for k in range(len(spans))])[i] for j in (0, 1))
            return turns[i, at] @ matrix(own*(spun*world).sum(1)[:, None]) @ matrix(rest)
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
            point = np.where(up, self.travel(frames, flown, modes, times, struck=struck)[0], point)
            turned = np.where(up[..., None], facing(spun), turned)
        if len(frames) > 1:
            swivel = swivels[i, at]+through(frames, modes, times, lambda k, t: unwound(np.angle(np.exp(1j*(
                swivels[k+1, t]-swivels[k, t]))), np.zeros(len(t), int))[:, None], flow=self.under_way(frames), struck=struck)[:, 0]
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
                # The clearance hump can reverse a bent knee between two
                # already elevated keys. Keep heel pitch and key timing.
                if not self.raised_path(states[k], states[k+1], point[f:g+1, 1]):
                    point[span, 1] += min(.16, lift)*min(1., flat/.12)*np.sin(np.pi*np.clip(x, 0., 1.))**1.5
                swing = np.sin(2*np.pi*x)*min(1., flat/.5)
                pitch[span] += np.where(swing > 0, 24.*rests[k], 10.*rests[k+1])*swing
                if motion_rules.rule() >= 19 and modes[k] == "smooth" and self.args.get("obstacles"):
                    import motion_treads
                    motion_treads.guide(self, side, f, g, point, turned, states[k], states[k+1], swivel, pitch)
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
        grip = np.array([0. if s.free else 1. for s in states])
        grip = grip[i]+(grip[after]-grip[i])*w
        for k, span, way, middle in self.led(side, frames, states, air, struck) if self.degrees else ():
            point[span], turned[span] = way[:2]
            if not (states[k].free or states[k+1].free):
                # On its way the leg is stretched as far as in the clip.
                near = np.minimum(at[span]-span.start, span.stop-1-at[span])
                grip[span] = np.maximum(.02, 1.-ease(near/6.))
            if loose[k, frames[k]] == loose[k+1, frames[k+1]] == 0.:
                continue                          # Two written turns keep their interpolation, even between steps.
            swivel[span] = way[2]
            if middle is not None:
                grip[middle] = 0.
        tilt = np.degrees(np.arcsin(np.clip(-turned[:, 1, 2], -1., 1.)))
        mine = np.array([1. if s.body else 0. for s in states])
        mine = mine[i]+(mine[after]-mine[i])*w
        self.owned[side] = mine.copy()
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
            self.owned[side][span] = 0.
        return point, turned, swivel, grip, tilt

    def strides(self, side, a, f, b, g):
        """The steps of the clip that lead this foot from the state `a` in frame f to `b` in frame g, none where it does not go by the clip."""
        if not self.degrees or a is b or a.free and b.free or not all(state.free or state.placed for state in (a, b)):
            return []
        if a.body or b.body or any(f < row["endFrame"] and row["startFrame"] < g for row in self.gaits):
            return []
        clip, steps, tips = self.stepped_in_clip[side]
        if not (a.free or b.free) and not (hasattr(a, "at") and hasattr(b, "at")):
            # Compare places on the same object at the same time. Separate contacts still allow a step.
            if np.linalg.norm(b.point[g]-a.point[g if a.space == b.space else f]) < 3*PIN:
                return []
        if any(not state.free and motion_on_clip.elsewhere(state.point[t]-clip.point[t], state.rotation[t] @ clip.rotation[t].T) for state, t in ((a, f), (b, g))):
            return []
        return motion_on_clip.within(steps, tips, f, g)

    def led(self, side, frames, states, air, struck):
        """The ways of this foot from one key to the next on which the clip takes a step: it takes that step, and what the keys are off the clip changes over on the way.
        Each row gives the starting key index, frames, path and interval between the first and last steps."""
        rows, stands = [], lambda state, f: not state.free and not state.body and (abs(state.point[f, 1]-self.ground) < .05 or bool(state.fixed))  # noqa: E731
        for k, (f, g) in enumerate(zip(frames[:-1].tolist(), frames[1:].tolist())):
            a, b = states[k], states[k+1]
            if air[k] or {k, k+1} & struck.keys() or not (parts := self.strides(side, a, f, b, g)):
                continue
            clip, *_ = self.stepped_in_clip[side]
            ends = [(state.point[t], state.rotation[t], state.swivel[t]) for state, t in ((a, f), (b, g))]
            middle = slice(parts[0][1], parts[-1][0]+1) if len(parts) > 1 else None
            path = motion_on_clip.led((clip.point, clip.rotation, clip.swivel), ends, parts, f, g, (stands(a, f), stands(b, g)), self.ground)
            rows.append((k, slice(f, g+1), path, middle))
        return rows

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
            if any("standing" in row for row in self.args["poses"]):
                # An edit pulls nothing down. Only the legs of its upright stands may get as straight as those of a take, or the feet come off by 3 mm.
                stands = np.interp(np.arange(self.n), [row["frame"] for row in self.args["poses"]], [float("standing" in row) for row in self.args["poses"]])
                self.soft = {side: straight(0., stands)[1] for side in SIDES}
            return
        # The steps have already taken their part of what a body may give up.
        needed, room = np.zeros(self.n), MAX_DROP-self.stepped
        if any("lifted" in row for row in self.args["poses"]):
            # What the height of who stands upright has added goes first. Only poses that say how high the pelvis is count: a step between two of them says nothing of it.
            high = [row for row in self.args["poses"] if "lifted" in row or "position" in row.get("pelvis", {})]
            room = np.maximum(0., room+np.interp(np.arange(self.n), [row["frame"] for row in high], [row.get("lifted", 0.) for row in high]))
        apart = ease(((plans["left"][0]-plans["right"][0])[:, [0, 2]]*self.r[:, 0, [0, 2], 0]).sum(axis=1)/APART) if motion_rules.rule() >= 64 else 1.
        for side, (point, turned, _, _, pitch) in plans.items():
            hip, knee, ankle = SIDES[side]["leg"]
            target = point.copy()
            target[:, 1] += foot_height(turned, pitch)
            speed = np.linalg.norm(np.gradient(point, axis=0), axis=1)*FPS
            # A foot in support stands up to its last frame, also while it turns on its ball.
            low = point[:, 1]-self.ground < .03
            for row in self.windows(side+"-foot"):
                speed[row["startFrame"]:row["endFrame"]], low[row["startFrame"]:row["endFrame"]] = 0., True
            stands = (speed < .1) & low
            carries = stands.astype(float)
            for k in range(1, 8):
                carries[k:] = np.maximum(carries[k:], stands[:-k]*ease(1.-k/8))
                carries[:-k] = np.maximum(carries[:-k], stands[k:]*ease(1.-k/8))
            start = self.p+apply(self.r[:, 0], self.rest[hip])
            gap = start-target
            pace = np.pad(np.linalg.norm(np.gradient(gap[:, [0, 2]], axis=0), axis=1)*FPS, 6, mode="edge")
            pace = np.lib.stride_tricks.sliding_window_view(pace, 13).max(axis=1)
            most, self.soft[side] = straight(pace, carries*apart)
            full = most*(np.linalg.norm(self.rest[knee])+np.linalg.norm(self.rest[ankle]))
            level = np.sqrt(np.maximum(0., full**2-gap[:, 0]**2-gap[:, 2]**2))
            # A foot that is written from the body hangs on it. It pulls nothing down, however still it is.
            pull = np.where(speed < .1, np.clip(gap[:, 1]-level, 0., room), 0.)*(1.-self.owned[side])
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
        for a, b, begin, end in [(a, b, drop[a], drop[b]) for a, b in self.flights]:
            # Nothing pulls in the air, and a body does not spring back at the take-off. It leaves the ground as low as it is and lands as low as it has to be.
            # An even way between the two leaves gravity as it is.
            drop[a:b+1] = np.linspace(begin, end, b-a+1)
        drop = np.minimum(drop, room)
        self.p[:, 1] -= drop
        self.lowered = drop
        for side, (point, *rest) in plans.items():
            if (hangs := drop*self.owned[side]).any():
                # And it goes down with the body, or it would be left behind by as much and miss its place.
                plans[side] = point-hangs[:, None]*[0., 1., 0.], *rest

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
        self.objects = tracks_of(self.args, self.n, carrier)

    def before_taking(self, side):
        """The objects as this hand reaches for them: one that it has taken stays where it took it, or the hand would chase itself."""
        view = dict(self.objects)
        for row in self.args.get("objects", ()):
            for hold in row.get("held", ()):
                if hold["joint"] == side+"-hand":
                    a, b = hold["startFrame"], hold["endFrame"]
                    turned, at = (track.copy() for track in view[row["name"]])
                    turned[a:b], at[a:b] = turned[a], at[a]
                    if "track" in row and b < self.n:
                        # A partner has it from there on. The hand stays with it, and not with where it was itself.
                        k = (a+b)//2
                        turned[k:b], at[k:b] = turned[b], at[b]
                    view[row["name"]] = turned, at
        return view

    def aim(self, side):
        """Elbow, palm and wrist for every key that says where the thumb side of the fist points, the way a blade leaves it, or
        which way the palm looks, as it lies on a door.

        The hand has its place, and one direction is asked of it. What is left is how far it turns about that direction and
        where the elbow goes. All of that is tried, judged by how far elbow, forearm and wrist leave their ease, and the keys
        are chosen together, so that the arm does not turn over between two of them.
        """
        spec, s, chosen = SIDES[side], SIDES[side]["sign"], {}
        _, _, _, hand = spec["arm"]
        rows = [(i, row["frame"], row[side+"Hand"]) for i, row in enumerate(self.args["poses"])
                if "thumb" in row.get(side+"Hand", {}) or directed(row.get(side+"Hand", {}).get("palm"))]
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
            faces = turned @ _unit(np.array(row["palm"], float), THUMB) if directed(row.get("palm")) else None
            # What has to point where it is asked to: the thumb side, or the palm of a hand that lies flat on something.
            mine, flat = (THUMB, False) if "thumb" in row else (FACE, True)
            way = faces if flat else turned @ (np.array(row["thumb"], float)/np.linalg.norm(row["thumb"]))
            point = self.place(name, row["position"])[f]
            # A hand frame with its z along the way, then every turn about it and a handle that lies askew in the palm.
            if motion_rules.rule() >= 23:
                # Sample the roll grid in the take's initial heading. A world-fixed grid
                # changes the available grasps after a rigid yaw of the same scene.
                basis = self.heading[0]
                first = basis @ _swing(mine[None], (basis.T @ way)[None])[0]
            else:
                first = _swing(mine[None], way[None])[0]
            # What lies in this fist may lean towards the fingers. The bare thumb side has to point there itself.
            loose, limits = not flat and self.grasped(side, f, name), lean_of(next((hold for _, hold in gripped(self.args, side, f)), None))
            lean = np.radians(np.linspace(*limits, len(tilts)))[np.searchsorted(tilts, tilt)]*s if loose else tilt
            hands = matrix(way*spin[:, None]) @ first @ matrix(np.array([0., 0., .5] if flat else [0., -1. if loose else 1., 0.])*lean[:, None])
            limb = whole.at(np.full(len(spin), f))
            top, mid, end, miss = limb.solve(point-apply(hands, spec["palm"]), elbow, np.ones(len(spin)))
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
                loose, np.stack((np.sin(lean), 0.*lean, np.cos(lean)), axis=1), mine))
            askew = (np.degrees(lean)*s-np.clip(10., *limits))/25. if loose else np.degrees(tilt)/15.
            off = np.degrees(np.arccos(np.clip(points_to @ way, -1., 1.)))
            rolled = np.degrees(rolled)
            over = lambda v, low, high: np.maximum(0., low-v)+np.maximum(0., v-high)  # noqa: E731
            spot = apply(inv(self.chest[0][f]), end-lower-self.chest[1][f])          # the elbow, seen from the chest
            inside = np.maximum(0., .18-spot[:, 0]*s)*(np.abs(spot[:, 2]) < .13)*(spot[:, 1] < .25)
            cost = ((flex/50.)**2+((aside+5.)/22.)**2+.6*(rolled/70.)**2+.5*(np.degrees(elbow)/70.)**2+askew**2
                    + .4*(over(flex, -60., 70.)+over(aside, -30., 22.)+over(rolled, -PRONE, PRONE))
                    + 200.*miss+30.*inside+50.*(now[:, 0]*rest[0] < 0)+(off/10.)**2)
            if self.near_boxes(limb.at([0]), [f]):
                likely = np.argsort(cost, kind="stable")[:600]
                deep = np.full(len(cost), np.inf)
                deep[likely] = self.arm_in_boxes(limb.at(likely), (end-lower)[likely], end[likely], self.near_boxes(limb.at(likely), np.full(len(likely), f)))
                cost = cost+300.*np.where(np.isfinite(deep), deep, 1.)
            if faces is not None and not flat:
                cost = cost+(np.degrees(np.arccos(np.clip(palms @ faces, -1., 1.)))/25.)**2
            elif "palm" in row and not flat:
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
        self.loose_arms()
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
                if not self.seen and hasattr(self, "reaching_down"):
                    import motion_ground
                    motion_ground.touch(self, side)
                news |= self.settle(side, bool(k) or not again)
                ready.add(side)
                self.hold(ready)
            if news:
                rounds = max(rounds, k+2)
            k += 1
            if k > 1 and not news and max(np.abs(self.objects[name][1]-before[name][1]).max() for name in before) < 1e-4:
                break

    def loose_arms(self):
        """Shoulders that rise and round, and arms that hang and swing. A hand with a place is put there afterwards."""
        self.arm_drops = {}
        gravity = motion_rules.rule() >= 6 and not self.based
        if not self.life.on and not gravity:
            return
        rotation, origin = self.chest
        for side, spec in SIDES.items():
            clavicle, upper, lower, _ = spec["arm"]
            if self.life.on:
                up, ahead = np.radians(self.life.shoulders(side)).T*spec["sign"]
                self.r[:, clavicle] = matrix(np.stack((0.*up, -ahead, up), axis=1)) @ self.r[:, clavicle]
                turned, top = chain(rotation, origin, self.r, (clavicle, upper), self.rest)
                swing, out = np.radians(self.life.hang(side, top, rotation)).T
                turning = matrix(-swing[:, None]*self.life.left+(spec["sign"]*out)[:, None]*self.life.front)
                self.r[:, upper] = inv(turned @ inv(self.r[:, upper])) @ turning @ turned
                self.r[:, lower] = self.r[:, lower] @ matrix((np.maximum(0., swing)*.5+np.radians(self.life.bend(side)))[:, None]*[0., -spec["sign"], 0.])
            if gravity and (self.life.on or any(row.get(side+"Hand", {}).get("relax") for row in self.args["poses"])):
                free = motion_alive.idle_arm(self.args, side, self.n)
                if free.any():
                    self.drop_arm(side, free)

    def drop_arm(self, side, free):
        """Hang from the moving shoulder in a level frame. Keep the old pose through an inversion or a written reach."""
        spec, chest = SIDES[side], self.chest[0]
        s, (_, upper, lower, hand) = spec["sign"], spec["arm"]
        limb = self.arm(side)
        # Judge the released poses alone. A roll with both hands placed must not
        # change the arm swing of the upright walk before or after it.
        tilt = np.degrees(np.arccos(np.clip(chest[:, 1, 1], -1., 1.)))
        low = limb.origin[:, 1] < self.ground+.90
        if not ((free == 1.) & ((tilt > 10.) | low | (self.life.seat > 0.))).any():
            return
        # reach_out samples this arm even at the placed end of a reach, to
        # decide how long it takes. Give it the hanging palm throughout.
        hanging = motion_alive.idle_arm(self.args, side, self.n, reference=True)
        boxes = self.near_boxes(limb, slice(None))
        swing, out = self.life.hang(side, limb.origin).T
        elbow = 14.+self.life.bend(side)+.5*np.maximum(0., swing)
        # Undo the turn of the chest relative to the heading, with a little delay. As the chest
        # turns upside down the short way round changes sides, so let go before then.
        level = vector(inv(chest) @ self.heading)
        limits = motion_rules.JOINTS
        angle = np.degrees(np.linalg.norm(level, axis=1))
        level *= ease((limits["shoulderUp"]["limit"][1]-angle)/36.)[:, None]
        level[:, 0] = np.minimum(level[:, 0], np.radians(limits["shoulderBack"]["easy"][1]))
        level[:, 2] = s*np.maximum(s*level[:, 2], -np.radians(18.))
        # In a fast flip start releasing the shoulder before reaching the inverted frames.
        size = np.linalg.norm(level, axis=1)
        level *= (-unhurried(-size, np.radians(10.))/np.maximum(size, 1e-9))[:, None]
        level = motion_alive.soft(level, 4, self.life.loop)
        if self.life.loop:
            level[0] = .65*level[0]+.35*level[-2]
        level[1:] = .65*level[1:]+.35*level[:-1]
        upright = chest @ matrix(level)
        # A relaxed hand curls in towards the knee. Measure its tips in the forearm frame once.
        tips = []
        first = hand+1
        for j in spec["fingers"]:
            if self.sk.bone_order_names[j].endswith("End"):
                tips.append(chain(self.r[:, hand], self.rest[hand], self.r, range(first, j+1), self.rest)[1])
                first = j+1
        tips = np.stack(tips, axis=1)
        if self.seen:
            # Verification skips leg IK. The leg in self.r is still in its
            # starting pose, so take the knee and ankle from the delivered motion.
            hip, knee, ankle = (self.seen["posed_joints"][:, j] for j in spec["leg"])
        else:
            leg = self.limb_leg(side, self.r, self.r[:, 0], self.p)
            hip, knee, ankle = leg.origin, leg.origin+leg.a, leg.end

        def pose(give):
            top, mid = arm_pose(side, (9.+out+.32*give)[:, None], (3.+swing+.25*give)[:, None], (elbow+.8*give)[:, None], 18.)
            top = upright @ top
            # A combined tilt and twist can still take the upper arm behind or across
            # the chest. Limit the actual direction in the same axes as the report.
            way = apply(inv(chest) @ top, self.rest[lower])/limb.l1
            for region, axis in (("shoulderBack", [0., 0., -1.]), ("shoulderAcross", [-s, 0., 0.]), ("shoulderUp", [0., 1., 0.])):
                limit = np.radians(limits[region]["limit"][1])
                cap = -np.cos(limit) if region == "shoulderUp" else np.sin(limit)
                dot = way @ axis
                over = dot > cap
                if over.any():
                    along = _unit(way[over]-dot[over, None]*axis, np.array([s, 0., 1.])/np.sqrt(2.) if region == "shoulderUp" else [0., -1., 0.])
                    goal = np.array(axis)*cap+np.sqrt(1.-cap**2)*along
                    top[over] = chest[over] @ _swing(way[over], goal) @ inv(chest[over]) @ top[over]
                    way[over] = goal
            return top, mid

        near = np.zeros(self.n, dtype=bool)
        obstacle = None
        def blocked(top, mid, record=False):
            nonlocal obstacle
            joint = limb.origin+apply(top, self.rest[lower])
            wrist = joint+apply(top @ mid, self.rest[hand])
            ends = joint[:, None]+apply((top @ mid)[:, None], tips)
            tip = ends[:, 2]
            inside = (np.minimum(joint[:, 1], wrist[:, 1]) < self.ground+.045) | (ends[:, :, 1].min(axis=1) < self.ground+.018)
            for a, b in ((limb.origin, joint), (joint, wrist), (wrist, tip)):
                inside |= motion_readback._apart(a, b, hip, knee) < .119
                inside |= motion_readback._apart(a, b, knee, ankle) < .10
            if boxes:
                x = np.linspace(0., 1., 9)[:, None]
                places = np.concatenate([ends, *(a[:, None]+(b-a)[:, None]*x for a, b in ((limb.origin, joint), (joint, wrist), (wrist, tip)))], axis=1)
                gap = self.room_beside(places, boxes, .05).min(axis=(0, 2))
                if record:
                    near[:] = ~inside & (gap >= .045) & (gap < .05)
                    if self.soft_arms is not None:
                        obstacle = ~inside & (gap < .05)
                inside |= gap < .05
            return inside

        # The elbow gives first. Bring it out and forward a little, starting before the wrist would hit.
        give = np.zeros(self.n)
        refine = bool(boxes) and motion_rules.rule() >= 39
        for step in range(20):
            low = blocked(*pose(give), record=refine and step == 0) & (hanging > 0.)
            if not low.any():
                break
            give[low] += 5.
        if give.any():
            if refine and near.any():
                give = _refine_arm_give(give, near, lambda v: blocked(*pose(v)))
            smooth = motion_alive.soft(unhurried(give, 5.), 6, self.life.loop)
            # Restore the clearance lost to smoothing gradually, so the hand
            # does not jerk on the first or last frame beside the knee.
            give = smooth+unhurried(np.maximum(0., give-smooth), .5)
        top, mid = pose(give)
        start = self.r[:, [upper, lower]]
        target = np.stack((inv(limb.parent) @ top, mid), axis=1)
        change = vector(inv(start) @ target)*hanging[:, None, None]
        self.r[:, [upper, lower]] = start @ matrix(change)
        if obstacle is not None and (obstacle & (hanging == 1.) & (give > 0.) & (give < 60.)).any():
            import motion_arm_clearance
            motion_arm_clearance.prepare(self, side, boxes, obstacle, give, hanging, free, top, mid, pose)
        if not np.array_equal(free, hanging):
            self.arm_drops[side] = start, change

    def wrist_of(self, i, side, spec):
        """Degrees that this pose bends a wrist to the palm and to the thumb, on top of what the clip or a borrowed pose has there."""
        asked = [spec.get(name, 0.) for name in ("wristDegrees", "wristSideDegrees")]
        if not self.exact(i) or not {"wristDegrees", "wristSideDegrees"} & spec.keys():
            return tuple(asked)
        hand = SIDES[side]["arm"][3]
        own, straight = self.r[self.arrival(side+"-arm", self.args["poses"][i]["frame"]), hand], self.sk.relaxed_hands_rest_pose.numpy()[hand].astype(float)
        seen = lambda turned: bent_wrist(turned.T @ self.rest[hand], straight.T @ self.rest[hand])  # noqa: E731
        goal = [spec.get(name, now) for name, now in zip(("wristDegrees", "wristSideDegrees"), seen(own))]
        return motion_on_clip.bent_on_top(lambda *more: wrist_bend(side, *more), seen, own, goal)

    def body_hand(self, side, frames, states, i, w):
        """How far each frame belongs to a hand whose place moves with the body and that holds nothing, and to one placed beside the pelvis."""
        mine = np.array([0. if s.fixed or s.free else 1. for s in states])
        after = np.minimum(i+1, len(frames)-1)
        beside = np.array([float(s.body) for s in states])
        share, beside = ease(1.5*(mine[i]*(1.-w)+mine[after]*w)-.5), beside[i]*(1.-w)+beside[after]*w
        for row in self.args.get("objects", ()):
            for hold in row.get("held", ()):
                if hold["joint"] == side+"-hand":
                    share = share*ease((np.maximum(hold["startFrame"]-self.t, self.t-hold["endFrame"]))/10.)
        return share, beside

    def reach_out(self, side, spec):
        s = spec["sign"]
        clavicle, upper, lower, hand = spec["arm"]
        hanging = self.arm(side)
        held = self.hand_point(side, hanging)
        # Choose elbows and palm directions for occupied keys from their own pose.
        reference = hanging
        if side in self.arm_drops:
            self.r[:, [upper, lower]] = self.arm_drops[side][0]
            reference = self.arm(side)
        keys, aimed, loose = Keys(), self.aim(side), {}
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
                              wrist=self.wrist_of(i, side, hand_spec))
                state.body = name == "pelvis"
                if self.degrees and "swivelDegrees" not in hand_spec:
                    state.swivel = reference.swivel
                if i in aimed:
                    elbow, palm, state.wrist, _ = aimed[i]
                    space = self.space(name)
                    state.swivel = np.full(self.n, elbow)
                    state.palm = np.tile(palm, (self.n, 1)) if space is None else apply(space[0], palm)
                elif "swivelDegrees" not in hand_spec:
                    loose[frame] = state
            elif hand_spec.get("relax") or self.covers(i, upper):
                state = State(held, None, hanging.swivel, np.zeros((self.n, 3)), free=True)
            else:
                continue
            keys[frame] = state, row.get("ease", "smooth")
        if loose and self.args.get("obstacles"):
            others = {f: float(state.swivel[f]) for f, (state, _) in keys.items() if f not in loose and not state.free}
            for frame, elbow in self.free_elbows(side, reference, loose, others).items():
                loose[frame].swivel = np.full(self.n, elbow)
        free = State(held, None, hanging.swivel, np.zeros((self.n, 3)), free=True)
        if not keys:
            keys[0] = free, "smooth"

        def evaluate(rows, side=side, free=free):
            # A contact is where the poses put it, not where a swinging hand happens to be.
            point, swivel, palm, _, _, wrist = self.hand_track(side, rows, free, lives=False)
            return point, None, swivel, palm, wrist
        keys = self.states(keys, side+"-hand", evaluate, free)
        self.pass_by(side, keys, free)
        track = None
        if side in self.arm_drops and not self.seen:
            # The key track (including patient waits) now knows when the arm
            # is occupied. Keep its original IK reference at a written place.
            track = self.hand_track(side, keys, free)
            start, change = self.arm_drops[side]
            self.r[:, [upper, lower]] = start @ matrix(change*(1.-track[3])[:, None, None])
        if "hands" in self.impulse and not self.seen:
            grip = (track or self.hand_track(side, keys, free))[3]
            if grip.min() < 1.:
                self.fling_free(side, 1.-grip)
        if not all(state.free for state, _ in keys.values()):
            track = track or self.hand_track(side, keys, free)
            if "hands" in self.impulse:
                track = (self.fling(side, keys, free, track[0]), *track[1:])
            active = track[3] > 1e-6
            if self.soft_arms and side in self.soft_arms:
                self.soft_arms[side].active[active] = False
            asked = self.asked(side, active, keys)
            if self.seen:
                there = points(self.seen, self.sk, side+"-hand")
                self.astray[side+"-hand"] = track[0]-there
                miss = np.linalg.norm(there-track[0], axis=1)
                floor = motion_rules.rule() >= 64 and any(side+"-hand@ground" in p.get("support", ()) for p in self.args["poses"])
                if (floor or (self.on_body(keys, free, side) > 0).any()) and active.any() and miss[active].max() > 1e-4:
                    # Solving the request again tells where the skin kept the hand out.
                    self.surfaced[side+"-hand"] = moved = self.solved_again().surfaced.get(side+"-hand", np.zeros((self.n, 3)))
                    self.astray[side+"-hand"] += moved
                    miss = np.linalg.norm(there-track[0]-moved, axis=1)
                self.clamps[side+"-hand"] = np.where(active & (track[4] > 1e-6) & ~(self.detoured(side) & ~asked), miss, 0.)
                return
            free_joints = self.r[:, list(spec["arm"])].copy()
            self.ways = {self.args["poses"][i]["frame"]: v[3] for i, v in aimed.items()}
            self.asks = [f for f, (state, _) in keys.items() if not state.free and np.abs(state.palm).max() > 1e-6]
            self.reach_hand(side, *track, self.windows(side+"-hand"))
            # Keeping the arm out of the body solves it again, with the forearm turned the way that was chosen.
            self.surface(side, track, free_joints, self.on_body(keys, free, side), self.on_body(keys, free, side, loose=True))
            self.ways, self.asks = {}, ()
            self.untangle(side, asked)
            self.unwring(side, track[3], free_joints[:, 3])

    def pass_by(self, side, keys, free):
        """A hand comes to a partner from outside and leaves the same way, and it hangs again if no pose says where it goes."""
        for row in self.args.get("hovers", ()):
            if row["side"] != side:
                continue
            for frame, a, b in ((row["before"], row["before"], row["startFrame"]), (row["after"], row["endFrame"]-1, row["after"])):
                if 0 <= frame < self.n and not any(a <= f <= b and f not in (row["startFrame"], row["endFrame"]-1) for f in keys):
                    there = State(self.place(row["object"], row["away"]), None, keys[row["startFrame"]][0].swivel, keys[row["startFrame"]][0].palm, row["object"])
                    keys[frame] = there, "smooth"
            if not any(f > row["after"] for f in keys) and row["after"] < self.n-1 and not self.based:
                keys[self.n-1] = free, "smooth"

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
        frames, states, _ = self.patient(keys, self.args.get("_idlePace", {}).get(side, 0)).rows(self.args, self.n, free if self.based else None)
        i, w, _, _ = locate(frames, self.delay.get(side+"-arm", self.punctual(side+"-hand")))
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
            which = request_of(self.args, self.given, self.n, self.sourced, self.flown)
            self.again = SOLVED.get(which)
            if self.again is None:
                work = Solver(self.args, self.given, self.n, self.sourced, flown=self.flown)
                work.run()
                self.again = remember(which, work)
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

    def hand_track(self, side, keys, free, lives=True):
        frames, states, modes = self.patient(keys, self.args.get("_idlePace", {}).get(side, 0)).rows(self.args, self.n, free if self.based else None)
        times = self.delay.get(side+"-arm", self.punctual(side+"-hand"))
        points = np.array([s.point for s in states])
        struck = self.throws(side, frames, points, self.struck(side+"-hand", frames))
        thrown = [k for k, v in struck.items() if not isinstance(v, tuple)]
        point, i, w = self.travel(frames, points, modes, times, [s.fixed for s in states], struck)
        after, at = np.minimum(i+1, len(frames)-1), np.arange(self.n)
        swivels, palms = np.array([s.swivel for s in states]), np.array([s.palm for s in states])
        wrists = np.array([np.broadcast_to(s.wrist, (self.n, 2)) for s in states], float)
        blows = {k: v for k, v in struck.items() if isinstance(v, tuple)}
        going = lambda way, turns=0: through(frames, modes, times, way, turns, self.under_way(frames), blows)  # noqa: E731
        grip, loose = np.array([0. if s.free else 1. for s in states]), np.array([s.swings for s in states])
        if len(frames) > 1:
            # Hands swing around the shoulder: half chord, half circle. An arm that only swings along keeps its length.
            shoulder = self.chest[1]+apply(self.chest[0], [SIDES[side]["sign"]*.165, .232, -.004])
            reach = points-shoulder
            far = np.linalg.norm(reach, axis=2)
            ahead = reach[i, at]/np.maximum(far[i, at], 1e-6)[:, None]
            arc = apply(matrix(going(lambda k, t: way_round(reach[k, t], reach[k+1, t]), 1)), ahead)*(
                far[i, at][:, None]+going(lambda k, t: (far[k+1, t]-far[k, t])[:, None]))
            straight = reach[i, at]+going(lambda k, t: reach[k+1, t]-reach[k, t])
            bow = np.where(loose[i] & loose[after], 1., .5)
            if thrown:
                # The way of a throw is on the line of the flight already.
                bow = np.where(np.isin(i, thrown) | np.isin(i, np.array(thrown)-1), 0., bow)
            if "strike" in modes:
                # A blow takes the short way.
                bow = np.where(np.array(modes)[i] == "strike", 0., bow)
            point = point+bow[:, None]*(arc-straight)
        point = self.recoiled(side+"-hand", point)
        pull = grip*~loose
        if len(frames) == 1:
            swivel, palm, wrist = swivels[0], palms[0], wrists[0]
        else:
            turned = going(lambda k, t: unwound(np.angle(np.exp(1j*(swivels[k+1, t]-swivels[k, t]))), np.zeros(len(t), int))[:, None])
            # Directions turn evenly from one to the other. Straight across, two opposite ones would swap in a single frame.
            a, b = palms[i, at], palms[after, at]
            la, lb = np.linalg.norm(a, axis=1, keepdims=True), np.linalg.norm(b, axis=1, keepdims=True)
            facing = apply(matrix(going(lambda k, t: way_round(palms[k, t], palms[k+1, t]), 1)), a/np.maximum(la, 1e-6))*(la+(lb-la)*w[:, None])
            swivel, wrist = swivels[i, at]+turned[:, 0], wrists[i, at]+going(lambda k, t: wrists[k+1, t]-wrists[k, t])
            palm = self.lingering(np.where((la > 1e-6) & (lb > 1e-6), facing, a+(b-a)*w[:, None]))
        if self.life.on and lives:
            self.life.clocks[side] = frames
            point, trail = self.life.hand(side, point, self.chest, *self.body_hand(side, frames, states, i, w), palm)
            wrist = wrist+trail[:, None]*[1., 0.]
        if side in self.args.get("_panelReach", {}) and motion_rules.rule() >= 24:
            point = point+self.args["_panelReach"][side]
        return point, swivel, palm, grip[i]+(grip[after]-grip[i])*w, pull[i]+(pull[after]-pull[i])*w, wrist

    def lingering(self, palms):
        """A palm that nobody asks about any more turns back to its ease in no less than LINGER frames, and as long before it is asked.
        The forearm unwinds from where it was then, so it notes the frame that says how far that is."""
        asked, self.wound = np.linalg.norm(palms, axis=1), np.arange(self.n)
        sure = np.flatnonzero(asked > .98)
        if not len(sure) or len(sure) == self.n:
            return palms
        last, following = np.maximum.accumulate(np.where(asked > .98, self.wound, -1)), np.minimum.accumulate(np.where(asked > .98, self.wound, self.n)[::-1])[::-1]
        left = [np.where(there, 1.-np.abs(self.wound-at)/LINGER, 0.) for there, at in ((last >= 0, last), (following < self.n, following))]
        until = np.full(self.n, self.n)                # Up to this frame the palm before counts.
        for a, b in zip(sure, sure[1:]):
            if b-a > 1:
                # It changes over where nobody asks for either, or one would take the place of the other at full strength in a single frame.
                middle, weak = (a+b)//2, a+1+np.flatnonzero(asked[a+1:b] < asked[a+1:b].min()+1e-9)
                until[a+1:b] = int(np.clip(weak[np.abs(weak-middle).argmin()], a+LINGER, b-LINGER)) if b-a >= 2*LINGER else middle
        near = np.where((self.wound <= until) & (last >= 0) | (following == self.n), last, following)
        size, open_ = np.maximum(asked, np.clip(np.maximum(*left), 0., 1.)), asked <= .98
        self.wound = np.where(open_, near, self.wound)
        return np.where(open_[:, None], palms[near]*size[:, None], palms)

    def patient(self, keys, least=0):
        """A hanging hand waits and then reaches in under a second. It also comes back at that pace. least: frames that its way takes anyhow."""
        result, order = Keys(keys), sorted(keys)
        for a, b in zip(order, order[1:]):
            (first, mode), (last, _) = keys[a], keys[b]
            if first.free == last.free or mode != "smooth":
                continue
            at = b if first.free else a
            pace = max(least, reach_frames(first.point[at], last.point[at]))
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
        # The hand may be far away for one frame, as in a blow. The girdle is heavy: it comes along early and stays a little.
        size = np.linalg.norm(full, axis=1)
        turned = np.where(active, share*size, 0.)
        spread = unhurried(turned, np.radians(GIRDLE))
        share = np.where(spread > turned, spread/np.maximum(size, 1e-9), share)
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
            asked[self.arrival(side+"-arm", frame)] = not state.free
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
        asked = np.linalg.norm(palm, axis=1)
        palm, asked = palm/np.maximum(asked, 1e-9)[:, None], ease(asked)
        for k in range(16):
            top, mid, end, _ = limb.solve(point-apply(turned, offset), swivel, grip)
            along = _unit(end-limb.origin-apply(top, self.rest[lower]), limb.axis)
            turned = mid @ wrist
            face = _unit(Limb.across(apply(turned, [0., -1., 0.]), along), limb.bend)
            wish = Limb.across(palm, along)
            size = np.linalg.norm(wish, axis=1)
            if last is None:
                last = steady(signed(along, face, _unit(wish, face)), size)
                # Each key asks for its palm on the short way round, whatever the forearm did before.
                goals = {f: float(np.angle(np.exp(1j*last[f]))) for f in self.asks}
                sides = branches(last, {**goals, **self.ways})
            else:
                last = steady(signed(along, face, _unit(wish, face)), size, last)
            roll = (np.clip(last+sides, -ROLL, ROLL)*ease(size/.5))[self.wound]*asked
            if k > 5:
                # Where place and palm chase each other they meet half way.
                roll = (roll+before)/2
            before = roll
            mid = matrix(along*(roll*.5)[:, None]) @ mid
            turned = self.hold_grip(matrix(along*roll[:, None]) @ turned, windows, side, along)
        return top, mid, turned, np.linalg.norm(end+apply(turned, offset)-point, axis=1)

    def hold_grip(self, natural, windows, side, along):
        """A hand in contact keeps its angle to the object while the wrist can still follow. along is where the forearm points."""
        result = natural
        for spec in windows:
            if spec.get("strike"):
                continue                          # A fist does not stick to what it hits.
            a, b = spec["startFrame"], spec["endFrame"]-1
            space = self.space(spec["object"])
            fixed = (np.tile(natural[a], (self.n, 1, 1)) if space is None
                     else space[0] @ (spec["turned"] if "turned" in spec else space[0][a].T @ natural[a]))
            if self.bending and np.ptp(self.bending[0][a:b+1], axis=0).max() > 1e-6:
                # A wrist that the poses inside bend further turns the hand on what it holds.
                _, straight, bend = self.bending
                fixed = fixed @ (inv(straight[a]) @ inv(bend[a]) @ bend @ straight[a])
            x = np.maximum(a-self.t, self.t-b)
            weight = ease(1.-np.maximum(0., x)/10.)
            turn_vector = vector(inv(result) @ fixed)
            # Who lies flat on a partner bends the wrist as far as it goes.
            weight *= yielding(np.linalg.norm(turn_vector, axis=1), np.radians(75. if "turned" in spec else 50.))
            result = result @ matrix(turn_vector*weight[:, None])
        return result if motion_rules.rule() == motion_rules.OLD or result is natural else self.spared(side, natural, result, along)

    def spared(self, side, natural, held, along):
        """The hands that hold something, with no wrist bent farther than people can. What is too much for it turns the hand on the thing: around the
        bar in the fist, or flat on the surface under the palm, by just that much. The palm stays where it is.

        The bend is taken as one way from the straight wrist, and what is beyond the easy region is drawn back along it. Two angles held in bounds one
        by one would whirl the hand, because near the thumb a small turn is a large change of the angle to the palm.
        """
        hand, s = SIDES[side]["arm"][3], SIDES[side]["sign"]
        straight = _unit(self.sk.relaxed_hands_rest_pose.numpy()[hand].astype(float).T @ self.rest[hand], np.array([s, 0., 0.]))
        level = np.hypot(straight[0], straight[1])
        to_palm = np.array([-straight[1], straight[0], 0.])*s/level
        to_thumb = np.array([straight[0]*straight[2]/level, straight[1]*straight[2]/level, -level])

        def bend(hands):
            """Degrees from straight, and their parts to the palm and to the thumb."""
            there = apply(inv(hands), along)
            size, out = np.degrees(np.arccos(np.clip(there @ straight, -1., 1.))), there-(there @ straight)[:, None]*straight
            out = _unit(out, to_palm)
            return there, out, size, size*(out @ to_palm), size*(out @ to_thumb)
        (by_itself, _, _, *own), (there, out, size, *now) = bend(natural), bend(held)
        # What the request or the arm does by itself is easy, and it stays allowed where it is beyond the limit already.
        reach = []
        ranges = motion_rules.JOINTS
        for k, power in (("easy", 4.), ("limit", 2.)):
            wide = np.maximum(1., stretched(*own, [ranges[name][k] for name in ("wrist", "wristSide")], power))
            reach.append(size/np.maximum(stretched(*now, [[v*wide for v in ranges[name][k]] for name in ("wrist", "wristSide")], power), 1e-6))
        # That is no leave to bend it as far in every other direction: there it ends where people do.
        beyond = np.flatnonzero(wide > 1.)
        if len(beyond):
            asked = bent_to(side, by_itself[beyond], straight)
            ends = [(np.minimum(low+.7, v)-1e-6, np.maximum(high-.7, v)+1e-6) for v, (low, high) in zip(asked, (ranges["wrist"]["limit"], ranges["wristSide"]["limit"]))]
            near, far = np.zeros(len(beyond)), np.full(len(beyond), 170.)
            for _ in range(30):
                half = (near+far)/2
                t = np.radians(half)[:, None]
                inside = np.all([(low <= v) & (v <= high) for v, (low, high) in zip(bent_to(side, straight*np.cos(t)+out[beyond]*np.sin(t), straight), ends)], axis=0)
                near, far = np.where(inside, half, near), np.where(inside, far, half)
            for row in reach:
                row[beyond] = np.minimum(row[beyond], near)
        easy, limit = reach
        room = np.maximum(.8*(limit-easy), .5)
        to = np.where(size > easy, easy+room*(1.-np.exp(-np.maximum(0., size-easy)/room)), size)
        busy = np.flatnonzero(size-to > 1e-6)
        if not len(busy):
            return held
        t, result = np.radians(to[busy])[:, None], held.copy()
        result[busy] = _swing(apply(held[busy], straight*np.cos(t)+out[busy]*np.sin(t)), along[busy]) @ held[busy]
        return result

    def run(self):
        self.pelvis()
        self.joints()
        self.heading = body(self.yaw)
        if motion_rules.rule() >= 64 and self.seen and not self.based:
            import motion_ground
            motion_ground.delivered(self)
        # Feet only need the pelvis. They may lower it, so the chest and arms come later.
        self.legs_before_chest()
        self.torso()
        if motion_rules.rule() >= 64 and not self.based:
            import motion_ground
            motion_ground.seated(self)
        if motion_rules.rule() >= 64 and self.seen and not self.based and any(gait.get("walking") for gait in self.args.get("gait", ())):
            # A walk tips the hips and the back after everything was solved, and arms go along. A place at the chest is read from the chest that the file has.
            self.p, self.r[:, 0] = self.seen["root_positions"].copy(), self.seen["global_rot_mats"][:, 0]
            self.chest = self.seen["global_rot_mats"][:, 3].copy(), self.seen["posed_joints"][:, 3].copy()
        self.arms()
        self.watch()
        if motion_rules.rule() >= 64 and not self.based and not self.seen:
            motion_ground.rest(self)
        return self.r, self.p

    def contacts(self):
        rows = [dict(c, anchor=np.asarray(c["anchor"]).round(9).tolist()) for c in self.holds]
        if motion_rules.rule() >= 64 and self.surfaced:
            import motion_ground
            return motion_ground.anchors(self, rows)
        return rows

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


SOLVED = {}                                    # the last request that was solved: to measure what came of it, the same one is asked for again


def request_of(args, base, n, sourced, flown):
    """Everything that an answer of the solver depends on, as a number."""
    return hashlib.sha256(pickle.dumps((args, base, n, sourced, flown, motion_rules.rule()))).digest()


def remember(which, solver):
    # What the skin did to its hands, the arms that swing over directly, and the rotations. A copy: the caller goes on with the arrays of the solver.
    answer = SimpleNamespace(surfaced={joint: track.copy() for joint, track in solver.surfaced.items()}, detours=[dict(row) for row in solver.detours], r=solver.r.copy())
    SOLVED.clear()
    SOLVED[which] = answer
    return answer


def shifted(args, base, n):
    """A by-only edit keeps world orientations and all unrelated local channels from the base."""
    from motion_edit import solve_limb
    sk, size = skeleton(77), args.get("characterScale", 1.)
    r, p = (channel[:n].astype(float) for channel in base)
    tracks = pose_tracks(r, p, sk, FPS)
    shift = np.zeros_like(p)
    for key in ("pelvis", *LIMBS):
        keys = Keys({row["frame"]: (row[key]["by"], row.get("ease", "smooth")) for row in args["poses"] if key in row})
        if not keys:
            continue
        frames, offsets, modes = keys.rows(args, n, rest=[0., 0., 0.])
        offsets = np.asarray(offsets)/size
        i, change = follow(frames, np.diff(offsets, axis=0), modes, np.arange(n))
        delta = offsets[i]+change
        if key == "pelvis":
            shift = delta
        else:
            solve_limb(r, tracks, sk, LIMBS[key], delta-shift)
    np.add(p, shift, out=p, where=shift != 0)
    return r, p, [], [], []


def solve(args, base, n, sourced, *, soft_arms=None):
    """Rotations and pelvis, the contacts in them, and the frames in which an arm swings over directly."""
    if relative(args):
        return shifted(args, base, n)
    which, solver = request_of(args, base, n, sourced, None), Solver(args, base, n, sourced)
    solver.soft_arms = soft_arms
    r, p = solver.run()
    if not solver.flights:
        remember(which, solver)
    for _ in range(4 if solver.flights else 0):
        flown, error = motion_flight.rounds(solver, r, p)
        if error < motion_flight.NEAR:
            break
        solver = Solver(args, base, n, sourced, flown=flown)
        r, p = solver.run()
    # No degrees at all: it lies across the hand and stays like that.
    leans = [dict(object=row["name"], startFrame=hold["startFrame"], lean=[] if hold.get("rigid") else hold["lean"])
             for row in solver.args.get("objects", ()) for hold in row.get("held", ()) if hold.get("lean")]
    return r, p, solver.contacts(), solver.detours, leans


@motion_geometry_cache.remember("trace")
def trace(args, base, n, sourced, tracks, detours=()):
    """What the request wished for and how far the delivered file stays from it. Quick, because nothing is solved,
    unless the report claims that an arm took a detour."""
    solver = Solver(args, base, n, sourced, tracks, detours)
    _, p = solver.run()
    return dict(contacts=solver.contacts(), clamps=solver.clamps, heels=solver.heels, surfaced=solver.surfaced, lowered=solver.lowered, stepped=solver.stepped, gaze=solver.gaze, path=p, late=solver.arrival, life=solver.life.moved,
                yaw=solver.yaw, lean=solver.lean, share=solver.share, rolls=solver.rolls, shuffles=solver.shuffles, pushed=solver.pushed,
                pulled=solver.pulled, astray=solver.astray, moved=solver.moved if solver.based else np.ones(n, bool), detours=solver.confirmed,
                soles={side: free.point for side, (free, _, _) in solver.stepped_in_clip.items()},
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
    return bent_wrist(tracks["global_rot_mats"][frame, hand].T @ arm, straight.T @ offset)


def bent_wrist(now, rest):
    """Degrees to the palm and to the thumb between two directions of the forearm, as the hand sees them."""
    now, rest = (v/np.linalg.norm(v) for v in (now, rest))
    return [float(np.degrees(np.arctan2(sign*now[k], abs(now[0]))-np.arctan2(sign*rest[k], abs(rest[0])))) for sign, k in ((1, 1), (-1, 2))]


def replay(data, sk):
    return pose_tracks(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), sk, FPS)


def measure(args, data, sk, contacts, tracks=None, trace=None):
    """Errors of every authored target and contact, on the saved motion, in real metres of the scene."""
    tracks = tracks or replay(data, sk)
    n, size = len(tracks["root_positions"]), args.get("characterScale", 1.)
    objects = tracks_of(args, n, carried_by(tracks, sk))
    objects["pelvis"] = tracks["global_rot_mats"][:, 0], tracks["root_positions"]
    objects["chest"] = tracks["global_rot_mats"][:, 3], tracks["posed_joints"][:, 3]

    def world(name, point, span):
        point = np.asarray(point, float)
        if name not in objects:
            return np.tile(point, (len(span), 1))
        r, p = objects[name]
        return apply(r[span], point)+p[span]

    def palm_error(side, spec, frame):
        """Compare with the written direction in its own space, before any wrist or reach correction."""
        yaw = Rotation.from_matrix(tracks["global_rot_mats"][frame, 0]).as_euler("YXZ", degrees=True)[0]
        if trace is not None and abs((yaw-trace["yaw"][frame]+180.) % 360.-180.) > 1.:
            yaw = trace["yaw"][frame]             # Upside down or lying, the angles alone do not tell the heading.
        name, palm = spec.get("space", "world"), spec["palm"]
        if directed(palm):
            way = (objects[name][0][frame] if name in objects else np.eye(3)) @ _unit(np.array(palm, float), np.eye(3)[0])
        else:
            way = body(yaw) @ palm_way(side, palm)
            if trace is not None and name in ("pelvis", "chest") and trace["share"][frame] > 0:
                way = trace["lean"][frame] @ way
        turned = tracks["global_rot_mats"][frame, SIDES[side]["arm"][3]]
        facing = -turned[:, 1] @ way
        return round(float(np.degrees(np.arccos(np.clip(facing, -1., 1.)))), 1), named(-(body(yaw).T @ turned)[:, 1])

    def held_hand(row, side):
        """The first placed hand anchors a contact. Between keys the last placement lasts until release."""
        hand = {}
        for pose in args["poses"]:
            if pose["frame"] >= row["endFrame"]:
                break
            spec = pose.get(side+"Hand", {})
            if "position" in spec:
                hand = spec
                if pose["frame"] >= row["startFrame"]:
                    break
            elif spec.get("relax") or "pose" in pose:
                hand = {}
        return hand

    track = {joint: points(tracks, sk, joint) for joint in LIMBS.values()}
    rows = []
    if trace and relative(args):
        before = pose_tracks(*trace["base"], sk, FPS)
        changes = {joint: (path-points(before, sk, joint))*size for joint, path in track.items()}
    for row in args["poses"]:
        # Footsteps the engine placed itself are its own means, not something the caller asked for.
        row = row.get("gesture", row)
        for key, joint in LIMBS.items() if "auto" not in row else ():
            if trace and "by" in row.get(key, {}):
                error = float(np.linalg.norm(changes[joint][row["frame"]]-row[key]["by"]))
                rows.append(dict(frame=row["frame"], joint=joint, errorMetres=round(error, 6),
                                 toleranceMetres=TARGET, passed=error <= TARGET))
                continue
            if "position" not in row.get(key, {}):
                continue
            asked = row["frame"]
            frame = trace["late"](joint.replace("hand", "arm"), asked) if trace and row[key].get("space") in ("pelvis", "chest") else asked
            goal = world(row[key].get("space", "world"), row[key]["position"], [frame])[0]
            # A held foot with a raised heel is asked for by the place where it stands.
            goal = next((at[frame] for a, b, at in (trace["rolls"].get(joint, ()) if trace else ()) if a <= frame < b and frame in at), goal)
            # And one whose heel the engine lifted by where its toes stand.
            heel = 0.
            if trace and joint in trace["heels"]:
                lift, way = trace["heels"][joint]
                heel, goal = lift[frame], goal+way[frame]
            # A body that tips over takes the feet and palms of its own space along.
            leans = trace is not None and row[key].get("space") in ("pelvis", "chest") and trace["share"][frame] > 0
            if leans and key.endswith("Foot"):
                goal = goal+along(trace["lean"][[frame]], tracks["global_rot_mats"][[frame], SIDES[joint.split("-")[0]]["leg"][2]])[0]
            out = trace["surfaced"][joint][frame] if trace and joint in trace["surfaced"] else np.zeros(3)
            push = trace["pushed"][joint][frame] if trace and joint in trace["pushed"] else np.zeros(3)
            # A style or a swing moves a hand of the body on purpose.
            swung = trace["life"][joint][frame] if trace and joint in trace["life"] else np.zeros(3)
            error = float(np.linalg.norm(track[joint][frame]-goal-out-push-swung))*size
            rows.append(dict(frame=asked, joint=joint, errorMetres=round(error, 6), toleranceMetres=TARGET,
                             passed=error <= TARGET))
            if (moved := round(float(np.linalg.norm(out))*size, 3)) > 0:
                rows[-1]["movedToSkinMetres"] = moved
            if heel > .5:
                rows[-1]["heelRaisedDegrees"] = round(float(heel), 1)
            if (moved := round(float(np.linalg.norm(push))*size, 3)) > 0:
                rows[-1]["pushedMetres"] = moved
            if (moved := round(float(np.linalg.norm(swung))*size, 3)) > .004:
                rows[-1]["movedByStyleMetres"] = moved
            if "palm" in row[key]:
                rows[-1]["palmDegrees"], rows[-1]["palmFaces"] = palm_error(joint.split("-")[0], row[key], frame)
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
        push = trace["pushed"][row["joint"]][span] if trace and row["joint"] in trace["pushed"] else 0.
        # While a blow makes this foot step it stands nowhere.
        steps = np.linalg.norm(np.gradient(trace["pushed"][row["joint"]], axis=0)[span], axis=1) > 1e-6 if row["joint"].endswith("foot") and np.ndim(push) else np.zeros(len(span), bool)
        if "stands" in row:
            # What stands is the ball under a raised heel, the heel under raised toes.
            spec = SIDES[row["joint"].split("-")[0]]
            heel = tracks["posed_joints"][:, spec["leg"][2]]+apply(tracks["global_rot_mats"][:, spec["leg"][2]], SOLE[0])
            stood = np.where(row["heel"][:, None], heel, tracks["posed_joints"][:, spec["toe"]])
            drift = np.linalg.norm(stood[span]-row["stands"][span]-push, axis=1)*size
        else:
            drift = np.linalg.norm(track[row["joint"]][span]-world(row["object"], row["anchor"], span)-push, axis=1)*size
        drift = np.where(steps, 0., drift)
        pinned.append(dict({k: row[k] for k in ("joint", "object", "startFrame", "endFrame", "declared", "toleranceMetres", "pivot") if k in row},
                           anchor=[round(v*size, 9) for v in row["anchor"]],
                           maxDriftMetres=round(float(drift.max()), 6), driftFrame=int(span[drift.argmax()]),
                           passed=bool(drift.max() <= row["toleranceMetres"])))
        if motion_rules.rule() >= 6 and row["joint"].endswith("-hand"):
            side = row["joint"].split("-")[0]
            hand = held_hand(row, side)
            if "palm" in hand:
                middle = int(span[len(span)//2])
                pinned[-1].update(palmFrame=middle, palmDegrees=palm_error(side, hand, middle)[0])
    return rows, pinned


def contact_labels(args, values, sk, contacts):
    """Measured support, plus held feet that are on the floor or on a named object that stands still."""
    labels = values["foot_contacts"].copy()
    tracks = replay(values, sk)
    speed = np.linalg.norm(np.gradient(tracks["posed_joints"], axis=0), axis=-1)*FPS
    objects = object_tracks([row for row in args.get("objects", ()) if not {"held", "flights"} & row.keys()], len(speed))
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


def kept_labels(labels, xyz, clip, *, feet=None):
    """Keep base support in unchanged frames. For by edits check each foot contact independently."""
    if clip["sourceFps"] != FPS or not (clip["source"].endswith(".npz") or real(clip["source"])):
        return labels
    data = arrays(source(clip["source"], {".npz"}))
    old, joints = data.get("foot_contacts"), data.get("posed_joints")
    if old is None or joints is None or old.shape != (len(joints), labels.shape[1]) or joints.shape[1:] != xyz.shape[1:]:
        return labels
    part = slice(clip["startFrame"], clip["startFrame"]+len(xyz))
    old, joints = old[part], joints[part]
    if len(old) != len(labels):
        return labels
    if feet is not None:
        half = labels.shape[1]//2
        ids = list(feet.left_foot_joint_idx)[:half]+list(feet.right_foot_joint_idx)[:half]
        same = np.abs(joints[:, ids]-xyz[:, ids]).max(axis=2) < 1e-5
        return np.where(same, old.astype(labels.dtype), labels)
    same = np.abs(joints-xyz).max(axis=(1, 2)) < 1e-5
    return np.where(same[:, None], old.astype(labels.dtype), labels)


def ranges(values, limit):
    edges = np.flatnonzero(np.diff(np.r_[False, values > limit, False])).reshape(-1, 2)
    return [(int(a), int(b), int(a+values[a:b].argmax())) for a, b in edges]


def pace(args, root):
    """Pelvis speed per frame, seen from whatever moves along with it, such as the car it sits in."""
    step = np.linalg.norm(np.diff(root, axis=0), axis=1)
    for r, p in object_tracks([row for row in args.get("objects", ()) if not {"held", "flights"} & row.keys()], len(root)).values():
        carried = p[1:]+apply(r[1:] @ inv(r[:-1]), root[:-1]-p[:-1])
        step = np.minimum(step, np.linalg.norm(root[1:]-carried, axis=1))
    step = np.r_[step, step[-1:]]*FPS
    return np.convolve(np.pad(step, 1, mode="edge"), np.full(3, 1/3), mode="valid")


def _foot_support(args, tracks, sk, trace, side):
    """A held ankle can be still in the air. Check heel, ball and tip, plus deliberate pins on a step or prop."""
    foot, toe = SIDES[side]["leg"][2], SIDES[side]["toe"]
    xyz, turns = tracks["posed_joints"], tracks["global_rot_mats"]
    sole = xyz[:, foot, None]+apply(turns[:, foot, None], SOLE)
    tip = xyz[:, toe]+apply(turns[:, toe], TOE)
    samples = np.concatenate((sole, tip[:, None]), axis=1)
    supported = samples[:, :, 1].min(axis=1) <= args.get("groundMetres", 0.)+FLOOR
    joint = side+"-foot"
    for row in trace["contacts"]:
        if row["joint"] == joint:
            supported[row["startFrame"]:row["endFrame"]] = True
    for pose in args["poses"]:
        if joint in supports(pose):
            supported[pose["frame"]] = True
    if args.get("obstacles") and not supported.all():
        from motion_solids import Placed
        # Tracks and object keys are in reference metres here. Collision shapes remain in scene metres.
        size = args.get("characterScale", 1.)
        moving = tracks_of(args, len(xyz), carried_by(tracks, sk))
        homes = {obj["name"]: home_of(obj) for obj in args.get("objects", ())}
        placed = Placed(args["obstacles"], moving, homes)
        for solid in placed:
            if not solid.ghost:
                gap = solid.distance(placed.local(solid, samples)*size)
                supported |= gap.min(axis=1) <= FLOOR*size
    return supported


def suspicious(args, tracks, sk, trace):
    """Moves that meet every number and still look broken: snapping joints, twisted legs, a flying pelvis."""
    root, turned = tracks["root_positions"], tracks["global_rot_mats"]
    n, flights = len(root), [(row["startFrame"], row["endFrame"]) for row in (*args.get("ballistic", ()), *(g for g in args.get("gait", ()) if g.get("run")))]
    size = args.get("characterScale", 1.)                     # Speeds are judged by leg length and told in real metres.
    snap, speed = angles(tracks["local_rot_mats"][:, BODY]), pace(args, root)
    if trace["base"] is not None:
        # Only the edit is judged here, not what the base already does.
        snap = np.where(snap > angles(trace["base"][0][:, BODY])+10., snap, 0.)
        speed = np.where(speed > pace(args, trace["base"][1])+.5, speed, 0.)
    for row in motion_hits.rows(args):
        # An arm whips into a blow, and may do so.
        snap[row["before"]:row["frame"]+row["pause"]+1] *= SNAP/90.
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
        if motion_rules.rule() >= 26 and apart.max() > TWIST:
            apart = np.where(_foot_support(args, tracks, sk, trace, side), apart, 0.)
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


FLOATS = .05                                    # metres between a thing and the nearest finger from which on nobody believes that this hand holds it
UNDER = .03                                    # metres from the middle of the palm to the lowest finger of a fist, and a little
FIST = .10                                     # metres that a hand closes round
MOVES = .001                                    # metres in a frame from which on a held thing is on its way, also of a place a hand's breadth beside it when it turns
AMID = .045                                     # metres that the empty middle of a thing reaches out of it. A fist around a handle needs as much above the rim
PALM_OUT = .03                                 # metres from the skin of a thing to the middle of a palm that lies on it


def grips(args, tracks, sk):
    """How each thing lies in the hand that takes it: how far its handle is from the palm, and how far askew in the fist."""
    carrier, size, n = carried_by(tracks, sk), args.get("characterScale", 1.), len(tracks["root_positions"])
    objects, rows = tracks_of(args, n, carrier), []
    for row in args.get("objects", ()):
        for hold in row.get("held", ()):
            if not hold["joint"].endswith("hand"):
                continue
            f, (turned, at) = hold["startFrame"], objects[row["name"]]
            r, p = carrier(hold["joint"])
            rows.append(dict(object=row["name"], joint=hold["joint"], startFrame=f, endFrame=min(hold["endFrame"], n),
                             handleToPalmMetres=round(float(np.linalg.norm(p[f]-at[f]))*size, 3)))
            # fit() scaled the object's origin and keys down to reference metres.
            # The collision parts still use the scene coordinates of its home.
            home = home_of(row)*(size if motion_rules.rule() >= 47 else 1.)
            spot = turned[f].T @ (p[f]-at[f])*size+home
            if "points" in row:
                # A long handle may be taken anywhere along it.
                long, gap = np.array(row["points"], float), turned[f].T @ (p[f]-at[f])*size
                along = float(np.clip(gap @ long/(long @ long), 0., 1.))
                rows[-1]["handleToPalmMetres"] = round(float(np.linalg.norm(gap-along*long)), 3)
                if along*np.linalg.norm(long) > .05:
                    rows[-1]["alongHandleMetres"] = round(along*float(np.linalg.norm(long)), 2)
            if any(Solid(box).distance(spot[None])[0] < .06 for box in args.get("obstacles", ()) if box.get("object") == row["name"]):
                # Two agents took the old name for a cup that lies on its side.
                rows[-1]["onItsSide" if motion_rules.rule() < 8 else "palmOnSolid"] = True
            if motion_rules.rule() >= 64 and not hold.get("hangs"):
                spots = np.concatenate([p[:, None], reaching(tracks, sk, hold["joint"])], axis=1)*size
                while_held = slice(f, rows[-1]["endFrame"])
                gap = floats(beside(skins_of(args.get("obstacles", ()), row["name"]), home, row.get("points"), turned[while_held], at[while_held]*size, spots[while_held], size), at[while_held]*size, turned[while_held], size)
                if gap > FLOATS*size:
                    rows[-1]["floatsMetres"] = round(gap, 3)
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


def beside(skins, home, points, turned, at, spots, size=1.):
    """Metres between a held thing and the nearest of these places of a hand, in every frame. None for a thing without a body. All in metres of the scene.
    spots: palm and finger joints, frames x places x 3. points: the long way of the thing from its origin, or None."""
    if not skins or not len(spots):
        return None
    local = (spots-at[:, None]) @ turned
    gaps = [solid.distance(local+home) for solid in skins]
    # Its origin may be a grip that is not drawn, and a long thing is taken anywhere along its points.
    if points is not None or not amid(skins, home, size):
        long = np.zeros(3) if points is None else np.array(points, float)
        along = np.clip(local @ long/max(long @ long, 1e-12), 0., 1.)
        gaps.append(np.linalg.norm(local-along[..., None]*long, axis=-1))
    return np.min(gaps, axis=(0, 2))


def amid(skins, home, size=1.):
    """Does the origin lie between the solids, as in the empty middle of a ring or a carton? That is no grip. A handle that nobody drew is outside of them."""
    corners = np.concatenate([solid.corners for solid in skins])-home
    return bool(np.all((corners.min(axis=0) < AMID*size) & (corners.max(axis=0) > -AMID*size)))


def floats(gaps, at, turned, size=1.):
    """How far a thing is from the hand that has it, most of the time, and also most of the time that it is on its way: the larger one counts.
    Fingers that come near only before or after that hold nothing, and neither do those that were near for one quick moment of a slow way."""
    if gaps is None:
        return 0.
    most = lambda v: float(np.sort(v)[(len(v)-1)//2])  # noqa: E731
    speed = lambda v: np.sqrt((np.gradient(v, axis=0)**2).reshape(len(v), -1).sum(axis=1))  # noqa: E731
    moves = speed(at)+FIST*size*speed(turned)/np.sqrt(2) > MOVES*size if len(at) > 2 else np.zeros(len(at), bool)
    return max(most(gaps), most(gaps[moves]) if moves.sum() > 2 else 0.)


def reaching(tracks, sk, joint):
    """The joints of the fingers of this hand in every frame, as the tracks have them."""
    hand = joint.split("-")[0].capitalize()+"Hand"
    return tracks["posed_joints"][:, [k for k, bone in enumerate(sk.bone_order_names) if bone.startswith(hand) and bone != hand]]


def skins_of(boxes, name):
    return [Solid(box) for box in boxes if box.get("object") == name and not box.get("ghost")]


def skin_at(args, tracks, sk, name, joint, frame):
    """Where on this thing a palm belongs that takes it from the side, in its own space, or its origin. The middle of a crate is no place for a palm. Its side is, a
    little out for the flesh. A handle stays the place to take: the origin lies outside of the solids, the thing is a rod, or a fist closes round it."""
    row = next(row for row in args["objects"] if row["name"] == name)
    if motion_rules.rule() < 64:
        return _skin_at(args, tracks, sk, row, joint, frame)
    spot, hold = _skin_at(args, tracks, sk, row, joint, frame), next((hold for hold in row.get("held", ()) if hold["joint"] == joint and hold["startFrame"] == frame), {})
    # A grip offset comes on top of what is written.
    return ((np.array(spot, float)-hold["gripOffsetMetres"]).round(2)+0.).tolist() if "gripOffsetMetres" in hold else spot


def _skin_at(args, tracks, sk, row, joint, frame):
    name = row["name"]
    skins = skins_of(args.get("obstacles", ()), name) if motion_rules.rule() >= 63 and ("points" not in row or motion_rules.rule() >= 64) else []
    carrier, size = carried_by(tracks, sk), args.get("characterScale", 1.)
    turned, at = tracks_of(args, len(tracks["root_positions"]), carrier)[name]
    home, p = home_of(row)*size, carrier(joint)[1]
    off = min((solid.distance(home[None])[0] for solid in skins), default=0.)
    empty = motion_rules.rule() >= 64 and off > .01*size and "points" not in row and amid(skins, home, size)
    if not skins or off > .01*size and not empty:
        return [0, 0, 0]
    if "points" in row:
        return _lifted(args, skins, turned[frame], at[frame]*size, home, size)
    spot = turned[frame].T @ (p[frame]-at[frame])*size+home
    skin = min(skins, key=lambda solid: solid.distance(spot[None])[0])
    if np.sort(np.ptp(np.asarray(skin.corners), axis=0))[1] <= FIST*size:
        if empty:
            return ((skin.surface(spot[None])[0]-home).round(2)+0.).tolist()                   # The rod of its frame, and not what is in the middle of it.
        return _lifted(args, skins, turned[frame], at[frame]*size, home, size) if motion_rules.rule() >= 64 else [0, 0, 0]
    return (((skin.surface(spot[None])+PALM_OUT*size*skin.out(spot[None]))[0]-home).round(2)+0.).tolist()


def _lifted(args, skins, turned, at, home, size):
    """The origin of a thin thing, or as far above it as a fist needs. Its lowest finger is that far under the palm, and around a biscuit that lies on a plate it would
    be in the plate."""
    low = min(float((turned @ (solid.corners-home).T)[1].min()) for solid in skins)
    if low <= (.005-UNDER)*size:
        return [0, 0, 0]
    under = at+np.linspace(low, -UNDER*size, 7)[:, None]*[0., 1., 0.]
    if under[-1, 1] > args.get("groundMetres", 0.)*size and not any(Solid(box).distance(under).min() < .005*size for box in args.get("obstacles", ()) if not box.get("object") and not box.get("ghost")):
        return [0, 0, 0]                                       # Nothing is under it that the fist could go into.
    return ((turned.T @ [0., math.ceil((UNDER*size+low)*100-1e-6)/100, 0.]).round(2)+0.).tolist()


def swung(args, tracks, sk):
    """Long things that go much farther round between two poses than those poses are apart: the hand took the long way."""
    n, rows = len(tracks["root_positions"]), []
    moving = tracks_of(args, n, carried_by(tracks, sk))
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


def instead(args, trace, tracks, sk, contacts, joint, first, end, peak, folded=False):
    """What motion_on_clip.beyond() says of a hand or foot of an edited clip that stays short of its place in the frames [first, end), most at `peak`."""
    side, limb = joint.split("-")
    size, off = args.get("characterScale", 1.), trace["astray"][joint]
    held = next(((row["startFrame"], row["endFrame"]) for row in contacts if row["joint"] == joint and row["startFrame"] <= peak < row["endFrame"] and row["declared"] == "contact"), None)
    key, feet, place, space = next(name for name, part in LIMBS.items() if part == joint), None, points(tracks, sk, joint)[peak], "world"
    asked = next((row[key].get("space", "world") for row in reversed(args["poses"]) if row["frame"] <= peak and "position" in row.get(key, {})), "world")
    if asked != "world":
        spaces = {**tracks_of(args, len(tracks["root_positions"]), carried_by(tracks, sk)), "pelvis": (tracks["global_rot_mats"][:, 0], tracks["root_positions"]),
                  "chest": (tracks["global_rot_mats"][:, 3], tracks["posed_joints"][:, 3])}
        if asked in spaces:
            space, place = asked, spaces[asked][0][peak].T @ (place-spaces[asked][1][peak])
    along = space in SPACES[1:] or any(row["name"] == space and "held" in row for row in args.get("objects", ()))      # Hips that move take such a place along.
    if limb == "foot" and not along:
        hip, knee, ankle = SIDES[side]["leg"]
        rest, joints = offsets_of(sk), tracks["posed_joints"]
        full = .985*(np.linalg.norm(rest[knee])+np.linalg.norm(rest[ankle]))
        stands = lambda x, high, z, yaw, pitch: np.array(rolled(x, high, z, yaw, pitch))+[0., foot_height(body(yaw, pitch)[None], pitch)[0], 0.]  # noqa: E731

        def flat(f):
            """The place and the heading of this foot if it stood flat there, and how far its heel is up."""
            ahead = tracks["global_rot_mats"][f, ankle][:, 2]
            yaw, pitch = math.degrees(math.atan2(ahead[0], ahead[2])), math.degrees(math.asin(max(-1., min(1., -ahead[1]))))
            return joints[f, ankle]+off[f]-stands(0., 0., 0., yaw, pitch), yaw, pitch

        def on_its_ball(f):
            sole, yaw, now = flat(f)
            pitch = motion_on_clip.heel(joints[f, hip], sole, yaw, full, stands)
            if pitch is None or now > 75:
                return None
            return dict(position=motion_on_clip.rounded(sole*size), yawDegrees=round(yaw), pitchDegrees=max(pitch, round(now)))
        sole, yaw, now = flat(peak)
        if not folded and (abs(sole[1]-args.get("groundMetres", 0.)) < .05 or any(row["joint"] == joint and row["startFrame"] <= peak < row["endFrame"] for row in contacts)):
            place = None                          # It stands. Where the leg gets to it would hang over the floor.
            pitch = motion_on_clip.heel(joints[peak, hip], sole, yaw, full, stands)
            feet = on_its_ball if pitch and pitch > now+2 and not next((row.get("object") != "world" for row in contacts if row["joint"] == joint and row["startFrame"] <= peak < row["endFrame"]), False) else None
    return motion_on_clip.beyond(joint, peak, first, end-1, far=float(np.linalg.norm(off[peak]))*size, folded=folded, pelvis=lambda f: tracks["root_positions"][f]*size, ground=args.get("groundMetres", 0.)*size,
                                 shift=None if along else motion_on_clip.hips_for(joint, off[peak])*size, feet=feet, place=None if place is None else place*size, space=space, held=held,
                                 written=[(part, row["frame"]) for row in args["poses"] for part in (key, "pelvis") if "position" in row.get(part, {})])


ANKLE_BENDS, SHIN_LEANS = 48., 40.            # degrees: what an ankle gives at most, and a shin over a flat foot that is still at ease


def flat_foot(args, tracks, joint, frame, size):
    """Why not to put this foot flat, and how far back the hips would have to be for it. "" where a flat foot is fine: the shin leans as far as the ankle would bend."""
    if motion_rules.rule() < 63:
        return ""
    hip, knee, ankle = tracks["posed_joints"][frame, SIDES[joint.split("-")[0]]["leg"][:3]]
    shin, thigh = float(np.linalg.norm(knee-ankle)), float(np.linalg.norm(hip-knee))
    leans = float(np.degrees(np.arccos(np.clip((knee-ankle)[1]/shin, -1., 1.))))
    if leans <= ANKLE_BENDS:
        return ""
    text = f"Leave it up: with the foot flat the ankle would bend by {leans:.0f} degrees, people reach about 45."
    ahead = (knee-ankle)[[0, 2]]/max(float(np.hypot(*(knee-ankle)[[0, 2]])), 1e-9)
    high = float((hip-ankle)[1])-shin*np.cos(np.radians(SHIN_LEANS))
    if leans < 90. and abs(high) < thigh:
        back = float((hip-ankle)[[0, 2]] @ ahead)-(shin*np.sin(np.radians(SHIN_LEANS))-float(np.sqrt(thigh**2-high**2)))
        import motion_ways
        at, there = tracks["posed_joints"][frame, 0][[0, 2]], tracks["posed_joints"][frame, 0][[0, 2]]-back*ahead
        if .02 < back < .4 and not sits(args, frame) and not motion_ways.blocked(motion_ways.solids(args, size), at, there):
            text += f" If it has to be flat, move the pelvis back by {back*size:.2f} m there and lean the trunk forward to balance it."
    return text


def sits(args, frame):
    """Whether the pelvis rests on something at this frame."""
    before = next((row for row in reversed(args["poses"]) if row["frame"] <= frame), {})
    after = next((row for row in args["poses"] if row["frame"] >= frame), {})
    return any(part.split("@")[0] == "pelvis" for row in (before, after) for part in row.get("support", ()))


def during(args, tracks, side, off, a, b, peak, sk, size):
    """In which poses a move of the pelvis that was measured at the peak is the right one: where the place and the body are the same as there."""
    place, root = points(tracks, sk, side+"-hand")+off, tracks["root_positions"]
    frames = [row["frame"] for row in args["poses"] if a <= row["frame"] < b and motion_lean.goes_along(args, side, row["frame"]) is False]
    same = [f for f in frames if np.linalg.norm(place[f]-place[peak]) < .04 and np.linalg.norm(root[f]-root[peak]) < .04]
    if not same:
        return f" around frame {peak}"
    return f" in the pose{'s' if len(same) > 1 else ''} at {', '.join(map(str, same[:4]))}{' and so on' if len(same) > 4 else ''}"


CROUCH = .5                                    # metres of the reference that a pelvis stays above the ground when nothing but the height of a hand asks for it


def nearer(args, tracks, rest, astray, frame, size):
    """How to bring the shoulders close enough for hands that stay short of their places: (words for the pelvis, words for the target). One move serves both hands.
    On the level the body comes nearer. A place far below or above what a stretched arm gets needs another height, of the body or of the place."""
    discs, down, up = [], 0., 0.
    for side in ("left", "right"):
        off = astray.get(side+"-hand")
        if off is None or motion_lean.goes_along(args, side, frame) is not False:
            continue                                           # What goes along with the body gets no nearer by moving it.
        arm = SIDES[side]["arm"]
        way = tracks["posed_joints"][frame, arm[3]]+off[frame]-tracks["posed_joints"][frame, arm[1]]
        reach = motion_lean.STRAIGHT*float(np.linalg.norm(rest[arm[2]])+np.linalg.norm(rest[arm[3]]))
        rise, most = float(way[1]), .9*reach
        down, up = max(down, -rise-most), max(up, rise-most)
        discs.append((way[[0, 2]], float(np.sqrt(reach**2-min(abs(rise), most)**2))-.01))
    # The least move into all the circles. Two hands may ask one body for different things: then nothing is said.
    move = np.zeros(2)
    for _ in range(60):
        for middle, radius in discs:
            gap = middle-move
            far = float(np.hypot(*gap))
            if far > radius:
                move = move+gap*(1.-radius/far)
    import motion_ways
    pelvis = tracks["posed_joints"][frame, 0]
    hips = pelvis[[0, 2]]
    # So low nobody goes on flat feet. That asks for another way down, and not for a number.
    if not discs or sits(args, frame) or down > .02 and pelvis[1]-args.get("groundMetres", 0.)/size-down < CROUCH:
        return "", ""
    if any(np.hypot(*(middle-move)) > radius+.01 for middle, radius in discs) or motion_ways.blocked(motion_ways.solids(args, size), hips, hips+move):
        return "", ""                                          # Or something stands where the body would have to go.
    move, down, up = move*size, down*size, up*size
    if max(np.hypot(*move), down) > 1. or down > .02 and up > .02:
        return "", ""
    vector = [round(float(v), 2)+0. for v in (move[0], -down if down > .02 else 0., move[1])]
    hips = f" by {vector}{' with a step for the feet' if np.hypot(*move) > .12 else ''}" if max(map(abs, vector)) > .02 else ""
    return hips, f"{up:.2f} m lower" if up > .02 else ""


def hands_exchanged(args, tracks, sk, astray, size):
    """One sentence if the left hand is on the person's right of the right one wherever the poses put both on the same thing or in the same place of the scene.
    The arms then go through each other and the belly, and no other note says why. Places on the own body are left alone: folded arms cross."""
    names, xyz, rows = list(sk.bone_order_names), tracks["posed_joints"], []
    # Where the hands should be, and not where they got stuck.
    palms = {side: points(tracks, sk, side+"-hand")+astray.get(side+"-hand", 0.) for side in SIDES}
    things = {row["name"] for row in args.get("objects", ()) if "points" not in row}       # On a pole one hand goes over the other.
    for pose in args["poses"]:
        left, right, f = pose.get("leftHand", {}), pose.get("rightHand", {}), pose["frame"]
        space = left.get("space", "world")
        if "position" not in left or "position" not in right or right.get("space", "world") != space or space not in things | {"world"}:
            continue
        gap, middle, wide = palms["left"][f]-palms["right"][f], (palms["left"][f]+palms["right"][f])/2, []
        if abs(gap[1]) > .12:
            return None                                        # A broom, a rope: one hand is above the other.
        for part in ("Arm", "Leg"):                            # A chest that turned has its own left.
            across = xyz[f, names.index("Left"+part)]-xyz[f, names.index("Right"+part)]
            level = float(np.hypot(across[0], across[2]))
            if level < .5*np.linalg.norm(across):
                return None                                    # Lying on the side there is no left in the ground plan.
            own = across[[0, 2]]/level
            wide.append(float(gap[[0, 2]] @ own)*size)
            if (middle-(xyz[f, names.index("Left"+part)]+xyz[f, names.index("Right"+part)])/2)[[0, 2]] @ [-own[1], own[0]] < .05:
                return None                                    # Behind the back: whoever turns round has them right.
        rows.append((max(wide), f, own.round(1)+0., space))
    if len(rows) < 2 or max(row[0] for row in rows) > -.12*size:
        return None
    wide, f, own, space = min(rows, key=lambda row: row[0])
    return (f"leftHand and rightHand look exchanged: in every pose that places both, the left palm is on the person's right of the right one, by {-wide:.2f} m at frame {f}. "
            f"The person's own left is [{own[0]:.1f}, 0, {own[1]:.1f}] there. Exchange the two places, unless the arms are meant to cross.")


ALIKE = 40.                                    # degrees between two looks that one turn of the body serves
GLANCE = 25.                                   # degrees that the eyes add to a neck without strain


def under_way(args, contacts, joint, a, b):
    """Whether these frames belong to a hand that holds nothing and is on its way to a place, or back. The points between are of the engine, nobody asked for them.

    Who walks up to something reaches out before the body has arrived. The place itself is measured on its own."""
    if motion_rules.rule() < 64 or not joint.endswith("-hand"):
        return False
    holds = [*contacts, *(hold for row in args.get("objects", ()) for hold in row.get("held", ()))]
    if any(row["joint"] == joint and row["startFrame"] < b and a < row["endFrame"] for row in holds):
        return False
    key = joint.split("-")[0]+"Hand"
    rows = [(row["frame"], (row[key].get("space", "world"), row[key]["position"]) if "position" in row[key] and not row[key].get("swings") else None) for row in args["poses"] if key in row]
    if any(place and a <= frame < b for frame, place in rows):
        return False
    before, after = next((place for frame, place in reversed(rows) if frame < a), None), next((place for frame, place in rows if frame >= b), None)
    if before and after:
        return before[0] != after[0] or math.dist(before[1], after[1]) > .05          # Or it is to stay there, and has to.
    return bool(before or after)


def left_standing(args, first, end):
    """What to write where the hips travel away from feet that nobody moves in the frames [first, end). "Move the pelvis or the target" sends the author the wrong way, when a walk was meant."""
    if motion_rules.rule() < 64 or args.get("base") or args.get("partners"):
        return ""
    rows, found = [row for row in args["poses"] if "position" in row.get("pelvis", {}) and "auto" not in row], []
    for one, two in zip(rows, rows[1:]):
        a, b = one["frame"], two["frame"]
        between = [row for row in args["poses"] if a <= row["frame"] <= b]
        far = math.dist(*(np.array(row["pelvis"]["position"])[[0, 2]] for row in (one, two)))*args.get("characterScale", 1.)
        if (a < end and first <= b and far > .35 and not any(row.get("move") for row in between[:-1]) and not any("leftFoot" in row or "rightFoot" in row for row in between)
                and not any(gait["startFrame"] < b and a < gait["endFrame"] for gait in args.get("gait", ()))
                and not any(row["joint"].endswith("-foot") and row["startFrame"] < b and a < row["endFrame"] for row in args.get("contacts", ()))):
            found.append((a, b, far))
    if not found:
        return ""
    starts = [str(a) for a, _, _ in found]
    return (f"No steps from frame {found[0][0]} to {found[-1][1]}, although the body travels {sum(far for *_, far in found):.1f} m: the feet stay where they stand. "
            f'Write "move":"walk" in the pose{"s" if len(starts) > 1 else ""} at frame {" and ".join(starts)}, and the steps are made for it.')


def report(args, values, sk, trace):
    """Compact numbers, one-line warnings and the frames worth looking at."""
    tracks, size = replay(values, sk), args.get("characterScale", 1.)
    targets, contacts = measure(args, values, sk, trace["contacts"], tracks, trace)
    ground, names = args.get("groundMetres", 0.), {v: k for k, v in LIMBS.items()}
    n = len(tracks["root_positions"])
    placed = {row["frame"] for row in args["poses"] if "auto" in row}
    written = [row.get("gesture", row) for row in args["poses"] if "auto" not in row or "gesture" in row]
    warnings, look, clamped, vital, lean, spared = [], [row["frame"] for row in written], [], [], None, []
    for joint, short in trace["clamps"].items():
        short = short*size
        for a, b, peak in ranges(short, .005):
            if motion_rules.rule() >= 64 and short[peak] <= motion_rules.at("reach.underWay")*size and under_way(args, contacts, joint, a, b):
                # No fault, but the receipt has it: a take that somebody passes off as that of another request differs here.
                spared.append(dict(joint=joint, startFrame=a, endFrame=b, shortMetres=round(float(short[peak]), 4)))
                continue
            clamped.append(dict(joint=joint, startFrame=a, endFrame=b, maxShortfallMetres=round(float(short[peak]), 4),
                                peakFrame=peak))
            look.append(peak)
            if clamped[-1]["maxShortfallMetres"] > TARGET:
                vital.append(peak)
                held = holder(args, contacts, joint, peak)
                side, limb = joint.split("-")
                if limb == "foot" and not held and (still := left_standing(args, a, b)):
                    if not any(text == still for _, text in warnings):
                        warnings.append((-9., still))
                    continue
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
                if args.get("base", {}).get("degrees") and not thing and not args.get("partners"):
                    wrong, better, write = instead(args, trace, tracks, sk, contacts, joint, a, b, peak, folded)
                    clamped[-1].update(atSeconds=round(peak/FPS, 2), write=write)
                    warnings.append((-1.-short[peak], f"{wrong} {better}"))
                    continue
                leaning = ""
                if motion_rules.rule() >= 63 and limb == "hand" and not folded and not thing and (not held or motion_rules.rule() >= 64) and not args.get("base") and not args.get("partners"):
                    if lean is None:
                        # Who leans farther keeps the hand on its place as well as who lets go. Up to rules 63 only the second was said.
                        lean = motion_lean.plan(args, tracks, offsets_of(sk), trace["astray"], {
                            (s, row["frame"]) for s in SIDES for row in args["poses"] if holder(args, contacts, s+"-hand", row["frame"])} if motion_rules.rule() < 64 else ())
                    leaning, write = motion_lean.advice(lean, side, a, b)
                    if write:
                        clamped[-1]["write"] = [dict(poses=write)]
                hips = aim = ""
                if motion_rules.rule() >= 63 and limb == "hand" and not folded and not thing and (not leaning or motion_rules.rule() >= 64) and not args.get("base") and not args.get("partners") and joint in trace["astray"]:
                    hips, aim = nearer(args, tracks, offsets_of(sk), trace["astray"], peak, size)
                # A place too high for the arm needs both, however near the body goes.
                hips += hips and during(args, tracks, side, trace["astray"][joint], a, b, peak, sk, size)
                asks = (f"ove the pelvis{hips} and the target {aim}: it takes both." if hips and aim else f"ove the target {aim}." if aim else
                        f"ove the pelvis{hips}, or the target." if hips else "ove the pelvis or the target.")
                along = motion_rules.rule() >= 63 and limb == "hand" and not folded and motion_lean.goes_along(args, side, peak)
                if along:
                    asks = "ove the target nearer. Its place goes along with the body."
                # This alone fails the take, so no note on a wrist comes before it, or it is cut off and nobody knows why.
                warnings.append((-1.-short[peak], f"{names[joint]} is {where} at frame {peak} "
                                 f"(frames {a} to {b-1}). "+(leaning+(f"Or m{asks} " if hips or aim else "")+"Or let go: "+held[:1].lower()+held[1:]+"." if held and leaning else held+(f", or m{asks}" if hips and aim else f", or move the pelvis{hips}.") if held else f"It holds {thing!r} and stays at its last place "
                                                             "while the body goes on. Give it a position with space chest or pelvis there, so that it comes along."
                                                             if thing else leaning+("Or m" if leaning else "M")+asks+(
                                                                 " Or leave pelvis, spine and feet out and write way auto: then the engine finds the body." if limb == "hand" and motion_rules.rule() >= 8 and not along
                                                                 and not args.get("base") and not args.get("partners") and not any("way" in row for row in args["poses"]) else ""))))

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
        pose = next(p for p in args["poses"] if p["frame"] == row["frame"])
        spec = pose.get(names[row["joint"]], {})
        degrees = pose.get("pose", {}).get("degrees", args.get("base", {}).get("degrees"))
        for name in ("wristDegrees", "wristSideDegrees"):
            if name in row and degrees != "added" and abs(row[name]-spec[name]) > WRIST:
                warnings.append((-.05, f"The {names[row['joint']]} wrist is at {name} {row[name]:.0f} at frame {row['frame']}, not at "
                                 f"{spec[name]:.0f}. What the hand holds or a fast move keeps it. Ask for less, or let go first."))
        if turned_off(row, "palmDegrees", PALM) and not any(c["joint"] == row["joint"] and c["startFrame"] <= row["frame"] < c["endFrame"]
                                                            and c.get("palmDegrees", 0.) >= row["palmDegrees"] for c in contacts):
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
        if "floatsMetres" in row:
            from motion_findings import FAILS
            same = [other["startFrame"] for other in held if "floatsMetres" in other and (other["object"], other["joint"]) == (thing, row["joint"])]
            if row["startFrame"] != same[0]:
                continue                                      # Told once for this hand and this thing.
            warnings.append((-9., f"The {side} takes {thing!r} at frame {row['startFrame']}{' (and at '+', '.join(map(str, same[1:7]))+(' and more' if len(same) > 7 else '')+')' if len(same) > 1 else ''}, but neither palm nor "
                             f"fingers touch it: it floats {row['floatsMetres']:.2f} m from them while it is held. "
                             f"Put the hand on it in that pose: {{\"position\": {json.dumps(skin_at(args, tracks, sk, thing, row['joint'], row['startFrame']), separators=(',', ':'))}, \"space\": \"{thing}\"}}, "
                             f"with fingers \"grip\", and move the later places of this hand by as much. Or let the hold start when the hand is there. {FAILS}"))
        elif row["handleToPalmMetres"] > .05 and not (row.get("onItsSide") or row.get("palmOnSolid")):
            warnings.append((-.5, f"The {side} takes {thing!r} at frame {row['startFrame']} from {row['handleToPalmMetres']:.2f} m away, and it floats "
                             f"beside the palm from then on. Put the hand on it in that pose: {{\"position\": {json.dumps(skin_at(args, tracks, sk, thing, row['joint'], row['startFrame']), separators=(',', ':'))}, \"space\": \"{thing}\"}}, or let "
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
        if row.get("palmDegrees", 0.) > PALM:
            look.append(row["palmFrame"])
            warnings.append((-.06, f"The {names[row['joint']]} palm faces {row['palmDegrees']:.1f} degrees away from the asked direction "
                             f"at frame {row['palmFrame']} during contact. Adjust swivelDegrees or turn the body."))
        if not row["passed"] and not stretched(row["joint"], row["driftFrame"]):
            why, off = "", trace["astray"].get(row["joint"]) if args.get("base", {}).get("degrees") and not args.get("partners") else None
            if off is not None and np.linalg.norm(off[row["driftFrame"]])*size > .005:
                # The limb is pulled nearly straight there, not enough to be called out of reach.
                first, end = next(((a, b) for a, b, _ in ranges(np.linalg.norm(off, axis=1)*size, .005) if a <= row["driftFrame"] < b), (row["driftFrame"], row["driftFrame"]+1))
                _, better, row["write"] = instead(args, trace, tracks, sk, contacts, row["joint"], max(first, row["startFrame"]), min(end, row["endFrame"]), row["driftFrame"])
                why = " "+better
            warnings.append((-1., f"{row['joint']} drifts {row['maxDriftMetres']:.3f} m at frame {row['driftFrame']} "
                             f"while it should stay on {row['object']}.{why}"))
    for row in args["poses"]:
        goal = row.get("pelvis", {}).get("position")
        if goal and any(f["startFrame"] < row["frame"] < f["endFrame"] for f in args.get("ballistic", ())):
            gap = float(np.linalg.norm(tracks["root_positions"][row["frame"]]-goal))*size
            if gap > TARGET:
                spot = (tracks["root_positions"][row["frame"]]*size).round(2).tolist()
                warnings.append((-.6, f"The pelvis position at frame {row['frame']} is {gap:.2f} m off, because "
                                 f"gravity decides the path inside a flight: it is at {spot}. Leave it out there, or move the take-off, the landing or their frames."))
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
    for joint, rows_ in trace["rolls"].items():
        for a, b, at in rows_:
            spots = [(float(np.linalg.norm((at[f]-row[names[joint]]["position"])[[0, 2]]))*size, f, row[names[joint]]) for row in args["poses"] for f in [row["frame"]]
                     if f in at and "position" in row.get(names[joint], {}) and row[names[joint]].get("space", "world") == "world"]
            gap, frame, spec = max(spots, key=lambda row: row[0], default=(0., 0, None))
            if gap > .08 and abs(spec.get("pitchDegrees", 0.)) < 5:
                warnings.append((-.3, f"The {joint.replace('-', ' ')} turns on its {spec.get('pivot', 'ball')}, so at frame {frame} it stands {gap:.2f} m from the place that the pose writes, at {(at[frame]*size).round(3).tolist()}. "
                                 "Write that place in the poses from there on, give pivot heel, or let the foot step."))
                break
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
                             "Let it step earlier, shorten the step or lower the pelvis key.")
                         + "".join(f" At the take-off at frame {row['startFrame']} it is still {lowered[row['startFrame']]:.2f} m lower, so hands reach less high in that flight."
                                   for row in [row for row in args.get("ballistic", ()) if lowered[row["startFrame"]] > .01][:2])))
    if motion_rules.rule() >= 63 and not args.get("base") and (text := hands_exchanged(args, tracks, sk, trace["astray"], size)):
        warnings.append((-1.2, text))
    for joint, (up, _) in trace["heels"].items():
        if up.max() > 5.:
            a, b, peak = max(ranges(up, 1.), key=lambda row: up[row[2]])
            warnings.append((-.01, f"On the {joint.replace('-', ' ')}, the heel comes up by {up[peak]:.0f} degrees at frame {peak} (frames {a} to {b-1}) to ease the ankle. "
                             f"{flat_foot(args, tracks, joint, peak, size) or 'Set pitchDegrees to 0 to keep the foot flat.'}"))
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
            if "swivelDegrees" not in other and not args.get("base", {}).get("degrees") and abs(turn) >= 20 and abs(turn) > 3*(b-a):
                warnings.append((-.2, f"The {side} knee turns back by {abs(turn):.0f} degrees between frames {a} and {b}, because the "
                                 f"{side}Foot key at frame {b} has no swivelDegrees, which means 0. Repeat {turn:g} to keep the knee."))
                break
    for side, foot in feet.items():
        frames = [row["frame"] for i, row in enumerate(args["poses"])
                  if "position" in row.get(side+"Foot", {}) or "pose" in row or i == 0 and "base" not in args]
        for a, b in zip(frames, frames[1:]):
            far = float(np.hypot(*(foot[b]-foot[a])[[0, 2]]))
            # A foot passes the other one, so in planned steps it travels twice the length of a step. Who is fast steps farther, and who jumps farther still.
            gone = float(np.hypot(*(tracks["root_positions"][b]-tracks["root_positions"][a])[[0, 2]]))
            most = 2*STRIDE+.1 if {a, b} & placed else .95 if gone*FPS < 2.*(b-a) else 1.2*gone+.6
            if side in trace.get("soles", {}):
                base_foot = trace["soles"][side]
                most = max(most, .3+float(np.hypot(*(base_foot[b]-base_foot[a])[[0, 2]])))
            if far > most and not any(first < b and a < last for first, last in leaps(args)):
                warnings.append((-.3, f"The {side} foot travels {far*size:.2f} m in one step between frames {a} and {b}. "
                                 "Add poses with shorter steps."))
    missed, eyes, ways = [], 12. if motion_rules.rule() < 63 else GLANCE, {}
    for i, point in trace["gaze"].items():
        frame = trace["late"]("head", args["poses"][i]["frame"])
        turned = tracks["global_rot_mats"][frame, 6]
        ray = point-tracks["posed_joints"][frame, 6]-turned @ EYES
        error, beside = (float(np.degrees(np.arccos(np.clip(ahead @ ray/max(np.linalg.norm(ray), 1e-9), -1., 1.)))) for ahead in (turned[:, 2], tracks["global_rot_mats"][frame, 9, :, 2]))
        if motion_rules.rule() >= 64 and error > eyes:
            error, eyes_still = beside, 18.                    # The eyes have gone down for it themselves. What they still miss counts.
        else:
            eyes_still = eyes
        if error > eyes_still:
            x, y, z = tracks["global_rot_mats"][frame, 3].T @ ray
            side, tilt = np.degrees(np.arctan2(x, z)), np.degrees(np.arctan2(y, np.hypot(x, z)))
            where, limit, way = ((f"{abs(side):.0f} degrees to the {'left' if side > 0 else 'right'}", NECK_YAW, "Turn")
                                 if abs(side) > NECK_YAW or abs(tilt) <= NECK_PITCH else
                                 (f"{abs(tilt):.0f} degrees {'up' if tilt > 0 else 'down'}", NECK_PITCH, "Tilt"))
            ways[frame] = turned.T @ ray/max(np.linalg.norm(ray), 1e-9)
            missed.append((error, frame, f". The point lies {where} of the chest, the neck reaches {limit:.0f}. {way} the pelvis or spine {error:.0f} "
                                         "degrees towards it, or choose a point nearer to where the chest faces."))
    groups = [[row] for row in missed]
    if motion_rules.rule() >= 63:
        groups = []                                            # One look that goes on over many poses is told once. Looks to other sides ask for something else.
        for row in sorted(missed, reverse=True):
            same = next((group for group in groups if ways[group[0][1]] @ ways[row[1]] > np.cos(np.radians(ALIKE))), None)
            same.append(row) if same else groups.append([row])
    for (error, frame, rest), *others in groups:
        more = [f"{other[1]} ({other[0]:.0f})" for other in others]
        warnings.append((-.1, f"The head stops {error:.0f} degrees short of lookAt at frame {frame}"
                         f"{' (and at '+', '.join(more[:6])+(' and more' if len(more) > 6 else '')+')' if more else ''}{rest}"))
    flights, notes = motion_flight.described(args, tracks, trace["path"])
    warnings.extend(notes)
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
    named = [{k: row[k] for k in ("frame", "name", "support") if k in row} for row in written]
    return dict(schema=SCHEMA_ID, poses=named, passed=sound(targets, contacts, clamped) and not any("floatsMetres" in row for row in held), **(dict(held=held) if held else {}),
                warnings=[text for _, text in warnings[:10]], targets=targets, contacts=contacts, reach=clamped,
                **(dict(onTheWay=spared[:24]) if spared else {}), **(dict(surface=surfaced) if surfaced else {}), ballistic=flights, pelvisLoweredMetres=round(float((lowered+stepped).max(initial=0.)), 4),
                minFootHeightMetres=round(float(low.min()), 4), reviewFrames=frames)
