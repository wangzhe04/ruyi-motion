"""Fit the engine's own skeleton to one shot of a filmed person. Torch on CPU.

Every unknown has a plain meaning: the pelvis in metres, joint angles in degrees, one camera. A single cost weighs what
the picture shows against what bodies do: joint limits, smooth movement, feet that stand or step, limbs that do not go
through each other. World: Y up, the floor at 0, the camera stands on +Z and looks towards -Z, +X is right in the picture.
"""
import copy
from functools import lru_cache
import math
import warnings

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from compose import FPS, skeleton
from motion_keys_solve import (ANKLE, CURL, CURL_BACK, FAN, GRAVITY, THUMB_CURL, THUMB_HINGE, THUMB_MEET, THUMB_OUT,
                               THUMB_OVER)

RAD = math.pi/180
# The joints that a picture can tell, in the order of this file.
NAMES = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head",
         *(side+part for side in ("Left", "Right") for part in ("Shoulder", "Arm", "ForeArm", "Hand")),
         *(side+part for side in ("Left", "Right") for part in ("Leg", "Shin", "Foot", "ToeBase")))
HIPS, SPINE1, SPINE2, CHEST, NECK1, NECK2, HEAD = range(7)
ARMS, LEGS = ((7, 8, 9, 10), (11, 12, 13, 14)), ((15, 16, 17, 18), (19, 20, 21, 22))
# Angle, least, greatest, usual spread and usual value. Degrees, mirrored for the right side.
TRUNK = (("lean", -35, 70, 18, 0), ("twist", -50, 50, 16, 0), ("side", -40, 40, 14, 0),
         ("nod", -45, 50, 18, 0), ("look", -75, 75, 30, 0), ("tilt", -38, 38, 14, 0))
ARM = (("collarUp", -12, 32, 8, 0), ("collarForward", -22, 25, 8, 0), ("armForward", -115, 115, 45, 0),
       ("armUp", -100, 95, 55, -60), ("armTwist", -100, 100, 35, 0), ("elbow", 0, 150, 60, 30),
       ("forearmTwist", -90, 90, 40, 0), ("wristBend", -70, 70, 16, 0), ("wristAside", -28, 28, 9, 0))
LEG = (("legForward", -40, 125, 35, 4), ("legOut", -30, 75, 16, 5), ("legTwist", -45, 55, 16, 8),
       ("knee", 0, 150, 45, 3), ("ankle", -32, 58, 16, 0), ("footRoll", -25, 25, 8, 0),
       ("footTurn", -20, 20, 8, 0), ("toes", -15, 55, 14, 0))
ANGLES = TRUNK+(ARM+LEG)*2
LOW, HIGH, SPREAD, USUAL = (torch.tensor([float(row[k]) for row in ANGLES]) for k in (1, 2, 3, 4))
PROPORTIONS = ("leg", "arm", "shoulders", "hips", "neck")
SIGN = torch.tensor([1., -1.])

# Points of the pose reading: number, the joint that carries it, its place on that joint, and how far off it is usually
# read, in pixels of a person whose trunk is 130 pixels long.
_FACE = ((0, HEAD, (0, .005, .095), 6), (2, HEAD, (.032, .048, .079), 6), (5, HEAD, (-.032, .048, .079), 6),
         (7, HEAD, (.075, .03, 0), 8), (8, HEAD, (-.075, .03, 0), 8))
_SIDE = ((11, 1, (0, 0, 0), 7), (13, 2, (0, 0, 0), 5), (15, 3, (0, 0, 0), 5), (17, 3, (.12, -.01, -.035), 9),
         (19, 3, (.15, -.005, .02), 8), (21, 3, (.07, -.01, .06), 9), (23, 4, (0, 0, 0), 10), (25, 5, (0, 0, 0), 5.5),
         (27, 6, (0, 0, 0), 5.5), (29, 6, (0, -.045, -.07), 8), (31, 7, (0, -.005, .085), 7))
MARKS = [(0, HEAD, (0, 0, 0), None)]*33
for row in _FACE:
    MARKS[row[0]] = row
for k, sign in enumerate((1, -1)):
    for number, joint, (x, y, z), off in _SIDE:
        MARKS[number+k] = (number+k, (ARMS+LEGS)[k+2*(joint//4)][joint % 4], (sign*x, y, z), off)
# The same point of the other side.
MIRROR = np.array([0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9]+[i+(1 if i % 2 else -1) for i in range(11, 33)])
DEEP = [0, 11, 12, 13, 14, 15, 16, 25, 26, 27, 28]           # points whose depth reading is worth something
PIXELS = 130.                                                # the length of trunk that pixel numbers are given for
WIDE = .39, .64                                              # hips and shoulders seen from the front, in lengths of the trunk
# Share of the body weight between two joints and where on that line it sits (Dempster).
MASS = ((HIPS, CHEST, .5, .36), (CHEST, NECK1, .5, .14), (HEAD, HEAD, 0, .08),
        *(row for arm, leg in zip(ARMS, LEGS) for row in (
            (arm[1], arm[2], .44, .027), (arm[2], arm[3], .5, .022), (leg[0], leg[1], .43, .10),
            (leg[1], leg[2], .43, .0465), (leg[2], leg[3], .5, .0145))))
# Thickness of a leg along its bones: hip to knee, knee to ankle, then the foot. Metres.
THICK = ((0, .45, .075), (0, .7, .068), (0, .95, .058), (1, .2, .055), (1, .4, .055), (1, .6, .05), (1, .8, .043), (1, 1., .04))
SEARCH = dict(
    arm=[dict(armForward=a, armUp=b, elbow=c, armTwist=d) for a, b, c, d in
         [(-35, -60, 75, -60), (-35, -60, 100, -80), (-20, -50, 110, -90), (-35, -60, 75, 60)]
         + [(a, b, c, d) for a in (-50, 20, 85) for b in (-65, 0, 60) for c, d in ((25, 0), (100, 0), (100, 70), (100, -60))]],
    leg=[dict(legForward=a, legOut=b, knee=c) for a in (-30, 5, 40, 85) for b in (0, 35) for c in (5, 60, 115)])


def column(name, side=None):
    """Where an angle is among all of them."""
    rows = TRUNK if side is None else ARM+LEG
    return [row[0] for row in rows].index(name)+(0 if side is None else len(TRUNK)+side*len(ARM+LEG))


def soft(square, limit):
    """A squared error that stops pulling far beyond the limit."""
    return square/(1+square/(limit*limit))


def expo(v):
    """Rotation matrices of rotation vectors."""
    angle = torch.sqrt((v*v).sum(-1)+1e-12)
    first, second = torch.sin(angle)/angle, 2*(torch.sin(angle/2)/angle)**2
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*v.shape, 3)
    return torch.eye(3)+first[..., None, None]*cross+second[..., None, None]*(cross@cross)


def about(axis, angle):
    """Rotation about x, y or z by an angle in radians."""
    v = [torch.zeros_like(angle)]*3
    v["xyz".index(axis)] = angle
    return torch.stack(v, -1)


_CHAIN = [[limb[k] for limb in ARMS+LEGS] for k in range(4)]


def moved(world, xyz, limb, local, size):
    """The same body with other rotations in one limb, whose four joints follow each other in NAMES."""
    offset, scales = bones()
    offset = offset*(1+(scales*(size-1)[:, None, None]).sum(0))
    root = CHEST if limb in ARMS else HIPS
    up, at, turned, places = world[:, root], xyz[:, root], [], []
    for k, j in enumerate(limb):
        at, up = at+up@offset[j], up@local[:, k]
        turned.append(up)
        places.append(at)
    a, b = limb[0], limb[-1]+1
    return (torch.cat([world[:, :a], torch.stack(turned, 1), world[:, b:]], 1),
            torch.cat([xyz[:, :a], torch.stack(places, 1), xyz[:, b:]], 1))


class Spots:
    """Fixed points on joints."""

    def __init__(self, rows):
        self.joints = [row[0] for row in rows]
        self.offset = torch.tensor([row[1] for row in rows], dtype=torch.float32)

    @lru_cache(maxsize=64)                                   # noqa: B019
    def _part(self, rows):
        return Spots([(self.joints[k], self.offset[k].tolist()) for k in rows])

    def part(self, rows):
        return self._part(tuple(rows))

    def __call__(self, world, xyz):
        return xyz[:, self.joints]+(world[:, self.joints]@self.offset[..., None])[..., 0]


class Between:
    """Fixed points on the lines between two joints."""

    def __init__(self, rows):
        self.share = torch.zeros(len(rows), len(NAMES))
        for k, (a, b, t) in enumerate(rows):
            self.share[k, a] += 1-t
            self.share[k, b] += t

    def __call__(self, xyz):
        return self.share@xyz


SPOTS = Spots([row[1:3] for row in MARKS])
SOLE = Spots([row for leg in LEGS for row in ((leg[2], (0, -ANKLE, -.055)), (leg[2], (0, -ANKLE, .132)), (leg[3], (0, -.020, .066)))])
PALM = Spots([(arm[3], (sign*.075, 0, 0)) for arm, sign in zip(ARMS, (1, -1))])
TIP = Spots([(arm[3], (sign*.10, 0, 0)) for arm, sign in zip(ARMS, (1, -1))])
GRIP = Spots([(arm[3], (sign*x, 0, 0)) for arm, sign in zip(ARMS, (1, -1)) for x in (0., .06, .11)])
SHANK = Between([(leg[k], leg[k+1], t) for leg in LEGS for k, t, _ in THICK])
FOOT = Spots([row for leg in LEGS for row in (*((leg[2], (0, -.045, z)) for z in (-.05, .03, .11)), (leg[3], (0, 0, .05)))])
RADII = torch.tensor([row[2] for row in THICK]+[.036, .04, .042, .036])
WEIGHT = Between([(0, 0, 0)])
WEIGHT.share = sum(Between([(a, b, t)]).share*m for a, b, t, m in MASS)/sum(row[3] for row in MASS)
INNER = Between([(a, b, t) for a, b in [(limb[k], limb[k+1]) for limb in (*(arm[1:] for arm in ARMS), *(leg[:3] for leg in LEGS))
                                        for k in (0, 1)]+[(HIPS, CHEST), (CHEST, HEAD)] for t in (.15, .4, .65, .9)])


@lru_cache(maxsize=1)
def bones():
    """Where every joint sits on its parent, and which of the numbers each proportion scales."""
    sk = skeleton(77)
    ids, rest, parents = [list(sk.bone_order_names).index(n) for n in NAMES], sk.neutral_joints.float(), sk.joint_parents
    offset = torch.stack([rest[j]-rest[parents[j]] if parents[j] >= 0 else rest[j] for j in ids])
    scales = torch.zeros(len(PROPORTIONS), len(NAMES), 3)
    for k, joints in enumerate(([i for leg in LEGS for i in leg[1:3]], [i for arm in ARMS for i in arm[2:]],
                                [arm[1] for arm in ARMS], [leg[0] for leg in LEGS], [NECK2, HEAD])):
        scales[k, joints] = torch.tensor([1., 0, 0] if PROPORTIONS[k] in ("shoulders", "hips") else [1., 1, 1])
    return offset, scales


def turns(root, q):
    """Local rotations: hips, three of the spine, three of the neck; then arms and legs, n x 4 limbs x 4 joints."""
    n, w, a = len(q), root*RAD, q*RAD
    spine = torch.stack([a[:, 0], a[:, 1], a[:, 2]], -1)
    neck = a[:, 3:6]
    middle = expo(torch.stack([about("y", w[:, 0]), about("x", w[:, 1]), about("z", w[:, 2]), spine*.3, spine*.35, spine*.35,
                               neck*.25, neck*.25, neck*.5], 1))
    trunk = torch.cat([(middle[:, 0]@middle[:, 1]@middle[:, 2])[:, None], middle[:, 3:]], 1)
    limbs = a[:, len(TRUNK):].reshape(n, 2, -1)
    return trunk, torch.cat([arm_turns(limbs[..., :len(ARM)], SIGN), leg_turns(limbs[..., len(ARM):], SIGN)], 1)


def arm_turns(a, m):
    """Collar, upper arm, forearm and hand. a: ... x sides x angles in radians, m: 1 for the left and -1 for the right."""
    up, ahead, swing, lift, roll, elbow, fore, bend, aside = a.unbind(-1)
    r = expo(torch.stack([
        about("y", -m*ahead), about("z", m*up), torch.stack([torch.zeros_like(up), -m*swing, m*lift], -1), about("x", roll),
        about("x", fore*.5), about("y", -m*elbow), about("x", fore*.5), about("z", m*bend), about("y", -m*aside)], 2)).unbind(2)
    return torch.stack([r[0]@r[1], r[2]@r[3], r[4]@r[5]@r[6], r[7]@r[8]], 2)


def leg_turns(a, m):
    """Thigh, shin, foot and toes."""
    hip, out, spin, knee, ankle, tilt, turn, toes = a.unbind(-1)
    r = expo(torch.stack([
        torch.stack([-hip, torch.zeros_like(hip), m*out], -1), about("y", m*spin), about("x", knee),
        about("y", m*turn), about("x", ankle), about("z", m*tilt), about("x", -toes)], 2)).unbind(2)
    return torch.stack([r[0]@r[1], r[2], r[3]@r[4]@r[5], r[6]], 2)


def pose(p, root, q, size=None):
    """World rotations and places of the joints in NAMES."""
    trunk, limbs = turns(root, q)
    offset, scales = bones()
    if size is not None:
        offset = offset*(1+(scales*(size-1)[:, None, None]).sum(0))
    world, xyz = [trunk[:, 0]], [p]
    for j in range(1, 7):
        before = CHEST if j == NECK1 else j-1
        world.append(world[before]@trunk[:, j])
        xyz.append(xyz[before]+world[before]@offset[j])
    up, at = torch.stack([world[j] for j in (CHEST, CHEST, HIPS, HIPS)], 1), torch.stack([xyz[j] for j in (CHEST, CHEST, HIPS, HIPS)], 1)
    chain_w, chain_x = [], []
    for k in range(4):
        step = offset[_CHAIN[k]]
        at, up = at+(up@step[..., None])[..., 0], up@limbs[:, :, k]
        chain_w.append(up)
        chain_x.append(at)
    return (torch.cat([torch.stack(world, 1), torch.stack(chain_w, 2).flatten(1, 2)], 1),
            torch.cat([torch.stack(xyz, 1), torch.stack(chain_x, 2).flatten(1, 2)], 1))


def spins(world):
    """Degrees that each upper arm turns about itself from one frame to the next, against the chest, as far as the forearm does not come along, (n-1) x 2.
    Shoulder, elbow and wrist stay where they are then, and a picture hardly shows it. In a throw the forearm swings with the upper arm: that is nothing here."""
    chest = world[:, CHEST].transpose(-1, -2)[:, None]
    arm, fore = (chest@world[:, [limb[k] for limb in ARMS]] for k in (1, 2))
    step, bend = arm[:-1].transpose(-1, -2)@arm[1:], arm.transpose(-1, -2)@fore
    about = lambda r: torch.atan2(r[..., 2, 1]-r[..., 1, 2], r[..., 1, 1]+r[..., 2, 2])/RAD  # noqa: E731
    turned, carried = about(step), about(step@bend[1:]@bend[:-1].transpose(-1, -2))
    way = turned.sign()
    return way*torch.minimum(torch.relu(way*(turned-carried)), turned.abs())


def sole(world, xyz):
    """n x 2 feet x heel, ball, tip."""
    return SOLE(world, xyz).reshape(-1, 2, 3, 3)


def project(points, camera, middle):
    """Pixels. camera: focal length in pixels, pitch (up) and roll in degrees, height and distance in metres."""
    f, a, b, h, d = camera[0], camera[1]*RAD, camera[2]*RAD, camera[3], camera[4]
    x, yy, zz = points[..., 0], points[..., 1]-h, points[..., 2]-d
    z = (-zz*torch.cos(a)+yy*torch.sin(a)).clamp(min=.15)
    y = yy*torch.cos(a)+zz*torch.sin(a)
    u, v = f*x/z, -f*y/z
    return torch.stack([middle[0]+u*torch.cos(b)-v*torch.sin(b), middle[1]+u*torch.sin(b)+v*torch.cos(b)], -1)


def away(points, camera):
    """Metres from the camera along its own axis."""
    a = camera[1]*RAD
    return -(points[..., 2]-camera[4])*torch.cos(a)+(points[..., 1]-camera[3])*torch.sin(a)


# ---- how bodies are not ----------------------------------------------------------------------------------------------

def beside(world, xyz, points):
    """Place of points seen from the axis of the trunk: share of its length, metres to the left and to the front."""
    base = xyz[:, HIPS]-world[:, HIPS, :, 1]*.06
    line = xyz[:, NECK1]-base
    t = ((points-base[:, None])*line[:, None]).sum(-1)/(line*line).sum(-1)[:, None]
    u = t.clamp(0, 1)[..., None]
    off = points-base[:, None]-line[:, None]*u
    side, front = (world[:, None, HIPS, :, k]*(1-u)+world[:, None, CHEST, :, k]*u for k in (0, 2))
    return t, (off*side).sum(-1), (off*front).sum(-1)


def _ellipse(t, x, z):
    return torch.sqrt((x/(.165+.015*(2*t.clamp(0, 1)-1).abs()))**2+((z-.01)/.115)**2+1e-6)


def in_trunk(world, xyz, sides=(0, 1)):
    """How deep half the forearm, the wrist and the palm of each arm are in the trunk, and how far in front of the spine
    the wrist is. n x sides x 3 and n x sides, metres."""
    elbow, wrist = (xyz[:, [ARMS[k][j] for k in sides]] for j in (2, 3))
    t, x, z = beside(world, xyz, torch.stack([elbow*.45+wrist*.55, wrist, TIP.part(sides)(world, xyz)], 2).flatten(1, 2))
    deep = torch.relu(1-_ellipse(t, x, z))*.115*((t > -.12) & (t < 1.02))
    return deep.reshape(-1, len(sides), 3), z.reshape(-1, len(sides), 3)[..., 1]


def on_trunk(world, xyz):
    """Distance of each palm from the surface of the trunk, and how far in front of the spine it is. n x 2, metres."""
    t, x, z = beside(world, xyz, PALM(world, xyz))
    e = _ellipse(t, x, z)
    return (e-1)*torch.sqrt(x*x+z*z+1e-6)/e.clamp(min=.35), z


def off_back(world, xyz):
    """What is missing until each palm lies on the small of the back."""
    t, x, z = beside(world, xyz, PALM(world, xyz))
    return (soft((torch.relu((z+.135).abs()-.02)/.04)**2, 30.)+(torch.relu(x.abs()-.10)/.05)**2
            + (torch.relu((t-.24).abs()-.12)/.10)**2)


def in_legs(world, xyz):
    """How deep one leg is inside the other, every point against every point. Metres."""
    n = len(xyz)
    points = torch.cat([SHANK(xyz).reshape(n, 2, -1, 3), FOOT(world, xyz).reshape(n, 2, -1, 3)], 2)
    return torch.relu(RADII[:, None]+RADII[None]-(points[:, 0, :, None]-points[:, 1, None]+1e-9).norm(dim=-1))


def in_head(world, xyz, sides=(0, 1)):
    """How deep wrist, palm and knuckles of each hand are in the head or the neck. n x sides x 3 x 2, metres."""
    points = GRIP.part([k*3+j for k in sides for j in range(3)])(world, xyz)
    skull = xyz[:, HEAD]+world[:, HEAD]@torch.tensor([0, .065, .015])
    line = xyz[:, HEAD]-xyz[:, NECK1]
    t = (((points-xyz[:, None, NECK1])*line[:, None]).sum(-1)/(line*line).sum(-1)[:, None]).clamp(0, 1)
    neck = xyz[:, None, NECK1]+line[:, None]*t[..., None]
    return torch.stack([torch.relu(.118-(points-skull[:, None]).norm(dim=-1)),
                        torch.relu(.085-(points-neck).norm(dim=-1))], -1).reshape(-1, len(sides), 3, 2)


_BLUR = torch.exp(-.5*(torch.arange(-5., 6.)/1.8)**2)
_BLUR = _BLUR/_BLUR.sum()
_PAIRS = torch.tensor([(i, j) for i in range(6) for j in range(i, 6)]).T


def unbalanced(xyz, soles):
    """How far the pull of weight and motion lands outside the feet on the floor, and how surely somebody stands."""
    c = WEIGHT(xyz)[:, 0]
    g = torch.nn.functional.conv1d(torch.nn.functional.pad(c.T[:, None], (5, 5), mode="replicate"), _BLUR[None, None])[:, 0].T
    pull = torch.zeros_like(g)
    if len(g) > 2:
        pull = torch.cat([(g[2:3]-2*g[1:2]+g[:1]), g[2:]-2*g[1:-1]+g[:-2], (g[-1:]-2*g[-2:-1]+g[-3:-2])])*FPS**2
    spot = c[:, [0, 2]]-pull[:, [0, 2]]*(c[:, 1:2]/(GRAVITY+pull[:, 1:2]).clamp(min=4.))
    down = torch.sigmoid((.035-soles[..., 1])/.008).flatten(1)
    points = soles[..., [0, 2]].flatten(1, 2)
    a, b = points[:, _PAIRS[0]], points[:, _PAIRS[1]]
    line = b-a
    t = (((spot[:, None]-a)*line).sum(-1)/((line*line).sum(-1)+1e-6)).clamp(0, 1)
    off = (spot[:, None]-a-line*t[..., None]+1e-9).norm(dim=-1)+1-down[:, _PAIRS[0]]*down[:, _PAIRS[1]]
    return off.min(1).values, down.max(1).values


# ---- what the reading means -------------------------------------------------------------------------------------------

def untilted(points, roll, middle):
    """Readings as a camera without this roll would have them: the pixels about the middle of the picture, and the reader's metres, which lie in the picture as
    tilted as the pixels do. points: ... x pictures x points x 7. roll: one for the shot, or pictures x 1."""
    if not np.any(roll):
        return points
    c, s, out = np.cos(roll*RAD), np.sin(roll*RAD), points.copy()
    for k, (x0, y0) in ((0, middle), (4, (0., 0.))):
        x, y = points[..., k]-x0, points[..., k+1]-y0
        out[..., k], out[..., k+1] = x0+x*c+y*s, y0+y*c-x*s
    return out


def level(world_hint, pitch):
    """The reader's own guess of the body in metres, turned from the axes of a camera without roll into the room. Y up, Z to the camera.
    pitch: one for the shot, or pictures x 1."""
    x, y, z = (world_hint[..., k] for k in range(3))
    a = pitch*RAD
    return np.stack([x, -y*np.cos(a)+z*np.sin(a), -y*np.sin(a)-z*np.cos(a)], -1)


def _turned(angle):
    return np.abs((angle+180) % 360-180)


def facing(points, at, pitch, trunk, told, yaw=None, still=None):
    """Where pelvis and chest face, each followed through time. A back seen from behind is often read as a front with left
    and right changed.

    points: passes x pictures x 33 x 7. told: rows of frame, pelvis, chest from somebody who looked. For a camera that moves, yaw: how far it is
    turned in every picture, and still: the points as a camera would show them that does not turn. The ways are those in the world then.
    Per part: the way in degrees per picture (0 to the camera, 90 to the right edge of the picture), which readings have
    left and right changed, which have no useful depth, the best way through every picture that faces somewhere else
    altogether, and how much more that one costs.
    """
    hint, grid, rows, swaps = level(points[..., 4:7], pitch), np.arange(-180, 180, 5.), [], []
    count, gaps = points.shape[1], np.diff(at)
    yaw, still = np.zeros(count, np.float32) if yaw is None else yaw, points[..., :2] if still is None else still
    for part, (i, j) in enumerate(((23, 24), (11, 12))):
        line = hint[..., i, :]-hint[..., j, :]
        read = np.degrees(np.arctan2(-line[..., 2], line[..., 0]))+yaw
        cost = np.zeros((count, len(grid)))
        for one in read:
            # Read right; left and right changed; changed, and near and far changed too; or no use at all.
            e = np.minimum.reduce([(_turned(grid-one[:, None])/25)**2, (_turned(grid-one[:, None]-180)/25)**2+1.2,
                                   (_turned(grid+one[:, None]-180)/25)**2+2., np.full(cost.shape, 5.)])
            cost += np.where(np.isnan(e), 5., e)/len(read)*4
        for row in told:
            t = int(np.abs(at-row["frame"]).argmin())
            cost[t] += (_turned(grid-row[("pelvis", "chest")[part]]-yaw[t])/5)**2
        apart, total, back, passed = _turned(grid-grid[:, None]), cost[0].copy(), [], [cost[0]]
        for t in range(1, count):
            step = total[None]+(apart/(14*gaps[t-1]+6))**2*1.5
            best = step.argmin(1)
            back.append(best)
            total = step[np.arange(len(grid)), best]+cost[t]
            passed.append(total)
        way = [int(total.argmin())]
        for best in back[::-1]:
            way.append(int(best[way[-1]]))
        way = blurred(np.degrees(np.unwrap(np.radians(grid[np.array(way[::-1])]))))
        # What the best way through every direction of every picture costs: from the start to it, and from it to the end.
        ahead = np.zeros(len(grid))
        for t in range(count-1, 0, -1):
            ahead = ((ahead+cost[t])[None]+(apart/(14*gaps[t-1]+6))**2*1.5).min(1)
            passed[t-1] = passed[t-1]+ahead
        passed = np.where(_turned(grid[None]-way[:, None]) > 100, np.array(passed), np.inf)
        other, more = grid[passed.argmin(1)], passed.min(1)-total.min()
        # Left and right are judged by the picture, where they lie beside each other; depth by the angle. Seen nearly from the
        # side they are a few pixels apart, and the way is not known to the degree. Where a turn of up to 40 degrees explains
        # the picture as it was read, the depth has to say the same before anything is changed.
        flat = points[..., i, 0]-points[..., j, 0]
        side = np.cos(np.radians(way-yaw))[None]
        seen = np.degrees(np.arccos(np.clip(flat/(WIDE[part]*trunk), -1, 1)))
        around = _turned(read-way) > 90
        across = (np.sign(flat) != np.sign(side)) & (around | (np.abs(seen-_turned(way-yaw)) > 40))
        swaps.append(np.where(np.abs(side) > .2, across, around) & (np.abs(flat) > .04*trunk))
        rows.append((way, read, other, more))
    alone = [lonely(still[:, :, limbs], swaps[k], swaps[1-k], trunk) for k, limbs in enumerate((slice(25, 29), slice(13, 17)))]
    return [(way, changed, _turned(np.where(changed, read+180, read)-way) > 55, other, more)
            for (way, read, other, more), changed in zip(rows, (swap & ~one for swap, one in zip(swaps, alone)))]


def lonely(points, changed, others, trunk):
    """Changes of left and right that last one or two pictures, that the other half of the body does not share, and that bring
    knees and ankles, or elbows and wrists, not clearly nearer to where the pictures beside them have them.

    points: passes x pictures x 4 x 2, left and right in turn. changed, others: passes x pictures.
    """
    found = np.zeros_like(changed)
    for xy, row, rest, mark in zip(points, changed, others, found):
        for a, b in runs(row):
            beside = xy[[k for k in (a-1, b) if 0 <= k < len(xy)]]
            if b-a > 2 or rest[a:b].any() or not len(beside):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                kept, turned = (np.nanmean(np.linalg.norm(v[:, None]-beside[None], axis=-1)) for v in (xy[a:b], xy[a:b][:, [1, 0, 3, 2]]))
            mark[a:b] = not kept-turned > .1*trunk                   # Also if there is nothing to compare.
    return found


def blurred(v):
    """A light smoothing over three neighbours along the first axis."""
    return (np.concatenate([v[:1], v[:-1]])+2*v+np.concatenate([v[1:], v[-1:]]))/4


def runs(mask):
    """Stretches of true values as start and end."""
    edge = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(int), 0]))
    return list(zip(edge[::2].tolist(), edge[1::2].tolist()))


class Rooms:
    """A camera of its own for every moment, given in the world. Each camera has a room: there it stands at x = 0 and z = 0 and looks along -Z. Whatever
    asks what is nearer to the camera, or what the picture shows, asks in that room. Whatever goes by time, the floor or the body stays in the world.

    path: frames x 8, eye, look, roll and the angle of view from top to bottom, as lens.json has them. Where it was made for another part of the picture than
    the one that was read, three more columns say so: the middle of that part, in pixels of this one, and its height. at: the moments, in frames, may lie
    between two.
    """

    def __init__(self, path, at, size):
        path, at = np.asarray(path, float), np.asarray(at, float)
        ahead = path[:, 3:6]-path[:, :3]
        ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
        yaw = np.unwrap(np.degrees(np.arctan2(-ahead[:, 0], -ahead[:, 2])), period=360)
        *self.middle, high = path[0, 8:].tolist() or (size[0]/2, size[1]/2, size[1])
        rows = np.stack([high/2/np.tan(path[:, 7]/2*RAD), np.degrees(np.arcsin(ahead[:, 1])), np.unwrap(path[:, 6], period=360), path[:, 1],
                         np.zeros(len(path)), yaw, path[:, 0], path[:, 2]], 1)
        rows = np.stack([np.interp(at, np.arange(len(path)), v) for v in rows.T], 1)
        self.values, self.yaw = rows[:, :5], rows[:, 5].astype(np.float32)       # The five numbers of a camera, and degrees from -Z to the left.
        self.camera, a = tensor(self.values.T)[..., None], rows[:, 5]*RAD        # As project and away take it: 5 x moments x 1.
        c, s, zero = np.cos(a), np.sin(a), np.zeros(len(a))
        self.turn = tensor(np.stack([c, zero, s, zero, zero+1, zero, -s, zero, c], 1).reshape(-1, 3, 3))
        self.eye = tensor(np.stack([rows[:, 6], zero, rows[:, 7]], 1))

    def inside(self, points):
        """Points of the world, moments x any x 3, each in the room of its moment."""
        return (points-self.eye[:, None])@self.turn

    def outside(self, points, rows=slice(None)):
        """And back. rows: the moment of each row of points."""
        return points@self.turn[rows].transpose(1, 2)+self.eye[rows, None]

    def still(self, xy):
        """Pixels as a camera would show them that stands there and does not turn. xy: ... x moments x points x 2."""
        (f, a, b), (u, v) = self.values[:, :3].T[..., None], (xy[..., k]-self.middle[k] for k in (0, 1))
        a, b = a*RAD, b*RAD
        u, v = (u*np.cos(b)+v*np.sin(b))/f, (v*np.cos(b)-u*np.sin(b))/f
        up, ahead = np.sin(a)-v*np.cos(a), np.cos(a)+v*np.sin(a)
        return np.stack([np.arctan2(u, ahead)-self.yaw[:, None]*RAD, -np.arctan2(up, np.hypot(u, ahead))], -1)*np.median(f)


class PictureNotes:
    """Match notes to pictures before and during a fit."""

    def __init__(self, start, end, at, notes):
        self.start, self.end, self.at, self.notes = start, end, np.asarray(at, float), list(notes)

    def noted(self, kind):
        return [note for note in self.notes if note["kind"] == kind]

    def nearest(self, frame):
        """The picture that shows a frame best."""
        return int(np.abs(self.at+self.start-frame).argmin())

    def shown(self, note):
        """Pictures that a note is about. A window between two pictures means the nearest one: a recording repeats pictures,
        and nobody who looks at a frame sees which of them has the reading."""
        at = self.at+self.start
        inside = (at >= note["startFrame"]) & (at < note["endFrame"])
        if not inside.any():
            first, last = max(note["startFrame"], self.start), min(note["endFrame"], self.end)-1
            inside[self.nearest((first+last)/2)] = True
        return inside

    def correct(self, points, steady=None):
        """Apply points in picture coordinates, or in the still view when steady is given."""
        placed = np.zeros(points.shape[1:3], bool)
        for note in self.noted("points"):
            k = self.nearest(note["frame"])
            for name, xy in note["points"].items():
                j = POINTS[name]
                if steady is not None:
                    h = steady[k]@np.array([*xy, 1.])
                    xy = h[:2]/h[2]
                points[:, k, j, :2], placed[k, j] = xy, True
                points[:, k, j, 3] = np.maximum(np.nan_to_num(points[:, k, j, 3]), .6)
                if j in (15, 16):
                    points[:, k, [j+2, j+4, j+6], 3] = .02
        ignored = np.zeros(placed.shape, bool)
        for note in self.noted("ignore"):
            for limb in note["limbs"]:
                ignored[np.ix_(self.shown(note), LIMBS[limb])] = True
        return placed, ignored


class Shot(PictureNotes):
    """The readings of one shot, with the camera's shake taken out, and what somebody noted about it.

    start, end: frames of the take. at: the pictures, in frames from the start, may lie between two frames.
    points: passes x pictures x 33 x 7. outline: pictures x h x w masks or None. hands: pictures x 2 x 21 x 4 or None.
    steady: pictures x 3 x 3, from each picture to the still one. path: the camera of every frame, see Rooms, or None for one camera
    that stands. With a path the pictures are taken as they are: the shake is in the path, and steady has to change nothing.
    roll: degrees of the camera's roll that somebody gave, in this round or an earlier one, or None. followed: pictures, whether the background was, or None. picture: width and height of the whole picture of the film, corner: where the
    part of size lies in it. Each may be None: readers before 0.3.6 say only the corner.
    """

    def __init__(self, number, start, end, at, points, size, steady, outline=None, hands=None, notes=(), path=None, *, followed=None, went=None, picture=None, corner=None, roll=None):
        self.followed, self.went, self.picture, self.corner, self.roll = followed, went, picture, corner, roll
        self.lifted = self.others = None                     # see motion_follow_room: how high the pelvis of somebody is who is off the floor, NaN where not, and pictures that show somebody else
        super().__init__(start, end, at, notes)
        self.number, self.count = number, end-start
        self.size, self.steady, self.path = size, steady, path
        self.points, self.hands = points.copy(), None if hands is None else hands.copy()
        self.points[..., :2] = self._still(self.points[..., :2])
        if hands is not None:
            self.hands[..., :2] = self._still(self.hands[None, ..., :2].reshape(1, len(at), 42, 2)).reshape(*hands.shape[:3], 2)
        self.distance = None
        if outline is not None:
            cell, seen = size[1]/outline.shape[1], outline.any((1, 2))
            self.distance = np.stack([distance_transform_edt(~mask)*cell if ok else np.zeros(mask.shape)
                                      for mask, ok in zip(outline, seen)]).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            middle = np.nanmedian(self.points[..., :2], 0)
            self.trunk = float(np.nanmedian(np.linalg.norm(middle[:, [11, 12]].mean(1)-middle[:, [23, 24]].mean(1), axis=-1)))

    def _still(self, xy):
        """passes x pictures x points x 2 in the still picture"""
        u = np.einsum("kij,akpj->akpi", self.steady, np.concatenate([xy, np.ones((*xy.shape[:-1], 1))], -1))
        return u[..., :2]/u[..., 2:]

    def window(self, note):
        """Frames of the shot that a note is about."""
        t = np.arange(self.count)+self.start
        return (t >= note["startFrame"]) & (t < note["endFrame"])

    @property
    def there(self):
        """Pictures in which some pass saw shoulders and hips."""
        return np.isfinite(self.points[:, :, [11, 12, 23, 24]][..., [0, 1, 4, 5, 6]]).all((2, 3)).any(0)

    @property
    def observed(self):
        """Pictures supported by a reading or a points note."""
        known = self.there
        known[[self.nearest(note["frame"]) for note in self.noted("points")]] = True
        return known


def sides(note):
    return [k for k, side in enumerate(("left", "right")) if note.get("side") in (side, "both")]


POINTS = dict(nose=0, **{side+name: number+k for k, side in enumerate(("left", "right")) for name, number in dict(
    Shoulder=11, Elbow=13, Wrist=15, Hip=23, Knee=25, Ankle=27, Heel=29, Toe=31).items()})
LIMBS = {"left-arm": (13, 15, 17, 19, 21), "right-arm": (14, 16, 18, 20, 22), "left-leg": (25, 27, 29, 31),
         "right-leg": (26, 28, 30, 32), "head": tuple(range(11))}
BELT = torch.tensor([[sign*.11, .07, .17] for sign in (1, -1)])       # a hand on the belt, metres from the pelvis


def tensor(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32)


class Fit:
    """Body and camera of one shot. camera and spread: focal pixels, pitch, roll, height, distance. A value whose spread is 0 was
    given by somebody and stays as it is. If the shot has a path, that is the camera, and nothing of it moves."""

    def __init__(self, shot, camera, spread, size=None, tick=lambda: None):
        self.shot, self.n, self.tick = shot, shot.count, tick
        self.middle = (shot.size[0]/2, shot.size[1]/2)
        low = np.clip(np.floor(shot.at).astype(int), 0, self.n-1)
        self.low, self.high = torch.tensor(low), torch.tensor(np.minimum(low+1, self.n-1))
        self.part = tensor(shot.at-low)
        self.camera = self.camera0 = tensor(camera)
        self.spread = tensor(spread)
        self.rooms = self.frame_rooms = None                 # of the pictures and of the frames
        self.yaw, self.frame_yaw = np.zeros(len(low), np.float32), np.zeros(self.n, np.float32)
        if shot.path is not None:
            self.rooms, self.frame_rooms = (Rooms(shot.path, at, shot.size) for at in (shot.at, np.arange(self.n)))
            self.yaw, self.frame_yaw = self.rooms.yaw, self.frame_rooms.yaw
            self.camera, self.middle = self.rooms.camera, self.rooms.middle
            self.camera0 = self.camera
            self.spread = torch.zeros(len(CAMERA))
        self.loose = self.spread > 0
        self.size = self.size0 = torch.ones(len(PROPORTIONS)) if size is None else tensor(size)
        self.skim = 1., 12.                                  # how much a low foot that moves is lifted, and where it stops
        self.contact, self.free = None, np.zeros((self.n, 2), bool)
        self.moves = []                                      # fast ways towards the camera and back, see bridge
        # Only a roll that somebody gave. With one that the fit finds by itself the readings are taken as they are, as ever.
        self.roll = self.rooms.values[:, 2:3] if self.rooms is not None else shot.roll or 0.
        self._read(camera[1] if self.rooms is None else self.rooms.values[:, 1:2])
        self._note()
        self._palms()
        self._start(camera)

    # -- the readings

    def _read(self, pitch):
        shot, points = self.shot, self.shot.points.copy()
        (hips, legs, hips_bad, *hips_other), (chest, arms, chest_bad, *chest_other) = facing(untilted(points, self.roll, self.middle), shot.at+shot.start, pitch, shot.trunk, shot.noted("facing"),
                                                                                          *(() if self.rooms is None else (self.yaw, self.rooms.still(points[..., :2]))))
        for note in shot.noted("sides"):
            inside = shot.shown(note)
            for part, changed in (("arms", arms), ("legs", legs)):
                if note.get("part", "both") in (part, "both"):
                    changed[:, inside] = note["reading"] == "changed"
        self.changed = np.stack([arms, legs])
        # Pelvis and chest of the second best answer, and what it costs more. Pictures x 2.
        self.other, self.surer = (np.stack(row, 1) for row in zip(hips_other, chest_other))
        chest = chest+360*np.round((hips-chest)/360)
        over = chest-hips-np.clip(chest-hips, -55, 55)
        hips, chest = hips+over/2, chest-over/2
        for m, i in zip(*np.nonzero(arms | legs)):
            old = points[m, i].copy()
            points[m, i, :11, 3] = .02
            if arms[m, i]:
                points[m, i, 11:23] = old[MIRROR[11:23]]
            if legs[m, i]:
                points[m, i, 23:] = old[MIRROR[23:]]
        wrong = arms | legs | hips_bad | chest_bad
        placed, ignored = shot.correct(points, shot.steady)
        # The picture term lets go of a reading that is far off. One that somebody confirmed keeps pulling.
        for note in shot.noted("sure"):
            for j in (POINTS[name] for name in note["joints"]):
                inside = np.flatnonzero(shot.shown(note) & ~ignored[:, j] & ~np.isnan(points[..., j, 0]).all(0))
                points[:, inside, j, 3], placed[inside, j] = np.maximum(np.nan_to_num(points[:, inside, j, 3]), .6), True
        # The pixels stay those of the picture. The metres are upright from here on.
        hint, self.stands = untilted(points, self.roll, self.middle)[..., 4:7].copy(), stood(shot)
        if not (wrong | np.isnan(points[..., 11, 4])).all():
            hint[wrong] = np.nan
        hint[:, self.stands] = np.nan
        self.reads = hint
        known = ~np.isnan(hint).all(0).any(-1)
        with warnings.catch_warnings():
            # A picture without any reading stays empty here. Its weight is nothing.
            warnings.simplefilter("ignore", RuntimeWarning)
            self.seen = np.nanmedian(points[..., :2], 0)
            self.apart = np.nanmax(np.linalg.norm(points[..., :2]-self.seen[None], axis=-1), 0)/shot.trunk
            hint, visible = np.nanmedian(hint, 0), np.nan_to_num(np.nanmean(points[:, :, [15, 16], 3], 0))
        # A picture without a person says nothing about hidden hands.
        visible = np.stack([np.interp(shot.at, shot.at[shot.there], visible[shot.there, k]) for k in (0, 1)], 1)
        hint = filled(hint, shot.at, self.stands, np.asarray(pitch, float))
        self.sure, self.median = tensor(placed & ~np.isnan(self.seen[..., 0])), tensor(np.nan_to_num(self.seen))
        self.hint, self.known = hint, tensor(known & known[:, 23:24] & known[:, 24:25])
        self.xy = tensor(np.nan_to_num(points[..., :2], nan=-1e4))
        there = ~np.isnan(points[..., 0])
        trust = np.clip(np.nan_to_num(points[..., 3]), .15, 1)*np.where(wrong[..., None] & (np.arange(33) < 11) & ~placed, .05, 1.)
        off = np.array([row[3] or 1e5 for row in MARKS])*shot.trunk/PIXELS
        self.weight = tensor(trust*there/off)
        self.scale = shot.trunk/PIXELS
        t = np.arange(self.n)
        per_frame = lambda v: np.stack([np.interp(t, shot.at, v[:, k]) for k in (0, 1)], 1)  # noqa: E731
        self.way = tensor(per_frame(np.stack([hips, chest], 1)))
        # A hand that nobody can see is behind the body, if the chest faces the camera. Seen from the back it is in front.
        hidden = 1/(1+np.exp(np.clip((per_frame(blurred(visible))-.30)/.05, -30, 30)))
        self.hidden = hidden*(_turned(self.way[:, 1].numpy()-self.frame_yaw) < 75)[:, None]
        outline = shot.distance
        if outline is not None:
            self.outline = tensor(outline)[:, None]
            self.unsteady = tensor(np.linalg.inv(shot.steady))

    def _note(self):
        shot, n = self.shot, self.n
        back, belt, rest, front, seen, air = (np.zeros((n, 2)) for _ in range(6))
        stand = np.zeros((n, 2, 3))
        seen += 1
        deep, told = np.zeros((n, 4, 2)), np.zeros((n, 4))
        for note in shot.noted("hand"):
            t = shot.window(note)
            for k in sides(note):
                # The last note about a hand counts.
                self.hidden[t, k] = note["place"] == "behind-back"
                back[t, k], belt[t, k], rest[t, k], front[t, k], seen[t, k] = 0, 0, 0, 0, 1
                if note["place"] == "behind-back":
                    back[t, k], seen[t, k] = 1, 0
                elif note["place"] == "belt":
                    belt[t, k] = 1
                else:
                    rest[t, k] = 1
                    front[t, k] = note["place"] == "front-of-body"
        for note in shot.noted("depth"):
            k = ("left-arm", "right-arm", "left-leg", "right-leg").index(note["limb"])
            t = shot.window(note)
            told[t, k], deep[t, k] = 1, (note["middle"], note["end"])
            if k < 2:
                self.hidden[t, k] = 0
        for note in shot.noted("air"):
            for k in sides(note):
                air[shot.window(note), k] = np.maximum(air[shot.window(note), k], note["height"])
        for note in shot.noted("stand"):
            for k in sides(note):
                stand[shot.window(note), k, dict(toes=2, heel=0).get(note.get("on"), slice(None))] = 1
        for note in shot.noted("ignore"):
            inside = torch.tensor(np.flatnonzero(shot.shown(note)))[:, None]
            for limb in note["limbs"]:
                self.weight[:, inside, torch.tensor(LIMBS[limb])[None]] = 0.
        self.hidden, self.back, self.belt, self.rest, self.front, self.air = map(tensor, (self.hidden, back, belt, rest, front, air))
        self.noted = bool(back.any() or belt.any() or rest.any())
        self.deep, self.told, self.held, self.unseen = tensor(deep), tensor(told), stand > 0, seen < 1
        shown = self.picked(tensor(seen))
        for k in (0, 1):
            self.weight[:, :, [15+k, 17+k, 19+k, 21+k]] *= shown[None, :, k:k+1]

    def _palms(self):
        """Which readings of the hands count, and how large each palm is at least, in pixels per metre. 0: not read."""
        read, trunk = self.shot.hands, self.shot.trunk
        self.palm, self.hands_seen = torch.zeros(len(self.low), 2), np.zeros((len(self.low), 2), bool)
        if read is None:
            return
        # What is read of a hand behind the back is the other hand or the belt.
        seen = ~np.isnan(read[:, :, 0, 0]) & (self.picked(self.hidden).numpy() < .5)
        # One whose wrist is not where the body's own wrist is read is the other hand.
        with np.errstate(invalid="ignore"):
            seen &= ~(np.linalg.norm(read[:, :, 0, :2]-self.seen[:, [15, 16]], axis=-1) > .25*trunk)
        for k in (0, 1):
            # A reading that jumps away from its neighbours in time is dropped.
            shape = (read[:, k, :, :2]-read[:, k, :1, :2])/trunk
            there = np.flatnonzero(seen[:, k])
            for i in there:
                near = [j for j in there if j != i and abs(j-i) <= 2]
                if near and min(np.linalg.norm(shape[i]-shape[j], axis=-1).mean() for j in near) >= .16:
                    seen[i, k] = False
            long = np.linalg.norm(read[:, k][:, PALM_LINES[0], :2]-read[:, k][:, PALM_LINES[1], :2], axis=-1)/palm_lengths(k)
            # The second longest: one finger root may be read too far out.
            self.palm[:, k] = tensor(np.where(seen[:, k], np.sort(np.nan_to_num(long), 1)[:, -2], 0.))
        self.hands_seen = seen

    def too_far(self, wrist, camera, palm):
        """What a wrist pays that is farther away than its palm allows. A palm can look smaller than it is, never larger."""
        return soft((torch.relu(away(wrist, camera)*palm/camera[0]-1.03)/.06)**2, 5.)*1.5

    def _start(self, camera):
        """A standing body that faces the right way, where the picture shows it."""
        f, pitch, _, height, distance = camera if self.rooms is None else self.rooms.values.T
        shot, t, a = self.shot, np.arange(self.n), pitch*RAD
        body = level(self.hint, pitch if self.rooms is None else pitch[:, None])
        frames = lambda v: np.interp(t, shot.at, v)  # noqa: E731
        p, root, q = np.zeros((self.n, 3)), np.zeros((self.n, 3)), np.tile(USUAL.numpy(), (self.n, 1))
        root[:, 0] = self.way[:, 0]
        lowest = np.minimum(body[:, [27, 28], 1].min(1), body[:, [31, 32], 1].min(1))
        high = np.clip(.03-lowest, .5, 1.05)
        # How far away: the metres of the hint against their pixels.
        seen = untilted(np.concatenate([self.seen, np.zeros((*self.seen.shape[:2], 5))], -1), self.roll, self.middle)[..., :2]
        depth = f/scale(unread(seen, self.stands), self.hint)
        if self.rooms is None:
            depth = blur(depth, shot.at, 4.)
            near = distance-(depth/np.median(depth)*(distance*np.cos(a)+(np.median(high)-height)*np.sin(a))-(high-height)*np.sin(a))/np.cos(a)
            near = np.clip(near-np.median(near), -.6*distance, .6*distance)
            hips = fill(seen[:, [23, 24]].mean(1), shot.at)
            p[:, 1], p[:, 2] = frames(high), frames(near)
            p[:, 0] = frames((hips[:, 0]-self.middle[0])/f*((distance-near)*np.cos(a)+(high-height)*np.sin(a)))
        else:
            for k, places in enumerate(self._places(depth, high if shot.lifted is None else np.where(np.isnan(shot.lifted), high, shot.lifted)).T):
                p[:, k] = frames(places)
        q[:, column("twist")] = np.clip((self.way[:, 1]-self.way[:, 0]).numpy(), -45, 45)
        lean = body[:, [11, 12]].mean(1)-body[:, [23, 24]].mean(1)
        ahead = np.radians(np.interp(shot.at, t, root[:, 0])-self.yaw)
        lean = frames(np.clip(np.degrees(np.arctan2(lean[:, 0]*np.sin(ahead)+lean[:, 2]*np.cos(ahead), lean[:, 1])), -15, 70))
        root[:, 1], q[:, column("lean")], q[:, column("nod")] = lean*.35, lean*.65, -lean*.4
        self.p, self.root, self.q = map(tensor, (p, root, q))

    def _places(self, depth, high):
        """The pelvis in the world at every picture of a camera that moves. Nothing says here that the person is at zero: how large the body is in the
        picture tells how far away it stands, and the path tells from where. Pictures without a person take the way between the others, in the world."""
        at, (f, a, b, *_) = self.shot.at, self.rooms.values.T
        a, b, depth = a*RAD, b*RAD, np.clip(depth, np.median(depth)/4, np.median(depth)*4)
        u, v = (self.seen[:, [23, 24]].mean(1)-self.middle).T/f
        u, v = u*np.cos(b)+v*np.sin(b), v*np.cos(b)-u*np.sin(b)
        along = np.cos(a)+v*np.sin(a)                        # Level with the floor, for a metre along the axis.
        places = lambda depth: fill(self.rooms.outside(tensor(np.stack([u*depth, high, -depth*along], 1))[:, None])[:, 0].numpy(), at)  # noqa: E731
        # The size in the picture wavers, so the way to the person is smoothed over time, but in the world: that the camera comes nearer is no error.
        raw = places(depth)
        calm = np.stack([blur(way, at, 4.) for way in raw.T], 1)
        return places(depth-((calm-raw)*self.rooms.turn[:, :, 2].numpy()).sum(1)/along)

    def go_on(self, before):
        """The pose of an earlier answer. Where facing notes turn the body far round it stands up anew, as small steps do not
        get it there, with a few frames on each side."""
        p, root, q = (np.array(getattr(before, key), float) for key in ("p", "root", "q"))
        way, spots = self.way[:, 0].numpy(), [note["frame"]-self.shot.start for note in self.shot.noted("facing")]
        anew = np.zeros(self.n, bool)
        for a, b in runs(_turned(root[:, 0]-way) > 60):
            if any(a-8 <= k < b+8 for k in spots):
                anew[max(0, a-4):b+4] = True
        if anew.any():
            for a, b in runs(~anew):                             # Whole turns, the same for all frames of a stretch that is kept.
                root[a:b, 0] += 360*np.round(np.median(way[a:b]-root[a:b, 0])/360)
            for mine, usual in ((root, self.root), (q, self.q)):
                mine[anew] = usual.numpy()[anew]
        self.p, self.root, self.q, self.anew = tensor(p), tensor(root), tensor(q), anew

    # -- one camera for the shot, or one for every moment. With one, all of this hands back what it was given.

    def own(self, points):
        """Points at the pictures, each in the room of its camera: +Z is towards it."""
        return points if self.rooms is None else self.rooms.inside(points)

    def own_frames(self, points):
        """The same for points at the frames."""
        return points if self.rooms is None else self.frame_rooms.inside(points)

    def lens(self, rows):
        """The camera for points of which each row belongs to one of these pictures."""
        return self.camera if self.rooms is None else self.camera[:, rows]

    def posed(self):
        """Place, attitude and angles at the pictures, for a pose in the room of each camera."""
        p, root, q = (self.picked(v) for v in (self.p, self.root, self.q))
        if self.rooms is not None:
            p, root = self.own(p[:, None])[:, 0], torch.cat([root[:, :1]-tensor(self.yaw)[:, None], root[:, 1:]], 1)
        return p, root, q

    def five(self):
        """The camera in five numbers. Of one that moves: how it is in the middle of the shot, and how far away the person is then."""
        if self.rooms is None:
            return self.camera
        k = self.n//2
        return torch.cat([self.frame_rooms.camera[:4, k, 0], -self.own_frames(self.p[:, None])[k, :, 2]])

    # -- the cost

    def picked(self, v):
        """A value per frame at the moments of the pictures."""
        share = self.part.reshape(-1, *[1]*(v.dim()-1))
        return v[self.low]*(1-share)+v[self.high]*share

    def insisted(self, uv, median, sure):
        """The pull of confirmed points. It never lets go."""
        return sure*(torch.sqrt(1+((uv-median)**2).sum(-1)/(.05*self.shot.trunk)**2)-1)*10

    def depth_hint(self, camera):
        y, z, a = tensor(self.hint[..., 1]), tensor(self.hint[..., 2]), camera[1].detach()*RAD
        return -y*torch.sin(a)-z*torch.cos(a)

    def terms(self, p, root, q, camera, size, limit=6., smooth=1., outline=1., hint=1., balance=1.):
        """What every wish costs. The numbers below a difference are what counts as one unit of wrong."""
        world, xyz = pose(p, root, q, size)
        marks, soles = SPOTS(world, xyz), sole(world, xyz)
        shown, e = self.own(self.picked(marks)), {}
        miss = ((project(shown, camera, self.middle)[None]-self.xy)**2).sum(-1)*self.weight**2
        e["picture"] = soft(miss, limit).sum()/len(self.xy)
        if self.sure.any():
            e["sure"] = self.insisted(project(shown, camera, self.middle), self.median, self.sure).sum()
        e["limits"] = (((torch.relu(q-HIGH)+torch.relu(LOW-q))/2)**2).sum()
        knees = q[:, [column("knee", k) for k in (0, 1)]]
        back = torch.relu(-(root[:, 1]+q[:, column("lean")])-8)/6
        # The picture hardly tells a straight leg from one bent by fifteen degrees. People stand straight.
        e["habit"] = ((((q-USUAL)/SPREAD)**2).sum()+(root[:, 1:]/18).pow(2).sum())*.06+soft((knees/9)**2, 1.6).sum()*.35+back.pow(2).sum()*.12
        bend = lambda v, unit: (torch.sqrt(1+((v[2:]-2*v[1:-1]+v[:-2])/unit)**2)-1).sum()  # noqa: E731
        ends = xyz[:, [i for arm in ARMS for i in arm[2:]]+[i for leg in LEGS for i in leg[1:3]]]
        jerk = (ends[2:]-2*ends[1:-1]+ends[:-2])/.03
        e["smooth"] = smooth*(1.3*(bend(q, 2.2+SPREAD*.06)+bend(root, torch.tensor([3., 2.2, 2.2]))+bend(p, torch.tensor([.010, .010, .012])))
                              + .8*(torch.sqrt(1+(jerk**2).sum(-1))-1).sum())
        if hint > 0:
            read = self.depth_hint(camera)
            mine = shown[:, DEEP, 2]-shown[:, [23, 24], 2].mean(1, keepdim=True)
            hips = shown[:, 23, 2]-shown[:, 24, 2]-(read[:, 23]-read[:, 24])
            e["depth"] = hint*((soft(((mine-read[:, DEEP]+read[:, [23, 24]].mean(1, keepdim=True))/.13)**2, 2.)*self.known[:, DEEP]).sum()*.5
                               + (soft((hips/.09)**2, 2.)*self.known[:, 23]).sum()*.7)
        turn = ((torch.stack([root[:, 0], root[:, 0]+q[:, column("twist")]], 1)-self.way+180) % 360-180)/20
        e["facing"] = (torch.relu(turn.abs()-.5)**2).sum()*.8
        e["through"] = ((in_legs(world, xyz)/.012)**2).sum()*.25+((in_head(world, xyz)/.012)**2).sum()*.35
        e.update(self._feet(soles, smooth))
        if outline > 0 and self.shot.distance is not None:
            e["outline"] = self._outline(xyz, camera)*outline
        if balance > 0:
            off, sure = unbalanced(xyz, soles)
            e["balance"] = (sure.detach()*soft((torch.relu(off-.03)/.05)**2, 3.)).sum()*.6*balance
        e.update(self._arms(world, xyz, camera))
        e["camera"] = (((size-self.size0)/.05)**2).sum()*3+(((camera-self.camera0)[self.loose]/self.spread[self.loose])**2).sum()*3
        return e, world, xyz

    def _feet(self, soles, smooth):
        e, high = {}, soles[..., 1]
        e["floor"] = ((torch.relu(-high)/.006)**2).sum()
        step = (soles[1:]-soles[:-1])[..., [0, 2]]
        if self.contact is not None:
            both = torch.minimum(self.contact[1:], self.contact[:-1])
            e["stand"] = (self.contact*(high/.008)**2).sum()+(both*(step**2).sum(-1)/.004**2).sum()
        low = high.min(-1).values
        if self.air.any():
            e["air"] = ((torch.relu(self.air-low)/.008)**2).sum()
        # A foot stands on some point or it is off the floor. It does not skim.
        speed = torch.sqrt((step**2).sum(-1)+1e-8)*FPS
        slowest = (speed*torch.softmax(-speed/.15, -1)).sum(-1)
        want = .035*((slowest-.35)/.8).clamp(0, 1)
        weight, limit = self.skim
        e["skim"] = soft((torch.relu(want-torch.minimum(low[1:], low[:-1]))/.008)**2, limit).sum()*.5*weight
        near = torch.sigmoid((.03-low.detach())/.006)
        e["ground"] = (soft((low.min(-1).values/.012)**2, 3.).sum()*.5+soft((torch.relu(low)/.012)**2, 2.).sum()*.12
                       + (near*soft(((high[..., 0]-high[..., 1])/.03)**2, 1.5)).sum()*.15)
        return e

    def _outline(self, xyz, camera):
        """Nothing of the body is outside of its outline."""
        u = project(self.own(self.picked(INNER(xyz))), camera, self.middle)
        raw = torch.cat([u, torch.ones_like(u[..., :1])], -1)@self.unsteady.transpose(1, 2)
        grid = torch.stack([raw[..., k]/raw[..., 2]/(self.shot.size[k]/2)-1 for k in (0, 1)], -1)
        off = torch.nn.functional.grid_sample(self.outline, grid[:, :, None].clamp(-1, 1), align_corners=False)[:, 0, :, 0]
        return soft((off*(grid.abs() < 1).all(-1)/(7.*self.scale))**2, 4.).sum()*.35

    def _arms(self, world, xyz, camera):
        e, joints = {}, [arm[k] for arm in ARMS for k in (2, 3)]
        ahead = ((xyz[:, joints]-xyz[:, None, NECK1])*world[:, None, CHEST, :, 2]).sum(-1)
        usual = (1-self.hidden)*(1-self.told[:, :2])
        # Arms work in front of the body unless the picture insists.
        e["front"] = (soft((torch.relu(torch.tensor([-.16, -.10, -.16, -.10])-ahead)/.05)**2, 4.)*usual[:, [0, 0, 1, 1]]).sum()*.5
        deep, wrist = in_trunk(world, xyz)
        e["trunk"] = ((deep/.012)**2).sum()*.7
        e["hidden"] = (self.hidden*(soft((torch.relu(wrist+.12)/.05)**2, 4.)*1.2+soft((torch.relu(-.21-wrist)/.04)**2, 3.)*.5)).sum()
        if self.told.any():
            limbs, near = [arm[1:] for arm in ARMS]+[leg[:3] for leg in LEGS], self.own_frames(xyz)
            mine = torch.stack([near[:, [limb[k] for limb in limbs], 2]-near[:, [limb[0] for limb in limbs], 2] for k in (1, 2)], -1)
            e["told"] = (self.told[..., None]*(torch.relu((mine-self.deep).abs()-.05)/.06)**2).sum()*.35
        if self.palm.any():
            e["palm"] = self.too_far(self.own(self.picked(xyz[:, [arm[3] for arm in ARMS]])), camera, self.palm).sum()
        if self.noted:
            e["hand"] = self.hand_places(world, xyz, self.back, self.belt, self.rest, self.front).sum()
        return e

    @staticmethod
    def hand_places(world, xyz, back, belt, rest, front):
        """What every hand pays that is not where a note puts it, n x 2."""
        hands = xyz[:, [arm[3] for arm in ARMS]]-xyz[:, None, HIPS]
        gap, before = on_trunk(world, xyz)
        return (back*off_back(world, xyz)*.3+belt*soft((((hands@world[:, HIPS]-BELT)/.05)**2).sum(-1), 9.)*.8
                + rest*soft(((gap-.02)/.02)**2, 16.)*.35+front*(torch.relu(.05-before)/.03)**2*.3)

    # -- the rounds

    def run(self, rounds, rate=1., camera=True, size=False, **weights):
        """Adam on everything at once. Returns the last cost."""
        base = [self.p, self.root, self.q, self.camera, self.size]
        camera = camera and self.rooms is None               # A path is given, whole.
        unit = [.02, 3., 3., torch.tensor([.015*float(self.camera0[0]), 1.5, .5, .06, .08])*self.loose if self.rooms is None else 0., .02]
        move = [torch.zeros_like(v, requires_grad=True) for v in base]
        asked = move[:3]+[move[3]]*camera+[move[4]]*size
        now = lambda: [b+v*k for b, v, k in zip(base, move, unit)]  # noqa: E731
        for _ in descent(asked, rounds, .06*rate, self.tick):
            sum(self.terms(*now(), **weights)[0].values()).backward()
        with torch.no_grad():
            self.p, self.root, self.q, self.camera, self.size = now()
            return self.cost()

    def cost(self):
        with torch.no_grad():
            return float(sum(self.terms(self.p, self.root, self.q, self.camera, self.size)[0].values()))

    def search(self, limbs=("arm", "leg"), rounds=140, hint=1.6):
        """Every picture on its own, every limb from many starts: a picture does not say whether a bent limb points to the
        camera or away. The best way through the answers becomes the next start."""
        for limb in limbs:
            for side in (0, 1):
                self._search(limb, side, rounds, hint)

    def _search(self, limb, side, rounds, hint):
        arm, starts = limb == "arm", SEARCH[limb]
        cols = [column(row[0], side) for row in (ARM if arm else LEG)]
        joints = (ARMS[side][2:] if arm else LEGS[side][1:])
        points = [number+side for number in ((11, 13, 15, 17, 19, 21) if arm else (25, 27, 29, 31))]
        deep = [j for j in points if j in DEEP]
        m, many = len(self.low), len(starts)+1
        wide = lambda v: v.repeat_interleave(many, 0)  # noqa: E731
        # Every picture stands alone here, so all of it goes on in the room of its camera.
        p, root, q = map(wide, self.posed())
        picture = wide(torch.arange(m))
        first = q[:, cols].reshape(m, many, -1).clone()
        still = pose(p, root, q, self.size)
        for k, start in enumerate(starts, 1):
            first[:, k] = torch.tensor([float(start.get(ANGLES[c][0], USUAL[c])) for c in cols])
        first = first.reshape(m*many, -1)
        xy, weight = (v[:, :, points].repeat_interleave(many, 1) for v in (self.xy, self.weight))
        sure, median = wide(self.sure[:, points]), wide(self.median[:, points])
        read = self.depth_hint(self.camera)
        read, known = wide(read[:, deep]-read[:, [23, 24]].mean(1, keepdim=True)), wide(self.known[:, deep])
        hidden, told = wide(self.picked(self.hidden)[:, side]), wide(self.picked(self.told)[:, side+2*(not arm)])
        wanted = wide(self.picked(self.deep)[:, side+2*(not arm)])

        places = [wide(self.picked(v)) for v in (self.back, self.belt, self.rest, self.front)] if arm and self.noted else None
        limb, middle = (ARMS if arm else LEGS)[side], still[1][:, [LEGS[0][0], LEGS[1][0]], 2].mean(1, keepdim=True)
        spots = Spots([row[1:3] for row in (MARKS[j] for j in points)])
        palm = wide(self.palm[:, side:side+1])
        chain, among, sign = limb[1:] if arm else limb[:3], [points.index(j) for j in deep], SIGN[side:side+1]

        def cost(x, rows):
            v = first[rows]+x*12
            local = (arm_turns if arm else leg_turns)(v[:, None]*RAD, sign)[:, 0]
            world, xyz = moved(still[0][rows], still[1][rows], limb, local, self.size)
            marks = spots(world, xyz)
            camera = self.lens(picture[rows])
            uv = project(marks, camera, self.middle)
            miss = ((uv[None]-xy[:, rows])**2).sum(-1)*weight[:, rows]**2
            e = soft(miss, 8.).sum(-1).sum(0)/len(xy)+self.insisted(uv, median[rows], sure[rows]).sum(-1)
            e = e+((torch.relu(v-HIGH[cols])+torch.relu(LOW[cols]-v))/2).pow(2).sum(-1)+(((v-USUAL[cols])/SPREAD[cols])**2).sum(-1)*.09
            far = (soft(((marks[:, among, 2]-middle[rows]-read[rows])/.13)**2, 2.5)*known[rows]).sum(-1)*.5
            e = e+far*hint*(1-told[rows])
            mine = xyz[:, chain[1:], 2]-xyz[:, chain[:1], 2]
            e = e+told[rows]*((torch.relu((mine-wanted[rows]).abs()-.05)/.06)**2).sum(-1)
            if arm:
                inside, wrist = in_trunk(world, xyz, (side,))
                ahead, unseen = ((xyz[:, joints]-xyz[:, None, NECK1])*world[:, None, CHEST, :, 2]).sum(-1), hidden[rows]
                e = (e+((inside/.012)**2).sum((1, 2))*.35+((in_head(world, xyz, (side,))/.012)**2).sum((1, 2, 3))*.35
                     + unseen*soft((torch.relu(wrist[:, 0]+.12)/.05)**2, 4.)*1.2
                     + soft((torch.relu(torch.tensor([-.16, -.10])-ahead)/.05)**2, 4.).sum(1)*.8*(1-unseen)*(1-told[rows]))
                e = e+self.too_far(xyz[:, joints[-1:]], camera, palm[rows])[:, 0]
                if places:
                    e = e+self.hand_places(world, xyz, *(v[rows] for v in places))[:, side]
            else:
                high = sole(world, xyz)[:, side, :, 1]
                e = (e+((torch.relu(-high)/.01)**2).sum(1)+soft((torch.relu(high.min(1).values)/.02)**2, 2.)*.3
                     + ((in_legs(world, xyz)/.012)**2).sum((1, 2))*.25)
            return e, v, xyz[:, joints]

        (x,), rows, kept = narrowed(cost, [torch.zeros_like(first)], m, many, rounds, .25, self.tick)
        with torch.no_grad():
            e, v, ends = cost(x, rows)
            if self.rooms is not None:                       # From picture to picture a limb moves in the world.
                ends = self.rooms.outside(ends, picture[rows])
        way = through(e.reshape(m, kept).numpy(), ends.reshape(m, kept, -1, 3).numpy(), self.shot.at, .07, (6., .15, .6))
        self.q[:, cols] = self.per_frame(v.reshape(m, kept, -1)[torch.arange(m), torch.tensor(way)].numpy())

    def per_frame(self, v):
        t = np.arange(self.n)
        return tensor(np.stack([np.interp(t, self.shot.at, v[:, c]) for c in range(v.shape[1])], 1))

    def flips(self, deep=.10):
        """Limbs that jump nearer or farther from one frame to the next while the picture hardly shows it: there the fit
        changes between the two answers a picture allows. Rows of limb, first frame after the jump, and metres."""
        rows = []
        with torch.no_grad():
            xyz = self.own_frames(pose(self.p, self.root, self.q, self.size)[1])
            camera = self.camera if self.rooms is None else self.frame_rooms.camera
            z, uv = away(xyz, camera), project(xyz, camera, self.middle)
            focal = camera[0] if self.rooms is None else camera[0][1:]
        for limb, (base, *chain) in enumerate([arm[1:] for arm in ARMS]+[leg[:3] for leg in LEGS]):
            jump = (z[:, chain]-z[:, [base]]).diff(dim=0).numpy()
            shown = ((uv[:, chain]-uv[:, [base]]).diff(dim=0).norm(dim=-1)*z[1:, chain]/focal).numpy()
            for t in np.flatnonzero(((np.abs(jump) > deep) & (np.abs(jump) > 2*shown)).any(1)):
                k = int(np.abs(jump[t]).argmax())
                rows.append(dict(limb=limb, part=k, frame=int(t)+1, depth=-float(jump[t, k]), picture=float(shown[t, k])))
        return rows

    def shows(self, limb, start, end):
        """Whether the readings show that a limb goes nearer or farther and back between two good frames: in the depth that the
        reader gives, or in a palm too large for the straight way between them."""
        t = (self.low+self.part).numpy()
        inside = np.flatnonzero((t > start+.01) & (t < end-.01))
        if not len(inside):
            return False
        around = [int(np.abs(t-frame).argmin()) for frame in (start, end)]
        base, *marks = ((11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28))[limb]
        chain = ARMS[limb][1:] if limb < 2 else LEGS[limb-2][:3]
        with torch.no_grad():
            xyz = self.own_frames(pose(self.p, self.root, self.q, self.size)[1])
            focal = lambda rows: self.camera[0] if self.rooms is None else self.camera[0][rows, 0]  # noqa: E731
            mine, read = self.picked(xyz[:, chain[1:], 2]-xyz[:, chain[:1], 2]), self.depth_hint(self.camera)
            read = read[:, marks]-read[:, [base]]
            mine, read = (v[inside]-v[around].mean(0) for v in (mine, read))
            known = self.known[inside][:, marks]*self.known[inside][:, [base]]
            end_ = int(mine.abs().mean(0).argmax())
            if float((read*known*mine.sign())[:, end_].mean()) > .35*float(mine[:, end_].abs().mean()):
                return True
            if limb > 1:
                return False
            z = self.picked(away(xyz[:, chain[2:]], self.camera if self.rooms is None else self.frame_rooms.camera))[:, 0]
            share = tensor((t[inside]-start)/(end-start))
            between = z[around[0]]*(1-share)+z[around[1]]*share
            # How much larger the palm is than it can be on that way, against what the movement asks for. Somebody with large
            # hands shows them before and after it too.
            usual = max(1., float((z[around]*self.palm[around, limb]/focal(around)).max()))
            grown = float((between*self.palm[inside, limb]/focal(inside)/usual-1).mean())
            return grown > max(.04, .5*float((between/z[inside]-1).mean()))

    def bridge(self, longest=6):
        """A limb that flips and flips back within a few frames starts again from the way between the good frames, unless the
        readings show the movement: a punch at the camera and back is one too. Every such movement is listed for the report."""
        rows = self.flips()
        with torch.no_grad():
            z = self.own_frames(pose(self.p, self.root, self.q, self.size)[1])[..., 2].numpy()
        for limb in range(4):
            mine, last = [row for row in rows if row["limb"] == limb], -1
            cols = [column(row[0], limb % 2) for row in (ARM if limb < 2 else LEG)]
            base, *chain = ARMS[limb][1:] if limb < 2 else LEGS[limb-2][:3]
            deep = z[:, chain]-z[:, [base]]
            for a, b in zip(mine, mine[1:]):
                start, end = a["frame"]-1, b["frame"]
                if start < last or end-start > longest+1 or a["depth"]*b["depth"] > 0 or self.told[start:end+1, limb].any():
                    continue
                last, way = end, (deep[start]+deep[end])/2
                far = np.abs(deep[start:end+1]-way).max(1)
                peak, kept = start+int(far.argmax()), self.shows(limb, start, end)
                self.moves = [row for row in self.moves if row["limb"] != limb or row["endFrame"] <= start or row["startFrame"] > end]
                self.moves.append(dict(limb=limb, startFrame=start+1, endFrame=end, frame=peak, kept=kept, part=int(np.abs(deep[peak]-way).argmax()),
                                       **{name: v.astype(float).round(2).tolist() for name, v in (("peak", deep[peak]), ("between", way))}))
                if not kept:
                    share = torch.linspace(0, 1, end-start+1)[:, None]
                    self.q[start:end+1, cols] = self.q[start:start+1, cols]*(1-share)+self.q[end:end+1, cols]*share
        return len(rows)

    def miss(self):
        """How far every point is from the picture, share of the trunk. NaN where nothing was read."""
        with torch.no_grad():
            world, xyz = pose(self.p, self.root, self.q, self.size)
            return np.linalg.norm(project(self.own(self.picked(SPOTS(world, xyz))), self.camera, self.middle).numpy()-unread(self.seen, self.stands), axis=-1)/self.shot.trunk

    def stand(self, high=.035, slow=.7, off=.11):
        """Which points of the soles stand, from the last fit: low and slow, at least three frames. A foot that the picture
        shows somewhere else was held too long: that stretch is given free and stays free."""
        with torch.no_grad():
            soles = sole(*pose(self.p, self.root, self.q, self.size)).numpy()
        if self.contact is not None:
            error, t = self.miss(), np.arange(self.n)
            for k in (0, 1):
                e = error[:, [27+k, 29+k, 31+k]]
                e = np.interp(t, self.shot.at, np.median(np.nan_to_num(e), 1))
                for a, b in runs(self.contact[:, k].numpy().any(1)):
                    wrong = blurred(e[a:b]) > off
                    if wrong.sum() < 3 and not wrong.all():
                        # Less than three frames in the middle are noise. At an end the foot was caught before it lands.
                        first, last = np.flatnonzero(~wrong)[[0, -1]]
                        wrong[first:last+1] = False
                    self.free[a:b, k] |= wrong
        # A foot on its way up or down is not standing either, though it stays in its place.
        speed = np.linalg.norm(np.diff(soles, axis=0), axis=-1)*FPS
        speed = blurred(np.minimum(np.concatenate([speed[:1], speed]), np.concatenate([speed, speed[-1:]])))
        # Of one foot, points that hardly move count first; the others only if they are nearly as still.
        on = (soles[..., 1] < high) & (speed < slow) & (speed <= speed.min(-1, keepdims=True)+.35)
        for k in (0, 1):
            on[self.free[:, k], k] = False
            for j in range(3):
                found = runs(on[:, k, j])
                for (_, a), (b, _) in zip(found, found[1:]):
                    if b-a <= 2 and not self.free[a:b, k].any():
                        on[a:b, k, j] = True
                for a, b in runs(on[:, k, j]):
                    if b-a < 3:
                        on[a:b, k, j] = False
        on[self.held] = True
        on[self.air.numpy() > 0] = False
        self.contact = tensor(on)


def idle(shot, camera):
    """Notes without which the fit would be asked for the same. Of two that say the same the later one counts."""
    def wishes(notes):
        bare = copy.copy(shot)
        bare.notes, bare.distance = notes, None
        fit = Fit(bare, camera, (1.,)*len(CAMERA))
        return fit.way.numpy(), [np.asarray(getattr(fit, key), float) for key in (
            "xy", "weight", "sure", "median", "reads", "changed", "hidden", "back", "belt", "rest", "front", "unseen", "deep", "told", "air", "held", "stands")]
    kept, rows = list(shot.notes), []
    way, rest = wishes(kept) if kept else (None, None)
    for note in shot.notes:
        k = next(i for i, other in enumerate(kept) if other is note)
        less = kept[:k]+kept[k+1:]
        other, others = wishes(less)
        if _turned(way-other).max() < 5 and all(np.allclose(a, b, atol=1e-4, equal_nan=True) for a, b in zip(rest, others)):
            rows.append(note)
            kept, way, rest = less, other, others
    return rows


def descent(values, rounds, rate, tick, steady=False):
    """Steps of Adam with a soft start and a soft end. The caller puts the gradients there in between."""
    way = torch.optim.Adam(values, lr=rate, betas=(.9, .95) if steady else (.9, .98))
    for k in range(rounds):
        if k % 20 == 0:
            tick()
        if not steady:
            for group in way.param_groups:
                group["lr"] = rate*min(1., k/20)*(.5*(1+math.cos(math.pi*k/rounds))*.97+.03)
        way.zero_grad()
        yield k
        way.step()


def narrowed(cost, moves, pictures, many, rounds, rate, tick, keep=14):
    """Descend from many starts per picture. After a third of the rounds only the best of each picture go on."""
    rows = torch.arange(pictures*many)
    for part, count in ((0, round(rounds*.3)), (1, rounds-round(rounds*.3))):
        if part and many > keep:
            with torch.no_grad():
                best = cost(*moves, rows)[0].reshape(pictures, many).argsort(1)[:, :keep].sort(1).values
            rows = (best+torch.arange(pictures)[:, None]*many).flatten()
            moves, many = [x.detach()[rows] for x in moves], keep
        moves = [x.detach().clone().requires_grad_() for x in moves]
        for _ in descent(moves, count, rate, tick, steady=True):
            cost(*moves, rows)[0].sum().backward()
    return [x.detach() for x in moves], rows, many


def through(cost, places, at, reach, give):
    """The cheapest way through one answer per picture. reach: metres a point moves in a frame without paying much."""
    limit, always, weight = give
    m, many = cost.shape
    total, back = cost[0].copy(), []
    for t in range(1, m):
        far = ((places[t][:, None]-places[t-1][None])**2).sum(-1)/(reach*max(at[t]-at[t-1], .5))**2
        step = total[None]+(limit*far/(limit+far)+always*far).sum(-1)*weight
        best = step.argmin(1)
        back.append(best)
        total = step[np.arange(many), best]+cost[t]
    way = [int(total.argmin())]
    for best in back[::-1]:
        way.append(int(best[way[-1]]))
    return np.array(way[::-1])


def fill(v, at):
    """Pictures without a reading take their neighbours'."""
    v = np.array(v, float)
    for column_ in v.reshape(len(v), -1).T:
        good = np.isfinite(column_)
        column_[:] = np.interp(at, at[good], column_[good]) if good.any() else 0.
    return v


def filled(hint, at, stands=None, pitch=0.):
    """The reader's metres without gaps. A joint that no picture shows gets the height it has on somebody who stands.
    stands: pictures x 33, joints of which a note says so. They hang straight down in the world, which a camera with this pitch does not see as down."""
    good = np.isfinite(hint).all(-1).any(0)
    out = fill(hint, at)
    with torch.no_grad():
        marks = SPOTS(*pose(torch.zeros(1, 3), torch.zeros(1, 3), USUAL[None])).numpy()[0]
    out[:, ~good] = out[:, [23, 24]].mean(1, keepdims=True)
    out[:, ~good, 1] -= (marks[:, 1]-marks[[23, 24], 1].mean())[~good]
    if stands is not None and stands.any():
        hang, down = np.repeat(out[:, [23, 24]].mean(1, keepdims=True), 33, 1), marks[[23, 24], 1].mean()-marks[:, 1]
        hang[..., 1] += down*np.cos(pitch*RAD)
        hang[..., 2] -= down*np.sin(pitch*RAD)
        out[stands] = hang[stands]
    return out


def stood(shot):
    """Pictures x 33: the legs that nobody filmed and that stand, as a note says. A reader makes such legs too short, and the camera and the hips came
    out too low with them. The engine never decides this by itself: who sits, squats or kneels outside the picture would be lifted by half a metre."""
    mask = np.zeros((len(shot.at), 33), bool)
    for note in shot.noted("ignore"):
        if note.get("as") == "standing":
            for limb in note["limbs"]:
                mask[np.ix_(shot.shown(note), LIMBS[limb])] = True
    return mask


def blur(v, at, width):
    share = np.exp(-.5*((at[:, None]-at[None])/width)**2)
    return (share@v)/share.sum(1)


def unread(seen, stands):
    """The places of the picture without the legs that only a note knows. Their pixels are guessed, and the metres are not those of the reader."""
    return np.where(stands[..., None], np.nan, seen) if stands.any() else seen


def scale(seen, hint):
    """Pixels per metre of every picture: the pixels of the trunk and the limbs against the reader's metres."""
    ids = np.arange(11, 29)
    xy, metres = seen[:, ids], hint[:, ids, :2]
    there = np.isfinite(xy).all(-1, keepdims=True) & np.isfinite(metres).all(-1, keepdims=True)
    middle = lambda v: np.where(there, v, 0).sum(1, keepdims=True)/np.maximum(there.sum(1, keepdims=True), 1)  # noqa: E731
    xy, metres = (np.where(there, v-middle(v), 0) for v in (xy, metres))
    k = (xy*metres).sum((1, 2))/np.maximum((metres**2).sum((1, 2)), 1e-9)
    good = np.isfinite(k) & (k > 1)
    return np.interp(np.arange(len(k)), np.flatnonzero(good), k[good]) if good.any() else np.ones(len(k))


# ---- hands ------------------------------------------------------------------------------------------------------------

# Thumb, index, middle, ring and little finger with three curls each, then how far they are spread.
OPEN = torch.tensor([.25, .2, .2]+[.22, .3, .25]*4+[.25])
LOOSE = torch.tensor([.35, .35, .35]+[.4, .45, .45]*4+[.3])
LEAST, MOST = torch.tensor([-.1, -.3, -.3]+[-.3, -.1, -.1]*4+[0.]), torch.ones(16)
FIRST, WRIST = (15, 43), ("forearmTwist", "wristBend", "wristAside", "armTwist")
_T = {name: tensor(value) for name, value in dict(out=THUMB_OUT, over=THUMB_OVER, meet=THUMB_MEET, hinge=THUMB_HINGE, thumb=THUMB_CURL,
                                                  curl=CURL, back=CURL_BACK, fan=[FAN[k] for k in ("index", "middle", "ring", "pinky")]).items()}


def finger_turns(g, side):
    """Rotations of the thumb, n x 3, and of the other fingers, n x 4 x 3. The same hand that motion_keyframe makes."""
    s = float(SIGN[side])
    mirror, base, spread = torch.tensor([1., s, s]), g[:, :1], g[:, 15]
    fan = FAN["thumb"]*(spread-2*torch.clamp(g[:, 0], max=0.))*(1-g[:, 0].clamp(0, 1))
    swing = (_T["out"]*(1-base)+_T["over"]*base+_T["meet"]*base*(1-base))*mirror
    thumb = torch.stack([expo(about("y", -s*fan*RAD))@expo(swing),
                         *(expo(_T["hinge"]*mirror*g[:, k:k+1]*_T["thumb"][k-1]*RAD) for k in (1, 2))], 1)
    curl = g[:, 3:15].reshape(-1, 4, 3)
    bent = expo(about("z", -s*RAD*curl*torch.where(curl < 0, _T["back"], _T["curl"])))
    aside = expo(about("y", -s*RAD*_T["fan"]*spread[:, None]*(1-curl[..., 0].clamp(0, 1))))
    return thumb, torch.cat([(aside@bent[:, :, 0])[:, :, None], bent[:, :, 1:]], 2)


@lru_cache(maxsize=2)
def finger_bones(side):
    sk = skeleton(77)
    rest, parents = sk.neutral_joints.float(), sk.joint_parents
    return (rest-rest[parents])[FIRST[side]:FIRST[side]+24]


def finger_points(turn, at, g, side):
    """The 21 points of one hand in the order of the hand reading: wrist, then every finger from its root to its tip."""
    bone, (thumb, others) = finger_bones(side), finger_turns(g, side)
    where, up = at+turn@bone[0], turn
    points = [at, where]
    for k in range(3):
        up = up@thumb[:, k]
        where = where+up@bone[k+1]
        points.append(where)
    ids = torch.arange(4)*5+4
    up = turn[:, None].expand(-1, 4, -1, -1)
    place = lambda up, k: (up@bone[ids+k][..., None])[..., 0]  # noqa: E731
    where = at[:, None]+place(up, 0)+place(up, 1)
    chain = [where]
    for k in range(3):
        up = up@others[:, :, k]
        where = where+place(up, k+2)
        chain.append(where)
    return torch.cat([torch.stack(points, 1), torch.stack(chain, 2).flatten(1, 2)], 1)


# Lines across the palm between points of the hand reading: wrist to the four finger roots, and from the first to the last root.
PALM_LINES = ((0, 0, 0, 0, 5), (5, 9, 13, 17, 17))


@lru_cache(maxsize=2)
def palm_lengths(side):
    points = finger_points(torch.eye(3)[None], torch.zeros(1, 3), OPEN[None], side)[0]
    return (points[list(PALM_LINES[0])]-points[list(PALM_LINES[1])]).norm(dim=-1).numpy()


class Hands:
    """Fingers and the attitude of the hands, on top of a fitted body."""

    def __init__(self, fit):
        self.fit, read = fit, fit.shot.hands
        self.seen = fit.hands_seen
        score = np.nan_to_num(read[:, :, 0, 3])
        self.read, self.right = tensor(np.nan_to_num(read)), tensor(score > .6)
        self.weight = tensor(self.seen*np.clip(np.abs(score), .3, 1))
        self.grip = OPEN.repeat(fit.n, 2, 1)

    def off(self, points, side, rows, camera):
        fit, read = self.fit, self.read[rows, side]
        e = soft(((project(points, camera, fit.middle)-read[..., :2])**2).sum(-1)/(4.2*fit.scale)**2, 4.).sum(-1)*.45
        z = away(points, camera)
        z = (z-z[:, :1])*camera[0]/z[:, :1]
        e = e+soft(((z-read[..., 2])/(.22*fit.shot.trunk))**2, 1.5).sum(-1)*.12*self.right[rows, side]
        return e*self.weight[rows, side]

    @staticmethod
    def habit(g):
        """Relaxed fingers that bend together and follow their neighbours."""
        tie, near = (g[..., 5:15:3]-.6*g[..., 4:15:3])/.18, (g[..., 6:12]-g[..., 9:15])/.3
        return ((((g-OPEN)/LOOSE)**2).sum(-1)*.10+((torch.relu(g-MOST)+torch.relu(LEAST-g))/.04).pow(2).sum(-1)
                + (tie**2).sum(-1)*.12+(near**2).sum(-1)*.10)

    def search(self, rounds=160):
        """The hands of every picture from many attitudes, then the best way through them."""
        fit = self.fit
        starts = [(a, b, c) for a in (-80, -25, 30, 80) for b in (-45, 0, 40) for c in (.05, .75)]
        m, many = len(fit.low), len(starts)+1
        wide = lambda v: v.repeat_interleave(many, 0)  # noqa: E731
        p, root, q = map(wide, fit.posed())
        picture = wide(torch.arange(m))
        for side in (0, 1):
            if not self.seen[:, side].any():
                continue
            cols = [column(name, side) for name in WRIST]
            first = q[:, cols].reshape(m, many, -1).clone()
            grip = wide(fit.picked(self.grip[:, side])).reshape(m, many, -1).clone()
            for k, (roll, bend, curl) in enumerate(starts, 1):
                first[:, k, 0], first[:, k, 1], first[:, k, 2] = roll, bend, 0
                grip[:, k, :3], grip[:, k, 3:15] = curl*.6, curl
            first, grip = first.reshape(m*many, -1), grip.reshape(m*many, -1)
            spots, hand = [15+side, 13+side], ARMS[side][3]
            xy, weight = (v[:, :, spots].repeat_interleave(many, 1) for v in (fit.xy, fit.weight))

            arm, still, sign = ARMS[side], pose(p, root, q, fit.size), SIGN[side:side+1]
            angles, inner = q[:, [column(row[0], side) for row in ARM]], [column(name, side)-column(ARM[0][0], side) for name in WRIST]

            def cost(x, y, rows):
                v, g, a = first[rows]+x*20, grip[rows]+y*.6, angles[rows].clone()                     # noqa: B023
                a[:, inner] = v                                                                       # noqa: B023
                world, xyz = moved(still[0][rows], still[1][rows], arm, arm_turns(a[:, None]*RAD, sign)[:, 0], fit.size)  # noqa: B023
                points = finger_points(world[:, hand], xyz[:, hand], g, side)                         # noqa: B023
                camera = fit.lens(picture[rows])
                u = project(xyz[:, [hand, hand-1]], camera, fit.middle)                               # noqa: B023
                e = (self.off(points, side, picture[rows], camera)+self.habit(g)                      # noqa: B023
                     + ((torch.relu(v-HIGH[cols])+torch.relu(LOW[cols]-v))/3).pow(2).sum(-1)          # noqa: B023
                     + (((v-USUAL[cols])/SPREAD[cols])**2).sum(-1)*.15                                # noqa: B023
                     + soft(((u[None]-xy[:, rows])**2).sum(-1)*weight[:, rows]**2, 6.).sum(-1).sum(0)/len(xy))  # noqa: B023
                return e, v, g, points

            (x, y), rows, kept = narrowed(cost, [torch.zeros_like(first), torch.zeros_like(grip)], m, many, rounds, .12, fit.tick)
            with torch.no_grad():
                e, v, g, points = cost(x, y, rows)
                if fit.rooms is not None:
                    points = fit.rooms.outside(points, picture[rows])
            shape = (points-points[:, :1])[:, [4, 5, 8, 12, 17, 20]].reshape(m, kept, -1, 3).numpy()
            way = torch.tensor(through(e.reshape(m, kept).numpy(), shape, fit.shot.at, .045, (5., .1, .35)))
            pick = torch.arange(m)
            fit.q[:, cols] = fit.per_frame(v.reshape(m, kept, -1)[pick, way].numpy())
            self.grip[:, side] = fit.per_frame(g.reshape(m, kept, -1)[pick, way].numpy())

    def run(self, rounds, rate=1.):
        """Arms and fingers together, the rest of the body stays."""
        fit, size = self.fit, len(ARM)
        cols = [column(ARM[0][0], k)+c for k in (0, 1) for c in range(size)]
        kept, fit.weight = fit.weight, fit.weight.clone()
        for k in (0, 1):
            # Where the fingers are seen, the three rough points of the body reading count less.
            fit.weight[:, :, [17+k, 19+k, 21+k]] *= torch.where(self.weight[:, k] > 0, .15, .8)[None, :, None]
        x, y = torch.zeros(fit.n, len(cols), requires_grad=True), torch.zeros_like(self.grip, requires_grad=True)
        rows = torch.arange(len(fit.low))

        def now():
            q = fit.q.clone()
            q[:, cols] = q[:, cols]+x*3
            return q, self.grip+y*.25

        for _ in descent([x, y], rounds, .06*rate, fit.tick):
            q, g = now()
            e, world, xyz = fit.terms(fit.p, fit.root, q, fit.camera, fit.size)
            bend = (g[2:]-2*g[1:-1]+g[:-2])/.09
            total = (sum(e.values())+self.habit(g).sum()+(torch.sqrt(1+bend**2)-1).sum()*.5
                     + (((g[1:]-g[:-1])/.12)**2).sum()*.02)
            for k in (0, 1):
                hand = ARMS[k][3]
                points = finger_points(fit.picked(world[:, hand]), fit.picked(xyz[:, hand]), fit.picked(g[:, k]), k)
                total = total+self.off(fit.own(points), k, rows, fit.camera).sum()
            total.backward()
        with torch.no_grad():
            q, g = now()
            fit.q, self.grip, fit.weight = q, torch.minimum(torch.maximum(g, LEAST), MOST), kept


# ---- one shot from start to end ----------------------------------------------------------------------------------------

def faults(fit):
    """Centimetres that feet slide, and the deepest crossing of two limbs or of an arm and the trunk."""
    with torch.no_grad():
        world, xyz = pose(fit.p, fit.root, fit.q, fit.size)
        slid = sum(row["metres"] for k in (0, 1) for row in slides(sole(world, xyz).numpy()[:, k]))
        deep = max(float(in_legs(world, xyz).max()), float(in_trunk(world, xyz)[0].max()), float(in_head(world, xyz).max()))
    return 100*slid, 100*deep


def slides(soles, low=.012, fast=.25):
    """Stretches in which a foot is down and no point of it stands. soles: frames x points x 3."""
    speed = np.linalg.norm(np.diff(soles[..., [0, 2]], axis=0), axis=-1)*FPS
    down = (soles[:-1, :, 1] < low) & (soles[1:, :, 1] < low)
    still = np.where(down, speed, np.inf).min(1)
    still[~np.isfinite(still)] = 0
    return [dict(startFrame=a, endFrame=b+1, metres=float(still[a:b].sum()/FPS), peakMetresPerSecond=float(still[a:b].max()))
            for a, b in runs(still > fast)]


def rank(fit):
    """What a start is worth: its cost, with slides and crossings a viewer would see."""
    slid, deep = faults(fit)
    return fit.cost()+4.*slid+25.*max(0., deep-1.5)


def doubts(fit, other, apart=.15):
    """Limbs that another start put nearer or farther at about the same cost: the picture alone does not settle them."""
    rows, chains = [], [arm[1:] for arm in ARMS]+[leg[:3] for leg in LEGS]
    with torch.no_grad():
        a, b = (f.own_frames(pose(f.p, f.root, f.q, f.size)[1])[..., 2] for f in (fit, other))
    for limb, chain in enumerate(chains):
        mine, theirs = ((z[:, chain[1:]]-z[:, chain[:1]]).numpy() for z in (a, b))
        for start, end in runs((np.abs(mine-theirs).max(1) > apart) & (fit.told[:, limb] == 0).numpy()):
            if end-start >= min(3, fit.n):
                rows.append(dict(limb=limb, startFrame=int(start), endFrame=int(end), here=mine[start:end].mean(0).astype(float).round(2).tolist(),
                                 there=theirs[start:end].mean(0).astype(float).round(2).tolist()))
    return rows


CAMERA = ("focalPixels", "pitch", "roll", "height", "distance")


def camera_start(shot, known, higher=0.):
    """Camera values to start from, and how far each may go. What somebody gave does not move: two people who are copied one by
    one fit together only in the same camera. The rest follows from the pictures and the reader's idea of upright: people stand
    straight on average. It sees a tilted camera as less tilted than it is."""
    if shot.path is not None:
        return tuple(Rooms(shot.path, [shot.count//2], shot.size).values[0].tolist()), (0.,)*len(CAMERA)
    middle, long = np.array(shot.size)/2, max(shot.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        read = untilted(np.nanmedian(shot.points, 0), shot.roll or 0., middle)
    stands = stood(shot)
    seen, hint = read[..., :2], filled(read[..., 4:7], shot.at, stands)
    # Where only a note knows the legs, the trunk alone tells what is upright.
    line = hint[:, [11, 12]].mean(1)-np.where(stands[:, [27, 28]].any(1)[:, None], hint[:, [23, 24]].mean(1), hint[:, [27, 28]].mean(1))
    upright = float(np.median(np.degrees(np.arctan2(line[:, 2], -line[:, 1]))))
    focal, roll = known.get("focalPixels", .85*long), known.get("roll", shot.roll or 0.)
    pitch = known.get("pitch", float(np.clip(upright+higher, -45, 50)))
    if stands.any():
        hint = filled(read[..., 4:7], shot.at, stands, pitch)
    body = level(hint, pitch)
    high = float(np.median(np.clip(.03-np.minimum(body[:, 27:29, 1].min(1), body[:, 31:33, 1].min(1)), .5, 1.05)))
    depth = float(np.median(focal/scale(unread(seen, stands), hint)))
    down = -(float(np.nanmedian(seen[:, [23, 24], 1]))-middle[1])/focal*depth
    a = math.radians(pitch)
    distance = known.get("distance", max(.5, depth*math.cos(a)-down*math.sin(a)))
    height = known.get("height", high-(down*math.cos(a)+depth*math.sin(a)))
    usual = .08*focal, 5., 1.5, .5, .35*distance
    return (focal, pitch, roll, height, distance), tuple(0. if key in known else far for key, far in zip(CAMERA, usual))


class Answer:
    """One fitted shot in plain arrays: what a take is made of, and what a later fit goes on from."""

    KEYS = ("p", "root", "q", "camera", "proportions", "contact", "grip")

    def __init__(self, start, end, facts=None, path=None, **values):
        self.start, self.end, self.facts, self.path = start, end, facts or {}, path
        self.camera_job = None
        for key in self.KEYS:
            setattr(self, key, np.asarray(values[key], np.float32))


def solve(shot, known, *, starts=2, effort=1., before=None, proportions=None, say=lambda text: None, tick=lambda: None):
    """Fit one shot. known: camera values somebody is sure of. before: an earlier answer to go on from."""
    shot = copy.copy(shot)
    shot.roll = known.get("roll", shot.roll)
    times = lambda rounds: max(20, round(rounds*effort))  # noqa: E731
    # Without given proportions every fit finds them. An earlier answer stands in the standard body, so it starts from there too.
    size = [proportions.get(k, 1.) for k in PROPORTIONS] if proportions else None
    plans = (["earlier answer"] if before else [])+["usual pose", "limbs first", "another camera"]
    rows = []
    for number, name in enumerate(plans[:starts], 1):
        say(f"start {number} of {min(starts, len(plans))}, {name}")
        camera, spread = camera_start(shot, known, {"limbs first": 10., "another camera": -8.}.get(name, 0.))
        if name == "earlier answer":
            camera = [known.get(key, float(v)) for key, v in zip(CAMERA, before.camera)]
        fit = Fit(shot, camera, spread, size, tick)
        if name == "earlier answer":
            fit.go_on(before)
            fit.stand()
            fit.run(times(300), rate=.8, size=size is None)
            fit.search(rounds=times(140))
            rates = (.8, .6, .5, .4)
        else:
            rates = (1., .8, .7, .6, .5)
            if name == "limbs first":
                fit.run(times(120), smooth=.3, limit=20., outline=0, balance=0)
                fit.search(rounds=times(140))
            fit.run(times(300), smooth=.3, limit=20., outline=0, balance=0)
            fit.run(times(400), smooth=.6, limit=8., balance=.3)
            fit.search(rounds=times(140))
            fit.run(times(400), smooth=.8, limit=8., balance=.6, size=size is None)
            fit.search(rounds=times(140))
            fit.run(times(400), size=size is None)
        for rate in rates:
            fit.stand()
            fit.run(times(350), rate=rate)
        slid, deep = faults(fit)
        rows.append((rank(fit), fit, dict(start=name, cost=round(fit.cost(), 1), slidesCm=round(slid, 1), deepestCrossingCm=round(deep, 1))))
    order = sorted(range(len(rows)), key=lambda k: rows[k][0])
    best, fit = order[0], rows[order[0]][1]
    open_ = doubts(fit, rows[order[1]][1]) if len(rows) > 1 and rows[order[1]][0] < 1.25*rows[best][0] else []
    say("last rounds")
    fit.skim = 3., 80.                                       # A foot that moves is lifted clear of the floor.
    for rate in (.7, .5, .4, .3):
        fit.stand()
        if rate > .3:
            fit.bridge()
        fit.run(times(350), rate=rate)
    measured = fit.size.numpy().copy()
    # The standard body takes the pose over. The same rules for the feet hold, or the slides come back. With legs of another
    # length it finds its own distance from the camera.
    fit.size = fit.size0 = torch.ones(len(PROPORTIONS))
    fit.run(times(500))
    grip = np.zeros((0, 2, 16))
    hands = Hands(fit) if shot.hands is not None else None
    if hands and hands.seen.any():
        say("hands and fingers")
        hands.search(times(160))
        hands.run(times(450))
        hands.run(times(250), .5)
        grip = hands.grip.numpy()
    facts = dict(starts=[dict(row, chosen=k == best) for k, (_, _, row) in enumerate(rows)], doubts=open_, moves=fit.moves)
    return fit, Answer(shot.start, shot.end, facts, shot.path, p=fit.p, root=fit.root, q=fit.q, camera=fit.five(), proportions=measured,
                       contact=fit.contact, grip=grip)
