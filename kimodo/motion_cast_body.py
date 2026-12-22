"""Places on a body that somebody else can reach for, look at, strike or carry: where each of them is in every frame.

A place is a frame with an origin and axes. The axes are those of a body that stands with its arms stretched out to the
sides, so x is its left, y is up and z is ahead, and they turn with the bone. Metres of the scene.
"""
from functools import lru_cache

import numpy as np

from motion_keys_solve import EYES, SIDES, apply, inv, points

# On the skin: the joint that it turns with, a point inside the body beside that joint, and the way out to the skin.
SPOTS = {
    "forehead": ("Head", (0., .115, .05), (0., .1, 1.)), "chin": ("Head", (0., .0, .04), (0., -.25, 1.)),
    "left-cheek": ("Head", (.0, .03, .055), (1., 0., .55)), "right-cheek": ("Head", (0., .03, .055), (-1., 0., .55)),
    "left-jaw": ("Head", (0., .0, .045), (1., -.1, .45)), "right-jaw": ("Head", (0., .0, .045), (-1., -.1, .45)),
    "back-of-head": ("Head", (0., .09, 0.), (0., 0., -1.)), "neck": ("Neck2", (0., -.02, 0.), (0., 0., -1.)),
    "breastbone": ("Chest", (0., .09, 0.), (0., 0., 1.)), "left-chest": ("Chest", (.085, .09, 0.), (.1, 0., 1.)), "right-chest": ("Chest", (-.085, .09, 0.), (-.1, 0., 1.)),
    "left-waist": ("Spine1", (0., .02, 0.), (1., 0., .1)), "right-waist": ("Spine1", (0., .02, 0.), (-1., 0., .1)), "belly": ("Spine1", (0., .03, 0.), (0., 0., 1.)),
    "left-ribs": ("Spine2", (0., .06, .02), (1., 0., .35)), "right-ribs": ("Spine2", (0., .06, .02), (-1., 0., .35)),
    "upper-back": ("Chest", (0., .10, 0.), (0., 0., -1.)), "lower-back": ("Spine1", (0., .0, 0.), (0., 0., -1.)),
    "left-shoulder": ("LeftShoulder", (.125, -.01, -.05), (.15, 1., 0.)), "right-shoulder": ("RightShoulder", (-.125, -.01, -.05), (-.15, 1., 0.))}
# Around a bone: from this joint to that one, how far along, and the joint that it turns with.
LIMBS = {"upper-arm": ("Arm", "ForeArm", .5, "Arm"), "elbow": ("ForeArm", "Hand", .0, "ForeArm"), "forearm": ("ForeArm", "Hand", .55, "ForeArm"),
         "wrist": ("ForeArm", "Hand", .93, "ForeArm"), "thigh": ("Leg", "Shin", .5, "Leg"), "knee": ("Shin", "Foot", 0., "Shin"),
         "shin": ("Shin", "Foot", .5, "Shin")}
# What of a hand or foot touches: the place in the axes of the joint, for the left side. Measured on the skin with closed fingers.
TIPS = dict(palm=(.085, -.02, 0.), knuckles=(.108, -.02, .012), fingertips=(.185, -.012, .0), sole=(0., -.071, .04), instep=(0., -.02, .075),
            heel=(0., -.05, -.055), toes=(0., -.055, .19))
CORE = {"head": "Head", "chest": "Chest", "pelvis": "Hips"}


@lru_cache(maxsize=1)
def names():
    from compose import skeleton
    return list(skeleton(77).bone_order_names)


@lru_cache(maxsize=1)
def rest():
    from compose import skeleton
    return skeleton(77).neutral_joints.numpy().astype(float)


@lru_cache(maxsize=1)
def mesh():
    """The skin of the reference body: every point with its four strongest joints, the triangles, the joint that owns each point."""
    from pathlib import Path
    import kimodo
    from motion_surface import Patch
    data = np.load(Path(kimodo.__file__).parent/"assets/skeletons/somaskel77/skin_standard.npz")
    if data["rig_joint_names"].tolist() != names():
        raise ValueError("The skin does not belong to this skeleton")
    corners, faces = data["bind_vertices"].astype(float), data["faces"].astype(int)
    a, b, c = (corners[faces[:, k]] for k in range(3))
    normals = np.zeros_like(corners)
    for k in range(3):
        np.add.at(normals, faces[:, k], np.cross(b-a, c-a))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    joints, weights, bind = data["lbs_indices"], data["lbs_weights"], data["bind_rig_transform"].astype(float)
    owner = joints[np.arange(len(corners)), weights.argmax(axis=1)]
    patch = lambda ids: Patch(np.asarray(ids), corners, normals, joints, weights, bind)  # noqa: E731
    return dict(patch=patch, faces=faces, owner=owner, count=len(corners))


@lru_cache(maxsize=1)
def stretched():
    """The skin of a body that stands with its arms out, where the places are looked up."""
    whole = mesh()["patch"](np.arange(mesh()["count"]))
    return whole.points_at(np.tile(np.eye(3), (1, 77, 1, 1)), rest()[None])[0]


@lru_cache(maxsize=256)
def spot(name, offset=(0., 0., 0.)):
    """The skin points that make up one place, or the skin beside it: offset is metres along the left, up and front of the body."""
    joint, inside, way = SPOTS[name]
    start, way = rest()[names().index(joint)]+inside+np.array(offset), np.array(way)/np.linalg.norm(way)
    away = stretched()-start
    along = away @ way
    wide = np.linalg.norm(away-along[:, None]*way, axis=1)
    limb = "LeftArm" if joint == "LeftShoulder" else "RightArm" if joint == "RightShoulder" else None
    mine = np.array([names()[j] for j in mesh()["owner"]])
    near = (wide < .022) & (along > 0) & ~np.isin(mine, [n for n in names() if n.endswith(("ForeArm", "Hand"))])
    if limb is None:
        near &= ~np.isin(mine, ["LeftArm", "RightArm"])
    if not near.any():
        raise ValueError(f"offset {list(offset)} leads off the body at {name}. Take a smaller one.")
    top = along[near].max()
    return mesh()["patch"](np.flatnonzero(near & (along > top-.02)))


@lru_cache(maxsize=256)
def ring(side, limb, offset=(0., 0., 0.)):
    """Skin all around one place of an arm or a leg. Of an offset only what goes along the bone counts."""
    first, second, share, joint = LIMBS[limb]
    a, b = (rest()[names().index(side.capitalize()+name)] for name in (first, second))
    way = (b-a)/np.linalg.norm(b-a)
    at = a+(b-a)*share+way*(np.array(offset) @ way)
    away = stretched()-at
    along = away @ way
    wide = np.linalg.norm(away-along[:, None]*way, axis=1)
    return mesh()["patch"](np.flatnonzero((np.abs(along) < .02) & (wide < .13)))


def _split(name):
    side, _, limb = name.partition("-")
    return (side, limb) if side in SIDES else (None, name)


def frame(tracks, name, size=1.):
    """Rotation and origin of a place in every frame. tracks are those of the reference body, the answer is in metres of the scene."""
    turned, xyz = tracks["global_rot_mats"], tracks["posed_joints"]
    side, limb = _split(name)
    if name == "shoulders":
        # Where both arms hang from, as if they had no part in it: what is carried on straight arms follows this point.
        j, both = names().index("Chest"), (rest()[names().index("LeftArm")]+rest()[names().index("RightArm")])/2
        return turned[:, j], (xyz[:, j]+apply(turned[:, j], both-rest()[j]))*size
    if name in CORE:
        j = names().index(CORE[name])
        return turned[:, j], (xyz[:, j]+(apply(turned[:, j], EYES) if name == "head" else 0.))*size
    if name in SPOTS:
        return turned[:, names().index(SPOTS[name][0])], spot(name).points_at(turned, xyz).mean(axis=1)*size
    if limb == "hand":
        return turned[:, SIDES[side]["arm"][3]], points(tracks, None, name)*size
    if limb == "foot":
        return turned[:, SIDES[side]["leg"][2]], points(tracks, None, name)*size
    first, second, share, joint = LIMBS[limb]
    a, b, j = (names().index(side.capitalize()+part) for part in (first, second, joint))
    return turned[:, j], (xyz[:, a]+(xyz[:, b]-xyz[:, a])*share)*size


def skin(tracks, name, size=1., toward=None, at=0, offset=(0., 0., 0.)):
    """The point of the skin where a hand meets this place and the way out of the body there, in every frame.

    toward is where the hand comes from in frame `at`. It decides on which side of an arm or a leg that is.
    """
    turned, xyz = tracks["global_rot_mats"], tracks["posed_joints"]
    side, limb = _split(name)
    if name in ("head", "chest", "pelvis"):
        name = dict(head="forehead", chest="breastbone", pelvis="belly")[name]
        side = None
    offset = tuple(round(v/size, 4) for v in offset)
    if name in SPOTS:
        patch, share = spot(name, offset), None
    elif limb == "hand":
        j = SIDES[side]["arm"][3]
        return points(tracks, None, name)*size+apply(turned[:, j], offset)*size, -turned[:, j, :, 1]
    elif limb == "foot":
        j = SIDES[side]["leg"][2]
        return (xyz[:, j]+apply(turned[:, j], np.array(TIPS["instep"])+offset))*size, turned[:, j, :, 1]
    else:
        patch = ring(side, limb, offset)
        _, axis = frame(tracks, name, size)
        way = np.asarray(toward, float)-axis[at] if toward is not None else np.array([0., 0., 1.])
        first, second = (xyz[at, names().index(side.capitalize()+part)] for part in LIMBS[limb][:2])
        line = (second-first)/np.linalg.norm(second-first)
        way = way-line*(way @ line)
        way = way/max(np.linalg.norm(way), 1e-9)
        out = patch.points_at(turned[[at]], xyz[[at]])[0]*size-axis[at]
        out = out-(out @ line)[:, None]*line
        share = np.exp((out @ way/np.maximum(np.linalg.norm(out, axis=1), 1e-9)-1.)/.01)
        share = share/share.sum()
    spots, ways = patch.points_at(turned, xyz)*size, patch.normals_at(turned)
    if share is None:
        share = np.full(patch.count, 1/patch.count)
    way = np.einsum("m,nmi->ni", share, ways)
    return np.einsum("m,nmi->ni", share, spots), way/np.linalg.norm(way, axis=1, keepdims=True)


def tip(side, what):
    """What of a hand or foot touches, from its joint and in its axes."""
    return np.array(TIPS[what])*[SIDES[side]["sign"], 1., 1.]


def shoulder(tracks, side, size=1.):
    """Where an arm hangs from while it does nothing. A shoulder that goes along with a long reach would answer to its own hand."""
    j = names().index("Chest")
    return (tracks["posed_joints"][:, j]+apply(tracks["global_rot_mats"][:, j], rest()[SIDES[side]["arm"][1]]-rest()[j]))*size


def relative(place, turned, at):
    """A frame as another one sees it."""
    return inv(place[0]) @ turned, apply(inv(place[0]), at-place[1])
