"""The whole skin of the reference body: where it is in a pose, which body part each spot belongs to. For checks and pictures."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from motion_surface import Patch, thinned

# Body part of a report and of a request, by the joint that carries the skin.
_OWNERS = dict(Hips="torso", Spine1="torso", Spine2="torso", Chest="torso", Neck1="torso", Neck2="head", Head="head", HeadEnd="head", Jaw="head",
               LeftEye="head", RightEye="head", Shoulder="torso", Arm="arm", ForeArm="arm", Hand="hand", Leg="leg", Shin="leg", Foot="foot", ToeBase="foot", ToeEnd="foot")
_SPOTS = dict(Hips="pelvis", Spine1="belly", Spine2="chest", Chest="chest", Neck1="neck", Neck2="neck", Shoulder="shoulder", Arm="upper arm", ForeArm="forearm",
              Hand="hand", Leg="thigh", Shin="shin", Foot="foot", ToeBase="toes", ToeEnd="toes")
PARTS = ("torso", "head", *(f"{side}-{limb}" for limb in ("arm", "hand", "leg", "foot") for side in ("left", "right")))
_FINE = dict(hand=.012, foot=.018, head=.022, arm=.022, leg=.024, torso=.03)     # metres between the spots that a check looks at


def part_of(joint):
    """Report part of a joint: torso, head, left-arm, left-hand, left-leg, left-foot and the same on the right."""
    side = next((s for s in ("Left", "Right") if joint.startswith(s)), "")
    rest = joint[len(side):]
    if side and rest.startswith("Hand"):
        rest = "Hand"
    kind = _OWNERS.get(joint) or _OWNERS[rest]
    return kind if kind in ("torso", "head") else f"{side.lower()}-{kind}"


def spot_of(joint):
    """The place in words: left shin, left fingers, chest."""
    side = next((s for s in ("Left", "Right") if joint.startswith(s)), "")
    rest = joint[len(side):]
    if side and rest.startswith("Hand") and rest != "Hand":
        return f"{side.lower()} fingers"
    name = _SPOTS.get(joint) or _SPOTS.get(rest, "head")
    return f"{side.lower()} {name}" if side and name != "head" else name


@lru_cache(maxsize=1)
def body():
    """Bind points, triangles, the four strongest joints of every point with their shares, and the joint that owns it."""
    import kimodo
    from compose import skeleton
    data = np.load(Path(kimodo.__file__).parent/"assets/skeletons/somaskel77/skin_standard.npz")
    names = data["rig_joint_names"].tolist()
    if names != list(skeleton(77).bone_order_names):
        raise ValueError("The skin does not belong to this skeleton")
    points, faces = data["bind_vertices"].astype(float), data["faces"].astype(int)
    joints, weights, bind = data["lbs_indices"], data["lbs_weights"], data["bind_rig_transform"].astype(float)
    normals = np.zeros_like(points)
    a, b, c = (points[faces[:, k]] for k in range(3))
    for k in range(3):
        np.add.at(normals, faces[:, k], np.cross(b-a, c-a))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    owner = joints[np.arange(len(points)), weights.argmax(axis=1)]
    return dict(names=names, points=points, faces=faces, joints=joints, weights=weights, bind=bind, normals=normals, owner=owner,
                part=np.array([PARTS.index(part_of(names[j])) for j in range(len(names))])[owner])


@lru_cache(maxsize=1)
def whole():
    data = body()
    return Patch(np.arange(len(data["points"])), *(data[key] for key in ("points", "normals", "joints", "weights", "bind")))


@lru_cache(maxsize=1)
def patches():
    """A few hundred spots of every part, and the joint that owns each of them."""
    data, rows = body(), {}
    for k, part in enumerate(PARTS):
        ids = thinned(np.flatnonzero(data["part"] == k), data["points"], _FINE[part.split("-")[-1]])
        rows[part] = Patch(ids, *(data[key] for key in ("points", "normals", "joints", "weights", "bind"))), data["owner"][ids]
    return rows


def vertices(turned, xyz, size=1.):
    """Every point of the skin in these frames, (frames, 18056, 3), in the metres of xyz. size is how big the body in xyz is."""
    patch = whole()
    return _at(patch, turned, xyz, size)


def _at(patch, turned, xyz, size=1.):
    turned, xyz = np.asarray(turned, float), np.asarray(xyz, float)
    return patch.points_at(turned, xyz/size)*size


def spots(part, turned, xyz, size=1.):
    """The checked spots of one part, (frames, spots, 3)."""
    return _at(patches()[part][0], turned, xyz, size)


@lru_cache(maxsize=None)
def _every(part):
    data = body()
    return Patch(np.flatnonzero(data["part"] == PARTS.index(part)), *(data[key] for key in ("points", "normals", "joints", "weights", "bind")))


@lru_cache(maxsize=None)
def owners(part):
    """The joint that carries each point of all_of."""
    data = body()
    return data["owner"][data["part"] == PARTS.index(part)]


def all_of(part, turned, xyz, size=1.):
    """Every point of the skin of one part, (frames, points, 3)."""
    return _at(_every(part), turned, xyz, size)


def can(sk, tracks):
    """Is this the skeleton that the skin belongs to, with its rotations known?"""
    return getattr(sk, "name", "") == "somaskel77" and "global_rot_mats" in tracks
