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


def fits(sk):
    """Whether this skeleton has the feet that these numbers are for."""
    return sk.name in ("somaskel30", "somaskel77")


class Legs:
    """Both legs of a motion with their world rotations and places. r: frames x joints x 3 x 3, p: frames x 3."""

    def __init__(self, r, p, sk):
        names, rest = sk.bone_order_names, sk.neutral_joints.numpy().astype(float)
        self.ids = [[names.index(side+part) for part in ("Leg", "Shin", "Foot", "ToeBase")] for side in SIDES]
        self.hips, self.root = np.asarray(r[:, 0], float), np.asarray(p, float)
        self.turns, self.places, self.bones = [], [], []
        for chain in self.ids:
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
            self.places.append(places)
            self.bones.append(bones)

    def ankle(self, side):
        return self.places[side][2]

    def toe(self, side):
        return self.places[side][3]


def _step(track):
    """Metres over the ground from every frame to the next."""
    return np.linalg.norm(np.diff(track[:, [0, 2]], axis=0), axis=1)


def sliding(legs):
    """(toe, whole foot): metres that both feet go over the ground while they are on it, added up."""
    toes = whole = 0.
    for side in (0, 1):
        toe, ankle = legs.toe(side), legs.ankle(side)
        way, back = _step(toe), _step(ankle)
        low = (toe[1:, 1] < LOW["toe"]) & (toe[:-1, 1] < LOW["toe"])
        toes += way[low & (ankle[1:, 1] < LOW["ankle"]) & (way*FPS < PACE)].sum()
        flat = (ankle[1:, 1] < FLAT) & (toe[1:, 1] < LOW["toe"]) & (back*FPS < PACE)
        whole += np.minimum(way, back)[flat].sum()
    return float(toes), float(whole)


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
                 _past(-vector(side+"Foot")[:, 0], "ankle")]
        told += [f"{side.lower()} {name}" for name in ("elbow", "knee", "hip", "ankle")]
    for name, chain in (("spine", ("Spine1", "Spine2", "Chest")), ("neck", ("Neck1", "Neck2", "Head"))):
        turn = vector(*chain)
        rows.append(_past(turn[:, 0], name)+_past(turn[:, 1], name+" turned")+_past(turn[:, 2], name+" sideways"))
        told.append(name)
    return np.stack(rows, axis=1), told


def measure(r, p, sk, *, legs=None):
    """What a receipt says about the feet and the joints of a motion. None for a skeleton without these numbers."""
    if not fits(sk):
        return None
    toes, whole = sliding(legs or Legs(r, p, sk))
    past, names = beyond(r, sk)
    frame, joint = np.unravel_index(past.argmax(), past.shape)
    worst = float(past[frame, joint])
    return dict(slideMetres=toes, wholeFootMetres=whole, beyondDegrees=worst,
                **(dict(beyondJoint=names[joint], beyondFrame=int(frame)) if worst > 0 else {}))
