"""Where the actor actually reached, measured from an explicit body reference.

The initial pelvis and a turning pelvis are different frames of reference.
Horizontal directions use only yaw. A direction is not evidence of contact,
weight support or an unobstructed path to the point.
"""
import math

import numpy as np


REFERENCES = {"start": "Hips", "pelvis": "Hips", "chest": "Chest", "head": "Head"}
BEARING = {"front": 0., "left": 90., "right": -90., "behind": 180.}


def _points(stage, row, span):
    if "object" in row:
        track = stage.moving.get(row["object"])
        return None if track is None else track[1][span]
    name = row["joint"]
    if name.endswith("-hand"):
        if getattr(stage.sk, "name", "") != "somaskel77":
            return None
        return stage.palms[name.split("-")[0]][0][span]
    part = {"pelvis": "Hips", "head": "Head", "chest": "Chest"}.get(name)
    if part is None:
        side, key = name.split("-")
        part = side.title()+{"elbow": "ForeArm", "knee": "Shin", "ankle": "Foot"}[key]
    return stage.joint(part)[span] if part in stage.names else None


def _hint(direction, gap, left, forward, lo, hi):
    """Nearest heading change with the point and the reference origin fixed, not an IK command."""
    dist = math.hypot(left, forward)
    if direction not in BEARING or dist < 1.e-6:
        return {}
    edge = lo if gap < lo else hi
    if edge > dist+1.e-9:
        return {}
    angle = math.degrees(math.atan2(left, forward))
    delta = (angle-BEARING[direction]+180.) % 360.-180.
    limit = math.degrees(math.acos(np.clip(edge/dist, -1., 1.)))
    change = abs(delta)-limit
    if abs(abs(delta)-180.) < 1.e-5 or abs(delta) < 1.e-5:
        return dict(eitherYawDegrees=round(abs(change), 3))
    return dict(yawChangeDegrees=round(change if delta > 0. else -change, 3))


def measure(stage, row):
    a, b = row["startFrame"], row["endFrame"]
    key, direction = row["space"], row["direction"]
    name = REFERENCES[key]
    at = _points(stage, row, slice(a, b))
    if at is None or len(at) != b-a or name not in stage.names:
        return dict(row, passed=None, measuredFrames=0, frame=a, why="Missing body reference, palm or object track.")
    ref = slice(0, 1) if key == "start" else slice(a, b)
    offset = np.asarray(at, float)-stage.joint(name)[ref]
    front = stage.turn(name)[ref, :, 2]
    flat = np.hypot(front[:, 0], front[:, 2])
    known = np.isfinite(offset).all(axis=1)
    if direction == "distance":
        values = np.linalg.norm(offset, axis=1)
    elif direction in ("above", "below"):
        values = offset[:, 1]*(1 if direction == "above" else -1)
    else:
        known &= np.isfinite(flat) & (flat >= .1)
        x, z = (front[:, k]/np.maximum(flat, .1) for k in (0, 2))
        left = offset[:, 0]*z-offset[:, 2]*x
        forward = offset[:, 0]*x+offset[:, 2]*z
        values = {"left": left, "right": -left, "front": forward, "behind": -forward}[direction]
    known &= np.isfinite(values)
    lo, hi = row.get("minMetres", 0.), row.get("maxMetres", math.inf)
    error = np.maximum(lo-values, values-hi)
    failed = known & (error > 1.e-6)
    result = dict(row, measuredFrames=int(known.sum()), withinFrames=int((known & ~failed).sum()))
    if known.any():
        result.update(lowMetres=round(float(values[known].min()), 6), highMetres=round(float(values[known].max()), 6))
    if failed.any():
        i = int(np.argmax(np.where(failed, error, -np.inf)))
        hint = _hint(direction, values[i], left[i], forward[i], lo, hi) if direction in BEARING and key != "start" else {}
        fix = ("Yaw is a geometric option at this frame only, with both points held fixed. Recheck reach, feet and clearance."
               if hint else "Check the vertical separation or distance at this frame." if direction not in BEARING else
               "Check the point and reference at this frame. Turning the body leaves the start axes fixed.")
        return dict(result, passed=False, frame=a+i, signedMetres=round(float(values[i]), 6),
                    errorMetres=round(float(error[i]), 6), **hint, fix=fix,
                    why=f"Point outside the {direction} interval relative to {key}.")
    if not known.all():
        return dict(result, passed=None, frame=a+int(np.argmin(known)),
                    why="Heading nearly vertical or pose unavailable in part of this window.")
    return dict(result, passed=True)
