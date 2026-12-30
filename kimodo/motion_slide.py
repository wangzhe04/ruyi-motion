"""A narrow exception to the open-palm pull warning. This is evidence of motion, not of friction."""
import numpy as np

import motion_skin
from motion_grasp import _points, _weights
from motion_surface_trace import BAND, regions
from motion_support_path import Study
from motion_timeline import FPS


def _claim(args, side, name, solid, first, end):
    """Require one declared top contact and direct ground support through the movement."""
    hand = side+"-hand"
    face = next((r for r in args.get("surfaceChecks", ()) if r.get("part") == hand and r.get("surface") == solid
                 and r.get("face") == "top" and r["startFrame"] <= first and end <= r["endFrame"]), None)
    if not face:
        return None
    a, b = face["startFrame"], face["endFrame"]
    base = next((r for r in args.get("taskChecks", {}).get("supports", ()) if r["object"] == name and r["surface"] == "ground"
                 and not r.get("via") and r["startFrame"] <= a and b <= r["endFrame"]), None)
    if not base:
        return None
    # Independent world tracks can coincide without the hand driving the object.
    fixed = any(r["joint"] == hand and r.get("object") == name and r["startFrame"] <= a and b <= r["endFrame"]
                for r in args.get("contacts", ()))
    if not fixed:
        rows = [p[side+"Hand"] for p in args.get("poses", ()) if a <= p["frame"] < b and "position" in p.get(side+"Hand", {})]
        if len(rows) < 2 or not all(r.get("space") == name for r in rows):
            return None
    return face, dict(base, startFrame=a, endFrame=b, toleranceMetres=min(BAND, base.get("toleranceMetres", BAND)))


def _pressed(stage, side, box, a, b, tolerance):
    turn, offset = stage.placed.way(box, stage.n)
    axes = turn[a:b] @ box.turned
    center = turn[a:b] @ box.middle+offset[a:b]
    # Only an upright, level slab. A point or an edge on the floor cannot carry this explanation.
    if not np.isfinite(axes).all() or not np.isfinite(center).all() or np.any(axes[:, 1, 1] < .999999):
        return False
    if (np.abs(axes[:, 1, ::2]) @ box.half[::2]).max() > .0001:
        return False
    if np.linalg.norm(center[:, ::2]-center[0, ::2], axis=1).max() < .07*stage.size:
        return False
    # Follow the same spot, clear of the rim. Check both a sudden slip and slow drift.
    palm, normal = stage.palms[side]
    local = np.einsum("ni,nij->nj", palm[a:b]-center, axes)
    if not np.all(-normal[a:b, 1] > .90) or not np.all(np.abs(local[:, ::2]) < box.half[::2]-.01*stage.size):
        return False
    if (np.linalg.norm(local-local[0], axis=1).max() > .01*stage.size
            or np.linalg.norm(np.diff(local, axis=0), axis=1).max()*FPS > .05*stage.size):
        return False
    # All fingers must stay above the plane within tolerance. Only palm skin inside the face counts.
    ids = regions(side)[0]
    weights = _weights(side+"-hand")[ids]
    weights = weights/weights.sum()
    shares = []
    for i in range(0, b-a, 48):
        end = min(i+48, b-a)
        points = _points(stage, side+"-hand", slice(a+i, a+end))
        skin = (points-center[i:end, None]) @ axes[i:end]
        gap = skin[:, :, 1]-box.half[1]
        if not np.isfinite(skin).all() or np.any(gap < -tolerance):
            return False
        inside = np.all(np.abs(skin[:, ids][:, :, ::2]) <= box.half[::2], axis=2)
        shares.extend(((gap[:, ids] <= tolerance) & inside) @ weights)
    # Reject sparse fingertip or thumb-base contact. Fractions refer to reference palm triangle weights.
    return min(shares) >= .02 and np.median(shares) >= .10


def supported(stage, touch, fast):
    """Return the verified window or None. Uncertain geometry keeps the warning."""
    side, box = touch["side"], touch["solid"]
    name = box.carrier
    if (not name or name not in stage.moving or box.ghost or box.shape != "box" or box.half[1] >= min(box.half[0], box.half[2])
            or fast[-1]-fast[0]+1 < 8 or getattr(stage, "fps", FPS) != FPS):
        return None
    try:
        claim = _claim(stage.args or {}, side, name, box.name, fast[0], fast[-1]+1)
        if not claim or any(s is not box and not s.ghost and s.carrier == name for s in stage.placed.solids):
            return None
        face, base = claim
        a, b = face["startFrame"], face["endFrame"]
        if not 0 <= a < b <= stage.n or not np.isfinite(stage.size) or stage.size <= 0.:
            return None
        if not motion_skin.can(stage.sk, stage.tracks) or stage.names != motion_skin.body()["names"]:
            return None
        if Study(stage).check(base).get("passed") is not True:
            return None
        if _pressed(stage, side, box, a, b, min(BAND, face.get("toleranceMetres", BAND))):
            return a, b
    except (ValueError, ArithmeticError, KeyError, IndexError, TypeError, FileNotFoundError, ImportError):
        return None
    return None
