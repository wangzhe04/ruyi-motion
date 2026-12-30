"""Try an arc around the free edge of a hinged panel, in the frames before or after a hand contact."""
from dataclasses import dataclass

import numpy as np

import motion_braced_steps
import motion_fixes
import motion_keys
import motion_keys_solve as solver
import motion_rules
import motion_skin
import motion_solids


@dataclass
class Leaf:
    solid: object
    tangent: np.ndarray
    normal: np.ndarray
    half: float
    edge: float


def _leaf(obj, obstacles, size):
    """Use a single upright, broad panel whose near edge contains the pivot."""
    axis = np.asarray(obj.get("axis", (0., 1., 0.)))
    if not obj.get("keys") or abs(axis[1]) < np.linalg.norm(axis)*.99999 or obj.get("held") or obj.get("flights"):
        return
    leaves = []
    for row in obstacles:
        if row.get("kind") != "panel" or row.get("ghost") or row.get("object") != obj["name"]:
            continue
        solid = motion_solids.known(row)
        if solid.shape not in ("box", "convex"):
            continue
        points = (solid.corners-solver.home_of(obj))/size
        if np.ptp(points[:, 1]) < .4:
            continue
        v = np.linalg.eigh(np.cov(points[:, [0, 2]].T))[1][:, -1]
        t = np.array([v[0], 0., v[1]])
        if points.mean(axis=0) @ t < 0:
            t = -t
        n = np.cross(t, [0., 1., 0.])
        along, across = points @ t, points @ n
        width, depth = np.ptp(along), np.ptp(across)
        if not (.35 < width <= 2.5 and .005 <= depth <= .2 and width > 4*depth and abs(along.min()) <= .16):
            continue
        if abs(across.mean()) <= .12:
            leaves.append(Leaf(solid, t, n, depth/2, along.max()))
    return leaves[0] if len(leaves) == 1 else None


def _intervals(args, frames):
    """Use spans between authored hand keys. Exclude every written lock, hold and support."""
    size = args.get("characterScale", 1.)
    objects = {o["name"]: o for o in args.get("objects", ())}
    poses = {p["frame"]: p for p in args["poses"]}
    leaves = {}
    for hold in args.get("contacts", ()):
        joint, name = hold["joint"], hold.get("object")
        if name not in objects or not joint.endswith("-hand") or hold.get("strike"):
            continue
        if name not in leaves:
            leaves[name] = _leaf(objects[name], args.get("obstacles", ()), size)
        leaf = leaves[name]
        if leaf is None:
            continue
        key = joint.split("-")[0]+"Hand"
        first, last = hold["startFrame"], hold["endFrame"]-1
        grip = poses.get(first, {}).get(key, {})
        if grip.get("space") != name or "position" not in grip:
            continue
        target = np.asarray(grip["position"])/size
        if not -.025 <= target @ leaf.tangent-leaf.edge <= .1 or abs(target @ leaf.normal) > leaf.half+.08:
            continue
        authored = [t for t, pose in poses.items() if key in pose]
        before = max((t for t in authored if t < first), default=first)
        after = min((t for t in authored if t > last), default=last)
        for a, b in [(before, first), (last, after)]:
            if not 8 <= b-a <= 40 or b >= frames or poses.get(a, {}).get("ease", "smooth") != "smooth":
                continue
            if any(row["joint"] == joint and a+1 < row["endFrame"] and row["startFrame"] < b for row in args["contacts"]):
                continue
            if any(a <= t < b and any(s.split("@")[0] == joint for s in p.get("support", ())) for t, p in poses.items() if t != last):
                continue
            if any(a < t < b and ("shoulders" in p or "pose" in p or "support" in p) for t, p in poses.items()):
                continue
            yield joint, name, leaf, a, b


def _samples(result, sk, joint, a, b, matrices, offset, size):
    """Local hand skin, including a chord sample between every pair of frames."""
    region = slice(a, b+1)
    v = solver.replay(dict(local_rot_mats=result[0][region].astype(np.float32),
                           root_positions=result[1][region].astype(np.float32)), sk)
    hand = motion_skin.all_of(joint, v["global_rot_mats"], v["posed_joints"]*size, size)
    local = (hand-offset[region, None]) @ matrices[region]
    points = np.stack([local[:-1], (local[:-1]+local[1:])*.5], axis=1).reshape(-1, local.shape[1], 3)
    return np.concatenate([points, local[-1:]])


def _arcs(args, spans, frames, result, sk):
    """Ease along the moving leaf, keeping both ends at rest. Measure offsets in reference metres."""
    size = args.get("characterScale", 1.)
    tracks = solver.tracks_of(args, frames)
    offsets, changes, tests = {}, [], []
    for joint, name, leaf, a, b in spans:
        solid = leaf.solid
        turn, base = tracks[name]
        if np.ptp(turn, axis=0).max() < .04 or np.ptp(base, axis=0).max() > .001*size:
            continue
        home = solver.home_of(next(o for o in args["objects"] if o["name"] == name))
        p = _samples(result, sk, joint, a, b, turn, base, size)
        gap = solid.distance(p+home, within=.005)/size
        if gap[[0, -1]].min() < -.012 or gap.min() >= -.010:
            continue
        # At each instant find how far the fingers have to move beyond the thin edge.
        need = np.where(gap < -.005, leaf.edge-p@leaf.tangent/size+.002, 0.).max(axis=1)
        if need.max() < .005 or need.max() > .115:
            continue
        t = np.arange(a+1, b)
        side = joint.split("-")[0]
        delta = offsets.setdefault(side, np.zeros((frames, 3)))
        if np.any(delta[t]):
            continue
        limit = max(3, int(np.ceil(.28*(b-a))))
        peak = int(np.clip(a+round(need.argmax()*.5), a+limit, b-limit))
        displacement = min(.095, float(need.max())+.006)
        w = np.minimum((t-a)/(peak-a), (b-t)/(b-peak))
        delta[t] = (turn[t] @ leaf.tangent)*(displacement*w*w*(3.-2.*w))[:, None]
        changes.append(dict(joint=joint, obstacle=solid.name, startFrame=a+1, endFrame=b, peakFrame=peak,
                            offsetMetres=round(displacement*size, 6), beforeMetres=round(float(gap[1:-1].min()*size), 6)))
        tests.append((a, b, turn, base, home, solid))
    return offsets, changes, tests


def _improved(args, alternate, sk, changes, tests):
    """Check actual hand skin on each revised approach and withdrawal, including half-frame samples."""
    size = args.get("characterScale", 1.)
    for row, (a, b, turn, base, home, solid) in zip(changes, tests):
        p = _samples(alternate, sk, row["joint"], a, b, turn, base, size)
        actual = float(solid.distance(p[1:-1]+home, within=np.inf).min())
        row["afterMetres"] = round(actual, 6)
        if actual < max(-.01*size, row["beforeMetres"]+.003*size):
            return False
    return True


def _only_arm(first, second, changes):
    """At saved precision, every other frame, joint, grip and root must be identical."""
    if not np.array_equal(first[1].astype(np.float32), second[1].astype(np.float32)):
        return False
    delta = (first[0].astype(np.float32) != second[0].astype(np.float32)).any(axis=(2, 3))
    if not delta.any():
        return False
    for change in changes:
        side = change["joint"].split("-")[0]
        delta[change["startFrame"]:change["endFrame"], solver.SIDES[side]["arm"]] = False
    return not delta.any()


def _cleared(after, changes):
    return all(not any(r["part"] == c["joint"] and r["obstacle"] == c["obstacle"] and
                       c["startFrame"] < r["endFrame"] and r["startFrame"] < c["endFrame"]
                       for r in after.get("clearance", ())) for c in changes)


def select(args, stepped, base, frames, sourced, sk, result):
    """One alternate, with the same whole-take checks as the original."""
    if motion_rules.rule() < 24 or not args.get("layers", {}).get("panelReach"):
        return stepped, result

    def skip(reason):
        return dict(stepped, panelReachReport=dict(kept=False, reason=reason)), result

    if (base is not None or sourced or args.get("draft") or args.get("partners") or args["layers"].get("phrasing")
            or any(o.get("held") or o.get("flights") for o in args.get("objects", ()))):
        return skip("Use an independent take without held objects, flights, borrowed poses or phrasing.")
    try:
        spans = list(_intervals(args, frames))
        if not spans:
            return skip("Check the free edge grip, the panel pivot and the time to approach or withdraw. Allow at least eight frames.")
        offsets, changes, tests = _arcs(args, spans, frames, result, sk)
        if not changes:
            return skip("No eligible crossing of the moving edge. Check any hits at a key or during a grip separately.")
        trial = dict(stepped, _panelReach=offsets)
        alternate = solver.solve(trial, None, frames, {})
        if not _only_arm(result, alternate, changes):
            return skip("The path would change another movement or leave the original arm in place.")
        if not _improved(args, alternate, sk, changes, tests):
            return skip("The revised path still clips the edge or gives too little clearance gain.")
        before, old = motion_braced_steps._assess(args, stepped, sk, result)
        after, new = motion_braced_steps._assess(args, trial, sk, alternate)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return skip("Could not verify another path around the panel. Check the hand and hinge positions.")
    if not _cleared(after, changes):
        return skip("The hand still contacts the panel too soon or too late. Give it more room near the free edge.")
    if (before["contacts"] != after["contacts"] or before["targets"] != after["targets"]
            or after["interaction"]["scoreV2"] < before["interaction"]["scoreV2"]
            or not motion_fixes.safer(before, old, after, new)):
        return skip("The alternate reach worsens another check. Review the surrounding obstacles and the contact window.")
    return dict(trial, panelReachReport=dict(kept=True, changes=changes,
                reason="Rerouted the free arm around a panel edge. Key targets and contact intervals unchanged.")), alternate
