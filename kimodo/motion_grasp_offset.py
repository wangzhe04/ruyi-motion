"""A small, explicit palm displacement in prop axes. One hold per request.

A bound prop follows the hand. A constant displacement in the rotating prop frame
changes the grip at pickup, while preserving the prop's original world trajectory.
"""
from copy import deepcopy
from itertools import product

import numpy as np

from compose import skeleton
from motion_around import of_request
import motion_edit
import motion_fixes
import motion_grasp as grasp
import motion_grasp_fit as fingers
import motion_interaction
import motion_keys as keys
import motion_keys_solve as solver
import motion_rules
import motion_selfclip
import motion_surface_fit as surface

FIELD = "gripOffsetMetres"
EASE = 6
REGIONS = ("shoulderUp", "shoulderBack", "shoulderAcross", "elbow", "forearm", "wrist", "wristSide")


def _holds(args):
    return [(obj, hold) for obj in args.get("objects", ()) for hold in obj.get("held", ())]


def _end(obj, hold):
    # The next hand takes the prop from this hand at b, not at b-1.
    b = hold["endFrame"]
    return b+any(h["startFrame"] == b for h in obj["held"])


def _eligible(args, obj, hold):
    if (args.get("draft") or any(k in args for k in ("base", "continues", "partners", "kits"))
            or keys.sources(args) or any(o.get("flights") for o in args["objects"])):
        raise ValueError("Grip offsets need a full self-contained take without flights.")
    hand = hold["joint"]
    if hand not in surface.HANDS or any(hold.get(k) for k in ("snap", "lean", "passed")):
        raise ValueError("Use a hand binding without snap, lean keys or a partner for grip offsets.")
    a, b = hold["startFrame"]-EASE+1, _end(obj, hold)+EASE-1
    for _, other in _holds(args):
        if other is not hold and other["joint"] == hand and other["startFrame"] < b and a < other["endFrame"]:
            raise ValueError("Another hold uses this hand during the grip offset.")
    if (surface._locked(args, hand, a, b)
            or any(a <= p["frame"] < b and hand in keys.supports(p) for p in args["poses"])):
        raise ValueError("A contact or support locks this hand during the grip offset.")


def _chosen(args):
    choice = [(obj, h) for obj, h in _holds(args) if FIELD in h]
    if len(choice) != 1:
        raise ValueError("Specify gripOffsetMetres on just one hold.")
    return choice[0]


def validate(args):
    obj, hold = _chosen(args)
    _eligible(args, obj, hold)
    if "gripApproach" in hold:
        if (len(_holds(args)) != 1 or hold["endFrame"] != keys.length(args)
                or hold.get("hangs") or hold.get("palmPose") or hold.get("level")):
            raise ValueError("Use gripApproach on one rigid hand binding through the final frame.")


def _move(stage, obj, hold, delta):
    if motion_rules.rule() >= 59 and hold.get("gripApproach") == "pinch":
        import motion_grasp_pinch
        return motion_grasp_pinch.move(stage, obj, hold, delta)
    frames = np.arange(stage.n)
    a, b = hold["startFrame"], min(_end(obj, hold), stage.n)
    ramp = np.clip(1.-np.maximum(a-frames, frames-b+1)/EASE, 0., 1.)
    ramp *= ramp*(3.-2.*ramp)
    turn = stage.moving[obj["name"]][0][np.clip(frames, a, b-1)]
    shift = (turn @ delta)*ramp[:, None]
    local = stage.local.copy()
    # Stage.tracks already contains joint positions in scene metres, including characterScale.
    if motion_edit.solve_limb(local, stage.tracks, stage.sk, hold["joint"], shift).any():
        raise ValueError("The grip offset is outside the arm's reach, including its approach and release.")
    return local


def _drift(first, later):
    """Upper tolerances allow only FK and float32 round-off. Compare rotations on every frame too."""
    distance, angle = 0., 0.
    if first.moving.keys() != later.moving.keys():
        raise ValueError("The trial has a different set of objects.")
    for name, (turn, at) in first.moving.items():
        other, pos = later.moving[name]
        distance = max(distance, float(np.linalg.norm(at-pos, axis=1).max()))
        chord = np.linalg.norm(turn-other, axis=(1, 2)).max()/np.sqrt(8.)
        angle = max(angle, float(np.degrees(2.*np.arcsin(min(1., chord)))))
    if distance > .00001 or angle > .002:
        raise ValueError("The offset moves a prop. Check its binding and the handoff.")
    return dict(maxPropDriftMetres=round(distance, 9), maxPropTurnDegrees=round(angle, 7))


def adjust(args, r, p, sk):
    """After the normal solve, preserve all channels outside the arm and keep the wrist's world orientation."""
    obj, hold = _chosen(args)
    source = of_request(args, dict(local_rot_mats=r, root_positions=p), sk)
    result = _move(source, obj, hold, hold[FIELD])
    _drift(source, of_request(args, dict(local_rot_mats=result, root_positions=p), sk))
    return result


def apply(args, edits):
    """Apply the finger keys and one offset to an unchanged grip declaration on a copy."""
    request = fingers.apply(args, [e for e in edits if FIELD not in e])
    for edit in edits:
        if FIELD not in edit:
            continue
        found = [h for obj, h in _holds(request) if obj["name"] == edit["object"] and h == edit["was"]]
        if len(found) != 1 or FIELD in found[0]:
            raise ValueError("The hold changed. Measure the request again.")
        found[0][FIELD] = deepcopy(edit[FIELD])
    keys.validate(request)
    return request


def _candidates(stage, part, series, a, b):
    """Search translations in prop space on representative frames. Only a replay can confirm them."""
    gap = series["gap"][a-series["first"]:b-series["first"]]
    frames = np.unique(np.r_[np.linspace(a, b-1, min(7, b-a), dtype=int), a+gap.argmin(), a+gap.argmax()])
    pieces = series["parts"]
    turn, shift = stage.placed.way(pieces[0], b)
    local = (grasp._points(stage, part, frames)-shift[frames, None]) @ turn[frames]
    weights = grasp._weights(part)

    def rate(delta):
        points = local+delta
        d = np.full(local.shape[:2], np.inf)
        for piece in pieces:
            np.minimum(d, grasp._distances(points, piece), out=d)
        low = d.min(axis=1)
        return np.abs(low).max(), ((np.abs(d) <= grasp.BAND) @ weights).min()

    # Find the most promising local axis, then allow two small tangential components.
    axis = min(np.vstack((np.eye(3), -np.eye(3))), key=lambda v: rate(.012*v)[0])
    tangents = np.eye(3)[axis == 0.]
    ranked = []
    for distance, u, v in product(range(6, 21, 2), (-4, 0, 4), (-4, 0, 4)):
        delta = (distance*axis+u*tangents[0]+v*tangents[1])*.001
        length = np.linalg.norm(delta)
        if length > .02:
            continue
        worst, near = rate(delta)
        if worst <= grasp.BAND and near >= .01:
            ranked.append((length, worst, -near, delta.tolist()))
    return [entry[-1] for entry in sorted(ranked)]


def _arm(old, stage, side):
    """Do not trade penetration for a tighter wrist, shoulder, elbow or forearm."""
    now = motion_interaction.angles(stage)
    for name in REGIONS:
        a, b = old[name, side], now[name, side]
        lo, hi = motion_rules.JOINTS[name]["easy"]
        if np.any((b < np.minimum(lo, a)-.01) | (b > np.maximum(hi, a)+.01)):
            return False
    return True


def _choose(take):
    args, stage = take.args, take.stage
    angles = motion_interaction.angles(stage)
    for obj, hold in _holds(args):
        try:
            _eligible(args, obj, hold)
        except ValueError:
            continue
        hand = hold["joint"]
        a, b = hold["startFrame"], hold["endFrame"]
        if (obj["name"], hand) not in take.study.bounds:
            continue
        series = take.study.measure(obj["name"], hand)
        if series is None or not take.study.hold(obj["name"], hand, a, b)["deepFrames"]:
            continue
        for delta in _candidates(stage, hand, series, a, b)[:12]:
            try:
                local = _move(stage, obj, hold, delta)
                trial = of_request(args, dict(local_rot_mats=local, root_positions=stage.root/stage.size), stage.sk)
                if _arm(angles, trial, hand.split("-")[0]):
                    return dict(object=obj["name"], was=deepcopy(hold), gripOffsetMetres=delta)
            except ValueError:
                continue


def _inside(stage, involved):
    """Largest hand/arm intrusion at each frame, including the self-checker's subframe samples."""
    body = motion_selfclip.Posed(stage.turned, stage.xyz/stage.size)
    pairs = (*motion_selfclip.DIRECTIONS, ("left-hand", "right-hand"), ("right-hand", "left-hand"))
    for pair in pairs:
        if involved.intersection(pair):
            row = motion_selfclip.depths(body, pair)
            worst = np.zeros(stage.n)
            if row is not None:
                np.maximum.at(worst, [m[0] for m in row[0]], row[1]*stage.size)
            yield worst


def _outside(stage, parts, external=False):
    """Check ground and solid clearance for the changed parts, including approach and release."""
    frames = np.arange(stage.n)
    held = {(name, hand) for name, hand, *_ in stage.holds()}
    for part in sorted(parts):
        for a in range(0, stage.n, 16):
            block = slice(a, a+16)
            sample = grasp._points(stage, part, block)
            yield stage.ground-sample[:, :, 1].min(axis=1)
            for solid in stage.placed.solids[:len(stage.obstacles)]:
                if solid.ghost or external and (solid.carrier, part) in held:
                    continue
                way = stage.placed.way(solid, stage.n)
                local = (sample-way[1][block, None]) @ way[0][block] if way else sample
                d = -grasp._distances(local, solid).min(axis=1)
                for name, hand, start, stop, _ in stage.holds():
                    if solid.carrier == name and part == hand:
                        d[(frames[block] >= start) & (frames[block] < stop)] = 0.  # Full grip checks cover the hold.
                yield d


def _clear(first, trial, parts, *, external=False):
    for check, options in ((_outside, (external,)), (_inside, ())):
        for a, b in zip(check(first, parts, *options), check(trial, parts, *options), strict=True):
            if np.any(b > np.maximum(a, 0.)+.0005):
                return False
    return True


def propose(args):
    """Offer at most one offset. Finger changes and the shift must pass together on the exported channels."""
    result = dict(schema="ruyi.motion.graspOffset.v1", tested=False, recommended=False, edits=[])
    if motion_rules.rule() < 17:
        return dict(result, why="Grip offsets need rules 17 or later.")
    if not _holds(args) or keys._grip_offsets(args):
        return dict(result, why="Use a request with holds and no existing grip offset.")
    eligible = False
    for obj, hold in _holds(args):
        try:
            _eligible(args, obj, hold)
            eligible = True
        except ValueError:
            pass
    if not eligible:
        return dict(result, why="No unlocked hand binding eligible for a grip offset.")
    caches = [(cache, cache.copy()) for cache in (solver.SOLVED, motion_interaction.KNOWN)]
    try:
        first = fingers._Take(deepcopy(args), skeleton(77))
        result["before"] = fingers._summary(first)
        bends = fingers._edits(first)
        shaped = fingers._Take(fingers.apply(args, bends), first.stage.sk) if bends else first
        if not fingers._kept_tracks(first.stage, shaped.stage):
            return dict(result, why="The grip trial would already move a prop or non-finger joint.")
        offset = _choose(shaped)
        if not offset:
            return dict(result, why="No remaining deep grip with a reachable offset in the contact band. Try finger suggestions alone.")
        edits = [*bends, offset]
        trial = fingers._Take(apply(args, edits), first.stage.sk)
        result.update(tested=True, after=fingers._summary(trial))
        result.update(_drift(first.stage, trial.stage), tracksPreserved=True)
        hand = offset["was"]["joint"]
        side = hand.split("-")[0]
        changed = {part for part, field in surface.HANDS.items() if any(e["field"] == field for e in bends)}
        changed.add(hand)
        if why := fingers._preserved(first, trial, {surface.HANDS[part] for part in changed}):
            return dict(result, why=why)
        row = next(r for r in result["after"]["holds"] if r["object"] == offset["object"]
                   and r["joint"] == hand and r["startFrame"] == offset["was"]["startFrame"])
        if row["withinFrames"] != row["endFrame"]-row["startFrame"]:
            return dict(result, why="The offset misses the contact band on replay.")
        for exchange in result["after"]["transfers"]:
            if exchange["object"] == row["object"] and exchange["frame"] in (row["startFrame"], row["endFrame"]):
                gaps = ("givingMetres", "receivingMetres", "beforeReleaseMetres")
                if (not exchange.get("simultaneousFrames") or exchange["bothAwayFrames"]
                        or any(abs(exchange[k]) > grasp.REVIEW for k in gaps if k in exchange)):
                    return dict(result, why=f"Check the handoff at frame {exchange['frame']}. Keep both hands within ±10 mm "
                                f"through the switch. {exchange['giving']} measures {exchange['givingMetres']*1000:+.1f} mm, "
                                f"{exchange['receiving']} {exchange['receivingMetres']*1000:+.1f} mm. "
                                "Set the receiving grip before releasing the other hand.")
        if not _arm(motion_interaction.angles(first.stage), trial.stage, side):
            return dict(result, why="The offset would put more strain on the arm.")
        parts = changed | {side+"-arm"}
        if motion_rules.rule() >= 18:
            import motion_grasp_edges
            if why := motion_grasp_edges.check(result, first, trial, parts):
                return dict(result, why=why)
        elif not _clear(first.stage, trial.stage, parts):
            return dict(result, why="The changed hand or arm would go deeper into the body or scenery.")
        before, old = first.judge()
        after, new = trial.judge()
        if why := fingers._goals(before, after):
            return dict(result, why=why)
        if not motion_fixes.safer(before, old, after, new):
            return dict(result, why="The offset worsens a whole-take geometry or interaction check.")
        if apply(args, edits) != trial.args:
            return dict(result, why="The grip edits would not replay exactly.")
        remaining = sum(h.get("deepFrames", 0) for h in result["after"]["holds"])
        return dict(result, recommended=True, edits=edits, remainingDeepFrames=remaining,
                    why="The adjusted hold is in band. Review remaining grips." if remaining else "The adjusted hold stays in band on replay.")
    except ValueError as exc:
        return dict(result, why=str(exc))
    finally:
        for cache, prior in caches:
            cache.clear()
            cache.update(prior)
