"""Opt-in restoration of a resting palm on its own thigh during the last second of a stable sit."""
import numpy as np

import motion_body_touch
import motion_braced_steps as braced
import motion_fixes
import motion_geometry_cache
import motion_hand_cross
import motion_keys as keys
import motion_keys_solve as solver
import motion_lap_pose
import motion_rules
import motion_seat_fit as seat_fit
import motion_seat_geometry as seating
import motion_seat_kinematics as kine
import motion_seat_review as review
import motion_skin


FIX = {
    "initialSeat": "Seat the pelvis within the soft layer first. Review the underside and the approach.",
    "alreadyResting": "Keep the present palm contact.",
    "handControl": "Keep the explicit wrist or anchor. Use free world hand positions to request another adjustment.",
    "palmControl": "Keep the written palm direction. For a free hand use palm down without a wrist angle.",
    "noLandingAnchor": "Write a near-thigh hand position at the start of the last second and at the end.",
    "noFreeWristAngle": "Move the free palm slightly nearer its thigh or relax the hand pose. Recheck bodyTouches.",
    "outsideLap": "Bring the free palm above the same-side thigh and recheck the fingers.",
    "back": "Keep the original back contact and review the shoulder before reaching down.",
    "task": "Keep all existing task checks. Review the affected hand and frame.",
    "wrist": "Keep the wrist inside its easy range and give it more time to settle.",
    "oppositeLimb": "Separate the hands and elbows slightly. Check the thumbs as they come to rest.",
    "sampling": "Slow the reach so that hand clearance can be checked between frames.",
    "noFreePath": "Give the hand more time between the approach and the resting target.",
    "scope": "Use a short standalone sit with two planted feet, one stationary seat and free hands.",
}


def _sides(args):
    side = args["layers"]["lapFit"]
    return ("left", "right") if side == "both" else (side,)


def _trial(request, sk, frames, offsets=None):
    plan, _, sourced = keys.walked(request, None, frames)
    if sourced:
        raise ValueError("Borrowed pose.")
    if offsets:
        plan = dict(plan, _panelReach={s: v/(request.get("characterScale", 1.)*1000.) for s, v in offsets.items()})
    arms = {}
    request, plan, found = keys._solved(request, plan, None, frames, {}, sk, lambda *a: None, soft_arms=arms)
    plan, found = seat_fit._finish(request, plan, sk, found, arms)
    return request, plan, found


@motion_geometry_cache.remember("lapFit")
def _proposal(args, stepped, sk, r, p):
    original = seat_fit._stage(args, sk, r, p)

    def solve(request):
        chosen, _, result = _trial(request, sk, original.n)
        return seat_fit._stage(chosen, sk, *result[:2])

    plan, note = motion_lap_pose.suggest(original, _sides(args), original.n-30, solve)
    fields = {key: note[key] for key in ("why", "attempts", "joint", "frame") if key in note}
    if plan:
        fields["wrists"] = [dict(joint=side+"-hand", frame=int(t), wristDegrees=int(info["angle"]))
                             for side, group in note["bends"].items() for t, info in group.items() if info["angle"]]
        fields["betweenMetres"] = {s: round(float(peak)*.001, 7) for s, peak in note["peakBetweenMM"].items()}
    return plan, fields


def _back(stage, first, obj):
    low = []
    for start in range(first, stage.n, 16):
        frames = np.arange(start, min(start+16, stage.n))
        points = motion_skin.all_of("torso", stage.turned[frames], stage.xyz[frames], stage.size)
        upper = ((points[:, :, 1] >= stage.joint("Spine2")[frames, None, 1]) &
                 (points[:, :, 1] <= stage.joint("Neck1")[frames, None, 1]))
        low.extend(np.min(np.where(upper, obj.distance(points), np.inf), axis=1))
    return np.array(low)


def _body(before, after, seat, sides, linked=()):
    keep = set(range(before.local.shape[1]))
    for side in sides:
        keep.difference_update(solver.SIDES[side]["arm"])
    if (not np.array_equal(before.local[:, sorted(keep)], after.local[:, sorted(keep)])
            or not np.array_equal(before.root, after.root)
            or not np.array_equal(before.local[:seat.fixed], after.local[:seat.fixed])):
        return dict(why="body")
    for obj in before.placed:
        if obj.kind == "back" and not obj.ghost:
            a, b = (_back(stage, seat.fixed, obj) for stage in (before, after))
            wrong = ((abs(a) <= .005) & (abs(b) > .005)) | (b < np.minimum(a, 0.)-.0001)
            if wrong.any():
                return dict(why="back", frame=seat.fixed+int(np.argmax(wrong)))
    for side in sides:
        times = [r["frame"] for r in before.poses if "position" in r.get(side+"Hand", {})]
        old, new = (stage.palms[side] for stage in (before, after))
        expected = old[0][times]
        for edit in linked:
            if edit["joint"] == side+"-hand":
                expected[times.index(edit["frame"])] += np.subtract(edit["positionAfter"], edit["positionBefore"])
        if (np.linalg.norm(expected-new[0][times], axis=1).max() > .0001*before.size or
                np.any(new[1][times, 1] > old[1][times, 1]+.0005)):
            return dict(why="handTarget", joint=side+"-hand")
        angles = np.array([solver.wrist_angles(after.tracks, after.sk, side, f) for f in range(seat.fixed, after.n)])
        bounds = [motion_rules.JOINTS[k]["easy"] for k in ("wrist", "wristSide")]
        distance = solver.stretched(*angles.T, bounds, 4.)
        if np.max(distance) > 1. or not np.isfinite(distance).all():
            return dict(why="wrist", joint=side+"-hand", frame=seat.fixed+int(np.argmax(distance)))
    return {}


def _palms(after, seat, sides):
    info = []
    for between, stage in ((False, after), (True, kine.midframes(after))):
        for side in sides:
            area = []
            for _, f, item in motion_body_touch._measure(stage, side, side, np.arange(seat.fixed, stage.n), {"leg"}):
                resting = f >= after.n-30
                if item[4] or item[5] or resting and not item[1]:
                    return dict(why="crossing" if item[4] or item[5] else "missedPalm",
                                joint=side+"-hand", frame=int(f), betweenFrames=between)
                if resting:
                    area.append(float(item[3]))
            if not between:
                info.append(dict(joint=side+"-hand", withinFrames=len(area), meanPalmShare=round(float(np.mean(area)), 5)))
    return dict(startFrame=after.n-30, endFrame=after.n, palms=info)


@motion_geometry_cache.remember("lapFit")
def _audit(args, stepped, sk, result, revised, plan, found, linked=()):
    before, after = (seat_fit._stage(q, sk, *solved[:2]) for q, solved in ((args, result), (revised, found)))
    seat, why = seating.measure(before)
    if why:
        return dict(why=why)
    _, why = review.check_seat(after, seat)
    if why:
        return dict(why=why)
    sides = _sides(args)
    error = _body(before, after, seat, sides, linked)
    if error:
        return error
    crossing = motion_hand_cross.inspect(after, max(0, seat.fixed-1), depth=False, stop=True)
    if crossing:
        if crossing.get("unresolved"):
            return dict(why="sampling", frame=int(crossing["frame"]))
        return dict(why="oppositeLimb", joint=crossing["joint"], other=crossing["other"],
                    frame=int(crossing["frame"]), betweenFrames=not float(crossing["frame"]).is_integer())
    info = _palms(after, seat, sides)
    if "why" in info:
        return info
    measured = kine.verify(before, after, seat)
    issues = review.veto(measured, seat)
    if issues:
        for name in ("hands", "half"):
            for key in ("missed", "newClips", "newSurface"):
                if measured[name][key]:
                    f, index, *_ = measured[name][key][0]
                    return dict(why=issues[0], frame=int(f), joint=("left-hand", "right-hand")[index], betweenFrames=name == "half")
        return dict(why=issues[0])
    previous, prior = braced._assess(args, stepped, sk, result)
    report, problems = braced._assess(revised, plan, sk, found)
    if args.get("taskChecks") and report.get("task", {}).get("declaredPassed") is not True:
        return dict(why="task")
    if not report["passed"] or not braced._preserved(previous, report):
        return dict(why="contactOrScore")
    if (not motion_fixes.safer(previous, prior, report, problems)
            or report["interaction"]["counts"]["warning"] > previous["interaction"]["counts"]["warning"]):
        return dict(why="evidence")
    return info


def select(args, stepped, base, frames, sourced, sk, result, progress):
    def skip(why, **fields):
        report = dict(kept=False, why=why, fix=FIX.get(why, "Keep the original motion. Review the hand targets and existing contacts."), **fields)
        return args, dict(stepped, lapFitReport=report), result

    if base is not None or sourced or frames < 36 or frames > 360 or not result:
        return skip("scope")
    try:
        progress("solving bodies, hands and contacts")
        proposal, note = _proposal(args, stepped, sk, *result[:2])
        if proposal is None:
            return skip(**note)
        request, offsets = proposal
        revised, plan, found = _trial(request, sk, frames, offsets)
        progress("rebuilding joint and contact tracks")
        error = _audit(args, stepped, sk, (*result[:2], None, *result[3:]), revised, plan, (*found[:2], None, *found[3:]))
        if "why" in error:
            return skip(**error, attempts=3)
        return revised, dict(plan, lapFitReport=dict(kept=True, **note, **error)), found
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return skip("numeric")
