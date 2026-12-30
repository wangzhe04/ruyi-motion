"""Rule 46 opt-in. Solve a single supported sit, replay both results and keep measured improvements only."""
import numpy as np

import motion_arm_clearance
import motion_around
import motion_braced_steps as braced
import motion_fixes
import motion_geometry_cache
import motion_keys as keys
import motion_keys_solve as solver
import motion_seat_back
import motion_seat_geometry as geometry
import motion_seat_hang
import motion_seat_kinematics as kine
import motion_seat_local
import motion_rules
import motion_seat_repair
import motion_seat_review as review

FIX = {
    "back": "Keep the original seat. Ease the upper torso with the hip change and recheck backrest contact.",
    "approach": "An earlier joint would move. Add a hand target before the final descent and keep its coordinate space consistent.",
    "handTarget": "Keep the written hands or explicitly choose linkedHands for unanchored targets.",
    "explicitPelvisTarget": "A pelvis place is already required. Align the authored pelvis with the top of this seat.",
    "uncertainStance": "Set both feet on stationary ground for the seated hold.",
    "noSeatSupport": "End with an explicit pelvis@seat support on a named level seat.",
    "noContinuousSeat": "Bring the pelvis close to this seat and keep it there before asking for a local correction.",
    "noDeepHold": "No persistent depth problem was found on the quiet tail.",
    "rigidOrNoBottomReserve": "Use an authored pose for a rigid seat or check its measured thickness.",
    "task": "Recheck the named parts and all task windows. An unmeasured task cannot authorize a change.",
    "newStop": "Ease into the seat over a longer interval and continue the shoulder or wrist motion.",
    "reach": "Keep the hands clear of the chair and review the supported feet.",
    "contact": "Keep the written object or hand contact. A separate unanchored sit is required.",
    "scope": "Use one stationary box seat at the end of a standalone take, without a second contact adjustment.",
    "budget": "Isolate the final sitting action in a shorter take.",
    "evidence": "Resolve the new target, contact or interaction warning first.",
    "balance": "Slow the transfer and check the planted feet before the hips meet the seat.",
    "geometry": "Inspect the target, planted feet and obstacle clearance of the original pose.",
    "warnings": "Keep the written take. Review clearance and joint limits around the seated hold.",
    "contactOrScore": "Recheck target accuracy, contact drift and interaction findings.",
    "noHandControl": "Give the hand a free target on the thigh or keep the authored pose.",
    "outsideReach": "Move the unanchored hand closer to the supported thigh and try again.",
    "bounds": "Shorten the initial gap between the seat and hips and preserve the approach timing.",
    "foot": "Fix both foot plants before adjusting the hips.",
    "shoeFloor": "Check shoe sole height on both planted feet.",
    "seatBetweenFrames": "Add a pelvis key during the final descent and check the frame between contacts.",
    "mirrored_arms": "Separate the elbows slightly or let one free hand settle later. Recheck the arm timing.",
    "relative": "Check the required separation in that reference space after raising the hips.",
    "numeric": "No reliable trial was available. Inspect the seat, stance and reachable hand targets.",
}


def _single(args):
    # Linked seat and lap already check both trials against the original.
    return motion_rules.rule() >= 60 and not args.get("layers", {}).get("lapFit")


def _stage(args, sk, r, p):
    turn, _ = keys.motion_face.act(r.copy(), p, args, sk, keys.seen(args, r, p, sk))
    data = dict(local_rot_mats=turn.astype('f'), root_positions=p.astype('f'))
    return motion_around.of_request(args, data, sk)


def _finish(args, plan, sk, found, arms):
    if arms:
        found = (motion_arm_clearance.finish(plan, arms, sk, *found[:2]), *found[1:])
    if args.get("layers", {}).get("phrasing"):
        import motion_phrasing
        r, p, report = motion_phrasing.adjust(plan, *found[:2], sk, sourced={}, detours=found[3])
        plan = dict(plan, phraseReport=report)
        found = (r, p, *found[2:])
    return plan, found


class _Budget(Exception):
    pass


@motion_geometry_cache.remember("seatFit")
def _plan(args, original, sk, r, p):
    """Cache the proposal, never the final solve or the comparison to the delivered NPZ."""
    stage = _stage(args, sk, r, p)
    seat, why = geometry.measure(stage)
    if why:
        return None, dict(why=why)
    if stage.n - max(0, min(seat.first, seat.touch-15)) > 170:
        return None, dict(why="budget")
    worst = seat.fixed + int(np.argmin(seat.gaps[seat.fixed:, 0]))
    note = dict(solid=seat.solid.name, firstFrame=seat.touch, startFrame=seat.fixed, endFrame=stage.n,
                frame=worst, depthFrame=worst, depthMetres=round(float(-seat.gaps[worst, 0]), 6), softMetres=seat.soft)
    count = 0

    def trial(hip, hands):
        nonlocal count
        if count >= 12:
            raise _Budget
        count += 1
        adj = dict(original, pelvisShift=hip/stage.size)
        if hands:
            adj["_panelReach"] = {side: move/stage.size for side, move in hands.items()}
        arms = None if args.get("layers", {}).get("phrasing") else {}
        raw = solver.solve(adj, None, stage.n, {}, soft_arms=arms)
        _, found = _finish(args, adj, sk, raw, arms)
        return _stage(args, sk, *found[:2])

    offer, why = motion_seat_repair.propose(stage, original, trial)
    note["attempts"] = count
    if why == "noDeepHold" and _single(args):
        note.update(motion_seat_back.describe(stage, stage, seat))
    if why:
        return None, dict(note, why=why)
    if not np.isfinite(offer.rise).all() or np.linalg.norm(offer.rise[:, ::2], axis=1).max() > .00451*stage.size:
        return None, dict(note, why="bounds")
    edits = list(offer.edits)
    hand = [e for e in edits if e["key"] != "pelvis"]
    if hand and args["layers"]["seatFit"] != "linkedHands":
        return None, dict(note, why="handTarget", frame=hand[0]["frame"], joint=hand[0]["key"])
    if any(not np.isfinite(e["positionAfter"]).all() for e in edits):
        return None, dict(note, why="numeric")
    if any(np.linalg.norm(np.subtract(e["positionBefore"], e["positionAfter"])) > stage.size*.11 for e in hand):
        return None, dict(note, why="reach")
    note.update(interpolatedHands=list(offer.arms), edits=[dict(e, positionBefore=np.round(e["positionBefore"], 7).tolist(),
                            positionAfter=np.round(e["positionAfter"], 7).tolist()) for e in edits],
                horizontalMetres=round(float(np.linalg.norm(offer.rise[:, ::2], axis=1).max()), 6))
    plan = offer.plan
    if motion_rules.rule() >= 50:
        plan, localized = motion_seat_local.localize(original, plan, stage, seat)
        if localized:
            note["preservedApproach"] = localized
    return (offer.request, plan), note


@motion_geometry_cache.remember("seatFit")
def _audit(args, stepped, sk, result, revised, plan, found):
    old, new = _stage(args, sk, *result[:2]), _stage(revised, sk, *found[:2])
    seat, why = geometry.measure(old)
    if why:
        return dict(why=why)
    next_seat, why = review.check_seat(new, seat)
    if why:
        return dict(why=why)
    approach = motion_seat_local.approach(old, new, seat) if motion_rules.rule() >= 50 else {}
    if "why" in approach:
        return approach
    measured = kine.verify(old, new, seat)
    problems = review.veto(measured, seat)
    for key in ("hands", "half"):
        evidence = measured[key]
        for flag in ("newSurface", "newClips", "missed"):
            if evidence[flag]:
                f, i, *_ = evidence[flag][0]
                return dict(why="reach", frame=f, betweenFrames=key == "half", joint=("left-hand", "right-hand")[i])
    if problems:
        why = problems[0]
        if why in ("dynamicCOM", "staticCOM", "horizontalCOM"):
            why = "balance"
        return dict(why=why)
    note = dict(approach, afterDepthMetres=round(float(-next_seat.gaps[seat.fixed:, 0].min()), 6),
                supportedFrames=old.n-seat.fixed,
                footChangeMetres=round(measured["feet"]["footDeltaMM"]*.001, 7),
                comChangeMetres=round(measured["feet"]["comDeltaMM"]*.001, 7))
    before, prior = braced._assess(args, stepped, sk, result)
    after, issues = braced._assess(revised, plan, sk, found)
    if args.get("taskChecks") and after.get("task", {}).get("declaredPassed") is not True:
        for group, rows in after["task"].get("checks", {}).items():
            for row in rows:
                if row.get("passed") is not True:
                    fields = {k: row[k] for k in ("joint", "frame", "direction") if k in row}
                    return dict(note, why="task", failedCheck=group, **fields)
        return dict(note, why="task")
    if not after["passed"]:
        return dict(note, why="geometry")
    if not braced._preserved(before, after):
        return dict(note, why="contactOrScore")
    if not motion_fixes.safer(before, prior, after, issues):
        for row in issues:
            matches = [was for was in prior if motion_fixes.same(row, was)]
            if not matches and row["severity"] != "error":
                matches = [was for was in prior if motion_fixes._same_subject(row, was)]
                if not matches:
                    continue
            if not any(motion_fixes._no_worse(row, was) for was in matches):
                return dict(note, why="evidence", failedCheck=row["kind"], frame=int(row["frames"][0]))
        return dict(note, why="evidence")
    if after["interaction"]["counts"]["warning"] > before["interaction"]["counts"]["warning"]:
        return dict(note, why="warnings")
    if _single(args):
        failed = motion_seat_back.protect(old, new)
        if failed:
            return failed
        note.update(motion_seat_back.describe(old, new, next_seat))
    return note


def select(args, stepped, base, frames, sourced, sk, result, progress):
    """One proposal and one final solution, with no recursion into solved, keyframe or repair trials."""
    def skip(why, **info):
        info.pop("edits", None)
        if "afterDepthMetres" in info:
            info["trialDepthMetres"] = info.pop("afterDepthMetres")
            for key in ("footChangeMetres", "comChangeMetres", "supportedFrames"):
                info.pop(key, None)
        info.pop("interpolatedHands", None)
        info.pop("preservedApproach", None)
        fix = FIX.get(info.get("failedCheck"), FIX.get(why, FIX["scope"]))
        report = dict(info, kept=False, why=why, fix=fix)
        return args, dict(stepped, seatFitReport=report), result

    if frames > 360:
        return skip("budget")
    if (base is not None or sourced or any(args.get(k) for k in (
            "draft", "objects", "partners", "hovers", "rides", "ballistic", "tempo", "speech", "continues", "chains",
            "surfaceFit", "graspFit", "surfaceChecks", "sequence"))
            or any(args["layers"].get(k) for k in ("bracedSteps", "passageFit", "panelReach", "protectTouches"))
            or any(p.get("way") or p.get("hit") for p in args["poses"])):
        return skip("scope")
    checks = args.get("taskChecks", {})
    if (any(c["joint"].endswith("-hand") or c.get("object") for c in args.get("contacts", ()))
            or any("-hand" in k for p in args["poses"] for k in p.get("support", ()))
            or any(checks.get(k) for k in ("holds", "touches", "bodyTouches", "passages"))
            or any("hand" in c.get("joint", "") for c in checks.get("places", ()))
            or any("hand" in k for c in checks.get("supports", ()) for k in c.get("via", ()))):
        return skip("contact")
    if _single(args):
        motion_geometry_cache.reserve(seatFit=2)
    try:
        progress("solving bodies, hands and contacts")
        candidate, note = _plan(args, stepped, sk, *result[:2])
        if candidate is None:
            return skip(**note)
        progress("rebuilding joint and contact tracks")
        arms = None if args["layers"].get("phrasing") else {}
        revised, plan = candidate
        revised, plan, found = keys._solved(revised, plan, None, frames, {}, sk, progress, soft_arms=arms)
        if not np.isfinite(found[0]).all() or not np.isfinite(found[1]).all():
            return skip("numeric")
        stage = _stage(args, sk, *result[:2])
        seat, _ = geometry.measure(stage)
        found, restored = motion_seat_hang.restore(stage, seat, plan, found)
        plan, found = _finish(revised, plan, sk, found, arms)
        evidence = _audit(args, stepped, sk, (*result[:2], None, *result[3:]),
                          revised, plan, (*found[:2], None, *found[3:]))
        note.update(evidence)
        if "why" in note:
            return skip(**note)
        return revised, dict(plan, seatFitReport=dict(note, kept=True, freeSwing=list(restored))), found
    except _Budget:
        return skip("budget")
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return skip("numeric")
