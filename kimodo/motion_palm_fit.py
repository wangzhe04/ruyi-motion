"""Read-only pickup alternatives. Ship the original animation, even when a proposal passes.

The hand planner only produces a candidate. Compare the actual solutions and
measure the two support patches on the solved transfer before publishing it.
"""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from compose import skeleton
import motion_fixes
import motion_geometry_cache
import motion_grasp as grasp
from motion_grasp_fit import _Take, _goals
import motion_interaction
import motion_keys as keys
import motion_keys_solve as solver
import motion_palm_author as author
import motion_palm_transfer as transfer
import motion_rules


def _carry(original, proposed, plan):
    """Compare the real box, including interpolation of the wrist after the last object key."""
    obj, solid, bind = plan["load"], plan["solid"], plan["holdFrame"]
    centres = [author.observed_centres(s, obj, solid) for s in (original, proposed)]
    distance = np.linalg.norm(centres[1] - centres[0], axis=1) * 1000
    delta = original.moving[obj][0].swapaxes(-2, -1) @ proposed.moving[obj][0]
    degrees = np.degrees(Rotation.from_matrix(delta).magnitude())
    if not np.isfinite(distance + degrees).all():
        raise ValueError("The load's solved trajectory is incomplete.")
    peak = int(np.argmax(distance[bind:])) + bind
    return dict(
        peakCentreMm=round(float(distance[peak]), 5),
        peakFrame=peak,
        atGripMm=round(float(distance[bind]), 5),
        endMm=round(float(distance[-1]), 5),
        peakTurnDegrees=round(float(degrees.max()), 7),
    )


def _summary(take, receipt, plan):
    test = dict(
        joint="left-hand" if plan["hand"] == "leftHand" else "right-hand",
        object=plan["load"],
        onSolid=plan["solid"],
        startFrame=plan["holdFrame"],
        endFrame=take.stage.n,
        evidence="palmBelow",
    )
    touch = grasp.Study(take.stage, [test], collect=True).test(test)
    start, hold = plan["contactFrom"], plan["holdFrame"]
    objects = receipt["interaction"].get("propSupport", {}).get("objects", ())
    pickup = next((o["pickup"] for o in objects if o.get("object") == plan["load"] and o.get("pickup")), {})
    summary = dict(
        geometryPassed=receipt["passed"],
        declaredPassed=receipt["task"]["declaredPassed"],
        score=receipt["interaction"]["score"],
        warnings=len(receipt.get("warnings", ())),
        counts=receipt["interaction"]["counts"],
        heldFrames=take.stage.n - hold,
        palmFrames=touch.get("withinFrames"),
        contactFrom=start,
        pickup={k: pickup[k] for k in ("startFrame", "firstReachFrame", "gapAtStartMetres", "fix") if k in pickup},
    )
    projection = touch.get("palmProjection", {})
    summary["centredFrames"] = projection.get("insideFrames")
    if "leastMarginMetres" in projection:
        summary["leastMarginMetres"] = projection["leastMarginMetres"]
    return summary


def _reject(before, old, after, new, result):
    trial = result["after"]
    if not trial["geometryPassed"] or trial["counts"]["error"]:
        return "The proposed hand cannot clear the scene or meet its targets."
    if trial["declaredPassed"] is False or after["task"]["unmeasured"]:
        return "The new take could not verify every original task and surface goal."
    if trial["palmFrames"] != trial["heldFrames"] or trial["centredFrames"] != trial["heldFrames"]:
        return "The solved palm does not support the box centre through the hold."
    pickup = trial["pickup"]
    if "firstReachFrame" not in pickup or pickup["firstReachFrame"] > pickup["startFrame"] or pickup.get("fix"):
        return "The box starts moving before the hand arrives, or its pickup could not be verified."
    if not result["transfer"]["passed"]:
        return result["transfer"]["why"]
    change = result["carry"]
    if change["peakTurnDegrees"] > 0.001:
        return "The solved box would change orientation. Keep the original turn."
    if result["mode"] in ("pickup", "delayLift") and (
        change["peakCentreMm"] > 1000 * grasp.BAND or change["atGripMm"] > 0.001 or change["endMm"] > 0.5
    ):
        return "The held box would move too far from its solved path. Retain its pickup, carry and end position."
    if trial["warnings"]:
        return "Resolve the proposed take's warning before using these edits. " + after["warnings"][0]
    if trial["counts"]["warning"] > before["interaction"]["counts"]["warning"]:
        return "The trial adds an interaction warning. Inspect posture and timing."
    if why := _goals(before, after):
        return why
    if not motion_fixes.safer(before, old, after, new):
        return "The proposal loses earlier evidence or worsens geometry. Keep the original targets."
    if result["beforeTransfer"]["passed"] and result["before"]["centredFrames"] == result["before"]["heldFrames"]:
        return "The existing pickup already has coverage through the transfer and hold. Keep the original."


@motion_geometry_cache.remember("palmPickup")
def _propose(request, sk):
    mode = request["graspFit"]
    result = dict(mode=mode, tested=False, recommended=False, edits=[])
    # Keep this isolated from both solve caches. A trial must never become the
    # input to a different alternative or the delivery's own verification.
    caches = [(c, c.copy()) for c in (solver.SOLVED, motion_interaction.KNOWN)]
    try:
        held = [o["name"] for o in request.get("objects", ()) if o.get("held")]
        if len(held) != 1:
            return dict(result, why="Choose a single held shelf load and supply its box collision part.")
        if request.get("draft") or keys.sources(request) or any(k in request for k in ("base", "continues", "partners", "speech")):
            return dict(result, why="Use a standalone keyframe take without clips, partners or speech.")
        if request.get("layers", {}).get("seatFit") or request.get("layers", {}).get("lapFit"):
            return dict(result, why="Keep automatic seating edits separate from a pickup proposal.")
        args = deepcopy(request)
        for k in ("graspFit", "surfaceFit", "wait", "priority", "idempotencyKey", "expectedSources"):
            args.pop(k, None)
        args.setdefault("frames", keys.length(args))
        first = _Take(deepcopy(args), sk)
        plan = author.propose(
            args,
            held[0],
            observed=first.stage,
            newDraw=mode in ("draw", "restage"),
            moveStart=mode == "restage",
            delayLift=mode == "delayLift",
            keep="loadYaw",
        )
        if not plan["planned"]:
            return dict(result, why=plan["why"], frame=int(plan.get("frame", 0)))
        result.update(
            object=plan["load"],
            hand=plan["hand"],
            shelf=plan["shelf"],
            holdFrame=plan["holdFrame"],
            startMoved=bool(plan["centreMovedMm"]),
            liftDelayed=bool(plan["liftDelayed"]),
        )
        candidate = plan["candidate"]
        if keys.prepared(candidate) != candidate:
            return dict(result, why="This expanded request would change on resubmission. Use explicit frame controls.")
        trial = _Take(deepcopy(candidate), sk)
        before, old = first.judge()
        after, new = trial.judge()
        result.update(
            tested=True,
            before=_summary(first, before, plan),
            after=_summary(trial, after, plan),
            carry=_carry(first.stage, trial.stage, plan),
            beforeTransfer=transfer.measure(first.stage, plan),
            transfer=transfer.measure(trial.stage, plan),
        )
        if why := _reject(before, old, after, new, result):
            return dict(result, why=why)
        result["exportTransfer"] = transfer.measure(transfer.exported(trial.stage), plan)
        if not result["exportTransfer"]["passed"]:
            return dict(result, why="The saved box track loses support or clearance after rounding. Leave more margin.")
        if motion_rules.rule() >= 62:
            import motion_grasp_mesh
            hand = "left-hand" if plan["hand"] == "leftHand" else "right-hand"
            if why := motion_grasp_mesh.review(result, trial.stage, hand, plan["load"]):
                return dict(result, why=why)
        scope = plan["edits"]
        field = plan["hand"]
        was = {p["frame"]: p.get(field) for p in args["poses"]}
        scope["changedHandFrames"] = [p["frame"] for p in candidate["poses"] if was.get(p["frame"]) != p.get(field)]
        return dict(
            result,
            edits=[scope],
            candidate=candidate,
            recommended=True,
            why="The trial covers the transfer and hold. Compare the score and changed fields. Resubmit candidate to use it.",
        )
    except (ValueError, ArithmeticError, LookupError, TypeError) as error:
        return dict(result, why="The shelf pickup could not be verified. " + str(error)[:230])
    finally:
        for cache, prior in caches:
            cache.clear()
            cache.update(prior)


def propose(args):
    if motion_rules.rule() < 56:
        return dict(tested=False, recommended=False, edits=[], why="Pickup proposals require rules 56 or later.")
    return _propose(args, skeleton(77))
