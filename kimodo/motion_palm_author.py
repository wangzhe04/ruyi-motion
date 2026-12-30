"""One explicit, side-effect-free palm pickup proposal. Inputs must use Motion keyframe schema.

Never treat planned=True as a task result. Solve the proposal and check scene,
body, fingertip and support evidence before offering it to an author.
"""

from copy import deepcopy
import numpy as np

import motion_palm_draw as keyed
import motion_palm_plan as base
from motion_palm_plan import Incompatible, one


def observed_centres(stage, obj, on=None):
    """Get world centres of the actual rigid box, including an off-centre object origin."""
    import motion_load_clearance as clearance

    solid = one(
        (x for x in stage.placed.solids if not x.ghost and x.carrier == obj and x.shape == "box" and (on is None or x.name == on)),
        0,
        "Choose the directly carried solid box.",
    )
    r, p = stage.moving[obj]
    return clearance.Body(solid, {obj: (r, p - r @ stage.homes[obj])}).center.copy()


def _object(request, obj):
    return one((x for x in request.get("objects", ()) if x.get("name") == obj), 0, "Choose the load by object name.")


def _single_slab(request, source, support):
    """A part of a support graph cannot be silently substituted for its whole."""
    hold = one(source.get("held", ()), 0, "Use one terminal hand hold.")
    start = hold["startFrame"]
    checks = [
        x
        for x in request.get("taskChecks", {}).get("supports", ())
        if x.get("object") == source["name"] and x["startFrame"] <= start
    ]
    for x in checks:
        if x.get("via") or x.get("togetherWith"):
            raise Incompatible(
                x["startFrame"],
                "This pickup needs one directly supporting slab. Preserve the full support chain and use a separate plan.",
            )
    surfaces = {x["surface"] for x in checks}
    if len(surfaces) > 1 or (surfaces and support is not None and support not in surfaces):
        raise Incompatible(0, "Use the same single shelf as the original support checks.")


def _guards(request, proposal, *, newDraw, moveStart, delayLift):
    """Check the edit against the declared scope. Do not weaken or regenerate task checks."""
    raw = proposal["candidate"]
    limb = proposal["hand"]
    obj = proposal["load"]
    edited = _object(raw, obj)
    before = _object(request, obj)
    hold = before["held"][0]
    bind = hold["startFrame"]

    def retained(a):
        copy = deepcopy(a)
        item = _object(copy, obj)
        item["held"][0].pop("palmPose", None)
        if newDraw or delayLift:
            item.pop("keys", None)
        if moveStart:
            item.pop("origin", None)
            for body in copy["obstacles"]:
                if body["name"] == proposal["solid"]:
                    for k in ("boxMin", "boxMax"):
                        body.pop(k, None)
        rows = {}
        for row in copy["poses"]:
            hand = row.get(limb)
            if hand is not None:
                hand.pop("position", None)
                hand.pop("fingers", None)
                if not hand:
                    row.pop(limb)
            if set(row) != {"frame"}:
                rows[row["frame"]] = row
        copy["poses"] = rows
        return copy

    if retained(raw) != retained(request):
        raise Incompatible(
            bind, "This plan would change fields beyond the chosen hand and draw. Edit the remaining controls separately."
        )
    oldFrames = {p["frame"] for p in request["poses"]}
    if not oldFrames <= {p["frame"] for p in raw["poses"]}:
        raise Incompatible(bind, "Keep every original guide frame.")
    beforeBoxes = one((x for x in request["obstacles"] if x["name"] == proposal["solid"]), bind, "Use one source box.")
    afterBoxes = one((x for x in raw["obstacles"] if x["name"] == proposal["solid"]), bind, "Use one output box.")
    delta = np.subtract(afterBoxes["boxMin"], beforeBoxes["boxMin"])
    shift = np.subtract(edited.get("origin", [0] * 3), before.get("origin", [0] * 3))
    if (
        (np.max(np.abs(shift)) > 1.0e-7 and not moveStart)
        or np.max(np.abs(delta - shift)) > 1.0e-7
        or np.max(np.abs(np.subtract(afterBoxes["boxMax"], beforeBoxes["boxMax"]) - shift)) > 1.0e-7
    ):
        raise Incompatible(0, "Keep the actual box size and translate both corners with its origin.")
    if not (newDraw or delayLift) and before.get("keys") != edited.get("keys"):
        raise Incompatible(0, "This request does not allow a new or retimed object path.")
    import motion_keys_solve as solver

    def track(item):
        return solver.object_tracks([item], request["frames"])[obj][1][: bind + 1]

    oldTrack = track(before)
    newTrack = track(edited)
    if delayLift:
        delta = newTrack - oldTrack
        if np.max(np.abs(delta[:, ::2])) > 1.0e-6 or np.max(np.abs(delta[[0, -1], :])) > 1.0e-6:
            raise Incompatible(bind, "The original starting and pickup points and the horizontal track must be kept.")
    offsets = newTrack - oldTrack
    for row in request.get("taskChecks", {}).get("places", ()):
        f = row["frame"]
        tol = row.get("toleranceMetres", 0.02)
        if f <= bind and row.get("object") == obj:
            if np.linalg.norm(newTrack[f] - row["position"]) > tol + 1.0e-7:
                raise Incompatible(
                    f, "The proposed draw conflicts with the existing place check. Keep that position or use another draw."
                )
        if row.get("joint") == hold["joint"]:
            target = next((p.get(limb, {}).get("position") for p in raw["poses"] if p["frame"] == f), None)
            if target is not None and np.linalg.norm(np.subtract(target, row["position"])) > tol + 1.0e-7:
                raise Incompatible(
                    f, "This palm target conflicts with a declared hand position. Retain the position and choose another grip."
                )
    for check in request.get("taskChecks", {}).get("supports", ()):
        if check.get("object") != obj or check.get("surface") != proposal["shelf"]:
            continue
        first = check["startFrame"]
        last = min(check["endFrame"], bind + 1)
        if first >= last:
            continue
        solid = base.Solid(afterBoxes)
        slab = base.Solid(
            one((x for x in raw["obstacles"] if x["name"] == proposal["shelf"]), first, "Choose one supporting shelf.")
        )
        centres = solid.middle + newTrack[first:last] - newTrack[0]
        local = (centres - slab.middle) @ slab.turned
        extents = np.abs(slab.turned.T @ solid.turned) @ solid.half
        contained = check.get("containment")
        pad = extents if contained == "full" else (np.zeros(3) if contained == "center" else -extents)
        horizontal = np.max(np.abs(local[:, ::2]) + pad[::2] - slab.half[::2], axis=1)
        bad = np.flatnonzero(
            (horizontal > 1.0e-6) | (np.abs(local[:, 1] - extents[1] - slab.half[1]) > check.get("toleranceMetres", 0.005) + 1.0e-6)
        )
        if len(bad):
            raise Incompatible(
                first + bad[0], "The draw would lose a declared shelf support. Keep its window and choose a later pickup."
            )
    return dict(
        hand=limb,
        handFields=["position", "fingers", "held.palmPose"],
        insertedFrames=sorted({p["frame"] for p in raw["poses"]} - oldFrames),
        startShiftMetres=base.vector(shift),
        gripShiftMetres=base.vector(offsets[-1]),
        objectKeysChanged=before.get("keys") != edited.get("keys"),
        peakPreHoldChangeMm=round(float(np.linalg.norm(offsets, axis=1).max()) * 1e3, 4),
        yawChangeDegrees=proposal.get("estimatedYawChangeDegrees", 0.0),
    )


def propose(request, obj, *, on=None, support=None, newDraw=False, moveStart=False, delayLift=False, keep="loadYaw", observed=None):
    """Return a candidate using ordinary keyframe fields or a frame and an explanation.

    By default change only the designated hand controls. For a static object
    newDraw permits authoring a straight approach and pickup. moveStart also
    permits translating its initial placement, never the shelf. On a keyed draw
    delayLift separately permits retiming only the vertical pre-pickup component.
    An optional N x 3 observed array supplies the previous solved box centres.
    """
    try:
        if any(type(x) is not bool for x in (newDraw, moveStart, delayLift)):
            raise Incompatible(0, "Use explicit boolean edit permissions.")
        if moveStart and not newDraw:
            raise Incompatible(0, "Moving the starting box also requires permission to add a draw.")
        if keep not in ("loadYaw", "finalHand"):
            raise Incompatible(0, "Use loadYaw to retain object turn or finalHand to authorize a different turn.")
        source = _object(request, obj)
        _single_slab(request, source, support)
        if source.get("keys"):
            if newDraw or moveStart:
                raise Incompatible(0, "This object already has a path. Keep it with newDraw and moveStart both false.")
            if keep != "loadYaw":
                raise Incompatible(0, "Use loadYaw for an authored draw. This helper preserves its held turn.")
            if observed is not None and hasattr(observed, "moving"):
                observed = observed_centres(observed, obj, on)
            proposal = keyed.draw(request, obj, on=on, support=support, delayLift=delayLift, observed=observed)
        else:
            if delayLift:
                raise Incompatible(0, "Only an existing draw can have its vertical lift delayed.")
            layout = base.scene(request, obj, on=on, support=support)
            if newDraw and layout.lip > 0.0 and not moveStart:
                raise Incompatible(
                    0,
                    f"The centre is {layout.lip * layout.size * 1000.0:.1f} mm outside the shelf. Authorize a changed start separately or choose a supported rest.",
                )
            proposal = base.propose(request, obj, on=on, support=support, allow_draw=newDraw, keep=keep)
            if not proposal["planned"]:
                return proposal
            proposal["source"] = "unkeyed"
            proposal["liftDelayed"] = False
            if not moveStart:
                # Preserve even sub-micrometre input rounding on a locked start.
                target = _object(proposal["candidate"], obj)
                if "origin" in source:
                    target["origin"] = deepcopy(source["origin"])
                else:
                    target.pop("origin", None)
                proposal["candidate"]["obstacles"] = deepcopy(request["obstacles"])
        proposal["edits"] = _guards(request, proposal, newDraw=newDraw, moveStart=moveStart, delayLift=delayLift)
        proposal["keep"] = keep
        proposal["requiresSolve"] = True
        return proposal
    except Incompatible as e:
        return dict(planned=False, frame=e.frame, why=str(e))
    except (KeyError, ValueError, IndexError, TypeError, AttributeError) as e:
        return dict(planned=False, frame=0, why=f"Check the terminal hold, world targets and rigid box layout ({e}).")
