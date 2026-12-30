"""Experimental wrist-only key proposals and bounded inter-key arm compensation. Off by default."""
import copy

import numpy as np

import motion_body_touch as touch
import motion_seat_geometry as seat_geometry
import motion_seat_review as review

from motion_lap_path import curve
from motion_lap_geometry import gaps, Sweep


def inspect(stage, sides, first):
    """Never infer permission from bodyTouches, seats or contact geometry alone."""
    q = stage.args or {}
    if not sides or set(sides)-{"left", "right"} or len(sides) != len(set(sides)):
        return None, "requestSides"
    if stage.n > 360 or first < 0 or stage.n-first < 6:
        return None, "window"
    if (any(q.get(field) for field in ("draft", "base", "partners", "objects", "hovers", "rides", "chains", "ballistic",
                                     "tempo", "sequence", "speech", "continues", "surfaceFit", "graspFit"))
            or any(part.carrier for part in stage.placed)
            or any(row.get("hit") or row.get("way") or row.get("pose") for row in stage.poses)
            or any(q.get("layers", {}).get(field) for field in ("seatFit", "panelReach", "protectTouches", "bracedSteps",
                                                              "passageFit", "phrasing"))):
        return None, "scope"
    seat, why = seat_geometry.measure(stage)
    if why:
        return None, why
    if first < max(seat.still, seat.fixed) or stage.n-seat.fixed > 170:
        return None, "window"
    # A seated hand proposal is not a way to waive existing seat checks.
    if review.check_seat(stage, seat)[1]:
        return None, "initialSeat"
    agents = {s+"-"+joint for s in sides for joint in ("hand", "elbow")}
    demands = q.get("taskChecks", {})
    for name in ("places", "relative"):
        if any(r.get("joint") in agents and r.get("endFrame", r.get("frame", -1)+1) > seat.fixed for r in demands.get(name, ())):
            return None, name
    if (any(demands.get(field) for field in ("holds", "touches", "passages"))
            or any(c.get("joint") in agents or c.get("object") for c in q.get("contacts", ()))
            or any(c.get("part") in agents for c in q.get("surfaceChecks", ()))
            or any("hand" in name for r in demands.get("supports", ()) for name in r.get("via", ()))
            or any("-hand@" in item for p in stage.poses for item in p.get("support", ()))):
        return None, "contact"
    for c in demands.get("bodyTouches", ()):
        if c.get("joint") in agents and (c.get("part") != c["joint"].split("-")[0]+"-leg"
                or c.get("evidence", "skin") not in ("skin", "palm")):
            return None, "bodyTouch"
    cases = {}
    for side in sides:
        name = side+"Hand"
        written = [p for p in stage.poses if p["frame"] >= seat.fixed and name in p]
        if len(written) < 2 or len(written) > 12 or written[-1]["frame"] != stage.n-1:
            return None, "handKeys"
        if any(any(key in p[name] for key in ("thumb", "wristDegrees", "wristSideDegrees", "anchor", "relax", "place")) or
               p[name].get("space", "world") != "world" or "position" not in p[name] for p in written):
            return None, "handControl"
        if any(p[name].get("palm") != "down" for p in written):
            return None, "palmControl"
        frames = [p["frame"] for p in written]
        previous = max((t for t in frames if t <= first), default=-1)
        if previous < 0 or first-previous > 12:
            return None, "noLandingAnchor"
        observed = list(touch._measure(stage, side, side, np.arange(seat.fixed, stage.n), {"leg"}))
        if any(item[5] for _, f, item in observed):
            return None, "forearm"
        if all(item[1] and not item[4] for _, f, item in observed if f >= first):
            continue
        near = np.array([bool(item[0] or item[4]) for _, f, item in observed])
        settled = next((seat.fixed+int(a) for a, b in seat_geometry.runs(near) if b-a >= 3 and b+seat.fixed >= previous), first)
        early = min(settled, previous)
        keys = [frame for frame in frames if frame >= early]
        if not keys or len(keys) > 6:
            return None, "budget"
        delta = gaps(stage, side, np.array(keys))
        if not np.isfinite(delta).all() or delta[:, 0].max() > 20.*stage.size or delta[-1, 1] < -35.*stage.size:
            return None, "outsideLap"
        cases[side] = dict(frames=frames, landing=previous, early=early, keys=keys)
    return (seat, cases), None if cases else "alreadyResting"


def bend(q, choices):
    revised = copy.deepcopy(q)
    for row in revised["poses"]:
        f = row["frame"]
        for side, angles in choices.items():
            if f in angles and angles[f]:
                hand = row[side+"Hand"]
                if "wristDegrees" in hand:
                    raise ValueError("Cannot replace a wrist target.")
                hand["wristDegrees"] = int(angles[f])
    return revised


def suggest(stage, sides, first, solve):
    """Bounded preliminary solves. The final replay and assessment belong to the caller."""
    scope, why = inspect(stage, sides, first)
    if why:
        return None, dict(why=why, attempts=0)
    seat, candidates = scope
    probe = -24
    calibration = bend(stage.args, {s: dict.fromkeys(spec["keys"], probe) for s, spec in candidates.items()})
    test = solve(calibration)
    details, choices = {}, {}
    for side, spec in candidates.items():
        options, active = {}, {}
        for f in spec["keys"]:
            sweep = Sweep.from_trial(stage, test, side, f, probe)
            angle, costs = sweep.choose(f >= spec["landing"])
            if angle is None:
                return None, dict(why="noFreeWristAngle", joint=side+"-hand", frame=f, attempts=1)
            active[f] = angle
            options[f] = dict(angle=angle, alternatives=len(costs))
        choices[side] = active
        details[side] = options
    proposal = bend(stage.args, choices)
    current = solve(proposal)
    frames = np.arange(seat.fixed, stage.n)
    offsets = {}
    for side, spec in candidates.items():
        matrix = np.zeros((stage.n, 3))
        heights = gaps(current, side, frames)
        near = frames >= spec["early"]
        pad = frames >= first
        try:
            delta = curve(stage.size, frames, seat.fixed+4, spec["frames"], near, pad, heights)
        except ValueError:
            return None, dict(why="noFreePath", joint=side+"-hand", attempts=2, bends=details)
        matrix[frames, 1] = delta
        if abs(delta).max() > .001:
            offsets[side] = matrix
    info = dict(bends=details, attempts=3, peakBetweenMM={side: abs(v).max() for side, v in offsets.items()})
    return (proposal, offsets), info
