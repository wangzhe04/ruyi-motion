"""Choose review stills from the delivered motion, without interpreting the name of an action.

A small number of measured events and authored boundaries get priority. Fill
the remaining slots at the largest deviations from a linearly reconstructed
pose. A selected frame is a place to look, never credit for completing a task.
"""
import math

import numpy as np


def window(args, count):
    """The half-open range of source frames in the requested time window."""
    rate = args.get("sourceFps", 30)
    start = args.get("start", 0)
    first = max(0, math.ceil(start*rate-1.e-9))
    end = min(count, math.ceil((start+args["seconds"])*rate-1.e-9)) if "seconds" in args else count
    if args.get("film"):
        from plugin import review_times
        times = review_times(args, count)
        end = min(end, math.floor(times[-1]+1.e-9)+1) if times else first
    if first >= end:
        raise ValueError("keyMoments needs at least one source frame in this interval. Check start, seconds and sourceFps.")
    return first, end


def _body(stage, span):
    """Pose, heading and gaze. Count global travel once, not once per joint."""
    hips = stage.root[span]
    tracks = [hips-hips[0]]
    for name in ("Head", "Chest", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
                 "LeftShin", "RightShin", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"):
        if name in stage.names:
            tracks.append(stage.joint(name)[span]-hips)
    for name, reach in (("Head", .34), ("Chest", .25), ("Hips", .22)):
        if name in stage.names:
            tracks.append(stage.turn(name)[span, :, 2]*stage.size*reach)
    return np.column_stack(tracks)/stage.size


def _props(stage, span):
    """Store a bounded number of active prop tracks, including turns about a fixed hinge."""
    ranks = []
    for name, (turn, at) in stage.moving.items():
        x, r = at[span], turn[span]
        if len(x) < 2:
            continue
        reach = np.linalg.norm((x-x[0])/stage.size, axis=1)
        spin = np.linalg.norm(r-r[0], axis=(1, 2))*.16
        strength = float(np.hypot(reach, spin).max())
        if strength > .02:
            ranks.append((-strength, name))
    for _, name in sorted(ranks)[:4]:
        turn, at = stage.moving[name]
        x, r = at[span], turn[span]
        yield name, np.column_stack(((x-x[0])/stage.size, .16*(r-r[0]).reshape(len(r), 9)))


def _residual(track, a, b):
    if b-a <= 1:
        return np.empty(0)
    t = np.arange(1, b-a)[:, None]/(b-a)
    delta = track[a+1:b]-track[a]-t*(track[b]-track[a])
    return np.einsum("ij,ij->i", delta, delta)


def _fill(track, chosen, budget, first):
    """Progressive reconstruction. Keep work linear in the clip length for a fixed budget."""
    while len(chosen) < budget:
        best, at = (-1., -1, 0), None
        frames = sorted(chosen)
        for a, b in zip(frames, frames[1:]):
            cost = _residual(track, a-first, b-first)
            if not len(cost):
                continue
            # A very shallow turn can otherwise spend every frame on numerical noise.
            i = int(np.argmax(cost.round(10)))
            error = round(float(cost[i]), 10)
            if error < 1.e-6:
                error, i = 0., (b-a)//2-1
            rank = error, b-a, -a
            if rank > best:
                best, at = rank, a+i+1
        if at is None:
            break
        chosen[at] = dict(frame=at, cue="poseChange" if best[0] else "interval")


def _markers(stage, span, props, measured, fps):
    """Order by type of evidence. Sample full swings, never manufacture an extra step from a pivot."""
    a, b = span.start, span.stop
    if measured is not None:
        swings = [(lo, peak, hi) for lo, peak, hi in measured.swings if a <= lo <= peak < hi < b]
        for lo, peak, hi in swings[-2:]:
            yield dict(frame=int(peak), cue="swing", landingFrame=int(hi))
    from motion_picture_issues import _sit
    seat = _sit(stage, a, b-1, fps)
    if seat:
        yield dict(frame=seat[0], cue="seatNear")
    # Hold windows are authored, even when recorded on a rigid prop. They
    # can be reviewed here when actual skin contact was absent or uncertain.
    for obj in stage.objects:
        if obj["name"] not in stage.moving:
            continue
        for hold in obj.get("held", ()):
            for key, tag in (("startFrame", "holdStart"), ("endFrame", "release")):
                f = hold[key]
                if a < f < b-1:
                    yield dict(frame=f, cue=tag, object=obj["name"], part=hold["joint"])
    if seat:
        yield dict(frame=seat[1], cue="descent")
    for name, track in props:
        cost = _residual(track, 0, b-a-1)
        if len(cost) and cost.max() > .02**2:
            yield dict(frame=a+1+int(np.argmax(cost.round(10))), cue="propChange", object=name)
    if measured is not None:
        for event in measured.events:
            if event["focus"] == "level" and a < event["frame"] < b-1:
                yield dict(frame=int(event["frame"]), cue="levelChange", foot=event["foot"])
    for row in stage.contacts:
        if a < row["startFrame"] < b-1 and row.get("object") in stage.moving:
            yield dict(frame=row["startFrame"], cue="contactStart", part=row["joint"], object=row["object"])


def select(stage, args, landings):
    """Return a sorted list plus small, explicit evidence about selection and locomotion."""
    first, end = window(args, stage.n)
    budget = min(args["keyMoments"], end-first)
    span = slice(first, end)
    chosen = {f: dict(frame=f, cue="boundary") for f in (first, end-1)}
    rate = args.get("sourceFps", 30)
    # Landing thresholds are calibrated at 30 fps. Keep other rates unmeasured.
    measured = landings if rate == 30 else None
    props = list(_props(stage, span))
    if budget > 3:
        for mark in _markers(stage, span, props, measured, rate):
            if len(chosen) >= budget-1:
                break
            f = mark["frame"]
            # Two true swings stay separate. Avoid near-duplicates of them.
            if f not in chosen and (mark["cue"] == "swing" or min(abs(f-t) for t in chosen) >= 3):
                chosen[f] = mark
    if len(chosen) < budget:
        track = np.column_stack([_body(stage, span), *(p for _, p in props)])
        _fill(track, chosen, budget, first)
    frames = sorted(chosen)
    steps = None
    if measured is not None and measured.support[span].any():
        rows = [row for row in measured.events if first <= row["frame"] < end]
        travel = sorted({int(row["frame"]) for row in rows if row["focus"] == "travel"})
        uncertain = {row["frame"] for row in rows if row["focus"] == "uncertain"}-set(travel)
        steps = dict(count=len(travel), landingFrames=travel[:16], uncertain=len(uncertain))
        if len(travel) > 16:
            steps["truncated"] = True
    return frames, dict(startFrame=first, endFrame=end, selected=[chosen[f] for f in frames], levelTravel=steps,
                        note="Review cues only. Hold and contact times are declarations. Level travel counts measured landing frames, excluding pivots and changes of level.")
