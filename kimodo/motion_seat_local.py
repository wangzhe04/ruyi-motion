"""Keep the approach to a sit local even when an authored hand changes coordinate spaces."""
import numpy as np


def onset(seat):
    return max(0, min(seat.first, seat.touch-15))


def retain_journeys(original, proposed, seat, edits):
    """Reuse solved walks that end strictly before the first changed anchor.

    Expanding the same steps with a later sit height can choose a different
    heel pitch during swing. Preserve complete earlier journeys before
    computing residuals. Never splice a swing, a turn or a changing pose.
    """
    before, after = original.get("gait", ()), proposed.get("gait", ())
    if not before or len(before) != len(after):
        return proposed
    stop = min(onset(seat), min((e["frame"] for e in edits), default=seat.touch)-1)
    def windows(rows):
        return [(g["startFrame"], g["endFrame"]) for g in rows]
    if stop <= 0 or windows(before) != windows(after):
        return proposed
    def frames(plan):
        return [p["frame"] for p in plan["poses"] if p["frame"] <= stop]
    if frames(original) != frames(proposed):
        return proposed
    return dict(proposed, gait=[a if a["endFrame"] <= stop else b for a, b in zip(before, after)])


def localize(original, proposed, stage, seat):
    """Compare nominal hand paths on the original body, before arm IK.

    A late pelvis key alters the interpolation between body-relative and world
    targets, even when the solver's actual hip offset is restricted to the final
    descent. Cancel this effect before the seat window. Fade to the new trajectory
    during the descent and never apply the compensation at an explicit target.
    """
    import motion_seat_advice as advice
    import motion_keys_solve as solver
    start, end = onset(seat), seat.touch
    if not start or end-start < 4:
        return proposed, []
    n = stage.n
    clocks = solver.Solver(proposed, None, n, {})
    anchors = {}
    for side in ("left", "right"):
        where = set()
        for p in stage.poses:
            h = p.get(side+"Hand", {})
            if "position" not in h:
                continue
            k = p["frame"]
            where.add(clocks.arrival(side+"-arm", k) if h.get("space", "world") != "world" else k)
        if where:
            anchors[side] = sorted(where)
    if not anchors:
        return proposed, []
    inputs = dict(stage.tracks, posed_joints=stage.xyz/stage.size, root_positions=stage.root/stage.size)
    before = advice._path(original, n, inputs)
    after = advice._path(proposed, n, inputs)
    added = dict(proposed.get("_panelReach", {}))
    changes = []
    for side, times in anchors.items():
        if side not in before or side not in after:
            continue
        offset = before[side]-after[side]
        peak = float(np.linalg.norm(offset[:start], axis=1).max())
        if peak <= .002:
            continue
        if not np.isfinite(offset).all() or peak > .14:
            raise ValueError("The nominal hand path cannot be localized.")
        u = np.clip((np.arange(n)-start)/(end-start), 0., 1.)
        offset *= (1.-u*u*u*(10.+u*(6.*u-15.)))[:, None]
        for f in times:
            if 0 <= f < n:
                offset[f] = 0.
        added[side] = offset+added.get(side, 0.)
        changes.append(dict(joint=side+"-hand", peakMetres=round(peak*stage.size, 6)))
    return (dict(proposed, _panelReach=added) if changes else proposed), changes


def approach(old, new, seat):
    """Reject a correction that moves an earlier joint by over 1 reference cm."""
    cut = onset(seat)
    if cut == 0:
        return {}
    errors = np.linalg.norm(old.xyz[:cut]-new.xyz[:cut], axis=-1)
    if not np.isfinite(errors).all():
        return dict(why="numeric")
    f, j = np.unravel_index(np.argmax(errors), errors.shape)
    peak = float(errors[f, j])
    report = dict(approachEndFrame=cut, approachPeakMetres=round(peak, 7))
    if peak > .01*old.size:
        return dict(report, why="approach", frame=int(f), joint=old.names[j])
    return report
