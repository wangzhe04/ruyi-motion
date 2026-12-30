"""Guard upper-torso proximity to fixed backrests across an opt-in seat adjustment."""
import numpy as np
import motion_seat_geometry as geometry


def compare(a, b, frames, n, windows=()):
    """Compare measured, signed upper-torso distances in metres. Frame windows are half-open."""
    if not len(a) or not np.isfinite([a, b]).all():
        return dict(why="back", frame=0)
    was, now = abs(a) <= .005, abs(b) <= .005
    required = frames >= n-30
    for start, end in windows:
        required |= (frames >= start) & (frames < end)
    # A crossing may briefly pass through the proximity band on its way
    # into an invalid deep hold. Only that transient may move earlier or
    # later. Never reduce the total evidence, or move a protected window.
    transit = np.zeros(len(a), dtype=bool)
    for i, j in geometry.runs(was):
        if j < len(a) and a[j] < -.005:
            transit[i:j] = True
    lost = was & ~now
    worse = b < np.minimum(a, 0.)-.0001
    failed = worse | (lost & (required | ~transit | (now.sum() < was.sum())))
    if failed.any():
        f = int(np.argmax(failed))
        return dict(why="back", frame=int(frames[f]), betweenFrames=bool(frames[f] % 1),
                    beforeMetres=round(float(a[f]), 7), afterMetres=round(float(b[f]), 7))
    return {}


def check(before, after, windows=()):
    """Both stages have the same stationary scene. windows can supply additional protected intervals."""
    from motion_lap_fit import _back
    from motion_seat_kinematics import midframes
    backs = [obj for obj in before.placed if obj.kind == "back" and not obj.ghost]
    if not backs:
        return {}
    q = before.args or {}
    named = list(q.get("surfaceChecks", ())) + list(q.get("contacts", ()))
    for rows in q.get("taskChecks", {}).values():
        if isinstance(rows, list):
            named.extend(r for r in rows if isinstance(r, dict))
    for half in (False, True):
        x, y = (midframes(s) for s in (before, after)) if half else (before, after)
        frames = np.arange(x.n) + (.5 if half else 0.)
        for obj in backs:
            if obj.carrier:
                return dict(why="back", solid=obj.name)
            extra = [(r["startFrame"], r["endFrame"]) for r in named
                     if "startFrame" in r and "endFrame" in r and
                     obj.name in (r.get("solid"), r.get("surface"), r.get("object"))]
            tested = compare(_back(x, 0, obj), _back(y, 0, obj), frames, before.n, [*windows, *extra])
            if tested:
                return dict(tested, solid=obj.name)
    return {}


def _near(before, after, first, solid, size):
    """Report a sustained small air gap on the delivered quiet tail. Never a demand to recline."""
    if len(after) < 6 or not np.isfinite([before, after]).all() or np.min(after) <= .005:
        return {}
    near = after <= .05*size
    hi = len(after)
    lo = int(np.max(np.flatnonzero(~near), initial=-1))+1
    if hi-lo < 6:
        return {}
    i = lo+int(np.argmin(after[lo:hi]))
    return dict(solid=solid, frame=first+i, startFrame=first+lo, endFrame=first+hi,
                gapMetres=round(float(after[i]), 7), beforeGapMetres=round(float(before[i]), 7),
                hint="Sampled upper-back vertices only. Inspect the top edge before trying a recline. "
                     "Leave room for a shallow sit or forward transfer.")


def describe(before, after, seat):
    """One nearby fixed backrest on the final supported second. Before and after use the same frame."""
    from motion_lap_fit import _back
    first = max(seat.fixed, seat.still, after.n-30)
    notes = []
    for obj in before.placed:
        if obj.kind != "back" or obj.ghost or obj.carrier:
            continue
        b = _back(after, first, obj)
        if not np.isfinite(b).all() or np.min(b) <= .005:
            return {}
        if b[-1] > .05*after.size:
            continue
        # A nearby seat in another row may face the actor. Do not suggest
        # leaning toward a panel at the front or side of the pelvis.
        ahead = after.turn("Hips")[-1, ::2, 2]
        offset = after.root[-1, ::2]-obj.middle[::2]
        if ahead @ offset <= .5*np.linalg.norm(ahead)*np.linalg.norm(offset):
            continue
        a = _back(before, first, obj) if before is not after else b
        note = _near(a, b, first, obj.name, after.size)
        if note:
            notes.append(note)
    return dict(backNear=min(notes, key=lambda r: r["gapMetres"])) if notes else {}


def protect(before, after):
    """Keep the seat name distinct from the obstacle that blocked an uncommitted trial."""
    error = check(before, after)
    if not error:
        return {}
    rename = dict(solid="backSolid", beforeMetres="beforeGapMetres", afterMetres="trialGapMetres")
    return {rename.get(k, k): v for k, v in error.items()}
