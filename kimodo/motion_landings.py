"""Evidence of travelling by foot, from delivered skin and body tracks at 30 fps.

A slowing ankle is not proof of a landing. A step needs its own lift, changed
support and a body moving along the step. All thresholds use reference metres.
Measure the take once so that a narrow check can use support on both sides of it.
"""
from dataclasses import dataclass

import numpy as np


TOUCH, CLEAR = .010, .020
STILL = .005
CHANGE = .10
PROGRESS = .05
DRAG = .10
SAMPLE_LIMIT = 12


@dataclass
class Trace:
    events: list
    support: np.ndarray
    # For review only. The landing counts and public event format stay unchanged.
    swings: tuple = ()


def lengths(x):
    return np.linalg.norm(x, axis=-1)


def spans(mask):
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def stance(height):
    """Two low samples make contact. Two high samples break it. Keep the first sample of each pair."""
    low, high = height <= TOUCH, height > CLEAR
    on = np.empty(len(height), bool)
    active = low[0]
    for f in range(len(height)-1):
        if low[f] and low[f+1]:
            active = True
        if high[f] and high[f+1]:
            active = False
        on[f] = active
    on[-1] = active
    return on


def lowest(y):
    return np.partition(y, 2, axis=1)[:, :3].mean(axis=1)


def floors(stage):
    """Horizontal top faces and the moving frames they belong to. Several treads may share one platform."""
    surfaces, moving = [], {}
    for solid in stage.placed:
        if solid.kind != "floor" or solid.ghost or solid.shape != "box":
            continue
        tag = 0
        if solid.carrier is None:
            axis = np.broadcast_to(solid.turned, (stage.n, 3, 3))
            center = np.broadcast_to(solid.middle, (stage.n, 3))
        else:
            way = stage.placed.way(solid, stage.n)
            if way is None:
                continue
            turn, shift = way
            axis, center = turn @ solid.turned, turn @ solid.middle+shift
            if np.abs(turn-turn[0]).max() > 1e-7 or np.abs(shift-shift[0]).max() > 1e-7:
                tag = moving.setdefault(solid.carrier, (len(moving)+1, turn, shift))[0]
        if np.allclose(axis[:, :, 1], (0., 1., 0.), rtol=0., atol=1e-6):
            surfaces.append((tag, axis, center, solid.half, solid.name))
    return surfaces, moving


def relative(at, gap, level, bottom, zones, root, mass, moving, size):
    """Choose the support frame independently of speed. Remove platform travel, heave and yaw from the entire body together."""
    near = gap.min(2)
    on = np.stack([stance(h/size) for h in near.T], axis=1)
    base = np.take_along_axis(zones, gap.argmin(2)[:, :, None], axis=2)[:, :, 0]
    space = np.where(on[:, 0], base[:, 0], np.where(on[:, 1], base[:, 1], 0))
    # Feet on different moving supports, or one foot spanning two platforms, do not establish a common frame.
    conflict = (on[:, :, None] & (gap <= TOUCH*size) & (zones != space[:, None, None])).any(axis=(1, 2))
    space[conflict] = -1
    for tag, rotation, shift in moving.values():
        i = np.flatnonzero(space == tag)
        if not len(i):
            continue
        r, v = rotation[i], shift[i]
        for point in (root, mass):
            point[i] = np.einsum("ni,nij->nj", point[i]-v, r)
        at[i] = np.einsum("nskj,nji->nski", at[i]-v[:, None, None], r)
        level[i] -= v[:, 1, None, None]
        bottom[i] -= v[:, 1, None, None]
    return space


def foot(stage, side, floors, span):
    """Use the same heel, ball and toe material throughout the take. A toe can be on a tread while the heel overhangs."""
    import motion_skin
    part = side+"-foot"
    pts = motion_skin.all_of(part, stage.turned[span], stage.xyz[span], stage.size)
    skin = motion_skin.body()
    bind = skin["points"][skin["part"] == motion_skin.PARTS.index(part)]
    ankle, toes = (skin["bind"][stage.names.index(side.title()+joint), :3, 3] for joint in ("Foot", "ToeBase"))
    along = bind[:, [0, 2]] @ (toes-ankle)[[0, 2]]
    group = np.digitize((along-along.min())/np.ptp(along), [.35, .78])
    centers, gaps, levels, bottoms, zones = [], [], [], [], []
    for i in range(3):
        cap = pts[:, group == i]
        centers.append(pts[:, (group == i) & (bind[:, 1] < .013)].mean(1))
        y = cap[:, :, 1]
        gap = lowest(y)-stage.ground
        bottoms.append(gap)
        plane = np.full(len(pts), stage.ground, float)
        zone = np.zeros(len(pts), int)
        for tag, axis, center, half, _ in floors:
            local = (cap-center[span, None]) @ axis[span]
            inside = np.all(np.abs(local[:, :, [0, 2]]) <= half[[0, 2]], axis=2)
            top = center[span, 1]+half[1]
            distance = lowest(np.where(inside, y-top[:, None], np.inf))
            on = (distance >= -.015*stage.size) & (distance <= .025*stage.size) & (distance <= gap)
            gap = np.where(on, distance, gap)
            plane = np.where(on, top, plane)
            zone[on] = tag
        zones.append(zone)
        gaps.append(gap)
        levels.append(plane)
    return [np.stack(x, axis=1) for x in (centers, gaps, levels, bottoms, zones)]


def measure(stage):
    """SOMA77 has a skinned foot and a whole-body mass model. Keep other skeletons explicitly unmeasured."""
    import motion_flight
    import motion_skin
    if stage.n < 2 or not motion_skin.can(stage.sk, stage.tracks):
        return None
    surfaces, moving = floors(stage)
    # Keep only the three regional summaries across chunks, even for a long motion.
    pieces = []
    for start in range(0, stage.n, 128):
        feet = [foot(stage, side, surfaces, slice(start, start+128)) for side in ("left", "right")]
        pieces.append([np.stack(value, axis=1) for value in zip(*feet)])
    at, gap, level, bottom, zones = (np.concatenate(values) for values in zip(*pieces))
    root, mass = stage.root.copy(), motion_flight.mass(stage.xyz)
    space = relative(at, gap, level, bottom, zones, root, mass, moving, stage.size) if moving else np.zeros(stage.n, int)
    result = trace(at, gap, level, bottom, root, mass, stage.size, stage.ground, space)
    names = {tag: name for name, (tag, _, _) in moving.items()}
    for event in result.events:
        tag = space[event["frame"]]
        if tag > 0:
            event["platform"] = names[tag]
    return result


def movements(at, a, b):
    """Least displacement of heel, ball and their midpoint. A pivot through one of them is not a stride."""
    delta = at[b]-at[a]
    middle = (delta[0]+delta[1])/2
    return min(*lengths(delta[:2]), lengths(middle)), middle


def flights(foot, at, touch, steady, other, level, opposite, bottom, turn, root, mass, size, space):
    rests = list(spans(touch))
    if rests and rests[0][0]:
        # The foot was already in the air at the start of the source. We cannot establish its prior print.
        b = int(rests[0][0])
        yield dict(foot=foot, frame=b, focus="uncertain", why="No earlier support in the source.")
    for (previous, a), (b, end) in zip(rests, rests[1:]):
        # A stance from long before a slide cannot certify the takeoff. Allow 0.2 s for toe roll or settling.
        look = max(previous, a-7)
        before = np.flatnonzero(steady[look:a-1])+look+1
        after = np.flatnonzero(steady[b:min(end-1, b+7)])+b
        first, last = before[-1] if len(before) else a-1, after[0] if len(after) else b
        if space[first] < 0 or np.any(space[first:last+1] != space[first]):
            yield dict(foot=foot, frame=int(b), startFrame=int(a), endFrame=int(b)+1, focus="uncertain",
                       why="The two footprints do not share a stationary or moving surface.")
            continue
        same = np.abs(opposite[a:b]-level[a-1]) <= .03
        support = max((stop-start+1 for start, stop in spans(other[a:b-1] & same[:-1] & same[1:])), default=0)
        step, delta = movements(at, first, last)
        swing, _ = movements(at, a-1, b)
        way = delta/max(lengths(delta), 1e-9)
        pelvis, body = (float((p[last]-p[first]) @ way) for p in (root, mass))
        angle = abs(turn[last]-turn[first])
        rise = max(0., bottom[a:b].max()-max(level[a-1], level[b]))
        row = dict(foot=foot, frame=int(b), startFrame=int(a), endFrame=int(b)+1, liftMetres=round(float(rise*size), 4),
                   travelMetres=round(float(step*size), 4), turnDegrees=round(float(angle), 2), supportFrames=int(support),
                   pelvisAlongMetres=round(pelvis*size, 4), massAlongMetres=round(body*size, 4))
        if abs(level[a-1]-level[b]) > .03:
            row.update(focus="level", fromHeightMetres=round(float(level[a-1]*size), 4), toHeightMetres=round(float(level[b]*size), 4))
        elif not (len(before) and len(after) and support):
            row.update(focus="uncertain", why="Check both footprints and the opposite foot during the lift.")
        elif min(step, swing) >= CHANGE-1e-7 and min(pelvis, body) >= PROGRESS-1e-7:
            row.update(focus="travel")
        elif angle >= 20.:
            row.update(focus="turn")
        else:
            row.update(focus="adjust")
        yield row


def grounded(foot, at, touch, turn, size, gaps, plane, shared):
    """Identify pivots and drags that never released the sole. Ignore approach and departure at the ends of a swing."""
    close = (gaps[1:] <= TOUCH) & (gaps[:-1] <= TOUCH)
    speed = lengths(np.diff(at, axis=0))
    # Every supporting patch must slide. A foot rolling onto the toes can move its heel by several centimetres.
    drift = np.where(close, speed, np.inf).min(1)
    drift[~np.isfinite(drift)] = 0.
    moving = (drift > .001) | (np.abs(np.diff(turn)) > 2.)
    moving &= shared & (np.abs(np.diff(plane)) < .015)
    for start, end in spans(touch):
        for a, b in spans(moving[start:end-1]):
            a, b = start+a, start+b
            if b-a < 3:
                continue
            step = movements(at, a, b)[0]
            angle = abs(turn[b]-turn[a])
            if angle >= 15. and min(lengths(at[b]-at[a])) < .05:
                focus = "pivot"
            elif step >= .05 and drift[a:b].sum() >= .04:
                focus = "slide"
            elif angle >= 15.:
                focus = "pivot"
            else:
                continue
            yield dict(foot=foot, frame=int(b), startFrame=int(a), endFrame=int(b)+1, focus=focus,
                       travelMetres=round(float(step*size), 4), turnDegrees=round(float(angle), 2))


def trace(at, gap, level, bottom, root, mass, size, ground, space=None):
    """Positions in scene metres. Heights in gap and bottom are relative to the nearest tread and to the ground respectively."""
    at, root, mass = (p[..., [0, 2]]/size for p in (at, root, mass))
    height = gap/size
    floor = (np.take_along_axis(level, height.argmin(2)[:, :, None], axis=2)[:, :, 0]-ground)/size
    low = bottom.min(2)/size
    touch = np.stack([stance(height[:, j].min(1)) for j in range(2)], axis=1)
    # Stability is measured in the same patch on both frames. A raised heel cannot steady a foot.
    if space is None:
        space = np.zeros(len(at), int)
    shared = (space[1:] == space[:-1]) & (space[1:] >= 0)
    still = (lengths(np.diff(at, axis=0)) <= STILL) & shared[:, None, None]
    possible = touch & (height.min(2) >= -.015) & (space[:, None] >= 0)
    steady = ((height[1:] <= .015) & (height[:-1] <= .015) & still).any(2) & possible[1:] & possible[:-1]
    events = []
    for j, side in enumerate(("left", "right")):
        direction = at[:, j, 2]-at[:, j, 0]
        turn = np.degrees(np.unwrap(np.arctan2(direction[:, 0], direction[:, 1])))
        events.extend(flights(side, at[:, j], touch[:, j], steady[:, j], steady[:, 1-j], floor[:, j], floor[:, 1-j],
                              low[:, j], turn, root, mass, size, space))
        events.extend(grounded(side, at[:, j], touch[:, j], turn, size, height[:, j], floor[:, j], shared))
        if not touch[-1, j] and height[-1, j].min() <= TOUCH:
            events.append(dict(foot=side, frame=len(at)-1, focus="uncertain", why="An apparent landing at the end needs another sample."))
    events.sort(key=lambda r: r["frame"])
    swings = []
    for event in events:
        if event["focus"] != "travel":
            continue
        a, b = event["startFrame"], event["frame"]
        foot = 0 if event["foot"] == "left" else 1
        apex = a+int(np.argmax(low[a:b, foot]))
        swings.append((a, apex, b))
    return Trace(events, possible.any(1), tuple(swings))


def check(measured, row):
    """Classify by landing frame, with simultaneous landings counted once. Pivots and slides have no airborne landing."""
    start, end = row["startFrame"], row["endFrame"]
    if measured is None or not measured.support[start:end].any():
        return dict(row, passed=None, steps=None, stepFrames=[], why="No measured sole support in this window.")
    events = [r for r in measured.events if start <= r["frame"] < end]
    travel = sorted({r["frame"] for r in events if r["focus"] == "travel"})
    landings = {r["frame"] for r in events if r["focus"] not in ("pivot", "slide") and "startFrame" in r}
    unknown = {r["frame"] for r in events if r["focus"] == "uncertain"}-set(travel)
    result = dict(row, steps=len(travel), stepFrames=travel[:SAMPLE_LIMIT], landings=len(landings), uncertain=len(unknown), events=events[:SAMPLE_LIMIT])
    if len(events) > SAMPLE_LIMIT:
        result["eventCount"] = len(events)
    if unknown and len(travel) <= row["count"] <= len(travel)+len(unknown):
        result.update(passed=None, why="An unclear landing could change the count. Check the support before and after each lift.")
    elif len(travel) != row["count"]:
        result.update(passed=False, fix="Count level travel only. Check the walking window, the lift and the weight transfer over each new footprint.")
    else:
        result["passed"] = True
    return result


def _slip(stage, part, start, end, surface):
    """Follow identical skin vertices on one horizontal face. A fixed pivot rules out a drag even if the ankle and toe move."""
    import motion_skin
    first = previous = common = away = None
    total, peak, frame, close = 0., 0., start, 0
    for i in range(start, end, 128):
        span = slice(i, min(i+128, end))
        points = motion_skin.all_of(part, stage.turned[span], stage.xyz[span], stage.size)
        if surface is None:
            height = points[:, :, 1]-stage.ground
        else:
            _, axis, center, half, _ = surface
            points = (points-center[span, None]) @ axis[span]
            inside = (np.abs(points[:, :, [0, 2]]) <= half[[0, 2]]).all(2)
            height = np.where(inside, points[:, :, 1]-half[1], np.inf)
        near = (height >= -.015*stage.size) & (height <= TOUCH*stage.size)
        bottom = lowest(height)
        if np.any(bottom < -.015*stage.size):
            return None
        close += int(np.sum(bottom <= .005*stage.size))
        common = near.all(0) if common is None else common & near.all(0)
        if common.sum() < 3:
            return None
        at = points[:, :, [0, 2]]
        if first is None:
            first = at[0]
        reach = lengths(at-first).max(0)
        away = reach if away is None else np.maximum(away, reach)
        if previous is not None:
            at = np.concatenate((previous[0], at))
            near = np.concatenate((previous[1], near))
        previous = at[-1:], near[-1:]
        # Each interval can have a different supporting patch. Charge only the least motion of any near vertex.
        drift = np.where(near[1:] & near[:-1], lengths(np.diff(at, axis=0)), np.inf).min(1)
        total += float(drift.sum())
        if drift.max() > peak:
            peak, frame = float(drift.max()), i+int(drift.argmax())+int(i == start)
    limit = DRAG*stage.size-1e-7
    if close < 2 or total < limit or away[common].min() < limit:
        return None
    return dict(surface=surface[-1] if surface is not None else "ground", pointCount=int(common.sum()),
                peakFrame=frame, driftMetres=round(total, 4))


def drags(stage, *, window=None, measured=...):
    """Large sustained displacement of a sole on one surface. Independent of the ankle-based slide and skate score."""
    lo, hi = window or (0, stage.n)
    if hi-lo < 4:
        return []
    if measured is ...:
        measured = measure(stage)
    if measured is None:
        return []
    surfaces, moving = floors(stage)
    tags = {name: value[0] for name, value in moving.items()}
    out = []
    for event in measured.events:
        if event["focus"] != "slide":
            continue
        a, b = max(lo, event["startFrame"]), min(hi, event["endFrame"])
        if b-a < 4:
            continue
        side = event["foot"]
        part = side+"-foot"
        # A platform can be flush with the ground. Never count its own translation as sole movement.
        tag = tags.get(event.get("platform"), 0)
        faces = [surface for surface in surfaces if surface[0] == tag]
        if not tag:
            faces.append(None)
        hits = [hit for face in faces if (hit := _slip(stage, part, a, b, face))]
        if hits:
            row = max(hits, key=lambda r: r["pointCount"])
            if tag:
                row["platform"] = event["platform"]
            row.update(foot=side, joint=part, startFrame=a, endFrame=b,
                       fix=f"If the drag is unintended, keep {side}Foot fixed on its support or lift it clear near frame {row['peakFrame']} and check the landing.")
            out.append(row)
    return sorted(out, key=lambda r: (-r["driftMetres"], r["peakFrame"]))[:SAMPLE_LIMIT]
