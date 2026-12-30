"""Optional authoring path for an already-keyed, straight shelf draw.

The return value is an input proposal. It cannot establish reach, self contact,
scene clearance or support on a solved body. No solver calls or scene writes.
"""

from copy import deepcopy
from types import SimpleNamespace as NS
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
import motion_palm_plan as base
import motion_palm_plan_surface as sf
from motion_palm_plan import Incompatible, one, vector


def _blend(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _turn(spec, frames, bind, side):
    keys = np.array([[r["frame"], r["degrees"]] for r in spec["heading"]], float)
    angles = (
        PchipInterpolator(*keys.T)(np.clip(np.arange(frames), keys[0, 0], keys[-1, 0]))
        if len(keys) > 1
        else np.full(frames, keys[0, 1])
    )
    y = np.convolve(np.pad(angles[bind:], 4, mode="edge"), np.full(9, 1.0 / 9.0), mode="valid")
    sign = 1.0 if side == "left" else -1.0
    return float(angles[bind]), sf.pose._rot("y", -sign * (y - y[0]))


def _carrier(request, obj, on, support, observed):
    """Read a validated request. Only the single pre-hold translation can be active."""
    import motion_keys_solve as solver

    raw = deepcopy(request)
    n = raw["frames"]
    item = one((q for q in raw["objects"] if q.get("name") == obj), 0, "Name the moving load.")
    h = one(item.get("held", ()), 0, "Use one terminal hand hold.")
    bind = h["startFrame"]
    try:
        sf.pose.validate(raw, n)
    except ValueError as e:
        raise Incompatible(bind, str(e)) from e
    if "palmPose" not in h:
        raise Incompatible(bind, "Specify a palmPose for this hold first.")
    keys = item.get("keys", ())
    if (
        len(keys) < 2
        or keys[0].get("frame") != 0
        or keys[-1].get("frame") != bind
        or any("position" not in key or key.get("degrees", 0.0) != 0.0 for key in keys)
        or any(item.get(k) for k in ("flights", "track", "drive", "points", "axis"))
        or any(a["frame"] >= b["frame"] for a, b in zip(keys, keys[1:]))
    ):
        raise Incompatible(
            0, "Use a single position track from frame zero through the pickup. Keep rotations, launches and later keys separate."
        )
    limb = h["joint"][:-5] + "Hand"
    spec = h["palmPose"]
    authored = deepcopy(item)
    oldAngle, oldTurn = _turn(spec, n, bind, h["joint"][:-5])
    # Geometry checks from the unkeyed planner run on a private normal form only.
    # The returned proposal is always made from the original request.
    item.pop("keys")
    spec["heading"] = [dict(frame=spec["readyFrame"], degrees=oldAngle)]
    supplied = any(r["frame"] == bind and limb in r for r in raw["poses"])
    if not supplied:
        # Required only for checking the input layout. No fabricated position is
        # used to reconstruct the held trajectory.
        row = next((p for p in raw["poses"] if p["frame"] == bind), None)
        if row is None:
            row = dict(frame=bind)
            raw["poses"].append(row)
            raw["poses"].sort(key=lambda p: p["frame"])
        row[limb] = dict(position=keys[-1]["position"])
    b = base.scene(raw, obj, on=on, support=support)
    if b.lip > -0.001 / b.size:
        raise Incompatible(0, "Start with the box centre inside the supporting slab.")
    if b.half[0] + b.lip < 0.021 / b.size:
        raise Incompatible(0, "Too little bottom is exposed for this approach. Choose another lip or grasp.")
    _, centres = solver.object_tracks([authored], n)[obj]
    centres = centres + np.asarray(b.centre) - np.array(keys[0]["position"])
    relative = (centres[: bind + 1] - centres[0]) @ b.edge / b.size
    advance = -relative[:, 0]
    steps = np.diff(advance)
    moving = np.flatnonzero(steps > 1.0e-6)
    if not len(moving):
        raise Incompatible(bind, "The object does not draw out over the nearest shelf edge.")
    begin = int(moving[0])
    if np.max(np.abs(relative[: begin + 1])) * b.size > 1.0e-6:
        first = np.flatnonzero(np.max(np.abs(relative[: begin + 1]), axis=1) * b.size > 1.0e-6)[0]
        raise Incompatible(
            first, "Keep the load at rest until the straight draw. Separate any earlier increase in height or sideways drift."
        )
    if begin < 7 or not 6 <= bind - begin <= 90:
        raise Incompatible(begin, "Leave room to turn the palm before motion and at least six frames to draw out.")
    bad = np.flatnonzero((np.abs(relative[:, 2]) > 0.0002 / b.size) | (relative[:, 1] < -0.00005 / b.size))
    if len(bad):
        raise Incompatible(bad[0], "This helper accepts a straight draw, with no sideways movement or dip below the shelf.")
    bad = np.flatnonzero((steps < -0.00001 / b.size) | (np.diff(relative[:, 1]) < -0.00001 / b.size))
    if len(bad):
        raise Incompatible(bad[0] + 1, "Keep the draw and lift monotone until the pickup.")
    lip = b.lip + advance
    if lip[-1] <= b.half[0] + 0.004 / b.size:
        raise Incompatible(bind, "Give the whole box clearance beyond the lip by the hold frame.")
    if observed is not None:
        seen = np.asarray(observed, float)
        if seen.shape != (n, 3) or not np.isfinite(seen).all():
            raise Incompatible(bind, "Supply the solved centre of the box solid at every frame.")
        drift = np.linalg.norm(seen[: bind + 1] - centres[: bind + 1], axis=1)
        if max(drift) > 0.0001:
            raise Incompatible(
                np.argmax(drift), "The observed centres do not match the authored rest and draw. Check the solid and revision."
            )
        centres[bind + 1 :] = seen[bind + 1 :]
    else:
        if request.get("hits") or request.get("layers", {}).get("timing"):
            raise Incompatible(bind, "Pass the measured box centres when timing can be remapped.")
        if not supplied:
            # Only fill a missing immediate neighbour. This is an authoring estimate,
            # not an exact replay when IK, phrasing or delayed reaches affect timing.
            rows = [p for p in request["poses"] if "position" in p.get(limb, {})]
            frames = np.array([p["frame"] for p in rows])
            if (
                not (np.any(frames < bind) and np.any(frames > bind))
                or np.min(np.abs(frames - bind)) > 1
                or request.get("layers", {}).get("settle")
            ):
                raise Incompatible(bind, "Pass measured centres or add a world hand target at this pickup.")
            points = np.array([p[limb]["position"] for p in rows], float)
            modes = [p.get("ease", "smooth") for p in rows]
            i, step = solver.follow(frames, np.diff(points, axis=0), modes, np.array([float(bind)]))
            previous = points[i][0] + step[0]
        else:
            previous = np.asarray(b.hands[bind]["position"])
        old = previous - centres[bind]
        points = [f for f in sorted(b.hands) if f >= bind]
        positions = [np.array(b.hands[f]["position"]) - oldTurn[f - bind] @ old for f in points]
        positions[0] = centres[bind].copy()
        if len(points) < 2:
            raise Incompatible(bind, "Add a world hand position at the end of the carry.")
        at = np.arange(bind, n)
        centres[bind:] = PchipInterpolator(points, positions)(np.minimum(at, points[-1]))
    b.asset = authored
    b.c = centres
    b.heading = oldAngle
    b.begin = begin
    b.frames = np.arange(begin, bind + 1)
    b.exposure = lip[b.frames]
    b.lift = relative[b.frames, 1]
    b.observed = observed is not None
    b.estimated = not supplied and observed is None
    b.oldTurn = oldTurn
    return b


def _lift(b, permit):
    """Delay the lift only when the caller has explicitly authorized retiming in Y."""
    c = b.c[b.frames].copy()
    bad = np.flatnonzero((b.exposure <= 0.002 / b.size) & (b.lift > 0.00001 / b.size))
    if len(bad):
        frame = int(b.frames[bad[0]])
        if not permit:
            raise Incompatible(
                frame,
                "The box leaves the slab before its centre clears the lip. A hand underneath cannot yet support the centre. Keep the original path for inspection or explicitly allow a later vertical lift.",
            )
        start = b.half[0] + 0.003 / b.size
        u = (b.exposure - start) / (b.exposure[-1] - start)
        c[:, 1] = c[0, 1] + (c[-1, 1] - c[0, 1]) * _blend(u)
    return c


def _rot(b, yaw, q):
    return b.to_edge @ sf.pose.orientation(yaw, q["pitch"], q["roll"])


def _route(b, q, samples, model, entry, lead, side, stop, *, drive=0.006, clearance=0.0034):
    c = samples.copy()
    u = np.linspace(0.0, 1.0, len(c))
    rot = _rot(b, q["heading"], q)
    yaw = entry + (q["heading"] - entry) * _blend((u - 0.32) / (stop - 0.32))
    turn = _rot(b, yaw, q)
    anchors = turn @ (rot.T @ np.asarray(q["anchor"]))
    v = model.point @ turn.swapaxes(-1, -2)
    reach = v[:, :, 0].max(1) + anchors[:, 0]
    driven = np.minimum(b.exposure - b.exposure[0], drive / b.size)
    end = _blend((u - 0.42) / 0.28) * _blend((1.0 - u) * (len(u) - 1))
    outward = np.maximum(reach + clearance / b.size + driven - b.exposure, lead * end / b.size)
    if outward[-1] > 0.000001:
        return None
    anchors[:, 0] -= outward
    anchors[:, 2] += side * end / b.size

    def ceiling(points, delta, guard):
        inside = np.all(np.abs(points[:, :, [0, 2]] + delta[:, None, [0, 2]]) < b.half[[0, 2]] + 0.0012 / b.size, axis=-1)
        return -b.half[1] - np.max(np.where(inside, points[:, :, 1], -np.inf), 1) - guard / b.size

    cap = ceiling(v, anchors, 0.0012)
    if not np.isfinite(cap).all():
        return None
    anchors[:-1, 1] = cap[:-1]
    # An edge can sweep across a higher knuckle between two valid samples.
    for t in (0.25, 0.50, 0.75):
        r = _rot(b, yaw[:-1] * (1.0 - t) + yaw[1:] * t, q)
        points = model.point @ r.swapaxes(-1, -2)
        x = anchors[:-1] * (1.0 - t) + anchors[1:] * t
        loss = np.maximum(0.0, x[:, 1] - ceiling(points, x, 0.00105))
        loss[-1] /= 1.0 - t
        anchors[:-1, 1] -= np.maximum(loss, np.r_[0.0, loss[:-1]])
    smooth = np.convolve(np.pad(anchors[:, 1], 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")
    anchors[:-1, 1] = np.minimum(anchors[:-1, 1], smooth[:-1])
    return NS(
        centres=c,
        positions=c + anchors @ b.edge.T * b.size,
        anchors=anchors,
        angles=yaw,
        lead=lead,
        side=side,
        stop=stop,
        entry=entry,
    )


def _effective(b, c):
    xyz = b.c.copy()
    xyz[b.frames] = c
    values = [np.zeros((len(c), 2))]
    for window in (3, 7, 11):
        if len(xyz) < window:
            continue
        acc = savgol_filter(xyz, window, 2, deriv=2, delta=1.0 / 30.0, axis=0)[b.frames] @ b.edge
        total = 9.81 + acc[:, 1]
        if np.min(total) < 0.1:
            raise Incompatible(b.frames[np.argmin(total)], "The keyed acceleration would unload this grip. Slow the draw and lift.")
        values.append(-b.half[1] * acc[:, [0, 2]] / total[:, None])
    return np.stack(values, axis=1)


def _margin(points, targets):
    if len(points) < 3:
        return -np.inf
    try:
        lines = sf.ConvexHull(points).equations
    except sf.QhullError:
        return -np.inf
    return -float(np.max(lines[:, :2] @ targets.T + lines[:, 2:3]))


def _inspect(b, q, z, model, targets, sub=4):
    """Screen a known shelf and box. Account for joint palm/shelf support before takeoff."""
    best = np.full(5, np.inf)
    worst = 0.0
    frame = b.begin
    count = (len(z.angles) - 1) * sub + 1
    for step in range(count):
        i, r = divmod(step, sub)
        j = min(len(z.angles) - 1, i + 1)
        f = r / sub
        def at(x):
            return x[i] * (1.0 - f) + x[j] * f
        rotation = _rot(b, at(z.angles), q)
        v = model.point @ rotation.T + at(z.anchors)
        err = np.abs(v) - b.half
        gap = float((np.linalg.norm(np.maximum(err, 0.0), axis=1) + np.minimum(err.max(1), 0.0)).min())
        lip = at(b.exposure)
        clearance = lip - v[:, 0].max()
        if min(gap, clearance) * b.size < 0.00045 or gap * b.size > 0.0049:
            return None
        ok = (
            (model.normal @ rotation[1] > 0.50)
            & (np.abs(v[:, 1] + b.half[1]) <= 0.005 / b.size)
            & np.all(err[:, [0, 2]] <= -0.005 / b.size, axis=1)
        )
        if not ok.any():
            return None
        palm = ok & model.mask
        allpts = v[ok][:, [0, 2]]
        palmpts = v[palm][:, [0, 2]]
        if lip < b.half[0] and abs(at(z.centres)[1] - z.centres[0, 1]) <= 1.0e-5:
            x0 = max(lip, -b.half[0])
            x1 = min(lip + b.depth, b.half[0])
            if x0 >= x1 or b.cross[0] >= b.cross[1]:
                return None
            table = [[x, y] for x in (x0, x1) for y in b.cross]
            allpts = np.vstack([allpts, table])
            palmpts = np.vstack([palmpts, table])
        total = _margin(allpts, targets[i, :1])
        palmMargin = _margin(palmpts, targets[i, :1])
        effective = _margin(allpts, targets[i]) if not r else np.inf
        if min(total, palmMargin, effective) * b.size < 0.00010:
            return None
        best = np.minimum(best, [gap, clearance, total, palmMargin, effective])
        if gap > worst:
            worst = gap
            frame = round(b.begin + step / sub, 3)
    values = np.round(np.r_[best, worst] * b.size * 1e3, 4)
    return dict(
        samples=count,
        gapMm=float(values[0]),
        shelfMm=float(values[1]),
        supportMm=float(values[2]),
        palmAndSlabMm=float(values[3]),
        translationMm=float(values[4]),
        largestGapMm=float(values[5]),
        largestGapAt=frame,
    )


def _choices(b, c, model):
    # Search in the lip frame, not global axes. The long fingers travel along the lip,
    # then turn in as clearance grows. Unwrap near the authored hand direction.
    reach = -float(np.degrees(np.arctan2(b.to_edge[2, 0], b.to_edge[0, 0])))
    reach = b.heading + (reach - b.heading + 180.0) % 360.0 - 180.0
    if abs(reach - 90.0) > 45.0 and abs(reach + 270.0) > 45.0:
        raise Incompatible(
            b.begin, "Use a roughly forward-facing shelf edge for an existing draw. A side approach needs another posture family."
        )
    targets = _effective(b, c)
    braking = np.max(np.abs(targets[:, 1:, 0])) * b.size
    fast = braking > 0.012
    # A short lead needs a distinct arm-opening key to keep the elbow outside the torso.
    last = max([0] + [f for f in b.hands if f < b.begin])
    # A shoulder which has just reached a guide below the lip needs space to turn
    # before getting under the box. The earlier the guide, the smaller the turn.
    turnIn = b.begin - last <= 14
    small = 56.0 if b.begin - last <= 10 else 54.0
    # The high-deceleration option spreads the heel and thumb across the force line.
    fastShape = (40.0, 10.0, -3.0, -0.001, 0.006, 0.74)
    calmShape = (43.0, 10.0, 2.0, 0.003, 0.0, 0.90)
    profiles = [fastShape, calmShape] if fast else [calmShape, fastShape]
    profiles.extend(
        [
            (40.0, 10.0, -3.0, 0.0, 0.006, 0.74),
            (40.0, 10.0, -2.0, 0.0, 0.006, 0.74),
            (43.0, 10.0, 2.0, 0.002, 0.0, 0.84),
            (41.0, 10.0, 0.0, 0.002, 0.0, 0.80),
            (45.0, 10.0, 2.0, 0.002, 0.0, 0.92),
        ]
    )
    for back, pitch, roll, lead, side, stop in profiles:
        h = round(reach - back, 6)
        if abs(h - b.heading) > 67.0:
            continue
        q = sf.score_one(
            model,
            h,
            pitch,
            roll,
            b.half,
            to_edge=b.to_edge,
            lip=b.exposure[-1],
            guard=0.005 / b.size,
            move=0.0,
            band=0.00475 / b.size,
            gap=0.00105 / b.size,
        )
        if q is None or q["radius"] * b.size < 0.001:
            continue
        for offset in (small, small + 2.0, small - 2.0):
            z = _route(b, q, c, model, round(reach - offset, 6), lead, side, stop)
            if z is None:
                continue
            data = _inspect(b, q, z, model, targets)
            if data is not None:
                yield q, z, data, turnIn


def _write(request, b, q, z, turnIn):
    raw = deepcopy(request)
    obj = next(o for o in raw["objects"] if o["name"] == b.name)
    spec = obj["held"][0]["palmPose"]
    first = b.begin
    ready = first - 5 if turnIn else first
    keys = [dict(frame=int(f), degrees=round(float(a), 6)) for f, a in zip(b.frames, z.angles)]
    keys.extend(
        dict(frame=r["frame"], degrees=round(float(r["degrees"] - b.heading + q["heading"]), 7))
        for r in spec["heading"]
        if r["frame"] > b.bind
    )
    if turnIn:
        keys.insert(0, dict(frame=ready, degrees=round(z.entry + 34.0, 6)))
    spec.update(heading=keys, readyFrame=ready, pitchDegrees=q["pitch"], rollDegrees=q["roll"])
    _, spin = _turn(spec, b.n, b.bind, b.side)
    if float(np.max(np.abs(spin - b.oldTurn))) > 1.0e-6:
        # A nonzero tangent at the original bind was affected by the new approach.
        # Preserve the original held turn at every authored sample in this case.
        if b.n - b.bind + len(z.angles) + int(turnIn) - 1 > 160:
            raise Incompatible(
                b.bind, "Keep the authored palm heading still around pickup or leave room for the original held turn."
            )
        old = np.array([[k["frame"], k["degrees"]] for k in b.asset["held"][0]["palmPose"]["heading"]], float)
        clipped = np.clip(np.arange(b.bind + 1, b.n), old[0, 0], old[-1, 0])
        directions = PchipInterpolator(*old.T)(clipped)
        keys = [k for k in keys if k["frame"] <= b.bind]
        keys.extend(
            dict(frame=i, degrees=round(float(v - b.heading + q["heading"]), 7)) for i, v in enumerate(directions, b.bind + 1)
        )
        spec["heading"] = keys
        _, spin = _turn(spec, b.n, b.bind, b.side)
        if float(np.max(np.abs(spin - b.oldTurn))) > 1.0e-6:
            raise Incompatible(b.bind, "Keep the original turn fixed in a separate take.")
    by = {r["frame"]: r for r in raw["poses"]}

    def place(frame, pos):
        row = by.setdefault(int(frame), dict(frame=int(frame)))
        row.setdefault(b.limb, {})["position"] = vector(pos)

    for f, pos in zip(b.frames, z.positions):
        place(f, pos)
    if turnIn:
        place(ready, z.positions[0] + b.edge @ [-0.08, -0.078, -0.02] * b.size)
    # Maintain the object-to-palm offset on every later guide. A measured previous
    # turn also handles a hold without a coincident hand key.
    peg = b.edge @ q["anchor"] * b.size
    for f, row in by.items():
        if not f or b.limb not in row:
            continue
        hand = row[b.limb]
        hand["fingers"] = deepcopy(q["hand"])
        if f > b.bind:
            place(f, b.c[f] + spin[f - b.bind] @ peg)
    raw["poses"] = [by[k] for k in sorted(by)]
    if len(raw["poses"]) > 160 or len(keys) > 160:
        raise Incompatible(first, "Leave enough pose and heading keys for a sampled draw.")
    if not np.array_equal(z.centres, b.c[b.frames]):
        old = obj["keys"]
        offset = np.asarray(old[0]["position"]) - b.c[0]
        obj["keys"] = [k for k in old if k["frame"] < first]
        obj["keys"].extend(dict(frame=int(f), position=vector(p + offset)) for f, p in zip(b.frames, z.centres))
    try:
        sf.pose.validate(raw, b.n)
    except ValueError as e:
        raise Incompatible(first, str(e)) from e
    return raw, ready


def draw(request, obj, *, on=None, support=None, delayLift=False, observed=None):
    """Propose a hand path along one authored translation. Nothing is written."""
    if type(delayLift) is not bool:
        raise Incompatible(0, "Use a boolean to authorize deferred lift.")
    b = _carrier(request, obj, on, support, observed)
    c = _lift(b, delayLift)
    model = sf.basis(b.side, -0.30, -0.06, 0.01, -0.30, 0.40)
    chosen = next(_choices(b, c, model), None)
    if not chosen:
        raise Incompatible(
            b.begin,
            "No tested palm turn kept contact, support and clearance through the existing draw. Leave more time before the lift or expose a wider edge.",
        )
    q, z, predicted, turnIn = chosen
    raw, ready = _write(request, b, q, z, turnIn)
    changed = not np.array_equal(c, b.c[b.frames])
    return dict(
        planned=True,
        candidate=raw,
        load=obj,
        solid=b.solid.name,
        shelf=b.slab.name,
        hand=b.limb,
        source="keyed",
        observed=b.observed,
        estimatedBinding=b.estimated,
        readyFrame=ready,
        contactFrom=b.begin,
        holdFrame=b.bind,
        originalCentre=vector(b.c[0]),
        proposedCentre=vector(b.c[0]),
        proposedAtGrip=vector(b.c[b.bind]),
        centreMovedMm=0.0,
        originalSupportMm=round(-b.lip * b.size * 1e3, 4),
        drawMm=round(float((b.exposure[-1] - b.exposure[0]) * b.size * 1e3), 4),
        liftDelayed=changed,
        verticalChangeMm=round(float(np.max(np.abs(c - b.c[b.frames]))) * 1e3, 4),
        handEntryDegrees=z.entry,
        posture=dict(**deepcopy(q), predicted=predicted),
        note="Existing draw. Validate actual joint motion, arm and obstacle clearance, contacts, support and final pose before applying.",
    )
