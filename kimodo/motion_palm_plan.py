"""Explicit authoring helper for a terminal, tray-like palm-up pickup.
No scoring, solver callback, collision exemption or side effect on the supplied request.
"""

from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from motion_solids import Solid
import motion_palm_plan_surface as sf


class Incompatible(ValueError):
    def __init__(self, frame, reason):
        self.frame = int(frame)
        super().__init__(reason)


def one(rows, frame, why):
    answers = list(rows)
    if len(answers) != 1:
        raise Incompatible(frame, why)
    return answers[0]


def vector(x):
    return np.round(np.asarray(x), 8).tolist()


def scene(request, obj, *, on=None, support=None):
    """Identify one participating box and the nearest lip of a horizontal rectangular slab."""
    n = request.get("frames")
    if type(n) is not int or n < 5:
        raise Incompatible(0, "Set frames on a standalone motion request.")
    source = one((row for row in request.get("objects", ()) if row.get("name") == obj), 0, "Name the load in objects.")
    hold = one(source.get("held", ()), 0, "Use one terminal hand hold.")
    bind = hold["startFrame"]
    if type(bind) is not int or not 0 < bind < n:
        raise Incompatible(0, "Set a valid startFrame for the terminal hold.")
    if (
        hold["joint"] not in ("left-hand", "right-hand")
        or not hold.get("level")
        or not hold.get("hangs")
        or hold.get("snap")
        or hold.get("endFrame") != n
    ):
        raise Incompatible(bind, "Use a level hanging hand hold with no snap through the final frame.")
    side = hold["joint"].split("-")[0]
    limb = side + "Hand"
    pose = hold.get("palmPose", {})
    ready = pose.get("readyFrame")
    if type(ready) is not int or ready < 3 or ready > bind or not pose.get("heading"):
        raise Incompatible(bind, "Supply a palmPose with heading and a readyFrame before the pickup.")
    if source.get("keys") or source.get("flights") or source.get("drive"):
        raise Incompatible(0, "The load already has authored motion. Keep its path or edit the pickup separately.")
    if source.get("axis") or source.get("degrees") or source.get("points"):
        raise Incompatible(bind, "Use a free box without a hinge, handle direction or initial rotation.")
    rows = request.get("poses", ())
    if not rows or rows[0].get("frame") != 0 or not rows[0].get(limb, {}).get("relax"):
        raise Incompatible(0, "Start this hand with relax at frame zero.")
    hands = {p["frame"]: p[limb] for p in rows if limb in p and p["frame"] > 0}
    if bind not in hands or min(hands) > ready:
        raise Incompatible(bind, "Give this hand a world position by readyFrame and exactly at the hold start.")
    for f, k in hands.items():
        if (
            "position" not in k
            or k.get("space", "world") != "world"
            or np.asarray(k["position"]).shape != (3,)
            or not np.all(np.isfinite(k["position"]))
            or any(name in k for name in ("by", "swivelDegrees", "wristDegrees", "wristSideDegrees", "thumb"))
        ):
            raise Incompatible(f, "Use ordinary world positions with no other wrist control.")
    try:
        sf.pose.validate(request, n)
    except ValueError as e:
        raise Incompatible(bind, str(e)) from e
    live = [r for r in request.get("obstacles", ()) if not r.get("ghost")]
    body = one(
        (r for r in live if r.get("object") == obj),
        bind,
        "Use one physical, level box for this load. A compound load needs a separate grasp.",
    )
    if on is not None and body.get("name") != on:
        raise Incompatible(bind, "The named underside must belong to the load.")
    if support is None:
        support = one(
            (
                r["surface"]
                for r in request.get("taskChecks", {}).get("supports", ())
                if r.get("object") == obj and r.get("startFrame") == 0
            ),
            0,
            "Name its first supporting shelf.",
        )
    fixed = one((r for r in live if r.get("name") == support and "object" not in r), 0, "Use a named static shelf slab.")
    if "boxMin" not in body or "boxMin" not in fixed:
        raise Incompatible(0, "The shelf and load need rectangular collision shapes.")
    box, rack = Solid(body), Solid(fixed)
    if max(np.linalg.norm(x.turned[:, 1] - [0.0, 1.0, 0.0]) for x in (box, rack)) > 1.0e-5:
        raise Incompatible(0, "Use a horizontal slab and a level box.")
    if np.max(np.abs((box.turned.T @ rack.turned) ** 2 - np.round((box.turned.T @ rack.turned) ** 2))) > 1.0e-5:
        raise Incompatible(0, "First align an edge of the box with the shelf lip.")
    size = float(request.get("characterScale", 1.0))
    if not np.isfinite(size) or size <= 0.0:
        raise Incompatible(0, "Set a positive characterScale.")
    contact = box.middle[1] - box.half[1] - rack.middle[1] - rack.half[1]
    if abs(contact) > 0.00005:
        raise Incompatible(0, "Set the bottom of the load on the top of the shelf.")
    rel = (box.middle - rack.middle) @ rack.turned
    lip_axis = max((0, 2), key=lambda i: abs(rel[i]) - rack.half[i])
    cross = 2 - lip_axis
    lateral = rack.half[cross] - abs(rel[cross])
    if lateral < 0.005:
        raise Incompatible(0, "Move the box centre away from the side edge of the shelf.")
    inward = rack.turned[:, lip_axis] * (-1.0 if rel[lip_axis] >= 0 else 1.0)
    up = np.array([0.0, 1.0, 0.0])
    sign = 1.0 if side == "left" else -1.0
    edge = np.column_stack((inward, up, sign * np.cross(inward, up)))
    lip = (abs(rel[lip_axis]) - rack.half[lip_axis]) / size
    half = np.abs(edge.T @ box.turned) @ box.half / size
    if lip > half[0] - 0.002 / size:
        raise Incompatible(0, "Move the box back until its footprint and shelf overlap at pickup.")
    yaw = next((r["pelvis"]["yawDegrees"] for r in rows if "yawDegrees" in r.get("pelvis", {})), 0.0)
    facing = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    to_edge = edge.T @ facing @ np.diag([sign, 1.0, 1.0])
    keys = np.array([[r["frame"], r["degrees"]] for r in pose["heading"]], float)
    if len(keys) > 1:
        headings = PchipInterpolator(*keys.T)(np.clip(np.arange(n), keys[0, 0], keys[-1, 0]))
    else:
        headings = np.full(n, keys[0, 1])
    if np.ptp(headings[ready : bind + 1]) > 0.1:
        raise Incompatible(bind, "Keep the palm heading still while sliding into the hold.")
    old = np.array(hands[bind]["position"]) - box.middle
    ruled = np.convolve(np.pad(headings[bind:], 4, mode="edge"), np.full(9, 1.0 / 9), mode="valid")
    turn = Rotation.from_euler("y", -sign * (ruled - ruled[0])[:, None], degrees=True).as_matrix()
    lateral_centre = float((rack.middle - box.middle) @ edge[:, 2]) / size
    cross_min = max(-half[2], lateral_centre - rack.half[cross] / size)
    cross_max = min(half[2], lateral_centre + rack.half[cross] / size)
    return SimpleNamespace(
        name=obj,
        n=n,
        side=side,
        limb=limb,
        asset=source,
        solid=box,
        slab=rack,
        half=half,
        size=size,
        bind=bind,
        ready=ready,
        edge=edge,
        to_edge=to_edge,
        hands=hands,
        heading=float(headings[bind]),
        lip=lip,
        centre=box.middle,
        old=old,
        turn=turn,
        lateral=lateral,
        depth=2 * rack.half[lip_axis] / size,
        cross=(cross_min, cross_max),
    )


def timing(layout, stage=False, *, peak=None, slow=2, inset=0.012, expose=False):
    """Calculate a shelf-supported pull followed by coast, then a stationary bind."""
    b = layout
    if not stage:
        return dict(first=b.bind, begin=b.bind, peak=0, slow=0, travel=0.0, slide=0.0, lip=b.lip, atGrip=b.lip)
    begin = b.ready + 1
    span = b.bind - begin
    peak = max(3, round(span * 0.16)) if peak is None else peak
    if span < peak + slow + 4:
        raise Incompatible(b.ready, "Leave more time for a synchronized pull, settling and binding.")
    if inset <= 0.0 or b.depth < 2 * inset:
        raise Incompatible(0, "Use a supporting slab that extends under the box centre.")
    # If the original start is supported, retain it and draw out to an exposed pickup point.
    first_lip = b.lip if b.lip <= 0.0 else -inset
    exposed = b.half[0] - max(0.012, 0.14 * b.half[0])
    pickup = b.lip if b.lip >= exposed * 0.8 else exposed
    if expose:
        # A narrow box can provide more room if the pickup is closer to the far edge.
        # Keep some physical overlap at the bind frame itself.
        pickup = max(pickup, b.half[0] - 0.006 / b.size)
    travel = pickup - first_lip
    if travel <= 0.005:
        raise Incompatible(b.bind, "Select an outward grip point beyond the lip before authoring the lift.")
    speed = travel * 2.0 / span
    if speed * b.size * 30.0 > 0.65 or speed * b.size * 900.0 / peak > 5.5:
        raise Incompatible(begin, "Lengthen the pull before lifting this far or shorten the shelf overhang.")
    return dict(
        first=b.ready,
        begin=begin,
        peak=peak,
        slow=slow,
        travel=travel,
        slide=travel * (1.0 - (peak + slow) / span),
        lip=first_lip,
        atGrip=pickup,
    )


def curve(t, peak, last, speed):
    t = max(0.0, min(float(t), float(last)))
    return speed * (t * t / (2.0 * peak) if t <= peak else 0.5 * last - (last - t) ** 2 / (2.0 * (last - peak)))


def write_plan(raw, b, q, t, *, keep="finalHand"):
    """Author ordinary input. Keep timing and centre, with explicit yaw policy."""
    result = deepcopy(raw)
    target = next(o for o in result["objects"] if o["name"] == b.name)
    pose = target["held"][0]["palmPose"]
    pose["pitchDegrees"], pose["rollDegrees"] = q["pitch"], q["roll"]
    if keep not in ("loadYaw", "finalHand"):
        raise Incompatible(b.bind, "Choose loadYaw to preserve prop turn or finalHand for the authored final hand direction.")
    keys = pose["heading"]
    last = keys[-1]["frame"]
    if keep == "finalHand" and last > b.bind:
        if not any(p["frame"] == b.bind for p in keys) and not any(p["frame"] > b.bind and p["degrees"] == b.heading for p in keys):
            keys.append(dict(frame=b.bind, degrees=b.heading))
            keys.sort(key=lambda p: p["frame"])
        pivot = b.bind
        for key in keys:
            if key["frame"] < b.bind:
                continue
            if key["degrees"] != b.heading or key["frame"] == last:
                break
            pivot = key["frame"]
        for key in keys:
            weight = np.clip((last - key["frame"]) / (last - pivot), 0.0, 1.0)
            key["degrees"] = round(float(key["degrees"] + (q["heading"] - b.heading) * weight), 7)
        if last < b.n - 1:
            keys.append(dict(frame=b.n - 1, degrees=keys[-1]["degrees"]))
        if len(keys) > 160:
            raise Incompatible(last, "Free a palm heading key to let the wrist settle.")
        samples = np.array([[k["frame"], k["degrees"]] for k in keys])
        angle = PchipInterpolator(*samples.T)(np.arange(b.bind, b.n))
        filtered = np.convolve(np.pad(angle, 4, mode="edge"), np.full(9, 1.0 / 9), mode="valid")
        sign = 1.0 if b.side == "left" else -1.0
        carried = Rotation.from_euler("y", -sign * (filtered - filtered[0])[:, None], degrees=True).as_matrix()
    else:
        for key in keys:
            key["degrees"] = round(float(key["degrees"] + q["heading"] - b.heading), 7)
        carried = b.turn
    by = {r["frame"]: r for r in result["poses"]}
    peg = b.edge @ np.array(q["anchor"]) * b.size
    delta = peg - b.old
    direction = b.edge[:, 0] * b.size
    grip_shift = b.lip - t["atGrip"]
    fixed = b.centre + grip_shift * direction

    def place(f, where):
        r = by.setdefault(f, dict(frame=int(f)))
        hand = r.setdefault(b.limb, {})
        hand.update(position=vector(where), fingers=deepcopy(q["hand"]))
        if f < b.ready:
            hand.pop("palm", None)

    start = t["first"]
    for f, hand in b.hands.items():
        if f >= b.bind or f < start:
            turn = carried[f - b.bind] if f >= b.bind else np.eye(3)
            prior = b.turn[f - b.bind] if f >= b.bind else np.eye(3)
            where = np.asarray(hand["position"]) + turn @ peg - prior @ b.old
            if f >= b.bind and grip_shift < 0.0:
                # Do not push the object back into the shelf while the authored motion catches up.
                intended = (where - turn @ peg - b.centre) @ b.edge[:, 0] / b.size
                shift = min(0.0, grip_shift - intended)
                if f == max(b.hands) and shift < -0.0001:
                    raise Incompatible(f, "Place the final box clear of the lip before planning the draw.")
                where = where + direction * shift
            place(f, where)

    if t["travel"] > 0:
        begin = t["begin"]
        span = b.bind - begin
        peak = t["peak"]
        stop = peak + t["slow"]
        speed = 2.0 * t["travel"] / span
        source = np.array(target.get("origin", [0.0, 0.0, 0.0]))
        # home_of uses the first position key as the rest transform. Move the authored
        # box by the same amount, or its visible skin will follow a different centre.
        shift = direction * (grip_shift + t["travel"])
        target["origin"] = vector(source + shift)
        block = next(ob for ob in result["obstacles"] if ob.get("object") == b.name and ob["name"] == b.solid.name)
        for field in ("boxMin", "boxMax"):
            block[field] = vector(np.asarray(block[field]) + shift)
        target["keys"] = [dict(frame=0, position=vector(source + direction * (grip_shift + t["travel"])))]
        for f in range(begin, b.bind + 1):
            moved = curve(f - begin, peak, span, speed)
            target["keys"].append(dict(frame=f, position=vector(source + direction * (grip_shift + t["travel"] - moved))))
        old = b.hands.get(start)
        if old and not any(f < start for f in b.hands):
            lower = np.asarray(old["position"]) + delta
            lower[1] = min(lower[1], b.centre[1] - b.half[1] * b.size - 0.060 * b.size)
            entry = fixed + peg + direction * (t["travel"] - t["slide"])
            depth = (lower - entry) @ b.edge[:, 0] / b.size
            lower -= direction * max(0.0, depth + 0.008)
            place(max(2, round(start * 0.68)), lower)
        for f in sorted(set(range(start, begin + stop + 1)) | {k for k in b.hands if start <= k < b.bind}):
            hand_travel = curve(f - begin, peak, stop, speed)
            offset = t["travel"] - t["slide"] - hand_travel
            place(f, fixed + peg + direction * offset)
    result["poses"] = [by[f] for f in sorted(by)]
    if len(result["poses"]) > 160:
        raise Incompatible(b.bind, "This pull needs more hand keys than this take has room for.")
    try:
        sf.pose.validate(result, b.n)
    except ValueError as e:
        raise Incompatible(b.bind, str(e)) from e
    return result


def _margin(x, centre=(0.0, 0.0)):
    if len(x) < 3:
        return -np.inf
    try:
        return float(-np.max(sf.ConvexHull(x - np.array(centre)).equations[:, 2]))
    except sf.QhullError:
        return -np.inf


def _complete(b, model, q, t, *, band=0.005, air=0.00045, inset=0.005, lag=1.2, estimate=False):
    """Reserve fingertip clearance and check the whole slide plus representative heading lag."""
    half = b.half
    nrows = 0
    least = np.inf
    tight = np.inf
    close = np.inf
    gap = np.inf
    overlap = np.inf
    coverage = np.inf
    shell = band / b.size
    rim = inset / b.size
    q0 = np.array(q["anchor"])
    for extra in (0.0,) if estimate else (0.0, lag, -lag):
        r = b.to_edge @ sf.pose.orientation(q["heading"] + extra, q["pitch"], q["roll"])
        v = model.point @ r.T + q0
        normals = model.normal @ r.T
        # The union of the box locations in the translating palm's frame.
        dx = t["slide"] if not extra else 0.0
        drift = np.array([dx / 2.0, 0.0, 0.0])
        outside = np.abs(v - drift) - (half + drift)
        signed = np.linalg.norm(np.maximum(outside, 0.0), axis=1) + np.minimum(0.0, outside.max(1))
        gap = min(gap, float(signed.min()))
        if gap * b.size < air:
            return None
        dist = np.abs(v[:, 1] + half[1])
        mask = model.mask & (normals[:, 1] > 0.55) & (np.abs(v[:, 0]) <= half[0] - rim) & (np.abs(v[:, 2]) <= half[2] - rim)
        near = mask & (dist <= shell)
        pts = v[near][:, [0, 2]]
        least = min(least, _margin(pts))
        tight = min(tight, _margin(v[mask & (dist <= 0.8 * shell)][:, [0, 2]]))
        close = min(close, _margin(v[mask & (dist <= 0.6 * shell)][:, [0, 2]]))
        coverage = min(coverage, len(pts))
        if least * b.size < 0.00065:
            return None
        if not extra and not estimate:
            # Verify underside contact in the actual approach to the fixed grip.
            if t["travel"] > 0:
                span = b.bind - t["begin"]
                speed = 2.0 * t["travel"] / span
                travel = [curve(i, t["peak"], span, speed) for i in range(span + 1)]
                anchor = [curve(i, t["peak"], t["peak"] + t["slow"], speed) for i in range(span + 1)]
            else:
                travel, anchor = [0.0], [0.0]
            for slide, pull in zip(travel, anchor):
                cloud = pts - [t["slide"] - slide + pull, 0.0]
                cloud = cloud[np.abs(cloud[:, 0]) <= half[0] - rim]
                if len(cloud) < 3:
                    return None
                x0 = max(-half[0], t["lip"] + slide)
                x1 = min(half[0], t["lip"] + slide + b.depth)
                if x1 <= x0 or b.cross[1] <= b.cross[0]:
                    return None
                slab = [[x, z] for x in (x0, x1) for z in b.cross]
                overlap = min(overlap, _margin(np.r_[cloud, slab]))
                nrows += 1
    if overlap * b.size < 0.0005:
        return None
    return dict(
        gapMm=round(gap * b.size * 1e3, 4),
        marginMm=round(least * b.size * 1e3, 4),
        tighterMm=round(tight * b.size * 1e3, 4) if np.isfinite(tight) else None,
        tightestMm=round(close * b.size * 1e3, 4) if np.isfinite(close) else None,
        contactMin=coverage,
        sharedMm=None if estimate else round(overlap * b.size * 1e3, 4),
        samples=nrows,
    )


def _rank(b, q):
    # Prefer a spread footprint and a heading near the authored reach.
    data = q["predicted"]
    tight = max(-1.0, data["tighterMm"] if data["tighterMm"] is not None else -1.0)
    close = max(-1.0, data["tightestMm"] if data["tightestMm"] is not None else -1.0)
    quality = min(data["marginMm"], 9.0) + 0.32 * min(tight, 6.0) + 0.05 * min(data["contactMin"], 24)
    quality += 0.55 * min(close, 2.0)
    return (
        quality
        - 0.05 * abs(q["heading"] - b.heading)
        - 0.055 * abs(q["pitch"] - 17.0)
        - 0.07 * abs(q["roll"])
        + 0.05 * min(15.0, q["clearance"] * b.size * 1e3)
    )


def postures(b, t, *, bank=None, best=False):
    """Offline candidate search. A returned posture still needs full FK and scene checks."""
    edge_angle = float(np.degrees(np.arctan2(b.to_edge[2, 0], b.to_edge[0, 0])))
    desired = [b.heading + step for step in (0.0, -12.0, 12.0, -24.0, 24.0, -36.0, 36.0, -48.0, 48.0)]
    near = [k - edge_angle for k in range(-180, 181, 15)]
    # Sample diagonals more finely. Fingers extend along the lip while the heel
    # remains clear beside it. Unwrap close to the existing hand direction.
    near.extend(k - edge_angle for k in range(45, 76, 5))
    headings = sorted(
        {
            round(b.heading + (h - b.heading + 180.0) % 360.0 - 180.0, 5)
            for h in desired + near
            if abs((h - b.heading + 180.0) % 360.0 - 180.0) <= 52.0
        },
        key=lambda x: (abs(x - b.heading), x),
    )
    shapes = [
        (-0.3, -0.06, 0.01, -0.30, 0.40),
        (-0.3, 0.025, 0.01, -0.30, 0.24),
        (-0.3, -0.06, 0.01, -0.15, 0.24),
        (-0.3, 0.025, 0.01, -0.30, 0.06),
    ]
    if bank is None:
        bank = [sf.basis(b.side, *shape) for shape in shapes]
    choices = []
    for model in bank:
        for heading in headings:
            for pitch, roll in (
                (18.0, 6.0),
                (20.0, 6.0),
                (14.0, 4.0),
                (22.0, 2.0),
                (18.0, 0.0),
                (10.0, -6.0),
                (12.0, -3.0),
                (16.0, -8.0),
                (16.0, 8.0),
                (22.0, 6.0),
                (26.0, 3.0),
                (22.0, 5.0),
                (20.0, 5.0),
            ):
                q = sf.score_one(
                    model,
                    heading,
                    pitch,
                    roll,
                    b.half,
                    lip=t["lip"],
                    move=t["slide"],
                    to_edge=b.to_edge,
                    gap=0.00105 / b.size,
                    guard=max(0.006, 0.0085 / b.size),
                    band=0.00475 / b.size,
                )
                if not q:
                    continue
                data = _complete(b, model, q, t, estimate=best)
                if data:
                    q["predicted"] = data
                    q["merit"] = round(_rank(b, q), 6)
                    choices.append((len(choices), q, model))
    choices.sort(key=lambda row: -row[1]["merit"])
    if not best:
        return [q for _, q, _ in choices]
    # Worst-case margins and contact counts over heading lag cannot exceed their
    # values at zero lag. The zero-lag score is an upper bound on the final score.
    # Check the full pull for contenders in that order, preserving source tie order.
    winner = None
    checked = 0
    for i, q, model in choices:
        if winner is not None and (q["merit"], -i) <= winner[:2]:
            break
        checked += 1
        data = _complete(b, model, q, t)
        if data is None:
            continue
        q["predicted"] = data
        q["merit"] = round(_rank(b, q), 6)
        if winner is None or (q["merit"], -i) > winner[:2]:
            winner = (q["merit"], -i, q)
    return ([] if winner is None else [winner[2]]), len(choices), checked


def propose(request, obj, *, on=None, support=None, allow_draw=False, keep="finalHand", bank=None):
    """Return one inspectable input proposal or a dated geometric explanation.
    The caller must explicitly allow a new starting place. The request is never edited.
    """
    try:
        if type(allow_draw) is not bool:
            raise Incompatible(0, "Only enable a draw for a permitted change to the approach.")
        if keep not in ("finalHand", "loadYaw"):
            raise Incompatible(0, "Use finalHand or loadYaw to specify the turn to preserve.")
        b = scene(request, obj, on=on, support=support)
        if b.lip > 0 and not allow_draw:
            raise Incompatible(
                0,
                f"The centre starts {b.lip * b.size * 1000.0:.1f} mm beyond the shelf. "
                "Choose a supported start and draw the box toward the pickup point.",
            )
        t = timing(b, allow_draw)
        choices, count, checked = postures(b, t, bank=bank, best=True)
        if not choices and allow_draw:
            # Only try this if there is no posture at the original pickup.
            t = timing(b, allow_draw, slow=1, expose=True)
            choices, n, tested = postures(b, t, bank=bank, best=True)
            count += n
            checked += tested
        if not choices:
            raise Incompatible(
                b.bind,
                "No tested posture leaves room between the whole hand, the underside and the shelf. "
                "Expose a wider bottom edge, change the reach direction or lengthen the pull.",
            )
        chosen = choices[0]
        plan = write_plan(request, b, chosen, t, keep=keep)
        first = b.centre + b.edge[:, 0] * (b.lip - t["lip"]) * b.size
        taken = b.centre + b.edge[:, 0] * (b.lip - t["atGrip"]) * b.size
        changed = keep == "finalHand" and b.asset["held"][0]["palmPose"]["heading"][-1]["frame"] > b.bind
        yaw = (chosen["heading"] - b.heading) * (1.0 if b.side == "left" else -1.0) if changed else 0.0
        return dict(
            planned=True,
            candidate=plan,
            hand=b.limb,
            load=b.name,
            solid=b.solid.name,
            shelf=b.slab.name,
            keep=keep,
            estimatedYawChangeDegrees=round(yaw, 4),
            holdFrame=b.bind,
            contactFrom=t["first"],
            originalCentre=vector(b.centre),
            proposedCentre=vector(first),
            proposedAtGrip=vector(taken),
            centreMovedMm=round(abs(b.lip - t["lip"]) * b.size * 1000.0, 3),
            drawMm=round(t["travel"] * b.size * 1e3, 3),
            originalSupportMm=round(-b.lip * b.size * 1e3, 3),
            supportedStartMm=round(min(-t["lip"] * b.size, b.lateral) * 1e3, 3),
            screened=count,
            checked=checked,
            posture=deepcopy(chosen),
            curve=t,
            note="Geometric proposal. Verify the solved hand, load, support, clearances and timing before use.",
        )
    except Incompatible as e:
        return dict(planned=False, frame=e.frame, why=str(e))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        return dict(planned=False, frame=0, why=f"Check the input frames, world targets and rectangular boxes ({e}).")
