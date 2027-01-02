"""Check the delivered grip against the travel of a hand-driven object."""
import numpy as np

import motion_keys_solve as solver
from motion_readback import FAILS

LIMIT = .03                            # scene metres, independent of the character's height
HANDS = {"left-hand": "leftHand", "right-hand": "rightHand"}


def contacts(args, name):
    """Keep the requested attachment, even when the solved hand never got there."""
    from motion_keys import implied
    return [c for c in (*args.get("contacts", ()), *implied(args)) if c.get("object") == name]


def clocked(args, *fields):
    """Does something in the request name times of its own? A drawing does when its text has parts. One text goes with the poses wherever they are,
    and the same request with and without it has to be the same take."""
    text = (args.get("between") or {}).get("text")
    return any(args.get(k) for k in fields) or isinstance(text, list) and len(text) > 1


def moves(obj):
    """(first, last) frame of each pair of keys between which a thing goes somewhere. A jar that only stands there has one key, or the same twice."""
    keys = obj.get("keys", ())
    return [(a["frame"], b["frame"]) for a, b in zip(keys, keys[1:]) if any(a.get(k) != b.get(k) for k in ("position", "degrees"))]


def as_solved(args, keys):
    """The request with the times of the finished take: what an automatic walk put off, and the parts that waited for a hand. The stored request has
    those of the author. Whoever reads the take again needs these, or finds a hand away from a thing that it holds."""
    if keys.get("rules", 0) < 64 or "base" in args or not args.get("poses"):
        return args
    if args.get("objects"):
        args = {k: v for k, v in wait(args).items() if k != "waits"}
    for row in keys.get("ways") or ():
        if "delayedFrom" in row:
            from motion_way_walk import delayed
            late = row["startFrame"]-row["delayedFrom"]
            args, _ = delayed(args, dict(row, startFrame=row["delayedFrom"], endFrame=row["endFrame"]-late, delayFrames=late)) or (args, None)
    return args


def wait(args):
    """Add a stationary interval before a single independent pull. Never move a written key.

    Dense samples of a drive, another limb on the part, explicit easing or an
    outside timing constraint leave no freedom to change the interpolation.
    """
    if clocked(args, "base", "partners", "tempo", "speech", "hits", "chains", "surfaceChecks", "taskChecks"):
        return args
    objects, notes = [], []
    for obj in args["objects"]:
        objects.append(obj)
        keys, name = obj.get("keys", ()), obj["name"]
        if ("mechanism" not in obj or obj["mechanism"].get("powered") or len(keys) < 2 or
                any(k in obj for k in ("held", "flights", "track")) or any("ease" in key for key in keys)):
            continue
        changes = [i for i, (a, b) in enumerate(zip(keys, keys[1:]), 1)
                   if any(a.get(k) != b.get(k) for k in ("position", "degrees"))]
        if len(changes) != 1:
            continue
        holds = contacts(args, name)
        if len(holds) != 1 or holds[0]["joint"] not in HANDS:
            continue
        hold = holds[0]
        index = changes[0]
        first, last = keys[index-1:index+1]
        start, at, end = first["frame"], hold["startFrame"], last["frame"]
        if not (0 < at-start <= 8 and at+2 <= end < hold["endFrame"] and first.keys() == last.keys()):
            continue
        if any(a < end and b > start for other in args["objects"] if "mechanism" not in other for a, b in moves(other)):
            continue                                            # What lies in the drawer was written to move along with it.
        hand = HANDS[hold["joint"]]
        if not any(p["frame"] == at and p.get(hand, {}).get("space") == name and "position" in p[hand] for p in args["poses"]):
            continue
        if any(p.get("head", {}).get("lookAt") == name or
               any(p.get(key, {}).get("space") == name and (key != hand or at < p["frame"] < end)
                   for key in ("leftHand", "rightHand", "leftFoot", "rightFoot")) for p in args["poses"]):
            continue
        objects[-1] = dict(obj, keys=[*keys[:index], dict(first, frame=at), *keys[index:]])
        notes.append(f"{name!r} waits from frame {start} to frame {at} for the {hold['joint'].replace('-', ' ')}.")
    return dict(args, objects=objects, waits=notes) if notes else args


def finding(name, joint, frame, gap, moved, fix):
    side = joint.replace("-", " ")
    why = f"At frame {frame} {name!r} has moved {moved:.4f} m without the {side}. The hand is {gap:.3f} m away. {fix}"
    return dict(object=name, joint=joint, frame=int(frame), gapMetres=round(float(gap), 5),
                movedMetres=round(float(moved), 5), why=why, fix=fix)


def missing(name, joint, first, path, gaps, fix):
    """Measure consecutive unsupported travel. A stationary gap alone fails nothing."""
    away = gaps > LIMIT+1e-7
    edges = np.flatnonzero(np.diff(np.r_[False, away, False]))
    for a, b in edges.reshape(-1, 2):
        distance = np.linalg.norm(np.diff(path[max(0, a-1):b], axis=0), axis=1).cumsum()
        lost = np.flatnonzero(distance > LIMIT+1e-7)
        if len(lost):
            i = int(lost[0])+max(0, a-1)+1
            return finding(name, joint, first+i, gaps[i], distance[lost[0]], fix)


def away(args, obj, turned, at, spots):
    """Metres from these places to the thing in every frame, and whether anybody said how big it is.

    Taken by its side or anywhere along its length. A ball without a solid has the radius that it flies with."""
    size = args.get("characterScale", 1.)
    gaps = solver.beside(solver.skins_of(args.get("obstacles", ()), obj["name"]), solver.home_of(obj), obj.get("points"), turned, at, spots, size)
    if gaps is not None:
        return gaps, True
    radius = max((f.get("radiusMetres", 0.) for f in obj.get("flights", ())), default=0.)
    gap = line((spots-at[:, None]) @ turned, [[0., 0., 0.], obj.get("points", [0., 0., 0.])]).min(1)
    return np.maximum(0., gap-radius), bool("points" in obj or radius)


def line(points, places):
    """Metres from each point to the way through these places."""
    places = np.asarray(places, float)
    rows = [np.linalg.norm(points-places[0], axis=-1)]
    for a, b in zip(places, places[1:]):
        way = b-a
        along = np.clip((points-a) @ way/max(way @ way, 1e-12), 0., 1.)
        rows.append(np.linalg.norm(points-a-along[..., None]*way, axis=-1))
    return np.min(rows, axis=0)


def under(args, obj, joint, a, b, moving, spots):
    """The same gaps for what lies on another thing in this hand, such as a cup on a tray. The hand then has to be on the lower one."""
    skins, home = solver.skins_of(args.get("obstacles", ()), obj["name"]), solver.home_of(obj)
    corners = np.concatenate([s.corners for s in skins])-home if skins else np.zeros((1, 3))
    turned, at = (track[a:b] for track in moving[obj["name"]])
    corners = at[:, None]+corners @ turned.transpose(0, 2, 1)
    for other in args["objects"]:
        if other is obj or not any(h["joint"] == joint and h["startFrame"] <= a and h["endFrame"] >= b for h in other.get("held", ())):
            continue
        way = [track[a:b] for track in moving[other["name"]]]
        yield np.maximum(away(args, other, *way, corners)[0], away(args, other, *way, spots)[0])


def carried(args, obj, things, palms, tracks, sk):
    """Does the hand that is said to hold it go along with it?"""
    name, size = obj["name"], args.get("characterScale", 1.)
    turned, at = things[name]
    for k, hold in enumerate(obj["held"]):
        joint, a, b = hold["joint"], hold["startFrame"], min(len(at), hold["endFrame"])
        if joint not in HANDS or a >= b or hold.get("passed"):
            continue
        palm = palms[HANDS[joint]]
        if a and hold.get("snap") and not any(f.get("endFrame") == a for f in obj.get("flights", ())):
            # Compare with the releasing hand at this same frame. Its last step
            # belongs to it, even when the receiver is moving very quickly.
            expected = at[a-1]
            if k and obj["held"][k-1]["endFrame"] == a:
                before = dict(obj, held=obj["held"][:k]+[dict(hold, snap=False)])
                expected = solver.object_tracks([before], len(at), solver.carried_by(tracks, sk, size))[name][1][a]
            jump = np.linalg.norm(at[a]-expected)
            if jump > LIMIT+1e-7:
                yield finding(name, joint, a, np.linalg.norm(palm[a]-expected), jump,
                              "Bring the receiving hand to the grip before the handoff and remove snap.")
                continue
        tips = solver.reaching(tracks, sk, joint)[a:b]*size
        spots = np.concatenate((palm[a:b, None], tips), axis=1)
        gaps, known = away(args, obj, turned[a:b], at[a:b], spots)
        gaps = np.min([gaps, *under(args, obj, joint, a, b, things, spots)], axis=0)
        if row := missing(name, joint, a, at[a:b], gaps, "Put the hand on the grip before starting held, or start the hold later."
                          if known else "Give points or a solid in obstacles, so that its size is known, or put the hand on its origin."):
            # The hand may well be at the side of a crate whose size nobody wrote.
            yield row if known else dict(row, advisory=True)


def unassigned(args, obj, moving, palms):
    """No driver specified. Report the nearest palm, but leave the cause open."""
    import motion_drive
    turned, at = moving
    device = motion_drive.Part(obj)
    opening = motion_drive.opening(obj, at, turned)
    travel = np.abs(np.diff(opening)).cumsum()*device.length/device.unit
    if not len(travel) or travel[-1] <= LIMIT+1e-7:
        return
    name = obj["name"]
    frame = int(np.searchsorted(travel, LIMIT+1e-7))+1
    solids = solver.skins_of(args.get("obstacles", ()), name)

    def distance(palm):
        local = turned[frame].T @ (palm[frame]-at[frame])
        here = local+solver.home_of(obj)
        return min((s.distance(here[None])[0] for s in solids), default=np.linalg.norm(local))

    gap, joint = min((distance(palms[key]), joint) for joint, key in HANDS.items())
    if gap > LIMIT:
        fix = "Add a hand contact or set mechanism.powered if it moves on its own."
        where = "the part" if solids else "its origin"
        why = (f"No hand is assigned to {name!r}. At frame {frame} the nearest palm ({joint}) is {gap:.3f} m from {where}. {fix}")
        return dict(object=name, joint=joint, frame=frame, gapMetres=round(float(gap), 5),
                    movedMetres=round(float(travel[frame-1]), 5), why=why, fix=fix, advisory=True)


def part(args, obj, moving, palms):
    """Measure the handle, not the stationary hinge. Free coasting after release is allowed."""
    name = obj["name"]
    turned, at = moving
    holds = sorted(contacts(args, name), key=lambda h: h["startFrame"])
    targets = {joint: [(p["frame"], p[key]["position"]) for p in args["poses"]
                       if p.get(key, {}).get("space") == name and "position" in p[key]] for joint, key in HANDS.items()}
    if not holds:
        for joint, rows in targets.items():
            if rows:
                holds.append(dict(joint=joint, startFrame=rows[0][0], endFrame=rows[-1][0]+1))
        holds.sort(key=lambda h: h["startFrame"])
    if not holds:
        if row := unassigned(args, obj, moving, palms):
            yield row
        return
    for k, hold in enumerate(holds):
        joint, a, b = hold["joint"], hold["startFrame"], min(len(at), hold["endFrame"])
        if joint not in HANDS or a >= b:
            continue
        # Without a named grip a contact takes its place from the hand. A hand that pushes on may slide from one named place to the next.
        places = [v for f, v in targets[joint] if a <= f < b] or [turned[a].T @ (palms[HANDS[joint]][a]-at[a])]
        path = at[:b]+turned[:b] @ np.asarray(places[0], float)
        gaps = line(np.einsum("nji,nj->ni", turned[:b], palms[HANDS[joint]][:b]-at[:b]), places)
        first = a if k else 0
        if row := missing(name, joint, first, path[first:], gaps[first:],
                          "Reach the handle before it starts moving, or delay the opening keys."):
            yield row


def check(keys, args, tracks, sk, points):
    """Use the saved channels in both production and verification."""
    if args.get("partners"):
        return []
    n = len(tracks["root_positions"])
    moving = solver.tracks_of(args, n, solver.carried_by(tracks, sk, args.get("characterScale", 1.)))
    rows = []
    for obj in args["objects"]:
        if obj.get("held"):
            rows.extend(carried(args, obj, moving, points, tracks, sk))
        elif "mechanism" in obj and not obj["mechanism"].get("powered") and obj.get("keys"):
            rows.extend(part(args, obj, moving[obj["name"]], points))
    if rows:
        keys["unattended"] = rows
        keys["reviewFrames"] = sorted({*keys["reviewFrames"], *(row["frame"] for row in rows)})
    return [*(row["why"]+("" if row.get("advisory") else FAILS) for row in rows), *args.get("waits", ())]
