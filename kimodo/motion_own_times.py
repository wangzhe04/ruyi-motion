"""The times of a request that the engine may change, and the request with the times that a finished take has.

Standard library only: the program that answers reads finished takes, too, and has no numpy loaded."""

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


def delayed(args, row):
    """Move an independent hand target, its hold and release as one unit.
    A clock, another part of the body or a driven object owns its own time.
    """
    from motion_timeline import MAX_FRAMES

    if (row["part"] not in ("left-hand", "right-hand") or
            clocked(args, "base", "partners", "tempo", "speech", "hits", "chains",
                    "surfaceChecks", "taskChecks", "ballistic", "offsets", "flow", "rhythm")):
        return
    hand = row["part"].split("-")[0]+"Hand"
    first, delta = row["startFrame"], row["delayFrames"]
    poses = list(args["poses"])
    i = next(i for i, p in enumerate(poses) if p["frame"] == first)
    target = poses[i].get(hand, {})
    if "position" not in target or poses[i-1].get("ease") == "hold":
        return
    limit = args.get("frames", MAX_FRAMES)
    for j in range(i, len(poses)):
        p = poses[j]
        if j > i and p["frame"] >= row["endFrame"] and not p.get(hand, {}).get("relax"):
            break
        shared = p.keys()-{"frame", "name", "role", "purpose", "way", hand}
        if p.get(hand, {}).get("relax") and (shared or p["frame"]+delta >= limit) and p["frame"]-poses[j-1]["frame"] >= 18:
            break
        if shared or p.get("way", "auto") != "auto":
            return
        poses[j] = dict(p, frame=p["frame"]+delta)
        if p.get(hand, {}).get("relax"):
            break
    if poses[-1]["frame"] >= limit or any(a["frame"] >= b["frame"] for a, b in zip(poses, poses[1:])):
        return
    moved = dict(args, poses=poses)
    end = args.get("frames", poses[-1]["frame"]+1)
    name = None
    for obj in args.get("objects", ()):
        if obj.keys() & {"mechanism", "flights", "track", "drive"} or moves(obj):
            return
        if obj.get("held"):
            if name or len(obj["held"]) != 1:
                return
            hold = obj["held"][0]
            if (hold["joint"] != row["part"] or hold["startFrame"] != first or hold["endFrame"]+delta > end
                    or hold.keys() & {"palmPose", "passed", "snap"}):
                return
            name = obj["name"]
            shifted = dict(hold, startFrame=first+delta, endFrame=hold["endFrame"]+delta)
            moved["objects"] = [dict(o, held=[shifted]) if o is obj else o for o in args["objects"]]
    if target.get("space", "world") not in ("world", name):
        return
    if args.get("contacts"):
        contacts = []
        for c in args["contacts"]:
            if c["endFrame"] <= first:
                contacts.append(c)
            elif c["joint"] == row["part"] and c["startFrame"] == first and c["endFrame"]+delta <= end:
                contacts.append(dict(c, startFrame=first+delta, endFrame=c["endFrame"]+delta))
            else:
                return
        moved["contacts"] = contacts
    action = f"the {name} is taken" if name else f"the {row['part'].replace('-', ' ')} arrives"
    return moved, action
