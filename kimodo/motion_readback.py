"""Say in words where the body is at a frame, and where it runs through objects. For callers that cannot see."""
import math

# From, to, share of body mass, radius in metres. The body part named in reports.
_BODY = (("Hips", "Chest", .435, .12, "torso"), ("Chest", "Neck2", .06, .09, "torso"), ("Neck2", "HeadEnd", .081, .09, "head"),
         ("LeftArm", "LeftForeArm", .028, .045, "left-arm"), ("LeftForeArm", "LeftHand", .016, .04, "left-arm"),
         ("LeftHand", "LeftHandMiddle2", .006, .03, "left-hand"),
         ("RightArm", "RightForeArm", .028, .045, "right-arm"), ("RightForeArm", "RightHand", .016, .04, "right-arm"),
         ("RightHand", "RightHandMiddle2", .006, .03, "right-hand"),
         ("LeftLeg", "LeftShin", .1, .07, "left-leg"), ("LeftShin", "LeftFoot", .0465, .05, "left-leg"),
         ("LeftFoot", "LeftToeBase", .0145, .035, "left-foot"),
         ("RightLeg", "RightShin", .1, .07, "right-leg"), ("RightShin", "RightFoot", .0465, .05, "right-leg"),
         ("RightFoot", "RightToeBase", .0145, .035, "right-foot"))
_POINT = dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=-1000, maximum=1000))
OBSTACLES = dict(type="array", minItems=1, maxItems=24, description="Solid boxes the body must not pass through: roof, "
                 "sill, seat, table, wall. World metres. With `object`, the box moves with that object and is given where "
                 "it stands at 0 degrees. Reported as warnings with part, depth and frames.",
                 items=dict(type="object", additionalProperties=False, required=["name", "boxMin", "boxMax"], properties=dict(
                     name=dict(type="string", minLength=1, maxLength=40), boxMin=_POINT, boxMax=_POINT,
                     object=dict(type="string", minLength=1, maxLength=40))))
# Skin, cushions and a hand on a surface are not a collision.
_TOUCH, _REST = .02, .08


def validate(rows, objects=()):
    names = set()
    for i, row in enumerate(rows):
        if any(a >= b for a, b in zip(row["boxMin"], row["boxMax"])):
            raise ValueError(f"obstacles[{i}].boxMin must be smaller than boxMax on every axis")
        if row["name"] in names:
            raise ValueError(f"obstacles[{i}].name '{row['name']}' is used twice")
        if "object" in row and row["object"] not in objects:
            raise ValueError(f"obstacles[{i}].object '{row['object']}' is not in objects")
        names.add(row["name"])


def _index(sk):
    names = list(sk.bone_order_names)
    return {n: names.index(n) for row in _BODY for n in row[:2]} | {"Hips": names.index("Hips")}


def _runs(mask, gap=4):
    """Frame ranges, joining those that only a few frames keep apart."""
    import numpy as np
    mask = mask.copy()
    on = np.flatnonzero(mask)
    for a, b in zip(on, on[1:]):
        if 1 < b-a <= gap:
            mask[a:b] = True
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def clearance(tracks, sk, obstacles, poses=(), objects=None, *, scale=1.):
    """Deepest overlap per body part and box, in the units of the tracks. `scale` is the size of this body.

    `objects` maps a name to its rotation and position per frame.
    """
    import numpy as np
    ix, xyz = _index(sk), tracks["posed_joints"]
    n, rows = len(xyz), []
    steps = np.linspace(0., 1., 9)[None, :, None]
    rests, parts = {}, {}
    for a, b in zip(poses, [*poses[1:], None]):
        # A part that rests on something may sink into its cushion until the next pose says otherwise.
        for text in a.get("support", ()):
            part, _, place = text.partition("@")
            rests.setdefault(place, []).append((part, a["frame"]-8, b["frame"]+8 if b else n))
    for start, end, _, radius, part in _BODY:
        line = xyz[:, None, ix[start]]*(1-steps)+xyz[:, None, ix[end]]*steps
        parts.setdefault(part, []).append((line, np.full(steps.size, radius*scale)))
    for box in obstacles:
        lo, hi = np.array(box["boxMin"], float), np.array(box["boxMax"], float)
        for part, lines in parts.items():
            p, r = np.concatenate([x for x, _ in lines], axis=1), np.concatenate([x for _, x in lines])
            if "object" in box:
                turned, at = objects[box["object"]]
                # Back to where the object stands at 0 degrees in its first place, the frame the box is written in.
                p = np.einsum("nji,nkj->nki", turned, p-at[:, None])+at[0]
            outside = np.linalg.norm(np.maximum(np.maximum(lo-p, p-hi), 0.), axis=-1)
            inside = np.minimum(p-lo, hi-p).min(axis=-1)
            depth = np.where(inside > 0, r+inside, r-outside).max(axis=1)
            allowed = np.full(n, _TOUCH)
            for who, a, b in rests.get(box["name"], []):
                if who == "pelvis" and part in ("torso", "left-leg", "right-leg") or who == part:
                    allowed[max(0, a):b] = _REST
            if part.endswith("hand"):
                allowed[:] = np.maximum(allowed, .05)
            for a, b in _runs(depth > allowed):
                peak = a+int(np.where(depth > allowed, depth, 0.)[a:b].argmax())
                move = _way_out(p[peak], r, lo, hi)
                if "object" in box:
                    move = objects[box["object"]][0][peak] @ move
                rows.append(dict(obstacle=box["name"], part=part, depthMetres=round(float(depth[peak]), 3),
                                 startFrame=a, endFrame=b, peakFrame=peak, moveMetres=move.round(3).tolist()))
    return sorted(rows, key=lambda r: -r["depthMetres"])


def _way_out(p, r, lo, hi):
    """The shortest straight move that takes the whole part out through one face, not just its deepest point."""
    import numpy as np
    best = None
    for axis in range(3):
        side = [k for k in range(3) if k != axis]
        # Only what is in line with the box has to pass that face.
        off = np.linalg.norm(np.maximum(np.maximum(lo[side]-p[:, side], p[:, side]-hi[side]), 0.), axis=1)
        near = off < r
        if not near.any():
            continue
        reach = np.sqrt(r[near]**2-off[near]**2)
        for size in (float((hi[axis]-p[near, axis]+reach).max()), -float((p[near, axis]-lo[axis]+reach).max())):
            if best is None or abs(size) < abs(best[1]):
                best = axis, size
    move = np.zeros(3)
    if best:
        move[best[0]] = best[1]
    return move


_FIX = dict(head="Bend the spine, lean back or lower the pelvis before that frame.", torso="Move the pelvis path around it.")


def _go(move):
    """A short displacement in words, in scene axes."""
    k = max(range(3), key=lambda i: abs(move[i]))
    size = math.hypot(*move)
    if abs(move[k]) < .9*size:
        return f"by {move}"
    return f"{size:.2f} m " + (("up" if move[1] > 0 else "down") if k == 1 else f"towards {'+' if move[k] > 0 else '-'}{'XYZ'[k]}")


def warn(rows, limit=6):
    """One line per overlap, worst first."""
    return [f"{r['part']} is {r['depthMetres']:.2f} m inside '{r['obstacle']}' at frame {r['peakFrame']} "
            f"(frames {r['startFrame']} to {r['endFrame']-1}). The shortest way out is {_go(r['moveMetres'])}. "
            + _FIX.get(r["part"], "Raise or move its target, or add a pose that goes around.") for r in rows[:limit]]


def _where(v):
    """A direction in the body's own frame: x left, z front."""
    words = [f"{abs(v[2]):.2f} {'front' if v[2] > 0 else 'behind'}"] if abs(v[2]) >= .05 else []
    words += [f"{abs(v[0]):.2f} {'left' if v[0] > 0 else 'right'}"] if abs(v[0]) >= .05 else []
    return " ".join(words) or "in the middle"


def _height(y, marks):
    return min(marks, key=lambda k: abs(marks[k]-y))


def _bend(a, b, c):
    import numpy as np
    u, v = a-b, c-b
    return 180-math.degrees(math.acos(float(np.clip(u@v/(np.linalg.norm(u)*np.linalg.norm(v)+1e-9), -1, 1))))


def _weight(mass, spots, local):
    """Where the centre of mass is, seen from the line between the parts that carry it."""
    import numpy as np
    if not spots:
        return "nothing carries the body"
    a, b = spots[0][1], spots[-1][1]
    line, at = (b-a)[[0, 2]], (mass-a)[[0, 2]]
    t = float(np.clip(line@at/(line@line+1e-9), 0, 1))
    away = local(np.array([at[0]-t*line[0], 0., at[1]-t*line[1]]))
    # A foot reaches about 0.17 m ahead of the ankle and 0.06 m behind it.
    off = math.hypot(max(0., abs(away[0])-.06), max(0., away[2]-.17, -away[2]-.06))
    who = " and ".join(name for name, _ in spots)
    if off >= .03:
        return f"weight {off:.2f} m outside {who} ({_where(away)})"
    return f"weight over {who}"+("" if len(spots) == 1 else f", {round((1-t)*100)}% {spots[0][0]}")


def describe(tracks, sk, frames, *, ground=0., names=None, soles=None, palms=None, supports=None):
    """One compact line per frame. Metres and degrees, left and right are the character's own."""
    import numpy as np
    ix, xyz, turned = _index(sk), tracks["posed_joints"], tracks["global_rot_mats"]
    rows = []
    for k, f in enumerate(frames):
        p = {n: xyz[f, i] for n, i in ix.items()}
        front, left = turned[f, ix["Hips"], :, 2], turned[f, ix["Hips"], :, 0]
        if abs(front[1]) > .8:
            # Lying or bent double: the front points at the floor or the sky, the left side still tells the heading.
            front = np.array([-left[2], 0., left[0]])
        yaw = math.atan2(front[0], front[2])
        c, s = math.cos(yaw), math.sin(yaw)
        local = lambda v: np.array([c*v[0]-s*v[2], v[1], s*v[0]+c*v[2]])  # noqa: E731
        hips = p["Hips"]
        spine = local(p["Neck2"]-hips)
        lean, side = (math.degrees(math.atan2(spine[2], spine[1])), math.degrees(math.atan2(spine[0], spine[1])))
        mass = sum(m*(p[a]+p[b])/2 for a, b, m, *_ in _BODY)/sum(row[2] for row in _BODY)
        feet, floor = {}, {}
        for part in ("Left", "Right"):
            sole = soles[part.lower()][f] if soles else p[part+"Foot"]-[0, .08, 0]
            feet[part] = sole
            floor[part] = sole[1]-ground < .04
        marks = dict(floor=ground, knee=.5+ground, hip=hips[1], waist=hips[1]+.12, chest=p["Chest"][1], shoulder=p["LeftArm"][1],
                     face=p["Neck2"][1]+.12, overhead=p["HeadEnd"][1]+.15)
        text = [f"pelvis {hips[1]-ground:.2f} high at x {hips[0]:.2f} z {hips[2]:.2f}, faces {round(math.degrees(yaw))}"]
        text.append(f"leans {abs(lean):.0f} {'forward' if lean > 0 else 'back'}"
                    + (f" {abs(side):.0f} {'left' if side > 0 else 'right'}" if abs(side) >= 5 else ""))
        held = None if supports is None or supports[k] is None else [s.partition("@") for s in supports[k]]
        if held and any(part == "pelvis" for part, *_ in held):
            text.append("sits on "+next(place or "its support" for part, _, place in held if part == "pelvis"))
        else:
            # Declared feet count wherever they stand. Without a declaration only those on the floor do.
            spots = [(x.lower()+" foot", feet[x]) for x in feet if (
                floor[x] if held is None else any(part == x.lower()+"-foot" for part, *_ in held))]
            hands = [part.replace("-", " ") for part, *_ in held or () if part.endswith("hand")]
            if hands and not spots:
                text.append("hangs or leans on "+" and ".join(hands))
            else:
                text.append(_weight(mass, spots, local)+("" if not hands else ", also on "+" and ".join(hands)))
        for part in ("Left", "Right"):
            v = local(feet[part]-hips)
            text.append(f"{part[0]} foot {'on floor' if floor[part] else f'{feet[part][1]-ground:.2f} up'} {_where(v)}")
        for part in ("Left", "Right"):
            hand = palms[part.lower()][f] if palms else p[part+"Hand"]
            text.append(f"{part[0]} hand {_height(hand[1], marks)} height {_where(local(hand-hips))}")
        knees = [_bend(p[x+"Leg"], p[x+"Shin"], p[x+"Foot"]) for x in ("Left", "Right")]
        elbows = [_bend(p[x+"Arm"], p[x+"ForeArm"], p[x+"Hand"]) for x in ("Left", "Right")]
        text.append(f"knees {knees[0]:.0f}/{knees[1]:.0f} elbows {elbows[0]:.0f}/{elbows[1]:.0f}")
        rows.append(dict(frame=int(f), **({"name": names[k]} if names and names[k] else {}), body="; ".join(text)))
    return rows


_BEAT = ("Hips", "Chest", "HeadEnd", "LeftForeArm", "LeftHand", "RightForeArm", "RightHand", "LeftShin", "LeftFoot",
         "RightShin", "RightFoot")


def rhythm(tracks, sk):
    """How unequal the beats are: the spread of the gaps between moments when the whole body is slowest.

    Acted and generated clips mostly measure .45 to .9, walking and repeated moves less. Takes that a person
    called slow and even measured .17 to .38. Too few beats say nothing.
    """
    import numpy as np
    names = list(sk.bone_order_names)
    x = tracks["posed_joints"][:, [names.index(n) for n in _BEAT]]
    if len(x) < 90:
        return None
    speed = np.convolve(np.linalg.norm(np.diff(x, axis=0), axis=-1).mean(axis=1)*30, np.ones(5)/5, "same")
    lows = [i for i in range(3, len(speed)-3) if speed[i] == speed[i-3:i+4].min()]
    gaps = np.diff([a for a, b in zip(lows, [*lows[1:], 10**9]) if b-a > 2])
    if len(gaps) < 10:
        return None
    return dict(beats=len(gaps)+1, everyFrames=round(float(gaps.mean()), 1), spread=round(float(gaps.std()/gaps.mean()), 2),
                meanSpeedMetresPerSecond=round(float(speed.mean()), 2))


def _standing(tracks, sk):
    """Frames in which the body stands on its legs: hips high above the lower foot and a foot near its lowest point."""
    import numpy as np
    names, xyz = list(sk.bone_order_names), tracks["posed_joints"]
    feet = np.minimum(*(xyz[:, names.index(n), 1] for n in ("LeftToeBase", "RightToeBase")))
    return (xyz[:, names.index("Hips"), 1]-feet > .8) & (feet-np.percentile(feet, 10) < .1)


def sideways(tracks, sk, *, least=.5):
    """Stretches where a standing body travels across the way it faces, like a crab."""
    import numpy as np
    hips = tracks["posed_joints"][:, list(sk.bone_order_names).index("Hips")]
    front = tracks["global_rot_mats"][:, 0][:, [0, 2], 2]
    step = np.diff(hips[:, [0, 2]], axis=0)
    size = np.linalg.norm(step, axis=1)
    along = np.abs((step*front[:-1]).sum(axis=1))/np.maximum(size*np.linalg.norm(front[:-1], axis=1), 1e-9)
    rows = []
    for a, b in _runs((size*30 > .25) & (along < .64) & _standing(tracks, sk)[:-1]):
        gone = float(np.linalg.norm(hips[b, [0, 2]]-hips[a, [0, 2]]))
        if gone >= least:
            rows.append(dict(startFrame=a, endFrame=b, metres=round(gone, 2),
                             facing=round(math.degrees(math.atan2(*front[(a+b)//2]))),
                             heading=round(math.degrees(math.atan2(*(hips[b, [0, 2]]-hips[a, [0, 2]]))))))
    return rows


def acting(tracks, sk, *, scale=1.):
    """Notes on how it moves rather than whether it reaches. They never fail a take. `scale` turns distances into the caller's."""
    import numpy as np
    notes, beat = [], rhythm(tracks, sk)
    for row in sideways(tracks, sk):
        row["metres"] = round(row["metres"]*scale, 2)
        notes.append(f"The body walks sideways for {row['metres']} m between frames {row['startFrame']} and {row['endFrame']}: "
                     f"it faces {row['facing']} but goes towards {row['heading']}. People turn first and then walk where they "
                     "face. Set pelvis.yawDegrees to the way it goes, or take it backwards. Keep it only for a guard stance or "
                     "a side step that is meant.")
    names, xyz = list(sk.bone_order_names), tracks["posed_joints"]
    up = np.flatnonzero(_standing(tracks, sk))[::3]
    if len(up) >= 15:
        knee = np.array([min(_bend(*(xyz[f, names.index(side+part)] for part in ("Leg", "Shin", "Foot")))
                             for side in ("Left", "Right")) for f in up])
        # Recorded and generated people straighten one leg most of the time: 6 to 22 degrees in the middle.
        if np.median(knee) > 27:
            notes.append(f"The person never stands up: while on their feet even the straighter knee is bent by "
                         f"{np.median(knee):.0f} degrees most of the time, people have 5 to 20. Raise the pelvis to about "
                         f"{scale:.2f} m in upright poses. Keep it only for sneaking, a fighting stance or a heavy load.")
    if beat:
        beat["meanSpeedMetresPerSecond"] = round(beat["meanSpeedMetresPerSecond"]*scale, 2)
        hips = tracks["posed_joints"][:, list(sk.bone_order_names).index("Hips")]
        walking = np.mean((np.linalg.norm(np.diff(hips[:, [0, 2]], axis=0), axis=1)*30 > .4) & _standing(tracks, sk)[:-1])
        # A short take scatters more by chance, so it has to be more even before it is named.
        if walking < .5 and beat["spread"] < .5-.5/math.sqrt(beat["beats"]-1):
            notes.append(f"The rhythm may be too even: {beat['beats']} beats, one every {beat['everyFrames']:.0f} frames, spread "
                         f"{beat['spread']}. Lively acting has .45 or more. Make the decisive moves quicker, let others settle or "
                         "overlap, and check the total time against a recipe. Ignore this for walking, waving, hammering and "
                         "other moves that repeat.")
    return notes, beat
