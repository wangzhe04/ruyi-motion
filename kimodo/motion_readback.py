"""Say in words where the body is at a frame, and where it runs through objects. For callers that cannot see."""
import math

import motion_geometry_cache
import motion_rules as rules
import motion_solids

_KNEE_RADIUS = .05
# From, to, share of body mass, radius in metres. The body part named in reports.
_BODY = (("Hips", "Chest", .435, .12, "torso"), ("Chest", "Neck2", .06, .09, "torso"), ("Neck2", "HeadEnd", .081, .09, "head"),
         ("LeftArm", "LeftForeArm", .028, .045, "left-arm"), ("LeftForeArm", "LeftHand", .016, .04, "left-arm"),
         ("LeftHand", "LeftHandMiddle2", .006, .03, "left-hand"),
         ("RightArm", "RightForeArm", .028, .045, "right-arm"), ("RightForeArm", "RightHand", .016, .04, "right-arm"),
         ("RightHand", "RightHandMiddle2", .006, .03, "right-hand"),
         ("LeftLeg", "LeftShin", .1, .07, "left-leg"), ("LeftShin", "LeftFoot", .0465, _KNEE_RADIUS, "left-leg"),
         ("LeftFoot", "LeftToeBase", .0145, .035, "left-foot"),
         ("RightLeg", "RightShin", .1, .07, "right-leg"), ("RightShin", "RightFoot", .0465, _KNEE_RADIUS, "right-leg"),
         ("RightFoot", "RightToeBase", .0145, .035, "right-foot"))
_POINT = dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=-1000, maximum=1000))
OBSTACLES = dict(type="array", minItems=1, maxItems=64, description="Solid things the body must not pass through: roof, "
                 "sill, seat, table, wall. Boxes by boxMin and boxMax, or another shape. Filled volumes, tested against the skin of every limb: for a table or a "
                 "chair give the top as a thin "
                 "slab, not the room under it. World metres. With `object`, it moves with that object and is still given in world metres, where it "
                 "stands at first: the object at its origin and 0 degrees. Reported as warnings with part, depth and frames, and drawn in pictures.",
                 items=dict(type="object", additionalProperties=False, required=["name"], properties=dict(
                     name=dict(type="string", minLength=1, maxLength=40), boxMin=_POINT, boxMax=_POINT,
                     object=dict(type="string", minLength=1, maxLength=40), **motion_solids.PROPERTIES)))
# Skin, cushions and a hand on a surface are not a collision.
_TOUCH = rules.at("clearance.skin")


def validate(rows, objects=()):
    names, faults = set(), []
    for i, row in enumerate(rows):
        try:
            motion_solids.validate(row, f"obstacles[{i}]")
        except ValueError as exc:
            faults.append(str(exc))
            continue
        if row["name"] in names:
            faults.append(f"obstacles[{i}].name '{row['name']}' is used twice")
        if "object" in row and row["object"] not in objects:
            faults.append(f"obstacles[{i}].object '{row['object']}' is not in objects")
        names.add(row["name"])
    if faults:
        raise ValueError("\n".join(faults))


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


def exclude_touches(stage, joint, free):
    """Exclude skin contact even when nobody wrote a hold or a support."""
    import numpy as np
    import motion_skin
    frames = np.flatnonzero(free)
    for first in range(0, len(frames), 64):
        at = frames[first:first+64]
        skin = motion_skin.all_of(joint, stage.turned[at], stage.xyz[at], stage.size)
        free[at] &= skin[:, :, 1].min(axis=1) > stage.ground+.005
        for solid in stage.placed:
            if solid.ghost:
                continue
            way = stage.placed.way(solid, stage.n)
            points = skin if way is None else np.einsum("nji,nmj->nmi", way[0][at], skin-way[1][at, None])
            free[at] &= solid.distance(points).min(axis=1) > .005


@motion_geometry_cache.remember("clearance")
def clearance(tracks, sk, obstacles, poses=(), objects=None, *, homes=None, fists=(), touches=None, scale=1., ground=None, report_soft=False, brushes=None):
    """Deepest overlap per body part and solid, in the units of the tracks. `scale` is the size of this body.

    `objects` maps a name to its rotation and position per frame. `fists` are (object, side, first, end) of what a hand holds,
    `touches` the same of what a hand is placed on, if the caller knows. Measured on the skin and between the frames too.
    """
    import motion_clearance
    return motion_clearance.measure(tracks, sk, obstacles, _BODY, _runs, poses, objects, homes=homes, fists=fists, touches=touches,
                                    scale=scale, ground=ground, report_soft=report_soft, brushes=brushes)


_FIX = dict(head="Bend the spine, lean back or lower the pelvis before that frame.", torso="Move the pelvis path around it.")


def _go(move):
    """A short displacement in words, in scene axes."""
    k = max(range(3), key=lambda i: abs(move[i]))
    size = math.hypot(*move)
    if abs(move[k]) < .9*size:
        return f"by {move}"
    return f"{size:.2f} m " + (("up" if move[1] > 0 else "down") if k == 1 else f"towards {'+' if move[k] > 0 else '-'}{'XYZ'[k]}")


def _rest(text):
    """What to write. Unless it is a whole sentence, going around helps as well."""
    return text if text.endswith(".") else text+", or add a pose that goes around."


def warn(rows, limit=6, targets=None):
    """One line per overlap, worst first. Before them one line for a seat that nobody declared: it is behind the others.
    targets: what to write instead, by (part, obstacle, peakFrame), where the caller knows it."""
    targets = targets or {}
    seats = {r["obstacle"]: r for r in reversed(rows) if r.get("seat") and r["part"] == "torso"}
    rows = [*seats.values(), *(r for r in rows if not (r.get("seat") and r["obstacle"] in seats))]
    return [f"{r['part']} is {r['depthMetres']:.2f} m inside '{r['obstacle']}' (frames {r['startFrame']} to {r['endFrame']-1}), and no pose says that it "
            f"carries the body. If the person sits or lies on it, write \"support\": [\"pelvis@{r['obstacle']}\"] in those poses"
            + (". Set soft only for a surface that compresses." if rules.rule() >= 64 else
               " and keep the height: a seat may give way. Do not raise the body or bend the back for it.") if r["obstacle"] in seats and r.get("seat") else
            f"{r['part']} goes right through '{r['obstacle']}' at frame {r['peakFrame']} (frames {r['startFrame']} to {r['endFrame']-1}): it is {r['depthMetres']:.2f} m past the "
            f"side where it went in. The way back is {_go(r['moveMetres'])}. {_rest(targets.get((r['part'], r['obstacle'], r['peakFrame']), 'Move its target to this side'))}" if r.get("through") else
            f"{r['part']} is {r['depthMetres']:.2f} m inside '{r['obstacle']}' at frame {r['peakFrame']} "
            f"(frames {r['startFrame']} to {r['endFrame']-1}). The shortest way out is {_go(r['moveMetres'])}. "
            + _FIX.get(r["part"], _rest(targets.get((r['part'], r['obstacle'], r['peakFrame']), 'Raise or move its target'))) for r in rows[:limit+len(seats)]]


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
        # Upside down the own left is on the other side of where the front points.
        own = -1. if c*left[0]-s*left[2] < 0 else 1.
        local = lambda v: np.array([own*(c*v[0]-s*v[2]), v[1], s*v[0]+c*v[2]])  # noqa: E731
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
        text.append("upside down" if turned[f, ix["Hips"], 1, 1] < -.34 else
                    f"leans {abs(lean):.0f} {'forward' if lean > 0 else 'back'}"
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


_SKIN = {"hand": .02, "forearm": .025}         # metres of skin and clothes that give way
_SEGMENT = {"Arm": "upper arm", "ForeArm": "forearm", "Hand": "hand", "Leg": "thigh", "Shin": "shin", "Foot": "foot"}
# How much of the depth that two centre lines can have counts as passing through. What people do stays below: hands on the
# hips, in pockets or on the head, a tuck, knees in the arms .34, a leg over the other .78, arms folded tightly .57.
# A knee against the chest shows at once: hugged knees measure .1, a leg that a person saw go through the ribs .3.
_INSIDE = {("leg", "arm"): .55, ("arm", "body"): .6, ("leg", "body"): .18, ("leg", "leg"): .8}


def _apart(p, q, a, b):
    """Distance of the lines p to q and a to b in every frame."""
    import numpy as np
    u, v, w = q-p, b-a, p-a
    uu, uv, vv, uw, vw = ((x*y).sum(axis=-1) for x, y in ((u, u), (u, v), (v, v), (u, w), (v, w)))
    s = np.clip((uv*vw-vv*uw)/np.maximum(uu*vv-uv*uv, 1e-12), 0., 1.)
    t = np.clip((uv*s+vw)/vv, 0., 1.)
    s = np.clip((uv*t-uw)/uu, 0., 1.)
    t = np.clip((uv*s+vw)/vv, 0., 1.)
    return np.linalg.norm(w+u*s[..., None]-v*t[..., None], axis=-1)


# A leg as round pieces: bone, share of its length or metres in the foot, radius in metres.
_LEG = [("thigh", k, r) for k, r in ((.4, .076), (.55, .072), (.7, .068), (.85, .062), (1., .057))]+[
    ("shin", k, r) for k, r in ((.15, .055), (.3, .055), (.45, .054), (.6, .05), (.75, .045), (.9, .041))]+[
    ("foot", z, r) for z, r in ((-.05, .036), (.03, .04), (.11, .042), (None, .036))]
LEG_RADII = tuple(r for *_, r in _LEG)
# Metres that two thighs give way, and that anything else on a leg does with its clothes.
_FLESH, _CLOTH = .04, .015
# Degrees about the bone. Clips fitted to film and generated ones mostly stay under 25 in the wrist and the ankle, at most 40 and 46,
# and under 96 in the forearm.
_WRUNG = dict(wrist=45., forearm=105., foot=50.)
_THROUGH = .03                                 # metres of one leg in the other that show
# The same for a step that is through in one or two frames: for the two thighs, which gave way by more already, and for the rest.
# A shoe or a calf that brushes the other leg this briefly does not show. An approved way into a car has .044, a fit of a film .053.
_DASH = .035, .055
# What nobody takes for a person any more, so the take fails: degrees in an ankle, metres of an arm in the trunk by its centre
# lines, metres below the skin. An approved way onto a bicycle turns an ankle by 96 degrees.
_GRAVE = dict(ankle=rules.at("self.ankleTurn"), through=rules.at("self.armInTrunk"), skin=rules.at("self.skin")["deep"], lasting=rules.at("self.skin")["frames"])
FAILS = " The take fails for it."
_QUIET = 25.                                   # degrees per second at which a part of the body rests


def leg_points(hip, knee, ankle, foot, toe, toes):
    """Middle of every piece of one leg, (frames, pieces, 3). foot and toes are the rotations of the two, the rest are joints."""
    import numpy as np
    rows = []
    for bone, k, _ in _LEG:
        rows.append(hip+(knee-hip)*k if bone == "thigh" else knee+(ankle-knee)*k if bone == "shin" else
                    toe+toes @ np.array([0., 0., .05]) if k is None else ankle+foot @ np.array([0., -.045, k]))
    return np.stack(rows, axis=1)


# How thick the skin of the reference body is around the bone at nine places of thigh and shin, metres. A foot stands on things, so only its
# upper half counts.
LEG_LINES = (.074, .089, .090, .083, .078, .074, .069, .066, .060, .066, .068, .072, .073, .067, .058, .046, .038, .037, *([.035]*9))


def leg_lines(hip, knee, ankle, toe):
    """Places along the bones of a leg for a quick look at how near it is to a thing, (frames, places, 3). LEG_LINES is the radius at each of them."""
    import numpy as np
    steps = np.linspace(0., 1., 9)[:, None]
    return np.concatenate([a[:, None]*(1-steps)+b[:, None]*steps for a, b in ((hip, knee), (knee, ankle), (ankle, toe))], axis=1)


def legs_inside(left, right):
    """How deep each piece of the left leg is in each of the right one beyond what gives way, (frames, pieces, pieces)."""
    import numpy as np
    radius, thigh = np.array(LEG_RADII), np.array([bone == "thigh" for bone, *_ in _LEG])
    # Squares of a difference, written out: this is asked very often.
    apart = np.sqrt(np.maximum(0., (left*left).sum(axis=-1)[:, :, None]+(right*right).sum(axis=-1)[:, None]-2.*left @ right.transpose(0, 2, 1)))
    return radius[:, None]+radius-np.where(thigh[:, None] & thigh, _FLESH, _CLOTH)-apart


def _rolled(tracks, sk, bone, end):
    """Degrees that this joint turns about the bone from it, or about the bone into it if that is named, without jumps at 180."""
    import numpy as np
    from motion_edit import wound
    names, rest = list(sk.bone_order_names), sk.neutral_joints.numpy().astype(float)
    tip = names.index(end)
    along = rest[tip]-rest[sk.joint_parents.tolist()[tip]]
    return np.degrees(wound(tracks["local_rot_mats"][:, names.index(bone)].astype(float), along/np.linalg.norm(along)))


def wrung(tracks, sk, before=None, *, clip_feet=None, fps=30):
    """Where a wrist, a forearm or an ankle turns about its bone farther than people do. Rows with the frames and the degrees."""
    import numpy as np
    rows = []
    if "LeftForeArm" not in sk.bone_order_names:
        return rows
    for side in ("left", "right"):
        name = side.capitalize()
        for part, kind, joints in (("wrist", "wrist", ((name+"Hand", name+"Hand"),)), ("foot", "ankle", ((name+"Foot", name+"Foot"),)),
                                   ("forearm", "wrist", ((name+"ForeArm", name+"Hand"), (name+"Hand", name+"Hand")))):
            turned = sum(_rolled(tracks, sk, *joint) for joint in joints)
            turned = turned-360*np.round(np.median(turned)/360)
            much = np.abs(turned)
            groups = [(rows, much)]
            if before is not None:
                # What the base clip does already is not the edit's fault.
                previous = sum(_rolled(before, sk, *joint) for joint in joints)[:len(much)]
                if part == "foot" and clip_feet is not None:
                    # Compare the same frames and turns. A small change can cross either limit.
                    old = previous-360*np.round(np.median(previous)/360)
                    turn, amount = turned[:len(old)], much[:len(old)]
                    crossed = (np.rint(np.abs(old)) <= _GRAVE["ankle"]) & (np.rint(amount) > _GRAVE["ankle"])
                    same = np.zeros(len(much), bool)
                    same[:len(old)] = (np.abs(old) > _WRUNG[part]) & (old*turn > 0.) & (amount <= np.abs(old)+10.) & ~crossed
                    groups = [(clip_feet["changed"], np.where(same, 0., much)), (clip_feet["inherited"], np.where(same, much, 0.))]
                else:
                    much[:len(previous)] = np.where(much[:len(previous)] > np.abs(previous)+10., much[:len(previous)], 0.)
            for group, magnitude in groups:
                for first, last in _runs(magnitude > _WRUNG[part], round(4*fps/30)):
                    if (last-first)/fps >= .1:
                        peak = first+int(magnitude[first:last].argmax())
                        group.append(dict(kind=kind, side=side, part=part, startFrame=first, endFrame=last, peakFrame=peak, degrees=round(float(turned[peak]))))
    return rows


def crossed(tracks, sk, *, planned=(), before=None, fps=30):
    """Where one leg goes into the other, and which parts. Two thighs and clothes give way first."""
    import numpy as np
    names = list(sk.bone_order_names)
    if "LeftToeBase" not in names:
        return []

    def depth(tracks):
        xyz, turned = tracks["posed_joints"].astype(float), tracks["global_rot_mats"].astype(float)
        hip, knee, ankle, toe = zip(*([names.index(side+part) for part in ("Leg", "Shin", "Foot", "ToeBase")] for side in ("Left", "Right")))
        return legs_inside(*(leg_points(xyz[:, hip[k]], xyz[:, knee[k]], xyz[:, ankle[k]], turned[:, ankle[k]], xyz[:, toe[k]], turned[:, toe[k]])
                             for k in (0, 1)))
    deep = depth(tracks)
    most = deep.max(axis=(1, 2))
    if before is not None:
        old = depth(before).max(axis=(1, 2))[:len(most)]
        most[:len(old)] = np.where(most[:len(old)] > np.maximum(old, 0.)+.01, most[:len(old)], 0.)
    for a, b in planned:
        most[a:b+1] = 0.
    rows = []
    for first, last in _runs(most > _THROUGH/2, round(.1*fps)):
        peak = first+int(most[first:last].argmax())
        one, other = np.unravel_index(deep[peak].argmax(), deep[peak].shape)
        if most[peak] > (_THROUGH if (last-first)/fps >= .1 else _DASH[not _LEG[one][0] == _LEG[other][0] == "thigh"]):
            rows.append(dict(left=_LEG[one][0], right=_LEG[other][0], startFrame=first, endFrame=last, peakFrame=peak, metres=round(float(most[peak]), 3)))
    return rows


_PARTS = dict(arms=("LeftArm", "LeftForeArm", "LeftHand"), others=("RightArm", "RightForeArm", "RightHand"), leg=("LeftLeg", "LeftShin", "LeftFoot"),
              step=("RightLeg", "RightShin", "RightFoot"), torso=("Hips", "Spine1", "Spine2", "Chest"), head=("Neck1", "Head"))


def stops(tracks, sk, *, fps=30):
    """Moments between two moves in which no part of the body turns, as (first, last) frames. A longer hold is a pose."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    names, r = list(sk.bone_order_names), tracks["local_rot_mats"].astype(float)
    # Only the rhythm filter needs a 30 Hz grid.
    count = math.floor((len(r)-1)*30/fps+1e-6)+1
    if "LeftForeArm" not in names or count < 60:
        return []
    times = np.minimum(np.arange(count)*fps/30, len(r)-1)
    rows = []
    for part in _PARTS.values():
        ids = [names.index(name) for name in part]
        turns = r[:, ids]
        step = Rotation.from_matrix((turns[:-1].swapaxes(-1, -2) @ turns[1:]).reshape(-1, 3, 3)).magnitude().reshape(-1, len(ids))
        travel = np.degrees(np.sqrt((step**2).mean(axis=1)))
        if fps != 30:
            # Count turns in both directions even when they cancel between filter samples.
            travel = np.diff(np.interp(times, np.arange(len(r)), np.r_[0., travel.cumsum()]))
        pace = travel*30
        rows.append(np.convolve(np.pad(pace, 1, mode="edge"), (.25, .5, .25), "valid"))
    fastest = np.max(rows, axis=0)
    return [(round(a*fps/30), round(b*fps/30)) for a, b in _runs(fastest < _QUIET, 1) if 3 <= b-a < 18 and a and b < len(fastest)
            and fastest[max(0, a-20):a].max() > 2*_QUIET and fastest[b:b+20].max() > 2*_QUIET]


def wringing(rows, *, advisory=False):
    """What wrung() found as (kind, row, why, fix), the worst of every joint."""
    worst = {}
    for row in rows:
        key = row["kind"], row["side"]
        # A wrung wrist says more than the forearm that turns with it.
        if key not in worst or (row["part"] != "forearm", abs(row["degrees"])) > (worst[key]["part"] != "forearm", abs(worst[key]["degrees"])):
            worst[key] = row
    for (kind, side), row in sorted(worst.items(), key=lambda item: -abs(item[1]["degrees"])):
        if row["part"] == "foot":
            yield ("ankle_wrung", row, f"The {side} foot is turned {abs(row['degrees'])} degrees about its shin, an ankle has about 30.",
                   f"Turn the knee the same way with {side}Foot.swivelDegrees, turn the pelvis, or bring yawDegrees of the foot closer to where the knee points."
                   +FAILS*(not advisory and abs(row["degrees"]) > _GRAVE["ankle"]))
        elif row["part"] == "wrist":
            yield ("wrist_wrung", row, f"The {side} hand is turned {abs(row['degrees'])} degrees about its forearm in the wrist, which has almost no such turn.",
                   "Let the forearm turn, up to 85 degrees, and the upper arm for the rest. Bones that a tool solves do so by themselves.")
        else:
            yield ("wrist_wrung", row, f"The {side} hand is turned {abs(row['degrees'])} degrees about its forearm, a forearm reaches about 85.",
                   f"Turn the palm less far, or move the {side} elbow with swivelDegrees so that the whole arm helps.")


def legs_through(tracks, sk, *, scale=1., before=None):
    """Where the skin of one leg is deep in the other, thighs too, as rows like those of clearance with the other leg as the obstacle. In metres of the scene."""
    import motion_selfclip
    import motion_skin
    if not motion_skin.can(sk, tracks):
        return []
    rows = motion_selfclip.measure(tracks["global_rot_mats"], tracks["posed_joints"]*scale, scale, pairs=(("left-leg", "right-leg"),),
                                   before=None if before is None else (before["global_rot_mats"], before["posed_joints"]))
    return [dict(row, obstacle=row["other"]) for row in rows if row["depthMetres"] >= rules.at("self.legs")]


def feet_exchanged(xyz, names, a, b, f):
    """What to check if the left foot is on the right side of the right one in nearly all of a crossing of a second or more. Else None.
    Feet that are set farther apart then cross more. A shorter crossing is a step around the other leg."""
    import numpy as np
    across = (xyz[:, names.index("LeftLeg")]-xyz[:, names.index("RightLeg")])[:, [0, 2]]
    feet = (xyz[:, names.index("LeftFoot")]-xyz[:, names.index("RightFoot")])[:, [0, 2]]
    # On the side the hips lie on top of each other: what is left of their line in the ground plane is noise.
    level = np.linalg.norm(across, axis=1) > .5*np.linalg.norm(xyz[:, names.index("LeftLeg")]-xyz[:, names.index("RightLeg")], axis=1)
    # Feet that point backwards were left behind by hips that turned. They need steps, not other names.
    toes = sum(xyz[:, names.index(side+"ToeBase")]-xyz[:, names.index(side+"Foot")] for side in ("Left", "Right"))[:, [0, 2]]
    along = toes[:, 1]*across[:, 0]-toes[:, 0]*across[:, 1] > 0
    wrong = level & along & ((across*feet).sum(axis=1) < 0)
    if b-a < 30 or not wrong[f] or wrong[a:b].mean() < .8:
        return None
    left = (across[f]/max(float(np.linalg.norm(across[f])), 1e-9)).round(1)+0.
    # Short enough for a finding, which keeps 300 characters with its prefix.
    return ("The left foot is mostly on the right side of the right one. If the hips turned there, write move=turn on the pose before. "
            f"Else check whether leftFoot and rightFoot are exchanged. At frame {f} the person's own left is [{left[0]:.1f}, 0, {left[1]:.1f}].")


def legged(rows, tracks=None, sk=None):
    """One sentence for each time that legs go through each other, the deepest first. They fail a take."""
    told = []
    for row in sorted(rows, key=lambda row: -row["depthMetres"]):
        if not any(row["startFrame"] < other["endFrame"]+6 and other["startFrame"] < row["endFrame"]+6 for other in told):
            told.append(row)
    advice = ("Place the feet farther apart, let the moving foot go around the other leg with one more pose, or turn a knee out with swivelDegrees. "
              "In a turn the foot on that side opens first and the other goes around its toes. move=turn places both.")
    if told and tracks is not None and rules.rule() >= 9:
        # Look along the person's own hip line. World X alone is wrong after a turn.
        names, xyz = list(sk.bone_order_names), tracks["posed_joints"]
        across = xyz[:, names.index("LeftLeg")]-xyz[:, names.index("RightLeg")]
        feet = xyz[:, names.index("LeftFoot")]-xyz[:, names.index("RightFoot")]
        if ((across[:, 0]*feet[:, 0]+across[:, 2]*feet[:, 2]) < 0).all():
            advice = ("The left ankle stays to the right of the right ankle throughout the take. Check the targets of leftFoot and rightFoot before widening the stance. "
                      "Facing +Z, the person's left is +X. Facing -Z, it is -X.")
    def way(row):
        return tracks is not None and rules.rule() >= 63 and feet_exchanged(
            tracks["posed_joints"], list(sk.bone_order_names), row["startFrame"], row["endFrame"], row["peakFrame"]) or advice
    return [f"The {row['where']} is {row['depthMetres']:.2f} m inside the {row['in']} at frame {row['peakFrame']} (frames {row['startFrame']} to {row['endFrame']-1}), measured on the skin. "
            +way(row)+FAILS for row in told], [row["peakFrame"] for row in told]


def crossing(rows, scale=1.):
    """What crossed() found as (kind, row, why, fix), deepest first."""
    for row in sorted(rows, key=lambda row: -row["metres"]):
        yield ("legs_through", row, f"The left {row['left']} is {row['metres']*scale:.2f} m inside the right {row['right']}.",
               "Place the feet farther apart, let the moving foot go around the other leg with one more pose, or turn a knee out with swivelDegrees. "
               "In a turn the foot on that side opens first and the other goes around its toes. move=turn places both.")


def resting(spans, *, fps=30):
    """What stops() found as (kind, row, why, fix). One stop can be meant, several make a list of separate moves."""
    if len(spans) >= 2:
        where = ", ".join(f"{a} to {b}" for a, b in spans[:4])
        yield ("stop_and_go", dict(startFrame=spans[0][0], endFrame=spans[-1][1], peakFrame=spans[0][0], spans=spans),
               f"The whole body comes to rest {len(spans)} times between moves, at frames {where}. It reads as one command after the other.",
               "Start the next weight shift or look before the hand is done, and let torso and head never stop completely. "
               f"Move the pelvis and head keys of the next move {max(1, round(4*fps/30))} to {max(1, round(10*fps/30))} frames earlier. "
               "Keep a stop that is meant.")


def bodily(tracks, sk, *, scale=1., planned=(), before=None, limit=4, clip_feet=None):
    """Notes on joints, legs and stops. A clip edit can collect changed and inherited ankle turns separately."""
    found = [*wringing(wrung(tracks, sk, before, clip_feet=clip_feet)), *crossing(crossed(tracks, sk, planned=planned, before=before), scale),
             *(resting(stops(tracks, sk)) if before is None else ())]
    notes = []
    for kind, row, why, fix in found[:limit]:
        at = "" if kind == "stop_and_go" else f" (frames {row['startFrame']} to {row['endFrame']-1}, most at {row['peakFrame']})"
        notes.append((f"{why[:-1]}{at}. {fix}", row["peakFrame"]))
    # A note on stops names its frames itself, and one picture does not show them.
    return [text for text, _ in notes], [peak for (_, peak), (kind, *_) in zip(notes, found) if kind != "stop_and_go"]


def _limbs():
    """Pairs that can pass through each other: both limbs, whether each is a leg, an arm or the body, and two segments."""
    rows = []
    for start, end, _, radius, part in _BODY:
        side, _, kind = part.partition("-")
        limb = (f"{side} {'leg' if kind in ('leg', 'foot') else 'arm'}" if kind else part)
        name = f"{side} {_SEGMENT[start[len(side):]]}" if kind else part
        rows.append((limb, limb.split()[-1] if kind else "body", name, start, end, radius))
    for i, one in enumerate(rows):
        for other in rows[i+1:]:
            for a, b in ((one, other), (other, one)):
                # A thigh starts in the torso and an upper arm beside it. Folded arms may lie in each other.
                if a[0] != b[0] and (a[1], b[1]) in _INSIDE and not (
                        a[2].endswith(("thigh", "upper arm")) and b[3] in ("Hips", "Chest") and (b[3] == "Hips" or a[1] == "arm")):
                    yield a, b
                    break


def tangled(tracks, sk, *, scale=1., planned=(), before=None, limit=3):
    """Limbs that pass through each other or through the body, deepest first, and the frames to look at.

    Only an arm deep inside the trunk or the head fails a take: the sizes are those of an average body, and skin gives way. planned are the frame ranges of
    steps that the engine placed, which answer for the legs themselves. before are the tracks of a base clip.
    """
    import numpy as np
    names, xyz, rows = list(sk.bone_order_names), tracks["posed_joints"], {}
    walking = np.zeros(len(xyz), bool)
    for a, b in planned:
        walking[a:b+1] = True
    line = lambda x, part: (x[:, names.index(part[3])], x[:, names.index(part[4])])  # noqa: E731
    for a, b in _limbs():
        size = a[5]+b[5]
        depth = size-_apart(*line(xyz, a), *line(xyz, b))
        if before is not None:
            # What the base clip does already is not the edit's fault.
            old = size-_apart(*line(before, a), *line(before, b))[:len(depth)]
            depth[:len(old)] = np.where(depth[:len(old)] > old+.01, depth[:len(old)], 0.)
        if a[1] == b[1] == "leg":
            depth = np.where(walking, 0., depth)
        for first, last in _runs(depth > _INSIDE[a[1], b[1]]*size):
            peak = first+int(depth[first:last].argmax())
            rows.setdefault((a[0], b[0]), []).append((float(depth[peak]), first, last, peak, a[2], b[2]))
    found = []
    for hits in rows.values():
        # A thigh and a shin in the same arm at the same time are one mistake.
        hits.sort(key=lambda row: row[1])
        groups = []
        for row in hits:
            if groups and row[1] <= groups[-1][0]+4:
                groups[-1] = max(groups[-1][0], row[2]), [*groups[-1][1], row]
            else:
                groups.append((row[2], [row]))
        for last, group in groups:
            depth, _, _, peak, a, b = max(group)
            if a.endswith(("thigh", "shin")) and not b.endswith(("thigh", "torso", "head")):
                a, b = b, a                           # The thinner one is inside the thicker one.
            # Nobody sees limbs in each other for less than a tenth of a second. In the trunk a person does: what is that
            # deep for a moment shows before and after too.
            if last-group[0][1] > (2 if b not in ("torso", "head") else 1 if a.endswith(("thigh", "shin")) else 0):
                found.append((-depth, peak, f"The {a} is {depth*scale:.2f} m inside the {b} at frame {peak} (frames {group[0][1]} to "
                              f"{last-1}). Move one of them, turn its elbow or knee with swivelDegrees, or add a pose that goes around."
                              +FAILS*bool(b in ("torso", "head") and depth >= _GRAVE["through"])))
    found = sorted(found)[:limit]
    return [text for *_, text in found], [peak for _, peak, _ in found]


def skewered(tracks, sk, things, *, scale=1., limit=2):
    """Long things in a hand that go through the trunk, the head or a leg, and the frames to look at.

    things are (name, side, handle, tip, startFrame, endFrame) with the two ends in every frame, in the metres of the tracks.
    """
    import numpy as np
    ix, xyz, found = _index(sk), tracks["posed_joints"], []
    # A quick cut is through a leg between two frames and out again: look at quarters of a frame too.
    finer = lambda x: np.stack([x+k/4*(np.concatenate((x[1:], x[-1:]))-x) for k in range(4)], 1).reshape(-1, 3)  # noqa: E731
    for name, side, handle, tip, a, b in things:
        worst, swept = {}, {}
        way = np.linalg.norm(np.diff(tip[a:b], axis=0), axis=1)*30
        quickly = np.maximum(np.concatenate((way, [0.])), np.concatenate(([0.], way)))[:b-a] > 3*scale       # metres per second at the tip
        for start, end, _, radius, part in _BODY:
            if part.endswith(("hand", "foot")) or part == side+"-arm":
                continue
            depth = radius*scale-_apart(xyz[a:b, ix[start]], xyz[a:b, ix[end]], handle[a:b], tip[a:b])
            worst[part] = np.maximum(worst.get(part, -1.), depth)
            quick = radius*scale-_apart(*(finer(x) for x in (xyz[a:b, ix[start]], xyz[a:b, ix[end]], handle[a:b], tip[a:b])))
            swept[part] = np.maximum(swept.get(part, -1.), quick.reshape(-1, 4).max(axis=1))
        for part, slow in worst.items():
            # What brushes by for a moment may be clothes, or a blade on its way to the belt. A cut through the middle of a limb is not.
            fast = (swept[part] > .05*scale) & quickly
            depth = np.where(fast, swept[part], slow)
            for first, last in _runs((slow > .04*scale) | fast):
                if last-first >= 3 or fast[first:last].any():
                    peak = first+int(depth[first:last].argmax())
                    found.append((-float(depth[peak]), a+peak, f"{name!r} in the {side} hand goes {depth[peak]:.2f} m deep through the {part.replace('-', ' ')} at frame "
                                  f"{a+peak} (frames {a+first} to {a+last-1}). Point it past the body with thumb, hold the hand further out, or add a pose that leads it around."))
    found = sorted(found)[:limit]
    return [text for *_, text in found], [peak for _, peak, _ in found]


def pressed(tracks, sk, *, scale=1., before=None, limit=3):
    """Hands and forearms below the skin of the trunk, deepest first, and the frames to look at.

    It measures the skin itself, so it starts where skin no longer gives way. before are the tracks of a base clip.
    """
    import numpy as np
    import motion_surface
    names, found = list(sk.bone_order_names), []
    xyz, turned = tracks["posed_joints"], tracks["global_rot_mats"]
    rows = motion_surface.depths(turned, xyz)
    old = None if before is None else motion_surface.depths(before["global_rot_mats"], before["posed_joints"])
    for (side, part), (depth, spot) in rows.items():
        if old is not None:
            # What the base clip does already is not the edit's fault.
            mine = np.zeros(len(depth))         # A take may be longer than its base.
            mine[:len(old[side, part][0])] = old[side, part][0][:len(depth)]
            depth = np.where(depth > mine+.01, depth, 0.)
        for first, last in _runs(depth > _SKIN[part]):
            # Nobody sees less than a tenth of a second.
            if last-first < 3:
                continue
            peak = first+int(depth[first:last].argmax())
            low, high = xyz[peak, names.index("Hips")], xyz[peak, names.index("Neck1")]
            ahead = turned[peak, names.index("Hips" if (spot[peak]-low) @ (high-low) < .5*((high-low) @ (high-low)) else "Chest")].T @ (spot[peak]-low)
            where = "back" if ahead[2] < 0 else "belly" if (spot[peak]-low) @ (high-low) < .45*((high-low) @ (high-low)) else "chest"
            found.append((-float(depth[peak]), peak, f"The {side} {part} is {depth[peak]*scale:.2f} m inside the {where} at frame {peak} "
                          f"(frames {first} to {last-1}). Place the hand further out, or give its place in pelvis or chest space, which keeps it on the skin."
                          +FAILS*bool(depth[peak] >= _GRAVE["skin"] and last-first >= _GRAVE["lasting"])))
    found = sorted(found)[:limit]
    return [text for *_, text in found], [peak for _, peak, _ in found]


# How far a part of the model is below the floor before the real one is seen there. A back lies 3 cm nearer to its bones.
_UNDER = dict(torso=.05, head=.04, arm=.03, hand=.03, knee=.03)


def _floor(tracks, sk, ground, *, fixed=False):
    """Depth of every part below the floor, and how far the trunk slides on it until the next frame."""
    import numpy as np
    names, xyz, turned = list(sk.bone_order_names), tracks["posed_joints"], tracks["global_rot_mats"]
    index = {name: i for i, name in enumerate(names)}
    if sk.name == "smplx22":
        index.update(Hips=index["pelvis"], Chest=index["spine3"], Neck2=index["neck"], HeadEnd=index["head"])
        for side in ("left", "right"):
            for part, bone in (("Arm", "shoulder"), ("ForeArm", "elbow"), ("Hand", "wrist"),
                               ("HandMiddle2", "wrist"), ("Shin", "knee"), ("Foot", "ankle")):
                index[side.capitalize()+part] = index[side+"_"+bone]
    elif sk.name == "somaskel30":
        index.update(HeadEnd=index["Head"], LeftHandMiddle2=index["LeftHand"], RightHandMiddle2=index["RightHand"])
    floor = ground
    if not fixed:
        soles = xyz[:, [index["LeftFoot"], index["RightFoot"]], 1].min(axis=1)-.08
        # A climb down can have a lower floor. Standalone analysis measures the specified plane throughout.
        soles = np.array([soles[max(0, f-15):f+16].min() for f in range(len(soles))])
        floor = np.where(soles < ground-.1, soles, ground)
    under, slid = {}, np.zeros(len(xyz)-1)
    for start, end, _, radius, part in _BODY:
        side, _, kind = part.partition("-")
        # Feet have checks of their own, and the thigh ends in the same knee as the shin.
        if kind == "foot" or start.endswith("Leg"):
            continue
        i, j = index[start], index[end]
        a, b = xyz[:, i], xyz[:, j]
        first = np.full(len(a), kind == "leg") | (a[:, 1] < b[:, 1])
        low = np.where(first[:, None], a, b)
        depth = floor+radius-low[:, 1]
        if kind == "hand":
            tips = [k for k, name in enumerate(names) if name.startswith(start) and name.endswith("End")]
            if tips:
                depth = np.maximum(depth, floor-xyz[:, tips, 1].min(axis=1))
        key = (f"{side} " if kind else "", {"leg": "knee"}.get(kind, kind or part))
        under[key] = np.maximum(under.get(key, -1.), depth)
        if not kind and not fixed:
            # The skin below the lower joint turns with its bone. This is how far it gets until the next frame.
            rows, bone = np.arange(len(a)-1), np.where(first, i, j)[:-1]
            under_joint = np.array([0., -radius, 0.])
            way = xyz[rows+1, bone]-xyz[rows, bone]-under_joint+np.einsum(
                "nij,nkj,k->ni", turned[rows+1, bone], turned[rows, bone], under_joint)
            slid = np.maximum(slid, np.where(depth[:-1] > -.03, np.linalg.norm(way[:, [0, 2]], axis=1), 0.))
    return under, slid


def grounded(tracks, sk, *, ground=0., scale=1., before=None, limit=3, offset=0, fixed=False, on_floor=None):
    """Parts below the floor and a trunk that slides over it instead of rolling, worst first, and the frames to look at.

    On older rules only a knee persistently under a confirmed floor can fail a take. A base clip answers for its own slides.
    With fixed=True measure only penetration of the supplied plane, without the 30 fps climb and slide checks.
    """
    import numpy as np
    ground, found = ground/scale, []
    under, slid = _floor(tracks, sk, ground, fixed=fixed)
    if before is not None:
        old, way = _floor(before, sk, ground, fixed=fixed)
        for key, depth in under.items():
            n = min(len(depth), len(old[key]))
            depth[:n] = np.where(depth[:n] > old[key][:n]+.01, depth[:n], -1.)
        n = min(len(slid), len(way))
        slid[:n] = np.where(slid[:n] > way[:n]+.002, slid[:n], 0.)
    if rules.rule() >= 64:
        import motion_skin
        if motion_skin.can(sk, tracks):
            import motion_ground
            found = motion_ground.below(tracks, ground, scale, offset, before)
            under = {}
    knee = rules.at("floor.knee") if on_floor is not None and not fixed else None
    for (side, part), depth in under.items():
        for first, last in _runs(depth > _UNDER[part]):
            peak = first+int(depth[first:last].argmax())
            advice = ("Raise the hand, or bend it back with negative wristDegrees so that the palm lies flat." if part == "hand" else
                      "Raise the pelvis, or bend the body so that this part lies on the floor.")
            if last-first > 1 or depth[peak]*scale > .05:
                if part == "knee" and knee:
                    # Warning intervals bridge short gaps. A failure needs consecutive frames, measured at the joint.
                    deep = (depth[first:last] > _KNEE_RADIUS+knee["deep"]) & on_floor[first:last]
                    spans = [(first+a, first+b) for a, b in _runs(deep, gap=0) if b-a >= knee["frames"]]
                    if spans:
                        first, last = max(spans, key=lambda span: depth[slice(*span)].max())
                        peak = first+int(depth[first:last].argmax())
                        advice += FAILS
                found.append((-float(depth[peak]), peak+offset, f"The {side}{part} is {depth[peak]*scale:.2f} m below the floor at frame {peak+offset} "
                              f"(frames {first+offset} to {last-1+offset}). {advice}"))
    for first, last in _runs(slid > .012):
        peak, way = first+int(slid[first:last].argmax()), float(slid[first:last].sum())
        if last-first > 2 and way > .08:
            found.append((-way/2, peak+offset, f"The body slides {way*scale:.2f} m over the floor between frames {first+offset} and {last+offset}, fastest at frame "
                          f"{peak+offset}. A body that rolls turns over the spot that touches. Let the pelvis travel as far as the turn carries it, "
                          "unless it is meant to slide."))
    found = sorted(found, key=lambda row: (not row[2].endswith(FAILS), row))[:limit]
    return [text for *_, text in found], [peak for _, peak, _ in found]


def sinks(before, after, sk, *, ground=0., scale=1.):
    """Whether the later take is the worse one in the floor. Where the skin is measured only what fails a take counts, and only if the earlier take did not fail for
    the same part as deep: two centimetres of a finger are said in a sentence and are no reason to give up a hand that gets there."""
    if rules.rule() >= 64:
        import motion_skin
        if motion_skin.can(sk, after):
            import motion_ground
            old, new = ([(text.split(" is ")[0], -depth*scale) for depth, _, text in motion_ground.below(tracks, ground/scale, scale, 0) if text.endswith(FAILS)]
                        for tracks in (before, after))
            return any(not any(part == name and depth <= deep+.01 for name, deep in old) for part, depth in new)
    return bool(grounded(after, sk, before=before, scale=scale, ground=ground)[0])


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
    if rules.rule() >= 64:
        # Somebody who walks slows down a little into every step, and steps are even. While the hips travel on that is no beat.
        travel = np.convolve(np.linalg.norm(np.diff(tracks["posed_joints"][:, names.index("Hips")][:, [0, 2]], axis=0), axis=1)*30, np.ones(5)/5, "same")
        lows = [i for i in lows if travel[i] < .4]
    gaps = np.diff([a for a, b in zip(lows, [*lows[1:], 10**9]) if b-a > 2])
    if len(gaps) < 10:
        return None
    return dict(beats=len(gaps)+1, frames=[a for a, b in zip(lows, [*lows[1:], 10**9]) if b-a > 2], everyFrames=round(float(gaps.mean()), 1), spread=round(float(gaps.std()/gaps.mean()), 2),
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


def steps(tracks, sk):
    """The steps that standing feet take: frames, length, top speed of the foot, speed of the hips and height of the foot."""
    import numpy as np
    names, xyz = list(sk.bone_order_names), tracks["posed_joints"]
    hips, stands, rows = xyz[:, names.index("Hips")][:, [0, 2]], _standing(tracks, sk), []
    for side in ("left", "right"):
        foot = xyz[:, names.index(side.capitalize()+"Foot")]
        speed = np.linalg.norm(np.diff(foot[:, [0, 2]], axis=0), axis=1)*30
        for a, b in _runs(speed > .4, 2):
            gone = float(np.linalg.norm(foot[b, [0, 2]]-foot[a, [0, 2]]))
            if gone >= .2 and b-a <= 30 and stands[a:b].all():
                rows.append(dict(side=side, startFrame=a, endFrame=b, metres=gone, peak=float(speed[a:b].max()),
                                 hips=float(np.linalg.norm(hips[b]-hips[a])/(b-a)*30), lift=float(np.ptp(foot[a:b+1, 1]))))
    return sorted(rows, key=lambda row: row["startFrame"])


def by_hand(tracks, sk, *, planned=(), scale=1.):
    """A whole walk whose every footstep the author placed: right to do for a dance, a lot of work for a walk."""
    import numpy as np
    hips, walk, best = tracks["posed_joints"][:, list(sk.bone_order_names).index("Hips")][:, [0, 2]], [], []
    for row in steps(tracks, sk):
        if any(a < row["endFrame"] and row["startFrame"] < b for a, b in planned):
            continue
        if walk and (row["side"] == walk[-1]["side"] or row["startFrame"]-walk[-1]["endFrame"] > 12):
            walk = []
        walk = [*walk, row]
        best = max(best, walk, key=len)
    if len(best) < 4:
        return []
    a, b = best[0]["startFrame"], best[-1]["endFrame"]
    path = hips[a:b+1]
    gone = np.linalg.norm(path[-1]-path[0])
    if gone < 1. or gone < .9*np.linalg.norm(np.diff(path, axis=0), axis=1).sum():
        return []
    # Straight on or straight back, on level ground.
    front = tracks["global_rot_mats"][a:b+1, 0][:, [0, 2], 2].sum(axis=0)
    foot = tracks["posed_joints"][:, list(sk.bone_order_names).index("LeftFoot"), 1]
    if abs(front @ (path[-1]-path[0])) < .8*gone*np.linalg.norm(front) or abs(foot[b]-foot[a]) > .08:
        return []
    return [f"{len(best)} footsteps in frames {a} to {b} were placed by hand over {gone*scale:.1f} m. move=walk on the pose at the start of "
            "the walk places them, rolls the feet and swings the free arms: keep that pose and the one where the walk ends, "
            "and drop the poses and feet between them unless the path bends or a hand does something there. Keep your own feet "
            "where exact spots matter, as in a dance."]


def standing(scale):
    """Metres of the pelvis of somebody of this size who stands upright, as a sentence says them."""
    return f"{1.008*scale:.3f}" if rules.rule() >= 64 else f"{scale:.2f}"


def crouched(tracks, sk, *, planned=(), ground=0., scale=1.):
    """A planned walk whose pelvis is a few centimetres low. At 1.008 m the straighter knee bends 9 degrees, at 1.0 m 18, at 0.955 already 40."""
    import numpy as np
    names, xyz = list(sk.bone_order_names), tracks["posed_joints"]
    for a, b in planned:
        hips = xyz[a:b+1, names.index("Hips")]
        # Lower than this is meant: sneaking, pushing, carrying something heavy.
        if b-a < 20 or np.linalg.norm(hips[-1, [0, 2]]-hips[0, [0, 2]]) < .6 or not .91 <= np.median(hips[:, 1])-ground/scale:
            continue
        knee = np.median([min(_bend(*(xyz[f, names.index(side+part)] for part in ("Leg", "Shin", "Foot"))) for side in ("Left", "Right"))
                          for f in range(a, min(b+1, len(xyz)), 2)])
        if knee > 33:
            return [f"The walk in frames {a} to {b} is done on bent knees ({knee:.0f} degrees in the straighter one, people have 5 to 20), "
                    f"because the pelvis is low. Write {standing(scale)} m above the floor for the pelvis at both ends of the walk: the engine lowers it in "
                    "each step by itself. Keep it only for sneaking or a heavy load."]
    return []


def striding(tracks, sk, *, scale=1., limit=2, runs=(), loaded=None):
    """Steps placed by hand that do not look like steps. In 113 takes none that a person approved has one of these.
    loaded(first, end) says whether both hands are measured on one thing that goes along. Such arms have no swing to give."""
    import numpy as np
    rows, notes = [row for row in steps(tracks, sk) if not any(a <= row["startFrame"] and row["endFrame"] <= b+1 for a, b in runs)], []
    # The foot of a planned walk is at most 4.1 times as fast as the hips. A kick is as fast, but high.
    shot = [row for row in rows if row["peak"] > max(4., 4.5*max(row["hips"], .3)) and row["lift"] < .35]
    for row in sorted(shot, key=lambda row: -row["peak"])[:limit]:
        notes.append(f"The {row['side']} foot shoots {row['metres']*scale:.2f} m between frames {row['startFrame']} and {row['endFrame']}: "
                     f"{row['peak']*scale:.1f} m/s at its fastest while the hips move at {row['hips']*scale:.1f}. Give the swing 10 or more frames "
                     "with the foot half way in the middle one, and let the hips travel during it. Or set move=walk on the pose before: "
                     "it places the steps. Keep it if it is a kick, a run or a slide that is meant.")
    names, xyz = list(sk.bone_order_names), tracks["posed_joints"]
    hips, front = xyz[:, names.index("Hips")], tracks["global_rot_mats"][:, 0][:, [0, 2], 2]
    front = front/np.maximum(np.linalg.norm(front, axis=1, keepdims=True), 1e-9)
    spans = []
    for row in rows:
        if spans and row["startFrame"]-spans[-1][1] < 10:
            spans[-1] = spans[-1][0], max(spans[-1][1], row["endFrame"]), spans[-1][2]+1
        else:
            spans.append((row["startFrame"], row["endFrame"], 1))
    for a, b, count in spans:
        if count < 2 or np.linalg.norm(np.diff(hips[a:b+1, [0, 2]], axis=0), axis=1).sum() < .35:
            continue
        # Where each hand is, seen from the hips and the way they face.
        z, y = front[a:b+1].T[::-1], []
        for side in ("Left", "Right"):
            d = (xyz[:, names.index(side+"Hand")]-hips)[a:b+1]
            y.append(np.ptp([z[0]*d[:, 0]-z[1]*d[:, 2], d[:, 1], z[1]*d[:, 0]+z[0]*d[:, 2]], axis=1))
        if max(np.linalg.norm(span) for span in y) < .2:
            if loaded and loaded(a, b+1):
                continue
            notes.append(f"Both arms hang still while the person takes {count} steps between frames {a} and {b}. Let each arm swing with the "
                         "opposite leg: move=walk on the pose before does it and places the steps, also for two or three of them"
                         f"{' and also sideways or backwards' if rules.rule() >= 63 else ''}, unless the poses give the hands a place. "
                         "Ignore this if both hands carry something.")
            break
    return notes


def acting(tracks, sk, *, scale=1., runs=(), loaded=None):
    """Notes on how it moves rather than whether it reaches. They never fail a take. `scale` turns distances into the caller's.
    runs are the frames of running that the engine planned: there the knees stay bent and a foot is as fast as it has to be.
    loaded: see striding."""
    import numpy as np
    notes, beat = [], rhythm(tracks, sk)
    for row in sideways(tracks, sk):
        row["metres"] = round(row["metres"]*scale, 2)
        notes.append(f"The body walks sideways for {row['metres']} m between frames {row['startFrame']} and {row['endFrame']}: "
                     f"it faces {row['facing']} but goes towards {row['heading']}. People turn first and then walk where they "
                     "face. Set pelvis.yawDegrees to the way it goes, or take it backwards. Keep it only for a guard stance or "
                     "a side step that is meant.")
    notes += striding(tracks, sk, scale=scale, runs=runs, loaded=loaded)
    names, xyz = list(sk.bone_order_names), tracks["posed_joints"]
    # Feet set wide apart, as in a lunge or a guard, bend the knees of anybody.
    wide = np.linalg.norm((xyz[:, names.index("LeftFoot")]-xyz[:, names.index("RightFoot")])[:, [0, 2]], axis=1) > .45
    for a, b in runs:
        wide[a:b+1] = True
    if rules.rule() >= 8:
        # Who bends down to something, or is going down or up, bends the knees with it. That is no way of standing.
        hips = xyz[:, names.index("Hips")]
        trunk = xyz[:, names.index("Neck1")]-hips
        wide |= (trunk[:, 1] < np.cos(np.radians(30))*np.linalg.norm(trunk, axis=1)) | (np.abs(np.gradient(hips[:, 1]))*30 > .1)
    up = np.flatnonzero(_standing(tracks, sk) & ~wide)[::3]
    if len(up) >= 15:
        knee = np.array([min(_bend(*(xyz[f, names.index(side+part)] for part in ("Leg", "Shin", "Foot")))
                             for side in ("Left", "Right")) for f in up])
        # Recorded and generated people straighten one leg most of the time: 6 to 22 degrees in the middle.
        if np.median(knee) > 27:
            notes.append(f"The person never stands up: while on their feet even the straighter knee is bent by "
                         f"{np.median(knee):.0f} degrees most of the time, people have 5 to 20. Raise the pelvis to about "
                         f"{standing(scale)} m in upright poses. Keep it only for sneaking, a fighting stance or a heavy load.")
    if beat:
        beat["meanSpeedMetresPerSecond"] = round(beat["meanSpeedMetresPerSecond"]*scale, 2)
        hips = tracks["posed_joints"][:, list(sk.bone_order_names).index("Hips")]
        walking = np.mean((np.linalg.norm(np.diff(hips[:, [0, 2]], axis=0), axis=1)*30 > .4) & _standing(tracks, sk)[:-1])
        # A short take scatters more by chance, so it has to be more even before it is named.
        if walking < .5 and beat["spread"] < .5-.5/math.sqrt(beat["beats"]-1):
            notes.append(f"The rhythm may be too even: {beat['beats']} beats, one every {beat['everyFrames']:.0f} frames, spread "
                         f"{beat['spread']}. The body is slowest at frames {', '.join(map(str, beat['frames'][:16]))}. Lively acting has .45 or more. "
                         "Bring some of these closer together, so that a decisive move is quick, and others farther apart, so that a move settles "
                         "slowly. Do not add full stops for it. Ignore this for walking, waving, hammering and other moves that repeat.")
    return notes, beat


def _sprung(args, tracks, sk, a, b):
    """Is this flight a jump off both feet that comes down on the feet? Leaps, hops, falls, throws and vaults are not."""
    import numpy as np
    names, xyz, turned = list(sk.bone_order_names), tracks["posed_joints"], tracks["global_rot_mats"]
    hips, poses = xyz[:, names.index("Hips")], args["poses"]
    toes = np.stack([xyz[:, names.index(side+"ToeBase"), 1] for side in ("Left", "Right")], axis=1)
    # Eight frames from one height to the same rise 0.09 m, for a body of this size. Less is a hop or a step of a run.
    if hips[a:b+1, 1].max()-hips[a, 1] < .07 or min(turned[f, 0, 1, 1] for f in (a, b)) < .5:
        return False
    if any(hips[f, 1]-toes[f].min() < .45 for f in (a, b)) or abs(toes[a, 0]-toes[a, 1]) > .1:
        return False
    # Seen from where the body faces: a person jumps back slowly, a blow throws them.
    front, way = turned[a, 0, [0, 2], 2], (hips[b]-hips[a])[[0, 2]]*30/(b-a)
    if way @ front < -1.5*np.linalg.norm(front):
        return False
    if a > 5 and np.linalg.norm(np.diff(hips[max(0, a-15):a-4, [0, 2]], axis=0), axis=1).mean()*30 > 1.:
        return False  # A run-up carries the body, so the crouch is shallow and one leg pushes.
    if any(f["startFrame"] != a and f["startFrame"] < b+12 and a-12 < f["endFrame"] for f in args["ballistic"]):
        return False
    if any(c["joint"].endswith("hand") and c.get("object", "world") == "world" and c["startFrame"] < b and a < c["endFrame"]
           for c in args.get("contacts", ())):
        return False
    before, after = [p for p in poses if p["frame"] <= a], [p for p in poses if b <= p["frame"] <= b+2]
    # The way into the take-off, and the one that leaves it.
    if any(p.get("move") in ("run", "slide", "fall", "ride") for p in before[-2 if before and before[-1]["frame"] == a else -1:]):
        return False
    carried = lambda p: {text.partition("@")[0] for text in p["support"]}  # noqa: E731
    leaves = next((carried(p) for p in reversed(before) if p.get("support")), {"left-foot", "right-foot"})
    lands = next((carried(p) for p in after if p.get("support")), {"left-foot"})
    return leaves == {"left-foot", "right-foot"} and lands <= {"left-foot", "right-foot"}


def _closed(fingers):
    """A fist or a grip: middle finger, ring finger and pinky are bent by more than 45 percent in all."""
    if isinstance(fingers, str):
        return fingers == "grip"
    rest = .6 if fingers.get("shape") == "grip" else .2
    curls = [fingers.get(name, rest) for name in ("middle", "ring", "pinky")]
    return sum(sum(c)/3 if isinstance(c, list) else c for c in curls)/3 > .45


def _holding(args, side, a):
    """Does this hand hold something at the take-off? Then nobody asks it to swing."""
    names, key = {row["name"] for row in args.get("objects", ())}, side+"Hand"
    if any(c["joint"] == side+"-hand" and c["startFrame"] <= a and a-24 < c["endFrame"] for c in args.get("contacts", ())):
        return True
    grip = on = False
    for row in (p[key] for p in args["poses"] if p["frame"] <= a and key in p):
        # A closed hand stays closed until another key opens it.
        grip = _closed(row["fingers"]) if "fingers" in row else grip and "relax" not in row
        on = row.get("space") in names
    return grip or on


def jumps(tracks, sk, args, *, scale=1., limit=3):
    """What makes a jump look stiff though it reaches every place. One note per jump, they never fail a take.

    A jump that a person accepted bends the knees by 100 degrees with the torso 46 forward, leaves the floor with 20 left
    in the knees, swings the hands 0.7 m and sinks 0.22 m after the landing. One that a person called unnatural had 71
    degrees with the torso upright, the same 71 at the take-off, still hands and no sinking.
    """
    import numpy as np
    notes = []
    if "base" in args:
        return notes
    names, xyz, turned = list(sk.bone_order_names), tracks["posed_joints"], tracks["global_rot_mats"]
    hips, n = xyz[:, names.index("Hips")], len(xyz)
    at = lambda f, *parts: [xyz[f, names.index(part)] for part in parts]  # noqa: E731
    knee = lambda f, pick: pick(_bend(*at(f, side+"Leg", side+"Shin", side+"Foot")) for side in ("Left", "Right"))  # noqa: E731
    for a, b in sorted((f["startFrame"], f["endFrame"]) for f in args.get("ballistic", ())):
        if not _sprung(args, tracks, sk, a, b):
            continue
        start, wrong, write = max(0, a-24), [], []
        low = start+int(hips[start:a+1, 1].argmin())
        push = min(knee(f, min) for f in range(max(0, a-1), min(n, a+2)))
        # A clip that begins at the take-off does not show how the jumper wound up.
        if a >= 8:
            # A stand has the hips 0.98 m above the toes. Below 0.9 the knees bend by more than 45 degrees.
            high, front = hips[low, 1]-min(at(low, "LeftToeBase", "RightToeBase"), key=lambda v: v[1])[1], turned[low, 0, [0, 2], 2]
            front = front/max(np.linalg.norm(front), 1e-9)
            up = xyz[low, names.index("Neck2")]-hips[low]
            lean = math.degrees(math.atan2(up[[0, 2]] @ front, up[1]))
            mass = sum(m*sum(at(low, *part))/2 for *part, m, _, _ in _BODY)/sum(row[2] for row in _BODY)
            behind = -float((mass-sum(at(low, "LeftFoot", "RightFoot"))/2)[[0, 2]] @ front)
            if high > .9:
                wrong.append("nothing bends before it")
            elif behind > .03:
                wrong.append(f"the weight is {behind*scale:.2f} m behind the ankles in the crouch at frame {low}")
            elif lean < 10 and knee(low, max) > 55:
                wrong.append(f"the torso stays upright in the crouch at frame {low}")
            if wrong or push > 35 and low > a-3:
                # Who is lowest at the take-off has no time left to push off.
                write.append((f"a crouch at frame {a-7} with the pelvis {.7*scale:.2f} m above the floor," if high > .9 or low > a-3
                              else "in the crouch")+" pelvis.pitchDegrees 30 and spine.leanDegrees 20")
            swing = []
            for side in ("Left", "Right"):
                if _holding(args, side.lower(), a):
                    continue
                arm = xyz[start:a+4, names.index(side+"Hand")]-xyz[start:a+4, names.index(side+"Arm")]
                # Neither an arm that leans with the chest nor one that hangs straight down while the chest leans swings.
                seen = np.einsum("nji,nj->ni", turned[start:a+4, names.index("Chest")], arm)
                swing.append(min(float(np.linalg.norm(np.ptp(v, axis=0))) for v in (arm, seen)))
            if swing and max(swing) < .2:
                wrong.append("the arms do not swing")
                write.append("the hands behind the hips in the crouch and in front of the face at the take-off")
        if push > 35:
            flat = all((lambda v: v[1] < .52*np.linalg.norm(v))(np.subtract(*at(a, side+"Foot", side+"ToeBase")))
                       for side in ("Left", "Right"))
            wrong.append(f"the knees are still bent by {push:.0f} degrees{' and the feet are flat' if flat else ''} at the take-off")
            write.append(f"frame {a} with the pelvis {1.05*scale:.2f} m above the floor and both feet "
                         f"{.06*scale:.2f} m further forward at pitchDegrees 40")
        after = hips[b:b+13]
        runs_on = any(p["frame"] == b and p.get("move") == "run" for p in args["poses"]) or (
            len(after) > 1 and np.linalg.norm(np.diff(after[:, [0, 2]], axis=0), axis=1).mean()*30 > 2.)
        if len(after) > 6 and not runs_on and after[0, 1]-after[:, 1].min() < .04:
            wrong.append("the body does not sink after the landing")
            write.append(f"frame {b+6} with the pelvis {.73*scale:.2f} m above the floor, leaning forward")
        if wrong:
            notes.append(f"The jump from frame {a} to {b} looks stiff: {', '.join(wrong)}. Write: {'; '.join(write)}. "
                         "The recipe jump-vertical-land has all poses. Keep it only where stiffness is meant.")
    return notes[:limit]
