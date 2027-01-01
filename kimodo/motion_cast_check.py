"""Do the performers touch where they should and nowhere else? Measured on the skin of the delivered motions, in metres of the scene."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from compose import FPS, skeleton
import motion_cast as cast
import motion_cast_body as body
import motion_keys_solve as solver
from motion_keys_solve import EYES, SIDES, apply
import motion_readback as readback
import motion_rules as rules
from motion_solids import Solid
from motion_throw import home_of

NEAR = .05                                     # metres between two round limbs before the skin is asked
CORE = .75                                     # share of the radius of a trunk, head or thigh inside which the bone of somebody else cannot be
TRUNK = "torso", "head"
STRIDE = .04                                   # metres that a limb may move between two looks at the bones
GIVES, SHOWS, SINKS, FADE = rules.at("cast.skin"), rules.at("cast.oneFrame"), rules.at("cast.touching"), rules.at("cast.fade")
EARLY, SHORT, ASIDE = rules.at("cast.blow").values()             # frames and metres that a blow may miss its moment and its place by
FACE = 14.                                     # degrees between a look and a face that still count as looking at it
THICK = .10                                    # metres from the skin beyond which a point is not said to be inside
FINE = dict(hand=.011, foot=.018, head=.02, arm=.02, leg=.024, torso=.026)
_PARTS = (("Shoulder", "torso"), ("ForeArm", "arm"), ("Arm", "arm"), ("Hand", "hand"), ("Shin", "leg"), ("Leg", "leg"), ("Foot", "foot"), ("Toe", "foot"))


def part_of(joint):
    """The part of the body in a report: torso, head, left-arm, left-hand, left-leg, left-foot and the same on the right."""
    side = next((s for s in ("Left", "Right") if joint.startswith(s)), "")
    if joint in ("Neck2", "Head", "HeadEnd", "Jaw", "LeftEye", "RightEye"):
        return "head"
    kind = next((kind for start, kind in _PARTS if side and joint[len(side):].startswith(start)), "torso")
    return kind if kind == "torso" else f"{side.lower()}-{kind}"


@lru_cache(maxsize=1)
def spots():
    """A few thousand points all over the skin and the part that each belongs to."""
    from motion_surface import thinned
    names, owner, points = body.names(), body.mesh()["owner"], body.stretched()
    parts = np.array([part_of(name) for name in names])[owner]
    ids = np.sort(np.concatenate([thinned(np.flatnonzero(parts == part), points, FINE[part.split("-")[-1]]) for part in np.unique(parts)]))
    return body.mesh()["patch"](ids), parts[ids], ids


class Skins:
    """The skin of one performer in the frames that somebody asks about."""

    def __init__(self, actor):
        self.actor, self.known, self.trees = actor, {}, {}

    def at(self, frame):
        if frame not in self.known:
            patch, tracks = spots()[0], self.actor.tracks
            turned, xyz = tracks["global_rot_mats"][[frame]], tracks["posed_joints"][[frame]]
            self.known[frame] = patch.points_at(turned, xyz)[0]*self.actor.size, patch.normals_at(turned)[0]
        return self.known[frame]

    def depth(self, points, frame):
        """How deep each of these points is in this body, below zero outside, and the part that is nearest."""
        from scipy.spatial import cKDTree
        skin, out = self.at(frame)
        if frame not in self.trees:
            self.trees[frame] = cKDTree(skin)
        away, ids = self.trees[frame].query(points, k=4)
        flat = np.einsum("mki,mki->mk", points[:, None]-skin[ids], out[ids])
        # Inside only what lies behind all of its neighbours. Near an edge one of them already sees it outside.
        inside = flat.max(axis=1)
        return np.where((inside < 0) & (away[:, 0] < THICK*self.actor.size), -inside, -away[:, 0]), spots()[1][ids[:, 0]]


def lines(actor):
    names = body.names()
    return [(actor.tracks["posed_joints"][:, names.index(a)]*actor.size, actor.tracks["posed_joints"][:, names.index(b)]*actor.size, radius*actor.size, part)
            for a, b, _, radius, part in readback._BODY]


def close(one, other):
    """The least gap between the round limbs of two bodies in every frame."""
    gap = np.full(len(one.r), np.inf)
    for a, b, size, _ in lines(one):
        for c, d, more, _ in lines(other):
            gap = np.minimum(gap, readback._apart(a, b, c, d)-size-more)
    return gap


def expected(stage, one, other):
    """Which parts of two performers belong on each other, in which frames, and how deep they may go: (part of one, part of other or None, start, end, metres)."""
    rows = []
    limb = lambda part: part_of_place(part)  # noqa: E731

    def add(mine, yours, a, b, sink):
        rows.append((mine, yours, a-FADE, b+FADE, sink))
    for touch in stage.touches:
        if touch["kind"] == "take":
            continue                                # The holds of the thing tell which hands meet.
        (who, hand), (on, place) = touch["who"].split("."), touch["on"].split(".")
        hands, sink = cast.KINDS[touch["kind"]] == "hands", SINKS.get(touch["kind"], SINKS["hands"])
        for (a, mine), (b, yours) in (((who, hand), (on, limb(place))), ((on, limb(place)), (who, hand))):
            if (a, b) == (one.name, other.name):
                add(mine, yours, touch["startFrame"], touch["endFrame"], sink)
                side = (mine if mine.endswith("hand") else yours).split("-")[0]
                if hands:
                    # A hand in a hand reaches the wrist and the forearm of the other as well.
                    add(mine, yours.split("-")[0]+"-arm", touch["startFrame"], touch["endFrame"], sink)
                    add(mine.split("-")[0]+"-arm", yours, touch["startFrame"], touch["endFrame"], sink)
                    if touch["kind"] == "hold":
                        add(mine.split("-")[0]+"-arm", yours.split("-")[0]+"-arm", touch["startFrame"], touch["endFrame"], sink)
                elif touch["kind"] != "strike" and side:
                    fore = hand.split("-")[0]+"-arm"
                    add(*((fore, yours) if mine == hand else (mine, fore)), touch["startFrame"], touch["endFrame"], sink)
    for a, b in ((one, other), (other, one)):
        for joint, place, start, end, carried in own_contacts(a, b.name):
            pair = (None, None) if carried else (joint, limb(place))
            add(*(pair if a is one else pair[::-1]), start, end, SINKS["carried" if carried else "rest"])
    for row in stage.things:
        hands = [(hold["joint"].split("."), hold) for hold in row.get("held", ()) if "+" not in hold["joint"]]
        for (a, mine), hold in hands:
            for (b, yours), more in hands:
                if a == one.name and b == other.name and mine.endswith("hand") and yours.endswith("hand") and abs(hold["endFrame"]-more["startFrame"]) < 2 or (
                        a == one.name and b == other.name and abs(more["endFrame"]-hold["startFrame"]) < 2):
                    # Passing a thing: both hands are on it for a while.
                    f = max(hold["startFrame"], more["startFrame"])
                    add(mine, yours, f-16, f+16, SINKS["hands"])
    return rows


def part_of_place(place):
    """The part of the body in a report that a named place belongs to."""
    side, _, limb = place.partition("-") if place.startswith(("left-", "right-")) else ("", "", place)
    if limb in ("head", "forehead", "chin", "cheek", "jaw", "back-of-head", "neck"):
        return "head"
    kind = dict(hand="hand", wrist="arm", forearm="arm", elbow="arm", foot="foot", shin="leg", knee="leg", thigh="leg").get(limb, "arm" if limb == "upper-arm" else "torso")
    return f"{side}-{kind}" if kind != "torso" else "torso"


def own_contacts(actor, partner):
    """What this performer's own request puts on that partner: joint, place, frames, and whether it is the whole body."""
    asked, rows = actor.asked, [(joint, *place.partition(".")[2:], a, b, carried) for joint, place, a, b, carried in getattr(actor, "meets", ()) if place.partition(".")[0] == partner]
    for row in asked.get("contacts", ()):
        name, _, place = row.get("object", "").partition(".")
        if name == partner:
            rows.append((row["joint"], place, row["startFrame"], row["endFrame"], False))
    poses = asked.get("poses", ())
    for i, pose in enumerate(poses):
        until = poses[i+1]["frame"] if i+1 < len(poses) else len(actor.r)
        name, _, _ = pose.get("pelvis", {}).get("space", "").partition(".")
        if name == partner:
            rows.append(("pelvis", "", pose["frame"], until, True))
        for key, joint in (("leftHand", "left-hand"), ("rightHand", "right-hand"), ("leftFoot", "left-foot"), ("rightFoot", "right-foot")):
            name, _, place = pose.get(key, {}).get("space", "").partition(".")
            if name == partner:
                rows.append((joint, place, pose["frame"], pose["frame"]+1, False))
    return rows


def limbs(actor, times):
    """The bones as lines at moments that may lie between two frames: ((moments, 3), (moments, 3), radius, part, thick)."""
    f = np.minimum(times.astype(int), len(actor.r)-1)
    g, w, xyz = np.minimum(f+1, len(actor.r)-1), (times-f)[:, None], actor.tracks["posed_joints"]*actor.size
    at = lambda j: xyz[f, j]*(1.-w)+xyz[g, j]*w  # noqa: E731
    names = body.names()
    return [(at(names.index(a)), at(names.index(b)), radius*actor.size, part, part in ("torso", "head") or a.endswith("Leg")) for a, b, _, radius, part in readback._BODY]


def moments(one, other):
    """The frames in which two bodies are near each other, and as many moments between two of them as the faster one needs."""
    xyz = [actor.tracks["posed_joints"]*actor.size for actor in (one, other)]
    step = np.append(sum(np.linalg.norm(np.diff(x, axis=0), axis=2).max(axis=1) for x in xyz), 0.)
    gap = close(one, other)
    near = gap < NEAR
    # What is far away in both frames may still have been there in between.
    passes = np.minimum(gap, np.append(gap[1:], np.inf)) < step
    return np.concatenate([f+np.arange(k)/k for f, k in zip(range(len(gap)), np.clip(np.ceil(step/STRIDE), 1, 24).astype(int)) if near[f] or passes[f]] or [np.zeros(0)])


def cores(stage, one, other, allowed):
    """Where a bone of one body lies in the trunk, the head or a thigh of the other. Two bodies in one place have their skins next to
    each other everywhere, so the skin alone does not tell."""
    times = moments(one, other)
    if not len(times):
        return []
    worst, pairs = np.zeros(len(times)), np.full(len(times), -1)
    mine, yours = limbs(one, times), limbs(other, times)
    for i, (a, b, r, part, thick) in enumerate(mine):
        for j, (c, d, more, place, wide) in enumerate(yours):
            trunks = part in TRUNK and place in TRUNK
            room = CORE*(r+more if trunks else max(r*thick, more*wide))
            if not room:
                continue
            sink = np.zeros(len(times))
            for here, there, start, end, metres in allowed:
                if here in (part, None) and there in (place, None):
                    sink = np.maximum(sink, np.where((times >= start) & (times < end), metres, 0.))
            gap = readback._apart(a, b, c, d)
            # A trunk in a trunk says most about two people who stand in one place.
            deep = np.where(gap+sink < room, r+more-gap+trunks, 0.)
            pairs, worst = np.where(deep > worst, i*len(yours)+j, pairs), np.maximum(worst, deep)
    rows, whole = [], times == np.floor(times)
    # Moments of one meeting follow each other without a gap of more than a few frames.
    ids = np.flatnonzero(worst)
    for run in np.split(ids, np.flatnonzero(np.diff(times[ids]) > 4.)+1) if len(ids) else ():
        k = run[worst[run].argmax()]
        (a, b, _, part, _), (c, d, _, place, _) = mine[pairs[k] // len(yours)], yours[pairs[k] % len(yours)]
        first, last = int(times[run[0]]), int(np.ceil(times[run[-1]]))
        metres, text = apart(mine, yours, k)
        parts = [f"{one.name}.{part}", f"{other.name}.{place}"]
        if part in TRUNK and place not in TRUNK:
            # The limb is in the trunk, whoever it belongs to. The first one is told where to go.
            parts, text = parts[::-1], {"+": "-", "-": "+"}[text[0]]+text[1]
        rows.append(dict(parts=parts, metres=round(float(worst[k] % 1.), 3), startFrame=first, endFrame=min(len(one.r), last+1),
                         peakFrame=int(round(times[k])), at=np.round(meeting(a[k], b[k], c[k], d[k]), 3).tolist(), apartMetres=metres, towards=text, **({} if whole[run].any() else {"betweenFrames": True})))
    return rows


def meeting(a, b, c, d):
    """The middle between two lines where they are closest."""
    s = np.linspace(0., 1., 25)[:, None]
    p, q = a+(b-a)*s, c+(d-c)*s
    i, j = np.unravel_index(np.linalg.norm(p[:, None]-q[None], axis=2).argmin(), (25, 25))
    return (p[i]+q[j])/2


def apart(mine, yours, k):
    """How many metres the first body has to go along the floor, and which way, until none of its limbs is in the other at this moment."""
    ways = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 0., 1.], [0., 0., -1.]])
    far = np.arange(.02, 1.6, .02)
    shift = (ways[:, None]*far[None, :, None]).reshape(-1, 3)
    clear = np.ones(len(shift), bool)
    for a, b, r, *_ in mine:
        for c, d, more, *_ in yours:
            put = lambda v: np.broadcast_to(v, shift.shape)  # noqa: E731
            clear &= readback._apart(a[k]+shift, b[k]+shift, put(c[k]), put(d[k])) > r+more
    clear = clear.reshape(len(ways), len(far))
    # Far enough is where it stays clear, not a gap between two legs.
    need = [float(far[min(len(far)-1, len(far)-int(np.argmin(row[::-1])) if not row.all() else 0)]) for row in clear]
    best = int(np.argmin(need))
    return round(need[best], 2), ("+X", "-X", "+Z", "-Z")[best]


def crossings(stage, one, other, skins):
    """Where one body is in the other, deepest first. Declared touches may sink in a little."""
    n, allowed = len(one.r), expected(stage, one, other)
    whole = cores(stage, one, other, allowed)
    busy = np.flatnonzero(close(one, other) < NEAR)
    patch, parts, _ = spots()
    deep, where = {}, {}
    for f in busy.tolist():
        for me, you, flip in ((one, other, False), (other, one, True)):
            points, _ = skins[me.name].at(f)
            there, _ = skins[you.name].at(f)
            low, high = there.min(axis=0)-.01, there.max(axis=0)+.01
            near = np.flatnonzero(((points > low) & (points < high)).all(axis=1))
            if not len(near):
                continue
            depth, yours = skins[you.name].depth(points[near], f)
            for k in np.flatnonzero(depth > GIVES):
                key = (yours[k], parts[near[k]]) if flip else (parts[near[k]], yours[k])
                if depth[k] > deep.setdefault(key, np.zeros(n))[f]:
                    deep[key][f] = depth[k]
                    where[key, f] = points[near[k]]
    rows = []
    for (mine, yours), depth in deep.items():
        limit = np.full(n, GIVES)
        for a, b, start, end, sink in allowed:
            if a in (mine, None) and b in (yours, None):
                limit[max(0, start):end] = np.maximum(limit[max(0, start):end], sink)
        over = np.where(depth > limit, depth, 0.)
        for a, b in readback._runs(over > 0, 2):
            peak = a+int(over[a:b].argmax())
            if b-a < 2 and over[peak] < SHOWS:
                continue
            if any(row["startFrame"] <= peak < row["endFrame"] for row in whole):
                continue                            # One body stands in the other there, which has been said with the metres that help.
            at = where[(mine, yours), peak]
            rows.append(dict(parts=[f"{one.name}.{mine}", f"{other.name}.{yours}"], metres=round(float(over[peak]), 3), startFrame=a, endFrame=b, peakFrame=peak,
                             at=np.round(at, 3).tolist()))
    return sorted([*whole, *rows], key=lambda row: -row["metres"])


def stretched(actor, part, frame):
    """Is the arm or the leg nearly straight there?"""
    side, limb = part.split("-", 1)
    a, b, c = (actor.tracks["posed_joints"][frame, j] for j in SIDES[side]["arm" if limb == "hand" else "leg"][1 if limb == "hand" else 0:][:3])
    return np.linalg.norm(c-a) > .97*(np.linalg.norm(b-a)+np.linalg.norm(c-b))


def gap_of(stage, touch, skins, frames):
    """How far the skin of the hand or foot is from the partner in these frames, below zero inside."""
    who, hand = touch["who"].split(".")
    mine = spots()[1] == hand
    return np.array([-float(skins[touch["on"].split(".")[0]].depth(skins[who].at(f)[0][mine], f)[0].max()) for f in frames])


def folded(stage, touch, frame):
    """The hand misses because its place lies right at the own shoulder."""
    name, part = touch["who"].split(".")
    side, limb = part.split("-", 1)
    if limb != "hand":
        return False
    actor = stage.actors[name]
    return np.linalg.norm(stage.reached(touch)[1][frame]-body.shoulder(actor.tracks, side, actor.size)[frame]) < .3*actor.size


def asked_for(touch):
    """The touch as the request has it, so that a joined scene can solve it again."""
    return {k: touch[k] for k in ("who", "on", "as", "startFrame", "endFrame", "meetAt", "offset", "pumps", "tip", "swivelDegrees", "toleranceMetres") if k in touch}


def met_by(actor, partners):
    """Everything that this performer's own poses put on others, for a scene that is joined later."""
    return [[joint, f"{name}.{place}", a, b, carried] for name in partners if name != actor.name for joint, place, a, b, carried in own_contacts(actor, name)]


def passed_on(stage, touch):
    """A thing that goes from hand to hand: is the second hand on it in time, and does the thing go on without a jerk?"""
    a, b, n = touch["startFrame"], touch["endFrame"], stage.n
    _, goal, until, old = stage.taken(touch)
    name, part = touch["who"].split(".")
    error = np.linalg.norm(stage.actors[name].frame(part)[1]-goal, axis=1)[a:until+1]
    way = np.diff(stage.now[touch["on"]][1], axis=0)*FPS
    jerk = np.linalg.norm(np.diff(way, axis=0), axis=1)[max(0, until-3):min(n-2, until+3)]
    row = dict(who=touch["who"], on=touch["on"], **{"as": "take"}, startFrame=a, endFrame=b, asked=asked_for(touch), fromHand=old["joint"], changesHandsFrame=until,
               maxErrorMetres=round(float(error.max()), 4), errorFrame=a+int(error.argmax()))
    row["passed"] = row["maxErrorMetres"] <= touch.get("toleranceMetres", rules.at("reach.touch"))
    if not row["passed"]:
        row["why"] = (f"{touch['who']} is {row['maxErrorMetres']:.2f} m away from its place on {touch['on']} at frame {row['errorFrame']}. Let {old['joint'].split('.')[0]} hold it out farther, bring {name} nearer, or lean "
                      "and turn the spine.")
    elif len(jerk) and jerk.max() > 1.2:
        row["note"] = f"{touch['on']!r} changes its speed by {jerk.max():.1f} m/s in one frame when it changes hands at frame {until}. Let both hands rest there for a few frames."
    return row


def touched(stage, touch, skins):
    """One touch of the request against what was delivered."""
    a, b, n = touch["startFrame"], touch["endFrame"], stage.n
    if touch["kind"] == "take" and not touch.get("kept"):
        return passed_on(stage, touch)
    who, on = touch["who"].split("."), touch["on"].split(".")
    row = dict(who=touch["who"], on=touch["on"], **{"as": touch["kind"]}, startFrame=a, endFrame=b, asked=asked_for(touch))
    actor, partner = stage.actors[who[0]], stage.actors.get(on[0])
    if touch.get("kept"):
        # Both were cut and moved alike. What the first scene measured still holds, only its frames are new.
        old = touch["source"]
        plain = touch["kind"] in ("strike", "take")
        gap = None if plain else gap_of(stage, touch, skins, range(a, b))
        return dict({k: v for k, v in old.items() if k not in ("asked", "why", "note")}, startFrame=a, endFrame=b, **touch["now"], **(
            {} if plain else dict(gapMetres=round(max(0., float(gap.max())), 3), sinkMetres=round(max(0., -float(gap.min())), 3))), asked=asked_for(touch), **{k: old[k] for k in ("why", "note") if k in old})
    if cast.KINDS[touch["kind"]] == "hands":
        places = {name: at for name, _, _, at in stage.clasped(touch)}
        errors = [np.linalg.norm(stage.actors[name].frame(part)[1]-places[name], axis=1) for name, part in (who, on)]
        error = np.maximum(*errors)
        worse = on[0] if errors[1][a:b].max() > errors[0][a:b].max() else who[0]
    else:
        error, worse = np.linalg.norm(actor.frame(who[1])[1]-stage.reached(touch)[1], axis=1), who[0]
    if touch["kind"] == "strike":
        frames = np.arange(max(0, a-10), min(n, b+3))
        gap = gap_of(stage, touch, skins, frames)
        met = np.flatnonzero(gap < SHOWS/2)
        there, spot = actor.frame(who[1])[1], partner.frame(on[1])[1]
        speed = np.linalg.norm(np.diff(there-spot, axis=0), axis=1)*FPS
        row.update(arrivesFrame=int(frames[met[0]]) if len(met) else None, gapMetres=round(max(0., float(gap[frames == a][0])), 3),
                   metresPerSecond=round(float(speed[max(0, a-1)]), 1), missMetres=round(float(error[a]), 3))
        early = a-row["arrivesFrame"] if len(met) else 0
        short = row["gapMetres"] > SHORT or row["missMetres"] > ASIDE
        row["passed"] = bool(len(met) and early <= EARLY and not short)
        if not row["passed"]:
            row["why"] = (f"{touch['who']} stops {row['missMetres']:.2f} m away from {touch['on']} at frame {a}. Bring {who[0]} nearer by that much (pelvis or place), turn the spine into it, or let it "
                          "hit later." if short or not len(met) else
                          f"{touch['who']} is already there at frame {row['arrivesFrame']}, {early} frames before the blow. Keep the hand back longer: a pose with the fist at the chin 4 or 5 frames before {a}.")
        elif row["metresPerSecond"] < 3.5:
            row["note"] = f"It lands with only {row['metresPerSecond']} m/s, a punch has 5 to 9. " + (
                f"The {'arm' if who[1].endswith('hand') else 'leg'} is straight before it is there, which stops it. Bring {who[0]} 0.1 to 0.15 m nearer." if stretched(actor, who[1], a) else
                f"Give {who[1].replace('-', ' ')} a pose 5 or 6 frames before frame {a} that is farther back on the same line, and no pose in between.")
        return row
    error = error[a:b]
    gap = gap_of(stage, touch, skins, range(a, b))
    row.update(maxErrorMetres=round(float(error.max()), 4), errorFrame=a+int(error.argmax()), gapMetres=round(max(0., float(gap.max())), 3), sinkMetres=round(max(0., -float(gap.min())), 3))
    row["passed"] = row["maxErrorMetres"] <= touch.get("toleranceMetres", rules.at("reach.touch"))
    if not row["passed"]:
        both = cast.KINDS[touch["kind"]] == "hands"
        row["why"] = (f"{worse}'s hand is {row['maxErrorMetres']:.3f} m away from its place at frame {row['errorFrame']}. " + (
            "Bring both nearer to each other, lean one spine forward, or write meetAt closer to the one who cannot reach." if both else
            f"{who[0]} is too close for the arm to fold that far. Move {who[0]} away from {on[0]} by 0.1 m or more, or choose a place farther off." if folded(stage, touch, row["errorFrame"]) else
            f"Bring {who[0]} nearer to {on[0]}, lean or turn the spine, or choose a place on the side that faces {who[0]}."))
    return row


def looks(stage):
    """Who looks whom in the face, and when both do."""
    seen, rows = {}, []
    head = body.names().index("Head")
    for one in stage.actors.values():
        turned = one.tracks["global_rot_mats"][:, head]
        eyes = one.tracks["posed_joints"][:, head]*one.size+apply(turned, EYES)*one.size
        for other in stage.actors.values():
            if other is not one:
                ray = other.frame("head")[1]-eyes
                angle = np.degrees(np.arccos(np.clip(np.sum(turned[:, :, 2]*ray, axis=1)/np.maximum(np.linalg.norm(ray, axis=1), 1e-9), -1., 1.)))
                seen[one.name, other.name] = angle < FACE
    for one, other in combinations(stage.actors, 2):
        spans = {f"{a} at {b}": [[int(x), int(y)] for x, y in readback._runs(seen[a, b], 2) if y-x > 2][:12] for a, b in ((one, other), (other, one))}
        both = [[int(x), int(y)] for x, y in readback._runs(seen[one, other] & seen[other, one], 2) if y-x > 2][:12]
        rows.append(dict(between=[one, other], **spans, eyeContact=both))
    return rows


def things_in(stage, skins):
    """Long things of one performer that go through another."""
    notes = []
    for row in stage.things+stage.props:
        if "points" not in row:
            continue
        turned, at = stage.now[row["name"]]
        tip = at+apply(turned, row["points"])
        for hold in row.get("held", ()):
            owner, _, joint = hold["joint"].partition(".")
            for actor in stage.actors.values():
                if actor.name == owner or "+" in hold["joint"]:
                    continue
                tracks = dict(posed_joints=actor.tracks["posed_joints"]*actor.size)
                found, peaks = readback.skewered(tracks, skeleton(77), [(row["name"], "partner", at, tip, hold["startFrame"], min(stage.n, hold["endFrame"]))], scale=actor.size)
                notes += [(f"{row['name']!r} of {owner} goes "+text.split(" goes ", 1)[1].split(". Point it")[0].replace("through the ", f"through {actor.name}'s ")
                           + f". Move {actor.name} out of its way or turn the hand of {owner} with thumb.", peak) for text, peak in zip(found, peaks)]
    return notes


def _loose(stage, row, hold, part):
    """What to say of a hand that does not touch what it holds, alone or with somebody else. None if it does: with the palm or with a finger."""
    (owner, joint), (turned, at), first, end = part.split("."), stage.now[row["name"]], hold["startFrame"], min(hold["endFrame"], stage.n)
    if not joint.endswith("hand") or end <= first:
        return None
    actor, palm = stage.actors[owner], stage.frame(part)[1]
    home = np.asarray(home_of(row) if "track" not in row else row["origin"], float)
    skins = solver.skins_of(stage.boxes, row["name"])
    spots = np.concatenate([palm[:, None], solver.reaching(actor.tracks, skeleton(77), joint)*actor.size], axis=1)[first:end]
    if skins:
        gap = solver.floats(solver.beside(skins, home, row.get("points"), turned[first:end], at[first:end], spots, actor.size), at[first:end], turned[first:end], actor.size)
    else:
        # Nothing is known of its size, so the palm belongs to its origin or to the line that it is held by.
        long = np.array(row.get("points", (0., 0., 0.)), float)
        spot = (palm[first]-at[first]) @ turned[first]
        gap = float(np.linalg.norm(spot-long*np.clip(spot @ long/max(long @ long, 1e-12), 0., 1.))) if "+" not in hold["joint"] else 0.
    if gap <= solver.FLOATS*actor.size:
        return None
    spot = (palm[first]-at[first]) @ turned[first]
    near = [solid.surface((spot+home)[None])[0]-home for solid in skins] or [np.zeros(3)]
    shift = turned[first] @ (spot-min(near, key=lambda point: np.linalg.norm(spot-point)))
    write = lambda v: "["+", ".join(f"{x+0.:.3f}" for x in v)+"]"  # noqa: E731
    told = f"{row['name']!r} floats {gap:.2f} m from {owner}'s {joint.replace('-', ' ')} when its hold begins at frame {first}. The palm is at {write(palm[first])}. "
    if "+" in hold["joint"]:
        # Where it is moved to one of them, it is farther from the other.
        return told+f"Move that hand by {write(-shift)} in the scene there and in the later poses, or draw the handle that it holds as a box of {row['name']!r}.", first
    return (f"{told}Move the thing by {write(shift)} there, its boxes too, or put the hand on it in that pose: space {row['name']!r}.", first)


def floating(stage):
    """Things that are not in the hand that holds them, from the first frame of the hold on."""
    notes = []
    for row in stage.things+stage.props:
        for hold in row.get("held", ()):
            f = hold["startFrame"]
            if hold.get("snap") or f >= stage.n:
                continue
            if rules.rule() >= 64 and not hold.get("hangs"):
                notes += [note for part in hold["joint"].split("+") if (note := _loose(stage, row, hold, part))]
                continue
            owner, _, joint = hold["joint"].partition(".")
            if "+" in hold["joint"] or not joint.endswith("hand"):
                continue
            (turned, at), palm = stage.now[row["name"]], stage.frame(hold["joint"])[1][f]
            home = np.asarray(home_of(row) if "track" not in row else row["origin"], float)
            spot = turned[f].T @ (palm-at[f])                    # as the thing sees it
            near = [spot*0.]
            if "points" in row:
                long = np.array(row["points"], float)
                near.append(long*np.clip(spot @ long/(long @ long), 0., 1.))
            near += [Solid(box).surface((spot+home)[None])[0]-home for box in stage.boxes if box.get("object") == row["name"] and not box.get("ghost")]
            inside = any(Solid(box).distance((spot+home)[None])[0] <= rules.at("cast.held") for box in stage.boxes if box.get("object") == row["name"] and not box.get("ghost"))
            best = min(near, key=lambda point: np.linalg.norm(spot-point))
            gap = float(np.linalg.norm(spot-best))
            if inside or gap <= rules.at("cast.held"):
                continue
            shift = turned[f] @ (spot-best)
            write = lambda v: "["+", ".join(f"{x+0.:.3f}" for x in v)+"]"  # noqa: E731
            notes.append((f"{row['name']!r} floats {gap:.2f} m from {owner}'s {joint.replace('-', ' ')} when its hold begins at frame {f}. The palm is at {write(palm)}. "
                          f"Move the thing by {write(shift)} there, its boxes too, or put the hand on it in that pose: space {row['name']!r}.", f))
    return notes


def advise(row):
    one, other = row["parts"]
    if "apartMetres" in row:
        (a, part), (b, place), last = one.split("."), other.split("."), row["endFrame"]-1
        go = f"Move {a} at least {row['apartMetres']:.2f} m towards {row['towards']}, or {b} the other way, with place or the pelvis"
        if row.get("betweenFrames"):
            return (f"{a}'s {part.replace('-', ' ')} goes through {b}'s {place.replace('-', ' ')} between the frames {row['startFrame']} and {last}, too fast to be seen in either of them. {go}, "
                    "let it pass beside, or write a touch as strike if it should hit.")
        if part in TRUNK and place in TRUNK:
            return f"{a} and {b} stand in each other from frame {row['startFrame']} to {last}: {a}'s {part.replace('-', ' ')} is in {b}'s {place.replace('-', ' ')} at frame {row['peakFrame']}. {go}."
        return (f"{a}'s {part.replace('-', ' ')} is {row['metres']:.2f} m inside {b}'s {place.replace('-', ' ')} at frame {row['peakFrame']} (frames {row['startFrame']} to {last}). {go}, "
                "bend that limb around the other body, or write a touch if they should meet there.")
    names = [text.replace(".", "'s ").replace("-", " ") for text in row["parts"]]
    limb = next((text for text in (one, other) if text.endswith(("hand", "arm"))), None)
    what = (f"Move the {limb.split('.')[1].split('-')[0]}Hand of {limb.split('.')[0]}, turn its elbow with swivelDegrees" if limb else
            f"Set the feet of {one.split('.')[0]} and {other.split('.')[0]} farther apart or beside each other" if all(text.endswith(("leg", "foot")) for text in row["parts"]) else
            "Give them more room: move one pelvis or place back")
    return (f"{names[0]} is {row['metres']:.2f} m inside {names[1]} at frame {row['peakFrame']} (frames {row['startFrame']} to {row['endFrame']-1}). {what} by about {row['metres']+.01:.2f} m, "
            "or write a touch if they should meet there.")


def measure(stage):
    """All of it: touches, bodies in each other, looks, and sentences about what to change."""
    skins = {name: Skins(actor) for name, actor in stage.actors.items()}
    touches = [touched(stage, touch, skins) for touch in stage.touches]
    between = [row for one, other in combinations(stage.actors.values(), 2) for row in crossings(stage, one, other, skins)]
    between.sort(key=lambda row: -row["metres"])
    pierced = things_in(stage, skins)+floating(stage)
    warnings = [f"touches[{i}]: {row['why']}" for i, row in enumerate(touches) if "why" in row]+[advise(row) for row in between[:4]]+[text for text, _ in pierced[:3]]
    warnings += [f"touches[{i}]: {row['note']}" for i, row in enumerate(touches) if "note" in row]
    frames = sorted({*(row["startFrame"] for row in touches), *(row["peakFrame"] for row in between[:6]), *(peak for _, peak in pierced)})
    return dict(touches=touches, between=between[:24], looks=looks(stage), warnings=warnings, reviewFrames=frames,
                passed=all(row["passed"] for row in touches) and not between and not pierced)
