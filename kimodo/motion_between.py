"""Movement that a model drew between key poses, put back on those poses.

A solved take is right in every pose and stiff between them. A drawn one moves like a person, but misses the poses by a hand's breadth and slides its
feet. So the trunk, the head and the arms that nobody asks about come from the drawing. The feet come from the solved take in every frame. A hand is where the
poses put it, whatever it touches or holds, and moves with the drawing between two of them. `share` says in each frame how much of the drawing is used.
At 0 the take is the solved one, so there is always a way back.
"""
import json
import sys
import traceback

import numpy as np

import motion_between_request
from motion_between_request import LONG, SAMPLES, SEED, _require
from motion_edit import solve_limb
import motion_keys_solve as solver

TRUNK, NECK = (0, 1, 2, 3), (4, 5, 6)
LEEWAY = {0: 3., 1: 2.5, 2: 2.5, 3: 2.5, 4: 3., 5: 3., 6: 3.}     # Degrees that a joint may stay away from its pose. The rest is taken back.
ARM, HIPS = 6., .02                                               # The same for an arm that is free, and metres of the pelvis.
TOLD = .3                                                         # Of that leeway, where the request says how the body is held.
FADE = 15                                                         # Frames in which a hand leaves the drawing for its place, and comes back.
LAP = .12, .25                                                    # Metres from the thigh: a free hand that near rests on it, one that far does not.
STILL = .02                                                       # Metres. A hand that moves less between two poses is meant to stay.
LOST = 60., .35                                                   # Degrees and metres. A drawing that is so far away from a pose shows something else.


def _vector(a, b):
    """Rotation vectors that turn a into b, in the space of a."""
    return solver.vector(a.swapaxes(-1, -2) @ b)


def _soft(v, leeway):
    size = np.linalg.norm(v, axis=-1, keepdims=True)
    return v*np.maximum(0., 1.-leeway/np.maximum(size, 1e-9))


def _spread(frames, values, n):
    """Values at some frames, without a stop at any of them. Constant before the first and after the last one."""
    from scipy.interpolate import PchipInterpolator
    frames, values = np.asarray(frames), np.asarray(values, float)
    if len(frames) == 1:
        return np.repeat(values, n, axis=0)
    return PchipInterpolator(frames, values, axis=0)(np.clip(np.arange(n), frames[0], frames[-1]))


def _mild(values, reach=6):
    """The peaks of values, spread to both sides, so that nothing jumps where they begin."""
    n = len(values)
    wide = np.max([np.r_[np.zeros(max(0, -k)), values[max(0, k):n+min(0, k)], np.zeros(max(0, k))] for k in range(-reach, reach+1)], axis=0)
    bell = np.exp(-.5*(np.arange(-reach, reach+1)/(reach/2.5))**2)
    return np.maximum(np.convolve(np.pad(wide, reach, mode="edge"), bell/bell.sum(), mode="valid"), 0.)


def lost(keyed, drawn, frames):
    """How far the drawing is away from the solved take: degrees of the hips in any frame, and metres of the pelvis at these frames, the worst of each.

    Between two poses the feet stand where they stood. Hips that turn round there would twist the legs."""
    turned = np.degrees(np.linalg.norm(_vector(drawn["global_rot_mats"][:, 0], keyed["global_rot_mats"][:, 0]), axis=-1)).max()
    away = np.linalg.norm(drawn["root_positions"][frames]-keyed["root_positions"][frames], axis=-1).max()
    return float(turned), float(away)


def hand_plan(args, keyed, sk, side, n):
    """(frames in which this hand is exactly where the solved take has it, those in which it carries something, the space of each frame)."""
    place, carry, space = np.zeros(n, bool), np.zeros(n, bool), np.full(n, "world", object)
    joint, wrist = side+"-hand", solver.SIDES[side]["arm"][3]
    holds = {row["name"]: row.get("held", ()) for row in args.get("objects", ())}

    def tied(span, name):
        """This hand is at that thing in these frames. It goes along with what holds the thing, if that is the trunk."""
        place[span] = True
        space[span] = "world"
        for hold in holds.get(name, ()):
            if hold["joint"] in ("chest", "pelvis"):
                space[max(span.start, hold["startFrame"]):min(span.stop, hold["endFrame"])] = hold["joint"]
    rows = [(row["frame"], row[side+"Hand"]) for row in args["poses"] if row.get(side+"Hand") and row["frame"] < n]
    written = [(f, "position" in spec and not spec.get("swings") and not spec.get("relax"), spec.get("space", "world")) for f, spec in rows]
    at = keyed["posed_joints"][:, wrist]
    for i, (f, own, where) in enumerate(written):
        if not own:
            continue
        place[f] = True
        space[f] = where if where in ("chest", "pelvis") else "world"
        goes_on = i+1 < len(written) and written[i+1][1] and written[i+1][2] == where
        if where in holds:
            # From one place on a thing to the next it stays at the thing, wherever that goes.
            tied(slice(f, written[i+1][0]+1 if goes_on else f+1), where)
        elif goes_on:
            span = slice(f, written[i+1][0]+1)
            way = at[span]
            if where in ("chest", "pelvis"):
                body = 3 if where == "chest" else 0
                way = np.einsum("nji,nj->ni", keyed["global_rot_mats"][span, body], way-keyed["posed_joints"][span, body])
            if np.linalg.norm(way-way[0], axis=1).max() < STILL:
                place[span] = True
                space[span] = space[f]
    ties = [c for c in args.get("contacts", ()) if c["joint"].endswith("hand")]
    for c in ties:
        # What a hand touches does not move with the drawing. What two hands have, neither may take away from the other.
        if c["joint"] == joint or c.get("object"):
            span = slice(c["startFrame"], min(n, c["endFrame"]))
            if c["joint"] == joint or any(h["joint"] == joint and h["startFrame"] < c["endFrame"] and c["startFrame"] < h["endFrame"]
                                          for o in args.get("objects", ()) if o["name"] == c.get("object") for h in o.get("held", ())):
                place[span] = True
                space[span] = "world"
    solids = {row["name"]: row.get("object") for row in args.get("obstacles", ())}
    for row in args.get("surfaceChecks", ()):
        if row.get("part") == joint:
            tied(slice(row["startFrame"], min(n, row["endFrame"])), solids.get(row["surface"]))
    for name in ("touches", "bodyTouches"):
        for row in args.get("taskChecks", {}).get(name, ()):
            if row["joint"] == joint:
                tied(slice(row["startFrame"], min(n, row["endFrame"])), row.get("object"))
    other = next(s for s in solver.SIDES if s != side)
    at_mine = [(row["frame"], row[other+"Hand"].get("space")) for row in args["poses"] if isinstance(row.get(other+"Hand"), dict) and "position" in row[other+"Hand"] and row["frame"] < n]
    for thing in args.get("objects", ()):
        for hold in thing.get("held", ()):
            if hold["joint"] == joint:
                carry[hold["startFrame"]:min(n, hold["endFrame"])] = True
                # The other hand is at what this one holds. Both stay where they are, or one would leave the other.
                for i, (f, where) in enumerate(at_mine):
                    if where == thing["name"] and hold["startFrame"] <= f < hold["endFrame"]:
                        until = at_mine[i+1][0] if i+1 < len(at_mine) and at_mine[i+1][1] == where else f
                        place[f:min(until+1, hold["endFrame"], n)] = True
        for flight in thing.get("flights", ()):
            hands = {h["joint"] for h in thing.get("held", ()) if h["endFrame"] == flight["startFrame"] or h["startFrame"] == flight.get("endFrame")}
            if hands and joint not in hands:
                continue
            # A thrown or caught thing meets the hand in one frame, on the path that was worked out for it.
            for f in (flight["startFrame"], flight.get("endFrame")):
                if f is not None:
                    place[max(0, f-3):min(n, f+4)] = True
    return place, carry, space


def ties(original, args, frames, held, n):
    """Where the drawing is taken back to the solved take: the pelvis in its place, the hips and the trunk in their turn, and the frames in which that was written.

    Every angle that somebody wrote counts, also in poses that the model never got. Where nobody wrote one and no take says how people do it, the model knows better."""
    rows = [row for row in original["poses"] if row["frame"] < n]
    pelvis = lambda row, *names: isinstance(row.get("pelvis"), dict) and bool(set(names) & row["pelvis"].keys())  # noqa: E731
    arms = lambda row: any(isinstance(row.get(side+"Hand"), dict) and row[side+"Hand"].get("swings") for side in solver.SIDES)  # noqa: E731
    told = {row["frame"] for row in rows if {"spine", "pose", "shoulders"} & row.keys() or pelvis(row, "pitchDegrees", "rollDegrees") or arms(row)}
    # What the engine found for a hand that a body has to go down for is a whole body, too.
    told |= {row["frame"] for row in args["poses"] if row.get("way") in ("squat", "kneel") and row["frame"] < n}
    trunk = {0, n-1, *told, *(frames if held is not None else ())}
    # An elbow or a knee that a pose turns belongs to that pose, and not to the trunk.
    bent = {part: {row["frame"] for row in rows if isinstance(row.get(key), dict) and "swivelDegrees" in row[key]}
            for side in solver.SIDES for part, key in ((side+"-arm", side+"Hand"), (side+"-leg", side+"Foot"))}
    return dict(told=sorted(told), bent=bent, trunk=sorted(trunk), hips=sorted(trunk | {row["frame"] for row in rows if pelvis(row, "yawDegrees")}),
                place=sorted({0, n-1, *frames, *(row["frame"] for row in rows if "pelvis" in row)}),
                **{part: sorted(trunk | at) for part, at in bent.items()})


def put(keyed, drawn, args, at, sk, share, held=None):
    """Local rotations and pelvis of the drawing on the solved take, and the metres that a hand misses its place by in each frame. at comes from ties. held is the take that says how the trunk is held, if it is another one."""
    n = len(keyed["root_positions"])
    share = np.broadcast_to(np.asarray(share, float), (n,))
    ends = lambda knots, more=(): np.array([0. if f in (0, n-1) else TOLD if f in at["told"] or f in more else 1. for f in knots])[:, None]  # noqa: E731
    own, other = keyed["local_rot_mats"], drawn["local_rot_mats"]
    r, p = own.copy(), keyed["root_positions"].copy()
    limbs = {j: f"{side}-{name}" for side, s in solver.SIDES.items() for name in ("arm", "leg") for j in s[name]}
    for j in (*TRUNK, *NECK, *limbs):
        part = "hips" if j == 0 else limbs.get(j, "trunk")
        knots = at[part]
        # An arm that hangs from a leaning trunk is another one than from a straight one.
        wanted = (keyed if held is None else held)["local_rot_mats"][knots, j]
        back = _soft(_vector(other[knots, j], wanted), np.radians(LEEWAY.get(j, ARM))*ends(knots, at["bent"].get(part, ())))
        mixed = other[:, j] @ solver.matrix(_spread(knots, back, n))
        r[:, j] = own[:, j] @ solver.matrix(_vector(own[:, j], mixed)*share[:, None])
    knots = at["place"]
    back = _soft(keyed["root_positions"][knots]-drawn["root_positions"][knots], HIPS*ends(knots))
    p += (drawn["root_positions"]+_spread(knots, back, n)-keyed["root_positions"])*share[:, None]
    facing(r, p, keyed, args, sk, n)
    standing(r, p, keyed, sk)
    resting(r, p, drawn, sk, share)
    return r, p, np.maximum(*(reaching(r, p, keyed, args, sk, side, n) for side in solver.SIDES))


def facing(r, p, keyed, args, sk, n):
    """A head that a pose turns somewhere looks there."""
    asked = [row["frame"] for row in args["poses"] if row.get("head") and row["frame"] < n]
    if not asked:
        return
    first = min(asked)
    knots = sorted({f for row in args["poses"] if (f := row["frame"]) >= first and f < n} | {n-1})
    turned = solver.pose_tracks(r, p, sk, solver.FPS)["global_rot_mats"]
    want = keyed["global_rot_mats"][knots, 6] @ turned[knots, 6].swapaxes(-1, -2)
    back = _soft(solver.vector(want), np.radians(2.))
    if first:
        # Before anybody asks the head moves as it was drawn.
        knots, back = [max(0, first-FADE), *knots], np.r_[np.zeros((1, 3)), back]
    way, parent = _spread(knots, back, n), turned[:, 3]
    for k, j in enumerate(NECK, 1):
        now = solver.matrix(way*k/len(NECK)) @ turned[:, j]
        r[:, j] = parent.swapaxes(-1, -2) @ now
        parent = now


def standing(r, p, keyed, sk):
    """Both feet stand and step as in the solved take. The hips come down where a leg would not get there."""
    tracks = solver.pose_tracks(r, p, sk, solver.FPS)
    for _ in range(3):
        move, worst = np.zeros_like(p), 0.
        for s in solver.SIDES.values():
            top, mid, end = s["leg"]
            line = lambda t, a, b: np.linalg.norm(t["posed_joints"][:, a]-t["posed_joints"][:, b], axis=1)  # noqa: E731
            full = line(keyed, top, mid)+line(keyed, mid, end)
            # As straight as the leg of the solved take was, and no straighter.
            most = np.maximum(full*.985, line(keyed, top, end))
            way = keyed["posed_joints"][:, end]-(tracks["posed_joints"][:, top]+p-tracks["root_positions"])
            far = np.linalg.norm(way, axis=1)
            over = _mild(np.maximum(0., far-most))
            worst = max(worst, float(np.maximum(0., far-most).max()))
            move += way/np.maximum(far, 1e-9)[:, None]*over[:, None]/2
        if worst < 1e-4:
            break
        p += move
    tracks = solver.pose_tracks(r, p, sk, solver.FPS)
    for side, s in solver.SIDES.items():
        end = s["leg"][-1]
        solve_limb(r, tracks, sk, side+"-foot", keyed["posed_joints"][:, end]-tracks["posed_joints"][:, end])
    turned = solver.pose_tracks(r, p, sk, solver.FPS)["global_rot_mats"]
    for s in solver.SIDES.values():
        _, mid, end = s["leg"]
        r[:, end] = turned[:, mid].swapaxes(-1, -2) @ keyed["global_rot_mats"][:, end]
        r[:, s["toe"]] = keyed["local_rot_mats"][:, s["toe"]]


def reaching(r, p, keyed, args, sk, side, n):
    """A hand goes to its places, and carries things as it carried them. Between them it moves as it was drawn. Returns how far it stays away from its places."""
    place, carry, space = hand_plan(args, keyed, sk, side, n)
    asked = place | carry
    if not asked.any():
        return np.zeros(n)
    lower, wrist = solver.SIDES[side]["arm"][2:]
    tracks = solver.pose_tracks(r, p, sk, solver.FPS)
    goal, faced = keyed["posed_joints"][:, wrist].copy(), keyed["global_rot_mats"][:, wrist].copy()

    def along(body):
        """The place and the turn of the hand if it goes along with this part of the body."""
        move = tracks["global_rot_mats"][:, body] @ keyed["global_rot_mats"][:, body].swapaxes(-1, -2)
        return tracks["posed_joints"][:, body]+solver.apply(move, keyed["posed_joints"][:, wrist]-keyed["posed_joints"][:, body]), move

    for name, body in (("chest", 3), ("pelvis", 0)):
        here = place & (space == name)
        if here.any():
            at, move = along(body)
            goal[here], faced[here] = at[here], (move @ keyed["global_rot_mats"][:, wrist])[here]
    loose = carry & ~place
    if loose.any():
        # What is carried goes along with the chest, and is in its place in the world where a pose says so.
        near = np.abs(np.arange(n)[:, None]-np.flatnonzero(place)).min(axis=1) if place.any() else np.full(n, 99)
        goes, (at, _) = solver.ease(near/8.)[:, None], along(3)
        goal[loose] = (goal+(at-goal)*goes)[loose]

    def eased(values):
        frames = np.flatnonzero(asked)
        knots, rows = list(frames), values[frames]
        if frames[0] >= 3:
            knots, rows = [max(0, frames[0]-FADE), *knots], np.r_[np.zeros((1, 3)), rows]
        if frames[-1] < n-3:
            knots, rows = [*knots, min(n-1, frames[-1]+FADE)], np.r_[rows, np.zeros((1, 3))]
        return _spread(knots, rows, n)

    now = tracks["global_rot_mats"][:, wrist]
    turned = solver.matrix(eased(solver.vector(faced @ now.swapaxes(-1, -2)))) @ now
    solve_limb(r, tracks, sk, side+"-hand", eased(goal-tracks["posed_joints"][:, wrist]))
    made = solver.pose_tracks(r, p, sk, solver.FPS)
    r[:, wrist] = made["global_rot_mats"][:, lower].swapaxes(-1, -2) @ turned
    return np.linalg.norm(made["posed_joints"][:, wrist]-goal, axis=1)*place


def resting(r, p, drawn, sk, share):
    """A free hand that rests on a thigh in the drawing stays on it, although the leg stands somewhere else now."""
    tracks = solver.pose_tracks(r, p, sk, solver.FPS)
    for side, s in solver.SIDES.items():
        wrist, move, sure = s["arm"][3], np.zeros_like(p), np.zeros(len(p))
        palm = solver.points(drawn, sk, side+"-hand")
        for other in solver.SIDES.values():
            hip, knee, _ = other["leg"]
            a, b = drawn["posed_joints"][:, hip], drawn["posed_joints"][:, knee]
            t = np.clip(np.einsum("ni,ni->n", palm-a, b-a)/np.einsum("ni,ni->n", b-a, b-a), 0., 1.)
            weight = 1.-solver.ease((np.linalg.norm(palm-a-t[:, None]*(b-a), axis=1)-LAP[0])/(LAP[1]-LAP[0]))
            better = weight > sure
            turn = tracks["global_rot_mats"][:, hip] @ drawn["global_rot_mats"][:, hip].swapaxes(-1, -2)
            goal = tracks["posed_joints"][:, hip]+solver.apply(turn, drawn["posed_joints"][:, wrist]-a)
            move[better] = ((goal-tracks["posed_joints"][:, wrist])*weight[:, None])[better]
            sure = np.maximum(sure, weight)
        if sure.max() > 0:
            solve_limb(r, tracks, sk, side+"-hand", move*share[:, None])


# One call: solved poses in, the same take with drawn movement out.
PART, SHAKE = .5, 5                                                # How much of a drawing is used, and the frames over which its quick shake is taken out.
MISS = .01                                                         # Metres that a hand may stay away from where the poses have it.
SMALL = .05                                                        # Metres. Poses whose faults are all smaller get their drawing, too. They still do not pass.
LEAST = .1                                                         # Of a drawing. With less there is no point in saying that it was used.
NEEDS = 20                                                         # Gigabytes. Measured: the text encoder asks for 19.6 at once.
TRIES, WORSE = 3, 8                                                # WORSE: points of the score that the drawing may cost. It passes every check either way.
JERKS = "pose_jump", "limb_snap"                                    # Of what is said about the flow, the harm that sits in a few frames.


def segments(text, frames):
    """Sentences with lengths that cover the take exactly, none longer than the model takes."""
    rows = [dict(frame=0, text=text)] if isinstance(text, str) else text
    parts = []
    for row, end in zip(rows, [*(r["frame"] for r in rows[1:]), frames]):
        span = end-row["frame"]
        count = -(-span//LONG)
        parts += [dict(text=row["text"], seconds=(span//count+(i < span % count))/solver.FPS) for i in range(count)]
    return parts


def asked_frames(args, keyed, sk, sparse):
    """The frames in which the drawing meets the solved take: the sparse pins, both ends of every hold, and each step, so that it walks in the same time."""
    n = len(keyed["root_positions"])
    found = {0, n-1, *sparse}
    for side in solver.SIDES:
        place, _, _ = hand_plan(args, keyed, sk, side, n)
        edges = np.flatnonzero(np.diff(np.r_[False, place, False]))
        for a, b in edges.reshape(-1, 2):
            found |= {int(a), int(b-1), *range(int(a)+20, int(b)-12, 20)}
    found |= {row["frame"] for row in args["poses"] if "auto" in row and row["frame"] < n}
    kept = []
    for f in sorted(found):
        # Pins right beside each other leave a jerk. What a hand does counts more than a step, and both ends always stay.
        if kept and f-kept[-1] < 5 and f != n-1:
            continue
        if f == n-1 and len(kept) > 1 and f-kept[-1] < 5:
            kept.pop()
        kept.append(f)
    return kept


def pins(original, args, keyed, frames, told, sk):
    """[(kind of pin, frames)]. A pose that says how the trunk or the head is held gives the model all of it. In the others only hands and feet
    have a place, and the model finds the body that belongs to them. A stiff trunk in every pin would come back stiff."""
    n = len(keyed["root_positions"])
    told = {0, n-1, *told, *(row["frame"] for row in original["poses"] if "head" in row)}
    whole = [f for f in frames if f in told]
    rest = [f for f in frames if f not in whole]
    rows = [("fullbody", whole)]
    for side in solver.SIDES:
        place, _, _ = hand_plan(args, keyed, sk, side, n)
        rows += [(side+"-hand", [f for f in rest if place[f]]), (side+"-foot", rest)]
    return [(kind, at) for kind, at in rows if at]


def _missed(keys, solved):
    """Goals that the request declares, which the solved take reached and this one does not."""
    def goals(report):
        found = {("surface", i): row for i, row in enumerate(report.get("surfaceChecks", {}).get("checks", ()))}
        return found | {(name, i): row for name, rows in report.get("task", {}).get("checks", {}).items() for i, row in enumerate(rows)}
    old, new = goals(solved), goals(keys)
    return [row for key, row in new.items() if row.get("passed") is not True and old.get(key, {}).get("passed") is True]


def faults(keys):
    """What keeps a take from passing: rows of what is at fault, by how many metres, and in which frames.

    What no length tells, such as a palm that faces the wrong way or an arm inside the trunk, counts as metres."""
    from motion_readback import FAILS
    grave, rows = 9., []
    for name in ("clearance", "loadClearance", "contacts", "targets", "reach"):
        for row in keys.get(name) or ():
            if row.get("passed") is True or name == "reach" and row["maxShortfallMetres"] <= solver.TARGET:
                continue
            size = next((row[key] for key in ("depthMetres", "maxDriftMetres", "errorMetres", "maxShortfallMetres") if key in row), grave)
            if name in ("contacts", "targets") and size <= row["toleranceMetres"]:
                size = grave
            rows.append(((name, row.get("part") or row.get("joint"), row.get("obstacle") or row.get("object")), size,
                         (row["frame"]-2, row["frame"]+3) if "frame" in row else (row["startFrame"], row["endFrame"])))
    return rows+[(("warning", text, None), grave, None) for text in keys.get("warnings") or () if text.endswith(FAILS)]


def _known(row, old):
    """The solved take has this fault at the same time, and it is no smaller there."""
    what, size, at = row
    return at is not None and any(what == same and size <= most+.002 and there and there[0]-6 <= at[0] and at[1] <= there[1]+6 for same, most, there in old)


def _fine(keys, old):
    """A take that passes, or one whose faults are those of the solved take and no larger."""
    return bool(keys["passed"]) or bool(old) and all(_known(row, old) for row in faults(keys))


def _offences(keys, details, before, solved, n, small=()):
    """Windows of frames in which the drawing did harm that the solved take did not have. small are the faults that it had."""
    rows = [row[2] for row in faults(keys) if row[2] and not _known(row, small)]
    rows += [(row.get("startFrame", row.get("frame", 0)), row.get("endFrame", row.get("frame", n-1)+1)) for row in _missed(keys, solved)]
    what = lambda row: (row["kind"], str(row.get("part")))  # noqa: E731
    old = [(what(row), *row["frames"]) for row in before if row.get("frames")]
    for row in details:
        if row.get("frames") and row["severity"] != "note" and (row["category"] != "flow" or row["kind"] in JERKS):
            a, b = row["frames"]
            if not any(same == what(row) and first < b and a < last for same, first, last in old):
                rows.append((a, b))
    return [(max(0, a), min(n, max(b, a+1))) for a, b in rows]


def _less(share, windows, ramp=12):
    """No drawing in these frames, and a soft way there and back."""
    at, share = np.arange(len(share)), share.copy()
    for a, b in windows:
        off = np.maximum(np.maximum(a-at, at-(b-1)), 0)
        share = np.minimum(share, solver.ease(np.maximum(0., off-2.)/ramp))
    return share


def gentle(base, drawn, sk):
    """The drawing half way back to the take it was drawn for. Against recorded people all of it is further away in the pose than the take, and the take moves less
    than they do. Half of it, without the quick shake, is near in both."""
    from scipy.ndimage import gaussian_filter1d
    soft = lambda v: gaussian_filter1d(v, SHAKE, axis=0, mode="nearest")*PART  # noqa: E731
    own = base["local_rot_mats"]
    return solver.pose_tracks(own @ solver.matrix(soft(_vector(own, drawn["local_rot_mats"]))),
                              base["root_positions"]+soft(drawn["root_positions"]-base["root_positions"]), sk, solver.FPS)


def choose(keyed, clips, args, frames, at, sk, before, measure, progress=lambda stage: None, held=None):
    """The drawing that passes the checks of the request with the best score, and what became of each. measure(r, p) returns the report and its details."""
    n, floor = len(keyed["root_positions"]), before[0]["interaction"]["score"]-WORSE
    best, tried = None, []
    small = [] if before[0]["passed"] else faults(before[0])
    # Where the poses have a small fault, nothing is drawn. It stays as it is for the author to correct.
    known = [at for _, _, at in small if at]
    for i, drawn in enumerate(clips, 1):
        progress(f"putting drawing {i} of {len(clips)} on the poses")
        turned, away = lost(held or keyed, drawn, frames)
        if turned > LOST[0] or away > LOST[1]:
            tried.append(dict(sample=i, passed=False, why=f"It is {turned:.0f} degrees and {away:.2f} m away from the poses."))
            continue
        part = 1. if drawn is held else PART
        if drawn is not held:
            drawn = gentle(held or keyed, drawn, sk)
        share, windows, row = _less(np.ones(n), known), list(known), None
        for _ in range(TRIES):
            r, p, short = put(keyed, drawn, args, at, sk, share, held)
            keys, details = measure(r, p)
            score, used = keys["interaction"]["score"], float(share.mean())
            # The arm of a trunk that moved away does not get there.
            away = [(int(a), int(b)) for a, b in np.flatnonzero(np.diff(np.r_[False, short > MISS, False])).reshape(-1, 2)]
            good = _fine(keys, small) and not _missed(keys, before[0]) and not away
            rank = (good and score >= floor and used >= LEAST, good, score, used)
            if row is None or rank > row[0]:
                row = rank, r, p, dict(sample=i, passed=bool(keys["passed"]), score=score, share=round(used*part, 2))
                if not rank[0]:
                    new = [text for text in keys["warnings"] if text not in before[0]["warnings"]]
                    row[3]["why"] = (new[0] if not _fine(keys, small) and new else f"A hand comes {short.max():.2f} m short of its place." if away else
                                     "It misses a goal of taskChecks or surfaceChecks that the poses reach." if not good else
                                     "Hardly anything of it could be used." if used < LEAST else f"It scores {score}.")
            more = _offences(keys, details, before[1], before[0], n, small)+away
            if not more or used < LEAST:
                break
            windows += more
            share = _less(np.ones(n), windows)
        tried.append(row[3])
        if best is None or row[0] > best[0]:
            best = row
    return (best if best and best[0][0] else None), tried


def _left():
    """Gigabytes that Windows still gives to programs, or None elsewhere. The model that reads the text needs more than most computers have to spare."""
    if sys.platform != "win32":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *((name, ctypes.c_ulonglong) for name in ("total", "free", "limit", "left", "all", "own", "more"))]
    status = Status(length=ctypes.sizeof(Status))
    return status.left/2**30 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None


def draw(job, name, spec, n, rows, ground, progress):
    """Clips of the model that meet the take in this file in these frames. The model knows one floor, at 0, and has to be told which way the first pose faces."""
    import engine
    data = dict(engine.arrays(job/name))
    left, right = (data["posed_joints"][0, solver.SIDES[side]["leg"][0]] for side in ("left", "right"))

    def lifted(clip, by):
        return clip | {key: np.asarray(clip[key])+np.array([0., by, 0.], np.float32) for key in ("root_positions", "posed_joints") if key in clip}
    if ground:
        name = "lowered.npz"
        np.savez(job/name, **lifted(data, -ground))
    request = dict(segments=segments(spec["text"], n), pins=[dict(source=f"jobs/{job.name}/{name}", type=kind, frames=at) for kind, at in rows],
                   samples=spec.get("samples", SAMPLES), seed=spec.get("seed", SEED), heading=float(np.arctan2((right-left)[2], (left-right)[0])))
    batch = engine.run_model(request, progress, lambda device: engine._generate(request, progress, device))["batch"]
    return [lifted(clip, ground) for clip in batch] if ground else batch


def tracks_of(clip, sk):
    return solver.pose_tracks(solver.promote(np.asarray(clip["local_rot_mats"])).astype(float), np.asarray(clip["root_positions"]).astype(float), sk, solver.FPS)


def leaning(job, original, args, keyed, sk, progress):
    """The solved take once more, with the trunk filled in where the request leaves it open: (its tracks, those frames), or nothing."""
    import torch
    from compose import derive
    from kimodo.exports.motion_io import save_kimodo_npz
    import motion_keys
    import motion_trunk
    more, todo = motion_trunk.filled(original, args, keyed)
    if not todo:
        return None, []
    progress("filling in the trunk")
    n = len(keyed["root_positions"])
    stepped, _, sourced = motion_keys.walked(more, None, n)
    _, stepped, (r, p, _, _, _) = motion_keys.solved(more, stepped, None, n, sourced, sk, lambda stage: None)
    made = derive(r, p, sk, stepped.get("groundMetres", 0.), torch.float32)
    save_kimodo_npz(str(job/"leaning.npz"), made)
    return solver.replay({k: v.numpy() for k, v in made.items()}, sk), todo


def perform(job, original, args, stepped, notes, sourced, detours, ways, motion, values, keys, details, contacts, sk, ground, progress, asked, feedback):
    """(motion, values, report, notes) of the take with the drawing on it, or of the solved take if that is the better one. asked is the request as it came."""
    import torch
    from compose import derive
    from engine import arrays, timed
    from kimodo.exports.motion_io import save_kimodo_npz
    import motion_fixes
    import motion_keys
    from plugin import source
    spec, n, beside, doing = args["between"], len(values["root_positions"]), {}, "The poses could not be prepared"
    keep = lambda why, **more: (motion, values, dict(keys, between=dict(kept=False, why=why, **more)), ["between: the take of the poses alone was kept. "+why])  # noqa: E731
    left = faults(keys)
    if not keys["passed"] and (not left or max(size for _, size, _ in left) > SMALL):
        return keep("Nothing was drawn, because the poses do not pass yet. Correct the warnings and send the request again with between left in: it is drawn as soon as they pass or no fault is over 5 cm.")
    clips, file, free = None, job/"motion.npz", None
    if "source" in spec:
        clip = arrays(source(spec["source"], {".npz"}))
        _require("local_rot_mats" in clip and "root_positions" in clip and len(clip["root_positions"]) == n,
                 f"between.source has {len(clip.get('root_positions', ()))} frames and the poses have {n}. Draw it with result.keys.fewerPins and result.keys.segments of the same poses.")
        _require(clip["local_rot_mats"].shape[1] in (22, 30, 77), "between.source needs a clip on the SOMA skeleton, as kimodo_generate makes it with its default model.")
        clips = [clip]
    solved = file.read_bytes()

    def built(r, p):
        made = derive(r, p, sk, ground, torch.float32)
        made["foot_contacts"] = torch.as_tensor(solver.contact_labels(stepped, {k: v.numpy() for k, v in made.items()}, sk, contacts), dtype=made["foot_contacts"].dtype)
        return made

    def measure(r, p):
        found = []
        data = {k: v.numpy() for k, v in built(r, p).items()}
        return motion_keys.assess(args, stepped, notes, data, sk, None, sourced, detours, found, ways, solved=keyed), found

    try:
        keyed, held = solver.replay(values, sk), None
        # A hand that poses put on something is as tied to it as one with a contact of its own.
        leant = [{k: row[k] for k in ("joint", "object", "startFrame", "endFrame")} for row in keys["contacts"] if row["joint"].endswith("hand")]
        tied = dict(stepped, contacts=[*stepped.get("contacts", ()), *leant])
        frames = asked_frames(tied, keyed, sk, keys["fewerPins"][0]["frames"])
        if trunk := spec.get("trunk", "text" in spec and motion_between_request.WEIGHTS.is_file()):
            held, filled = leaning(job, original, args, keyed, sk, progress)
            beside["trunk"] = filled
            if held is None and not {"text", "source"} & spec.keys():
                return keep("The trunk had nothing to do here: every pose with a placed hand says already how it is held. For natural movement send the request with between {\"text\": the action in English}.")
        at = ties(original, args, frames, held, n)
        if "text" in spec:
            doing, free = "The model could not draw", _left()
            # A trunk that people have may be shown to the model in every pin.
            rows = pins(original, tied, keyed, frames, at["told"], sk) if held is None else [("fullbody", frames)]
            clips = draw(job, "motion.npz" if held is None else "leaning.npz", spec, n, rows, ground, progress)
            for i, clip in enumerate(clips, 1):
                save_kimodo_npz(str(job/f"drawing-{i}.npz"), clip)
            beside.update(drawn=[f"jobs/{job.name}/drawing-{i}.npz" for i in range(1, len(clips)+1)], pins=frames)
        doing = "The drawing could not be put on the poses"
        with timed(progress, "analysisMs"):
            best, tried = choose(keyed, [held] if clips is None else [tracks_of(clip, sk) for clip in clips], tied, frames, at, sk, (keys, details), measure, progress, held)
        if best is None:
            return keep(f"No drawing kept what the poses reach, with a score near their {keys['interaction']['score']}. {tried[0].get('why', '')} "
                        + ("Say the action more plainly in between.text, or try another seed." if "text" in spec else ""), tried=tried, **beside)
        _, r, p, row = best
        made = built(r, p)
        save_kimodo_npz(str(file), made)
        data, found = arrays(file), []
        new = motion_keys.assess(args, stepped, notes, data, sk, None, sourced, detours, found, ways, solved=keyed)
        if states := motion_fixes.outcomes(new["interaction"], found):
            new["repairTrials"] = states
        new["pins"], new["segments"] = keys["pins"], keys["segments"]
        new["fewerPins"] = motion_keys.fewer(keys["pins"], args, solver.replay(data, sk), sk)
        for name in ("leans", "eased", "sceneNotes", "gripOffsets", "graspFit", "surfaceFit"):
            if name in keys:
                new[name] = keys[name]
        new["between"] = dict(kept=True, solvedScore=keys["interaction"]["score"], **row, tried=tried, **beside)
        # The same check that the finished job has to pass. What fails it must not cost the poses.
        motion_keys.verify(data, asked, json.loads(json.dumps(dict(keys=dict(new, **(dict(wayRequests=feedback) if feedback else {}))))), new=True)
        return made, data, new, []
    except InterruptedError:
        raise
    except Exception as exc:
        # The poses are solved and pass. A full graphics card or a drawing that is none must not cost them.
        traceback.print_exc()
        file.write_bytes(solved)
        said = str(exc)[:300] or type(exc).__name__
        if doing == "The model could not draw" and free is not None and free < NEEDS and not {"GPU", "CUDA"} & set(said.replace(":", " ").split()):
            said = f"{said[:160].rstrip('.')}. Windows had {free:.0f} GB of memory left, the page file included, and reading the text takes about {NEEDS}. Close other programs and send it again"
        return keep(f"{doing}: {said}", **beside)


def check(stated, args):
    """What a receipt says about the drawing. How the take came out is measured on its file."""
    _require(isinstance(stated, dict) and type(stated.get("kept")) is bool and (stated["kept"] or isinstance(stated.get("why"), str)), "between does not match the request")
    _require("text" not in args["between"] or not stated["kept"] or isinstance(stated.get("drawn"), list), "between does not match the request")


def under(args, stepped, frames, sourced, sk):
    """The solved take as it was before the drawing came on it."""
    import torch
    from compose import derive
    import motion_keys
    args, stepped, (r, p, _, _, _) = motion_keys.solved(args, stepped, None, frames, sourced, sk, lambda stage: None)
    data = {k: v.numpy() for k, v in derive(r, p, sk, stepped.get("groundMetres", 0.), torch.float32).items()}
    return args, stepped, solver.replay(data, sk)
