"""Small movements of unoccupied hands. All places here are in reference body metres."""
import math
import re

import motion_rules

SIDES = ("left", "right")
FRONT = .25                     # Metres before the pelvis. Two hands side by side out there are at work.
LOW = .06                       # Metres over which a hand stops above the floor.
UPRIGHT = math.cos(math.radians(20))


def _busy(args, side, carrying=False, *, windows=True, resting=False):
    """A named constraint wins even if only one frame of the hand is measured."""
    joint = side+"-hand"
    if windows and any(c["joint"] == joint for c in args.get("contacts", ())):
        return True
    other = "right" if side == "left" else "left"
    own, opposite = ("左", "右") if side == "left" else ("右", "左")
    for p in args["poses"]:
        purpose = p.get("purpose", "").lower()
        described = (opposite in purpose or re.search(r"\b"+other+r"\b", purpose)) and not (
            own in purpose or re.search(r"\b"+side+r"\b", purpose))
        if resting:
            text = purpose+" "+p.get("name", "").lower()
            if own+"手" in text or re.search(r"\b"+side+r"[ -](hand|palm|arm|fingers?)\b", text):
                return True
        contact = p.get("role", "").lower() == "contact"
        if contact and not purpose:
            active = p.get(other+"Hand", {})
            described = "anchor" in active or "thumb" in active or active.get("fingers") == "grip"
            if resting and active.get("fingers", "relaxed") != "relaxed":
                described = True
        if (any(s.partition("@")[0] == joint for s in p.get("support", ())) or
                (purpose or contact) and not described or p.get("hit") or "source" in p.get("pose", {})):
            return True
    for obj in args.get("objects", ()):
        if windows and not carrying and any(h["joint"] == joint for h in obj.get("held", ())):
            return True
    checks = [*args.get("targets", ()), *args.get("surfaceChecks", ())]
    for rows in args.get("taskChecks", {}).values():
        checks.extend(row for row in rows if isinstance(row, dict))
    parts = (joint, side+"-elbow") if resting else (joint,)
    return any(r.get("joint") in parts or r.get("part") in parts or carrying and "object" in r for r in checks)


def _clear(args, point, objects, gap=.12, *, per_frame=False):
    """Check the whole path of moving solids, in their original axes."""
    import numpy as np
    from motion_solids import known
    size = args.get("characterScale", 1.)
    clear = np.asarray(point)[..., 1] > args.get("groundMetres", 0.)+gap
    for _, at in objects.values():
        clear &= np.linalg.norm(at-point, axis=1) > gap
    for row in args.get("obstacles", ()):
        local = np.asarray(point)
        if row.get("object") in objects:
            turn, at = objects[row["object"]]
            local = np.einsum("nji,nj->ni", turn, local-at)+at[0]
        clear &= known(row).distance(local*size, within=.13*size) > gap*size
    return clear if per_frame else bool(clear.all())


def _plain(hand, space="world"):
    return ("position" in hand and hand.get("space", "world") == space and
            hand.get("fingers", "relaxed") == "relaxed" and hand.keys() <= {"space", "position", "fingers"})


def _candidate(hand):
    return ("position" in hand and hand.get("space", "world") in ("world", "pelvis", "chest")
            and hand.get("fingers", "relaxed") == "relaxed"
            and hand.keys() <= {"space", "position", "fingers", "palm", "swivelDegrees"}
            and hand.get("palm") in (None, "inward", "down"))


def _planned(args, side, frame):
    """Did `way` bring the body to this hand? Then it is the reach itself, however much it looks like a hanging hand afterwards."""
    return any(part in (side+"-hand", "both-hands") and a <= frame < b for part, a, b in args.get("_planned", ()))


def _keyed(body, side):
    """The poses that say something of this hand. An arm that swings along with the steps says nothing."""
    return [row for row in body.args["poses"] if side+"Hand" in row and not row[side+"Hand"].get("swings") or "pose" in row]


def _kept(body, side, f):
    """The hand of the pose in force at that frame, if it stays in a place until the next one."""
    rows = _keyed(body, side)
    before = next((row for row in reversed(rows) if row["frame"] <= f), {}).get(side+"Hand", {})
    after = next((row for row in rows if row["frame"] >= f), {}).get(side+"Hand", {})
    return before if "position" in before and "position" in after else None


def _seen(body, side, f, *, plain=False):
    """Where that hand is from the pelvis of who faces ahead, or None."""
    hand = _kept(body, side, f)
    return None if hand is None or plain and not _candidate(hand) else body.heading[f].T @ (body.place(hand.get("space", "world"), hand["position"])[f]-body.p[f])


def _works(body, side, f, shoulder, sign):
    """Has this hand something to do at that frame: a hold, a contact, a grip, or a place away from where it would hang? On the way there it has, too."""
    holds = [*body.args.get("contacts", ()), *(h for obj in body.args.get("objects", ()) for h in obj.get("held", ()))]
    if any(h["joint"] == side+"-hand" and h["startFrame"] <= f < h["endFrame"] for h in holds):
        return True
    if _kept(body, side, f) is None:
        f = next((row["frame"] for row in _keyed(body, side) if row["frame"] > f), f)
    hand, relative = _kept(body, side, f), _seen(body, side, f)
    if hand is None or not _candidate(hand) or _planned(body.args, side, f):
        return hand is not None
    hanging = [.24*sign, -.18, .10], body.heading[f].T @ (shoulder[f]-body.p[f])+[.06*sign, -.62, .10]
    return min(math.dist(relative, place) for place in hanging) > .25


def _offset(point, a, b):
    """From the closest point of the segment to the palm."""
    import numpy as np
    axis = b-a
    return point-a-axis*np.clip((point-a) @ axis/max(axis @ axis, 1e-9), 0., 1.)


def _resting(body, side, shoulder, leg, sign, other, works):
    """Find a low, free hand in the level frame of the pelvis. Judge a bend
    together so that an uncertain point cannot interrupt a moving arm."""
    import numpy as np
    chest, origin = body.chest
    home = np.array([.24*sign, -.18, .10])
    previous = stand = None
    groups, group, gestures, tasks, shared, same = [], [], set(), set(), set(), set()
    # Where this hand was written in the poses in which he stands upright and it hangs: (space, place).
    hung = []
    for row in body.args["poses"]:
        f, hand = row["frame"], row.get(side+"Hand", {})
        if chest[f, 1, 1] >= UPRIGHT and _candidate(hand):
            point = body.place(hand.get("space", "world"), hand["position"])[f]
            if math.dist(body.heading[f].T @ (point-body.p[f]), home) <= .25:
                hung.append((hand.get("space", "world"), hand["position"]))
    for row in body.args["poses"]:
        f = row["frame"]
        hand = row.get(side+"Hand", {})
        if chest[f, 1, 1] >= UPRIGHT:
            stand = f
        if "position" not in hand:
            if hand.get("relax") or "pose" in row:
                previous = None
                group = []
            continue
        point = body.place(hand.get("space", "world"), hand["position"])[f]
        local = chest[f].T @ (point-origin[f])
        if previous is not None:
            g, last = previous
            if (math.dist(local, last) > .15 and math.dist(origin[f], origin[g]) < .05
                    and np.linalg.norm(chest[f]-chest[g]) < .20):
                gestures.update((g, f))
        previous = f, local
        if chest[f, 1, 1] >= UPRIGHT:
            group = []
            continue
        if not _candidate(hand) or hand.get("space") == "chest" and local[1] >= 0.:
            tasks.add(f)
            group = []
            continue
        if not group:
            groups.append(group)
        # Four centimetres outside the skin, measured from the palm centre.
        if not _clear(body.args, point, body.objects, .065):
            group.append((f, False, False))
            continue
        relative = body.heading[f].T @ (point-body.p[f])
        drop = body.heading[f].T @ (shoulder[f]-body.p[f])+[.06*sign, -.62, .10]
        # In a squat a hand can stay at hip height while the shoulder goes
        # forward, or descend with it. Allow the space between these paths.
        near = min(math.dist(relative, home), math.dist(relative, drop)) <= .25
        # Written beside the hip of the stand before, and he has gone down since. Then it may be higher than the shoulder.
        left = (stand is not None and body.p[stand, 1]-body.p[f, 1] > .2
                and math.dist(body.heading[stand].T @ (point-body.p[stand]), home) <= .25)
        low = left or point[1] < shoulder[f, 1] and relative[1] < .15
        across = sign*relative[0]
        beside = .10 < across and np.max(np.abs((relative-home)[::2])) <= .27
        # A palm laid flat against a thigh or knee, or set against the hip
        # or back. Brushing the leg on the way down is not a placement.
        hip = leg.origin[f]
        gap = _offset(point, hip, hip+leg.a[f])
        thigh = np.linalg.norm(gap)
        seated = any(s.partition("@")[0] == "pelvis" for s in row.get("support", ()))
        flat = hand.get("palm") == "down" and (seated and thigh <= .20 or thigh <= .15 and gap[1] > .65*thigh)
        braced = (not left and relative[1] > -.08 and
                  (thigh <= .13 or np.linalg.norm(_offset(point, body.p[f], origin[f])) <= .19))
        # A resting run can bridge the two places. A high forward point
        # alone is a reach even if it happens to line up with the shoulder.
        along = np.linalg.norm(_offset(relative[::2], home[::2], drop[::2])) <= .25
        free = low and across > .06 and not flat and not braced and not _planned(body.args, side, f)
        # Two plain hands side by side hold, press or lean on something together. One that opens or grips only passes by.
        place = other(f)
        pair = place is not None and abs(place[1]-relative[1]) < .12 and abs(place[2]-relative[2]) < .15
        group.append((f, free and not (pair and relative[2] > FRONT) and (along or beside), near or beside))
        if pair:
            shared.add(f)
        if any(space == hand.get("space", "world") and math.dist(hand["position"], place) <= .08 for space, place in hung):
            same.add(f)
    # A single relaxed key next to an active pose can shape the approach
    # or withdrawal. Keep it with the task until the trunk straightens.
    frames = [p["frame"] for p in body.args["poses"] if side+"Hand" in p]
    adjacent = {f for a, b in zip(frames, frames[1:]) if a in tasks or b in tasks for f in (a, b)}
    # A hand that comes to a place is at work, however near the hip that is, unless the other one works and this one only has to be somewhere meanwhile.
    # One that is where it already hung was left there.
    return [f for run in groups if (len(run) > 1 or run[0][0] not in adjacent)
            and (all(f in same for f, _, _ in run) or any(works(f) for f, _, _ in run if f not in shared))
            and any(rest for _, _, rest in run)
            and all(ok and f not in gestures for f, ok, _ in run) for f, _, _ in run]


def _path(body, shoulder, knee, sign, frames, behind=False):
    """Use a level shoulder offset throughout the bend. Route the arm past
    the knee or beside a solid, keeping one offset through neighbouring keys."""
    import numpy as np
    from motion_alive import soft
    from motion_solids import known
    across = body.heading[:, :, 0]*sign
    forward = body.heading[:, :, 2]
    width = np.maximum(.09, np.sum((knee-shoulder)*across, axis=1)+.16)
    width = soft(width, 5, body.life.loop)
    # The palm is about 64 cm from the shoulder at full extension.
    # A small bend lets the forearm point down and slightly forward.
    offsets = [(x, z) for x in np.arange(0., .31, .04) for z in (.08, 0., -.08, -.16)]
    at = np.asarray(frames)
    preferred = -.16 if behind else .08
    for extra, ahead in sorted(offsets, key=lambda pair: math.hypot(pair[0], pair[1]-preferred)):
        out = np.minimum(.38, width+extra)
        fall = np.sqrt(.622**2-out**2-ahead**2)
        target = shoulder+across*out[:, None]+ahead*forward
        # All at once, the elbow would open within a frame when somebody quick comes up again.
        above = shoulder[:, 1]-fall-body.ground-.15
        target[:, 1] = body.ground+.15+.5*(above+np.sqrt(above**2+LOW**2))
        path = np.stack([shoulder[at]+(target[at]-shoulder[at])*w for w in (.45, .7, .9, 1., 1.16)], axis=1)
        for row in body.args.get("obstacles", ()):
            local = path
            if row.get("object") in body.objects:
                turn, point = body.objects[row["object"]]
                local = (path-point[at, None]) @ turn[at]+point[0]
            if known(row).distance(local*body.size, within=.09*body.size).min() <= .07*body.size:
                break
        else:
            return target


def _weight(body, key, changed, behind=False):
    """Ease transitions on the hand clock, following unkeyed bends in between."""
    import numpy as np
    from motion_alive import ease
    from motion_keys_solve import REACH_FRAMES
    rows = body.args["poses"]
    gain = {p["frame"]: float(p["frame"] in changed) for p in rows if key in p or "pose" in p}
    released = {p["frame"] for p in rows if p.get(key, {}).get("relax")}
    # A released arm can wait until the last part of an approach.
    # Leave it on its reference curve until it starts to move.
    approach = REACH_FRAMES[1 if behind else 0]
    knots = list(gain)
    if knots[0] > 0 and gain[knots[0]]:
        gain[max(0, knots[0]-approach)] = 0.          # Until then nobody wrote a place for it, either.
    for a, b in zip(knots, knots[1:]):
        if gain[a] == gain[b]:
            continue
        if a in released or b in released:
            if b-a > approach:
                gain[b-approach if a in released else a+approach] = 0.
        else:
            for row in rows:
                f = row["frame"]
                if a < f < b and ("pelvis" in row or "spine" in row) and body.chest[0][f, 1, 1] < UPRIGHT:
                    gain[f] = 1.
    knots = sorted(gain)
    return ease(np.interp(body.t, knots, [gain[f] for f in knots]))[:, None]


def hanging(args, frames, *, behind=False):
    """Move resting keys with the shoulder, without pulling the shoulder towards the hand."""
    if motion_rules.rule() < 64 or "base" in args or any(args.get(k) for k in ("partners", "ballistic", "draft")):
        return args
    import motion_keys_solve as solver
    rows, notes, paths, left, body = list(args["poses"]), [], {}, [], None
    for side in SIDES:
        key = side+"Hand"
        if not any(_candidate(row.get(key, {})) for row in rows) or _busy(args, side, resting=True):
            continue
        if body is None:
            body = solver.Solver(args, None, frames, {})
            body.pelvis()
            body.joints()
            body.heading = solver.body(body.yaw)
            body.legs_before_chest()
            body.torso()
            import motion_ground
            motion_ground.seated(body)
        sign = solver.SIDES[side]["sign"]
        shoulder = body.arm(side).origin
        leg = body.limb_leg(side, body.r, body.r[:, 0], body.p)
        who = SIDES[side == "left"]
        changed = _resting(body, side, shoulder, leg, sign, lambda f, who=who: _seen(body, who, f, plain=True),
                           lambda f, who=who, at=body.arm(who).origin: _works(body, who, f, at, solver.SIDES[who]["sign"]))
        if not changed:
            continue
        target = _path(body, shoulder, leg.origin+leg.a, sign, changed, behind)
        if target is None:
            continue
        for i, row in enumerate(rows):
            f = row["frame"]
            if f in changed:
                left.append((side, f, body.place(row[key].get("space", "world"), row[key]["position"])[f].tolist(), row[key]["position"]))
                hand = dict(row[key], space="world", position=target[f].tolist(), palm="inward", swings=True)
                rows[i] = dict(row, **{key: hand})
        paths[side] = target, _weight(body, key, changed, behind)
        notes.append(f"{side} hand at {'frame' if len(changed) == 1 else 'frames'} {', '.join(map(str, changed))} followed the shoulder")
    if not notes:
        return args
    trial = dict(args, poses=rows, _idlePaths=paths, _idlePoses=args["poses"], _idleFrom=left,
                 # The way behind the shoulder takes longer. The arm has to set off with it, or a part of the way is there all at once when it follows.
                 _idlePace=dict.fromkeys(paths, solver.REACH_FRAMES[1]) if behind else {},
                 idleReport=f"Idle {' and '.join(notes)}. Use contacts to keep the point fixed.")
    if args.get("obstacles") and not any("source" in p.get("pose", {}) for p in rows):
        # The arm bends and the fingers extend past the palm. Test the blended
        # approach and release on the solved skin, including moving obstacles.
        import motion_keys
        r, p = solver.solve(trial, None, frames, {})[:2]
        world, xyz = solver.forward(r, p, body.sk, body.rest)
        tracks = dict(global_rot_mats=world, posed_joints=xyz, root_positions=p, local_rot_mats=r)
        parts = {side+"-"+part for side in paths for part in ("arm", "hand")}
        for side, (_, weight) in paths.items():
            _, shoulder, elbow, _ = solver.SIDES[side]["arm"]
            if ((weight[:, 0] == 1.) & (xyz[:, elbow, 1] >= xyz[:, shoulder, 1])).any():
                break
        else:
            if not any(row["part"] in parts for row in motion_keys.overlaps(trial, tracks, body.sk, limit=None)):
                return trial
        # Fingers can catch the edge during the approach, even when the
        # hanging palm itself clears it. Try behind the shoulder once.
        return args if behind else hanging(args, frames, behind=True)
    return trial


def judge(keys, asked, args, tracks):
    """Measure the moved hands against the places that were written. The targets of the solver are the new ones, so they say nothing of it.

    What a contact holds or a way was planned for is never moved. Should it happen all the same, the take does not pass."""
    import numpy as np
    from motion_keys_solve import SIDES as arms
    from motion_readback import FAILS
    size, far = args.get("characterScale", 1.), {}
    for side, f, point, written in args["_idleFrom"]:
        if not any(pose.get(side+"Hand", {}).get("position") == written for pose in asked["poses"]):
            continue                                            # A way had put the free hand there. Nobody misses it.
        j = arms[side]["arm"][3]
        palm = tracks["posed_joints"][f, j]+tracks["global_rot_mats"][f, j] @ arms[side]["palm"]
        gap = float(np.linalg.norm(palm-point))*size
        far[side] = max(far.get(side, 0.), gap)
        if gap > .03 and (_planned(args, side, f) or any(
                c["joint"] == side+"-hand" and c["startFrame"] <= f < c["endFrame"] for c in args.get("contacts", ()))):
            keys["passed"] = False
            keys["warnings"] = [f"The {side} hand was taken for idle at frame {f} and hangs {gap:.2f} m from its place. Write fingers or a contact for it.{FAILS}", *keys["warnings"]]
    if far:
        keys["idle"] = args["idleReport"]+" From where they were written: "+", ".join(f"{side} {100*gap:.0f} cm" for side, gap in far.items())+"."


def guide(life, side, point):
    """Follow the actual shoulder curve between keys, fading into the authored approach and release."""
    path = life.args.get("_idlePaths", {}).get(side)
    if path is None:
        return point
    target, weight = path
    return point+(target-point)*weight


def advice(args, tracks):
    """An optional release for a placed hand whose elbow actually stands high. Level with the shoulder it also is in any good swing."""
    if motion_rules.rule() < 64 or "base" in args:
        return
    from motion_keys_solve import SIDES as arms
    xyz = tracks["posed_joints"]
    for side in SIDES:
        key = side+"Hand"
        _, upper, lower, wrist = arms[side]["arm"]
        for row in args["poses"]:
            f = row["frame"]
            if (_candidate(row.get(key, {})) and xyz[f, lower, 1] > xyz[f, upper, 1]+.08
                    and xyz[f, wrist, 1] < xyz[f, lower, 1]-.05):
                return (f'The {side} elbow stands above the shoulder at frame {f}. '
                        f'If the placement is optional, use "{key}":{{"relax":true}} to let the arm hang.')


def _room(life, side, point, chest):
    """Return the available share at each frame, or None if this is a reach or a contact."""
    import numpy as np
    from motion_alive import ease
    args = life.args
    places = [(p["frame"], p[side+"Hand"]) for p in life.poses if side+"Hand" in p]
    if not places or any("position" not in h or h.get("swings") for _, h in places):
        return None
    first = places[0][1]
    space = first.get("space", "world")
    if any(h.get("space", "world") != space for _, h in places):
        return None
    stationary = all(math.dist(h["position"], first["position"]) <= .03 for _, h in places)
    # If one hand carries the box, the other already follows the box in its own space.
    carried = [h for obj in args.get("objects", ()) for h in obj.get("held", ())
               if h["joint"] == side+"-hand" or obj["name"] == space and h["joint"] in ("chest", "pelvis")]
    if _busy(args, side, bool(carried)):
        return None
    if not carried:
        if space not in ("world", "chest", "pelvis") or any(not _plain(h, space) for _, h in places):
            return None
        if space == "world" and any(abs((point[f]-life.p[f]) @ life.front[f]) > .25 for f, _ in places):
            return None
        if life.clear(np.einsum("nji,nj->ni", chest[0], point-chest[1])).min() < 1.:
            return None
        if args.get("objects") or args.get("obstacles"):
            from motion_keys_solve import tracks_of
            if not _clear(args, point, tracks_of(args, life.n)):
                return None
    frames = [0, life.n-1, *(f for f, _ in places)]
    if carried:
        if not stationary or any(_busy(args, who, True) for who in SIDES):
            return None
        # Leave a load braced against a surface or held with crossed arms alone.
        if any(row.get("object") != space or "object" not in row for row in args.get("obstacles", ())):
            return None
        for p in life.poses:
            left, right = p.get("leftHand", {}), p.get("rightHand", {})
            if ("position" in left and "position" in right and left.get("space") == right.get("space") == space
                    and left["position"][0] < right["position"][0]):
                return None
        frames.extend(p["frame"] for p in life.poses if "leftHand" in p or "rightHand" in p)
    gain = ease(np.min([np.abs(life.t-f) for f in frames], axis=0)/7.)*life.gain
    if carried:
        gain *= np.maximum.reduce([ease(np.minimum(life.t-h["startFrame"], h["endFrame"]-1-life.t)/7.) for h in carried])
    elif not stationary:
        # A later reach should not freeze a long wait. Leave the approach,
        # the reach itself and every written key alone.
        waits = np.zeros(life.n, bool)
        for (a, one), (b, two) in zip(places, places[1:]):
            if b-a >= 30 and math.dist(one["position"], two["position"]) <= .01:
                waits[a:b] = True
        gain *= waits
    return gain


def breathe(life, side, point, chest):
    """Let stationary hands rise on the inhale, easing to zero at every written target."""
    args = life.args
    if motion_rules.rule() < 64 or not life.on or life.n < 3 or "base" in args:
        return point
    import numpy as np
    from motion_alive import FPS, ease
    layers = args.get("layers", {})
    alive = layers.get("alive", 0.)
    strength = alive.get("breath", 0.) if isinstance(alive, dict) else alive
    if not strength or args.get("offsets") or args.get("partners") or args.get("ballistic"):
        return point
    gain = _room(life, side, point, chest)
    if gain is None:
        return point
    # A little forward travel on the intake, back on the exhale.
    inhale = life.inhale
    if "breath" in layers:
        spec = layers["breath"]
        phase = life.t/(FPS*spec.get("periodSeconds", 4.)) % 1.
        inhale = np.where(phase < .4, ease(phase/.4), ease((1.-phase)/.6))*2.4*strength
        if not spec.get("amplitudeDegrees", 1.):
            return point
    rise = np.clip(inhale*.010-.012*strength, -.008, .008)
    ahead = np.clip(np.gradient(rise)*12., -.005, .005)
    return point+(chest[0][:, :, 1]*rise[:, None]+chest[0][:, :, 2]*ahead[:, None])*gain[:, None]


def _leader(life):
    from motion_keys_solve import winding
    pelvis = [p["pelvis"] for p in life.poses if "pelvis" in p]
    heading = [life.poses[0].get("pelvis", {}).get("yawDegrees", 0.)]
    heading.extend(p["yawDegrees"] for p in pelvis if "yawDegrees" in p)
    for a, b in zip(heading, heading[1:]):
        turn = winding(b-a)
        if abs(turn) > 2.:
            return "left" if turn > 0 else "right"
    positions = [p["position"] for p in pelvis if "position" in p]
    if len(positions) >= 2:
        across = (positions[-1] @ life.left[0])-(positions[0] @ life.left[0])
        if abs(across) > .08:
            return "left" if across > 0 else "right"
    return next((g["falls"][0][0] for g in life.args.get("gait", ()) if g.get("falls")), "left")


def _pair(row, field):
    return all(field in row.get(who+"Hand", {}) for who in SIDES)


def breathing_arms(args):
    """An explicit breath can move two unwritten arms even without other life layers."""
    layers = args.get("layers", {})
    return (motion_rules.rule() >= 64 and "breath" in layers and "alive" not in layers
            and layers["breath"].get("amplitudeDegrees", 1.) > 0
            and not any(args.get(k) for k in ("base", "objects", "obstacles", "partners", "ballistic", "offsets"))
            and not any("leftHand" in p or "rightHand" in p or "pose" in p for p in args.get("poses", ()))
            and "poses" in args and not any(_busy(args, who) for who in SIDES))


def _paired_place(row):
    if "auto" in row or not _pair(row, "position"):
        return False
    left, right = row["leftHand"], row["rightHand"]
    if left.get("space", "world") != right.get("space", "world"):
        return False
    return math.dist(left["position"][1:], right["position"][1:]) < .06


def _withdraw(p, q):
    """Both hands have opened and go from the same object to a point clear of it."""
    if not _paired_place(q):
        return False
    space = p["leftHand"].get("space", "world")
    if space in ("world", "chest", "pelvis") or q["leftHand"].get("space") != space:
        return False
    for side in SIDES:
        a, b = p[side+"Hand"], q[side+"Hand"]
        if any(h.get("fingers", "relaxed") not in ("open", "relaxed") or "thumb" in h for h in (a, b)):
            return False
        if math.hypot(*b["position"])-math.hypot(*a["position"]) < .1:
            return False
    return True


def release(life, side, point):
    """Ease one hand out of a two-handed placement a few frames later.
    Delay only the free part of the withdrawal, never a key or a hold."""
    args = life.args
    if (motion_rules.rule() < 64 or not life.on or not life.spec["drag"] or
            any(k in args for k in ("base", "partners", "offsets", "ballistic"))):
        return point
    poses = [p for p in life.poses if "leftHand" in p or "rightHand" in p or "pose" in p]
    spans = [(p["frame"], q["frame"]) for p, q in zip(poses, poses[1:])
             if _paired_place(p) and _pair(q, "relax") and q["frame"]-p["frame"] >= 12]
    if life.quiet:
        spans.extend((p["frame"], q["frame"]) for p, q in zip(poses, poses[1:])
                     if _paired_place(p) and _withdraw(p, q) and q["frame"]-p["frame"] >= 12
                     and life.quiet.room[p["frame"]:q["frame"]].min() > 0.)
    if (not spans or side == _leader(life) or any(_busy(args, who, windows=False) for who in SIDES)
            or any(p.get("move") == "jump" for p in life.poses)):
        return point
    import numpy as np
    from motion_alive import ease
    holds = [*args.get("contacts", ()), *(h for obj in args.get("objects", ()) for h in obj.get("held", ()))]
    result = point.copy()
    for a, b in spans:
        if any(h["startFrame"] < b and h["endFrame"] > a and h["joint"].endswith("-hand") for h in holds):
            continue
        # The arm is down and free long before a late pose. What is left of the delay then would be gone in one frame.
        b = min([b, *(int(f) for f in life.clocks.get(side, ()) if f > a)])
        t = np.arange(a, b)
        lag = min(6, (b-a)//3)
        delta = point[np.maximum(t-lag, a)]-point[t]
        weight = ease(np.minimum(t-a, b-t)/lag)*life.arm_gain[side][t]*min(1., 1.25*life.spec["drag"])
        result[t] += delta*np.minimum(weight, .08/np.maximum(np.linalg.norm(delta, axis=1), 1e-9))[:, None]
    return result


def follow(life, side, swing):
    """The arm opposite the turn or first step trails by six frames with a smaller swing."""
    args = life.args
    if motion_rules.rule() < 64 or not life.spec["drag"] or "base" in args or args.get("ballistic") or not life.poses:
        return swing
    paired = any(_pair(p, "relax") for p in life.poses)
    if any(_busy(args, who, windows=not paired) for who in SIDES) or any(p.get("move") == "jump" for p in life.poses):
        return swing
    if args.get("partners") or args.get("offsets") or any(
            "auto" not in p and all("position" in p.get(who+"Hand", {}) for who in SIDES) for p in life.poses):
        return swing
    if args.get("obstacles") and not paired:
        return swing
    import numpy as np
    from motion_alive import idle_arm
    free = np.minimum(*(idle_arm(args, who, life.n) for who in SIDES))
    if not free.any():
        return swing
    if side == _leader(life):
        return swing
    earlier = np.arange(life.n)-6
    earlier = earlier % (life.n-1) if life.loop else earlier.clip(0)
    late = .75*swing[earlier]
    # During a turn the outside shoulder itself moves forward. Let the palm
    # trail that arc too. Shoulder radius .165 m, hanging length .63 m.
    across = np.sum(life.left[earlier]*life.front, axis=1)
    late[:, 0] += (1 if side == "left" else -1)*np.degrees(.75*.165/.63*across)*life.spec["drag"]
    return swing+free[:, None]*(late-swing)
