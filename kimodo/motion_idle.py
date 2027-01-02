"""Small movements of unoccupied hands. All places here are in reference body metres."""
import math
import re

import motion_rules

SIDES = ("left", "right")
UPRIGHT = math.cos(math.radians(20))


def _busy(args, side, carrying=False, *, windows=True):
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
        contact = p.get("role", "").lower() == "contact"
        if contact and not purpose:
            active = p.get(other+"Hand", {})
            described = "anchor" in active or "thumb" in active or active.get("fingers") == "grip"
        if (any(s.partition("@")[0] == joint for s in p.get("support", ())) or
                (purpose or contact) and not described or p.get("hit") or "source" in p.get("pose", {})):
            return True
    for obj in args.get("objects", ()):
        if windows and not carrying and any(h["joint"] == joint for h in obj.get("held", ())):
            return True
    checks = [*args.get("targets", ()), *args.get("surfaceChecks", ())]
    for rows in args.get("taskChecks", {}).values():
        checks.extend(row for row in rows if isinstance(row, dict))
    return any(joint in (r.get("joint"), r.get("part")) or carrying and "object" in r for r in checks)


def _clear(args, point, objects, gap=.12):
    """Check the whole path of moving solids, in their original axes."""
    import numpy as np
    from motion_solids import known
    size = args.get("characterScale", 1.)
    if np.min(np.asarray(point)[..., 1]) <= args.get("groundMetres", 0.)+.12:
        return False
    if any(np.linalg.norm(at-point, axis=1).min() <= gap for _, at in objects.values()):
        return False
    for row in args.get("obstacles", ()):
        local = np.asarray(point)
        if row.get("object") in objects:
            turn, at = objects[row["object"]]
            local = np.einsum("nji,nj->ni", turn, local-at)+at[0]
        if known(row).distance(local*size, within=.13*size).min() <= gap*size:
            return False
    return True


def _plain(hand, space="world"):
    return ("position" in hand and hand.get("space", "world") == space and
            hand.get("fingers", "relaxed") == "relaxed" and hand.keys() <= {"space", "position", "fingers"})


def _beside(hand):
    """A palm direction may be intentional even when the elbow is unspecified."""
    return ("position" in hand and hand.get("space", "world") in ("world", "pelvis") and
            hand.get("fingers", "relaxed") == "relaxed" and
            hand.keys() <= {"space", "position", "fingers", "palm"})


def _touches(body, leg, f, point):
    """Thigh and knee capsule, hips and back, with room for six cm above the skin."""
    import numpy as np
    a = leg.a[f]
    d = point-leg.origin[f]
    if np.linalg.norm(d-a*np.clip(d @ a/(a @ a), 0., 1.)) <= .14:
        return True
    return body.life.clear((body.chest[0][f].T @ (point-body.chest[1][f]))[None])[0] < 1.


def _rest(body, limb, leg, sign, run):
    """Compare in the level frame of the pelvis. A squat can translate all the
    points together, and the pelvis space itself can pitch with the trunk."""
    import numpy as np
    if len(run) < 2 or any("palm" in h for _, h in run):
        return {}
    offset = np.array([.054*sign, -.627, .109])
    home = np.array([.22*sign, -.19, .11])
    local, standing = [], []
    fixed = all(_plain(h) and math.dist(h["position"], run[0][1]["position"]) <= .03 for _, h in run)
    for f, h in run:
        point = body.place(h.get("space", "world"), h["position"])[f]
        relative = body.heading[f].T @ (point-body.p[f])
        if h.get("space") == "pelvis":
            relative = np.asarray(h["position"])
        if (relative[0]*sign < .19 or relative[2] < -.04 or math.dist(relative, home) > .18
                or _touches(body, leg, f, point) or not _clear(body.args, point, body.objects, .085)):
            return {}
        local.append(relative)
        if body.chest[0][f, 1, 1] >= UPRIGHT:
            standing.append(body.heading[f].T @ (point-limb.origin[f]))
    # Small variations of a resting point are common. A separately animated
    # excursion or a reach forward without a standing reference is ambiguous.
    if not standing and max(v[2] for v in local) > .21:
        return {}
    if not fixed and np.linalg.norm(np.ptp(local, axis=0)) > (.04 if standing else .10):
        return {}
    rest = np.mean(standing, axis=0) if standing else offset+np.mean(local, axis=0)-home
    low = not standing and min(limb.origin[f, 1] for f, _ in run) < body.ground+.9
    moved = {}
    for f, h in run:
        if body.chest[0][f, 1, 1] >= UPRIGHT:
            continue
        target = limb.origin[f]+body.heading[f] @ rest
        if low:
            # In a deep squat the hand must still clear the knee while the
            # body rises. Keep its lateral clearance in the initial stance.
            point = body.place(h.get("space", "world"), h["position"])[f]
            limits = np.array([.02, .06, .15])
            shift = body.heading[0].T @ (target-point)
            target = point+body.heading[0] @ np.clip(.7*shift, -limits, limits)
        target[1] = max(target[1], body.ground+.16)
        if (_touches(body, leg, f, target) or not _clear(body.args, target, body.objects, .085)
                or math.dist(target, limb.origin[f]) > .66):
            return {}
        moved[f] = dict(h, space="world", position=target.tolist())
    return moved


def _elbow(body, limb, side, f, h):
    """For an ambiguous low hand, keep the palm and swivel the elbow down and out."""
    import numpy as np
    from motion_keys_solve import SIDES as arms
    sign = arms[side]["sign"]
    if body.chest[0][f, 1, 1] >= UPRIGHT:
        return
    point = body.place(h.get("space", "world"), h["position"])[f]
    x, y, z = body.heading[f].T @ (point-body.p[f])
    balance = .28 < sign*x < .43 and -.20 < z < .15 and 0. < y < .16 and _plain(h)
    if not balance and not (body.p[f, 1] < body.ground+.90 and .09 < sign*x < .43
                            and -.26 < y < .12 and -.20 < z < .39):
        return
    if not _clear(body.args, point, body.objects, .07):
        return
    # Estimate the wrist along the line to the palm, as in obstacle avoidance.
    angles = np.arange(0., 121., 5.)
    arm = limb.at(np.full(len(angles), f))
    delta = point-limb.origin[f]
    wrist = point-delta*(.085/max(.085, np.linalg.norm(delta)))
    top = arm.solve(wrist, np.radians(angles*sign), 1.)[0]
    height = (top @ body.rest[arms[side]["arm"][2]])[:, 1]
    # When the shoulder passes over the palm, halfway through a turn can
    # raise the elbow higher than either end. Keep the same side of the
    # bend through neighbouring poses while the arm is still folded.
    choice = np.argmin(np.maximum(height, -.16)+angles*.0003)
    if (balance or z < -.07) and height[-1] < -.09 and height[0] > -.14:
        return 110.
    if height[0] > -.14 and choice:
        return float(angles[choice])
    if (balance or height[0] > -.20 and (y < 0. or height[0] > -.16)) and height[-1] < -.065:
        return 0.


def hanging(args, frames):
    """Move only repeated resting palms. Keep uncertain points and lower the elbow."""
    if motion_rules.rule() < 64 or "base" in args or any(args.get(k) for k in ("partners", "ballistic", "draft", "offsets")):
        return args
    import motion_keys_solve as solver
    rows, notes, body = list(args["poses"]), [], None
    for side in SIDES:
        key = side+"Hand"
        places = [(row["frame"], row.get(key, {})) for row in rows if key in row or "pose" in row]
        if (not any(_beside(h) for _, h in places) or _busy(args, side, windows=False)
                or places[0][1].get("space", "world") not in ("world", "pelvis")):
            continue
        if body is None:
            body = solver.Solver(dict(args, layers={}, style={}), None, frames, {})
            body.pelvis()
            body.joints()
            body.heading = solver.body(body.yaw)
            body.legs_before_chest()
            body.torso()
        limb, sign = body.arm(side), solver.SIDES[side]["sign"]
        leg = body.limb_leg(side, body.r, body.r[:, 0], body.p)
        busy = _busy(args, side)
        changed, turned, run = {}, {}, []
        for f, hand in [*places, (frames, {})]:
            if _beside(hand):
                run.append((f, hand))
                continue
            if not run:
                continue
            if not busy:
                changed.update(_rest(body, limb, leg, sign, run))
            # An initial brace, then both arms free, then a later contact.
            # A later grip still forbids changing any of the written points.
            before_contact = (hand.get("relax") and run[0][0] == 0 and
                              all(c["startFrame"] > f for c in body.holds if c["joint"] == side+"-hand") and
                              not any(h["joint"] == side+"-hand" for obj in args.get("objects", ()) for h in obj.get("held", ())))
            if not busy or before_contact:
                angles = [None if at in changed else _elbow(body, limb, side, at, h) for at, h in run]
                for j, (at, h) in enumerate(run):
                    angle = angles[j]
                    if angle == 0.:
                        angle = max(v or 0. for v in angles[max(0, j-1):j+2])
                        if body.chest[0][at, 1, 1] > .78:
                            angle = min(angle, 75.)
                    if angle:
                        turned[at] = dict(h, swivelDegrees=angle)
            run = []
        for i, row in enumerate(rows):
            f = row["frame"]
            if f in changed or f in turned:
                rows[i] = dict(row, **{key: changed.get(f) or turned[f]})
        if changed:
            notes.append(f"{side} hand at {'frame' if len(changed) == 1 else 'frames'} {', '.join(map(str, changed))} followed the shoulder")
        if turned:
            notes.append(f"{side} hand stayed in place with the elbow turned out at frames {', '.join(map(str, turned))}")
    if not notes:
        return args
    return dict(args, poses=rows, idleReport=f"Idle {' and '.join(notes)}. Use contacts to keep the point fixed.")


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
