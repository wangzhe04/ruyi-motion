"""Give a finished take a style, a life, loose parts, a face or the beat of a music, without touching what it stands on or holds.

The take keeps its feet, its seat and its hands on things: the body is bent and swung around them and the limbs are solved again.
"""
import json
import math

import motion_alive
import motion_carry
import motion_chains
import motion_face
import motion_speech
import motion_timeline

FPS = 30
MAX_FRAMES = 3600
HANDS = {"left-hand": 14, "right-hand": 42}
FEET = {"left-foot": 69, "right-foot": 74}
DESCRIPTION = ("Change how a finished take is performed, without planning it again: style (tired, heavy, proud, nervous, exaggerated), life in the holds, hits exactly on the beat, eyes, blinks and mouth, "
               "and loose parts such as hair, a cape or a tail. Feet, seats and hands on things stay where they are, result.kept says how exactly. Any human motion.npz: generated, authored, imported or followed from a video. "
               "A new motion_keyframe request takes the same fields by itself. CPU, seconds. Poll kimodo_status, then look at it with kimodo_review.")


def _properties():
    number = lambda low, high, **more: dict(type="integer", minimum=low, maximum=high, **more)  # noqa: E731
    alive = json.loads(json.dumps(motion_alive.ALIVE))
    alive["description"] = "Life added to what the take has: 0 none, .5 for a stiff take, 1 plain to see. Default 0. An object switches the parts one by one."
    speech = dict(motion_timeline.SPEECH, properties=dict(motion_timeline.SPEECH["properties"], mouth=motion_face.MOUTH))
    speech["description"] = "Words that this take is speaking, for the mouth, the blinks and the brows. Gestures belong to motion_keyframe."
    return dict(
        source=dict(type="string", minLength=1, maxLength=512, description="A motion.npz inside the studio, up to 3600 frames at 30 fps."),
        style=motion_alive.STYLE, alive=alive,
        accents=dict(type="array", minItems=1, maxItems=200, description="Hits of the take. Each one stops dead on its frame. With tempo they are also moved onto their beats. Left out with tempo, they are found.", items=dict(
            type="object", additionalProperties=False, required=["frame"], properties=dict(
                frame=number(1, MAX_FRAMES-1), strength=dict(type="number", minimum=0, maximum=1, description="Default .7."),
                beat=motion_timeline.PLACE["beat"] | dict(description="The beat it belongs on. Default the nearest one.")))),
        tempo=dict(motion_timeline.TEMPO, description="The beat of the music, as bpm or as the beats of motion_listen. The whole take, feet included, runs a little faster or slower between its hits, so that every hit falls on a beat."),
        chains=motion_chains.SCHEMA, face=motion_face.SCHEMA, speech=speech,
        keep=dict(type="array", minItems=1, maxItems=24, description="More hands that must stay where they are in the scene, as on a wall. Holds and contacts of the job that made the take are known.", items=dict(
            type="object", additionalProperties=False, required=["joint", "startFrame", "endFrame"], properties=dict(
                joint=dict(type="string", enum=list(HANDS)), startFrame=number(0, MAX_FRAMES-1), endFrame=number(1, MAX_FRAMES)))),
        groundMetres=dict(type="number", minimum=-1000, maximum=1000, description="Height of the floor. Default that of the job that made the source."),
        blender=dict(type="boolean", description="Default false. true adds full.blend and source.fbx."), unreal=dict(type="boolean", description="Default false. true adds the UE bundle."),
        rootMotion=dict(type="string", enum=["travel", "inPlace", "pelvis"], description="UE only."))


PROPERTIES = _properties()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def prepared(args):
    """The request with the words of a timings file written out. Whoever speaks has a face."""
    args = motion_speech.read(args)
    return dict(args, face=True) if "speech" in args and "face" not in args else args


def validate(args):
    _require(any(k in args for k in ("style", "alive", "accents", "tempo", "chains", "face", "speech")), "Say what to change: style, alive, accents, tempo, chains, face or speech.")
    motion_timeline.check(args)
    motion_face.validate(args)
    if "chains" in args:
        motion_chains.validate(args["chains"])
    frames = [row["frame"] for row in args.get("accents", ())]
    _require(all(b >= a+4 for a, b in zip(frames, frames[1:])), "accents must be in order and at least 4 frames apart.")
    _require("tempo" in args or not any("beat" in row for row in args.get("accents", ())), "accents with beat need tempo.")
    for i, row in enumerate(args.get("keep", ())):
        _require(row["startFrame"] < row["endFrame"], f"keep[{i}] ends before it starts.")


# ---------------------------------------------------------------- hits and beats: numpy from here on

def hits(xyz, names, *, least=.8):
    """Frames in which a take stops something fast, with how hard: what an eye takes for an accent."""
    import numpy as np
    parts = [names.index(n) for n in ("Hips", "Chest", "HeadEnd", "LeftHand", "RightHand", "LeftFoot", "RightFoot")]
    local = xyz[:, parts]
    speed = np.r_[np.zeros((1, len(parts))), np.linalg.norm(np.diff(local, axis=0), axis=2)*FPS]
    kernel = np.array([.25, .5, .25])
    speed = np.stack([np.convolve(np.pad(track, 1, mode="edge"), kernel, "valid") for track in speed.T], axis=1)
    weight = np.array([2.2, 1.8, 1.4, 1., 1., .8, .8])
    rows = []
    for k, track in enumerate(speed.T):
        for f in range(3, len(track)-3):
            top = track[max(0, f-8):f+1].max()
            # The first quiet frame after a fast stretch.
            if top > least/weight[k]**.5 and track[f] < .35*top <= track[f-1]:
                rows.append((top*weight[k], f+int(track[f:f+6].argmin())))
    found = []
    for size, f in sorted(rows, reverse=True):
        if all(abs(f-other) >= 6 for _, other in found):
            found.append((size, f))
    top = max((size for size, _ in found), default=1.)
    return [dict(frame=int(f), strength=round(float(min(1., .35+.65*size/top)), 2)) for size, f in sorted(found, key=lambda row: row[1])]


def onto_beats(rows, tempo, n):
    """[(frame now, frame wanted, strength, beat)] with every hit on a beat of its own, in order, and no part of the take pulled out of shape."""
    out = []
    for row in rows:
        now = motion_timeline.beat_at(tempo, row["frame"]/FPS)
        # A whole beat unless the hit is clearly between two.
        beat = row.get("beat", float(round(now)) if abs(now-round(now)) <= .3 else round(now*2)/2.)
        want = int(math.floor(motion_timeline.beat_seconds(tempo, beat)*FPS+.5))
        before = out[-1][:2] if out else (0, 0)
        if want <= before[1]+3:
            _require("beat" not in row, f"accents: beat {beat} is frame {want}, not after the hit before it at {before[1]}.")
            continue
        pace = (row["frame"]-before[0])/(want-before[1])
        # Farther than this a body looks sped up. A hit that lies in between keeps its place in the take.
        if not .72 <= pace <= 1.4 and "beat" not in row:
            continue
        _require(.5 <= pace <= 2., f"The hit at frame {row['frame']} is {row['frame']-want:+d} frames from beat {beat}: the take would run {pace:.1f} times as fast there. Choose a nearer beat.")
        out.append((row["frame"], want, row.get("strength", .7), beat))
    return out


def retimed(r, p, rows, n):
    """The take read at other times: straight between the hits, and standing still for a moment on every one of them."""
    import numpy as np
    from compose import mix
    old, new = np.array([0, *(a for a, *_ in rows), n-1], float), np.array([0, *(b for _, b, *_ in rows)], float)
    new = np.r_[new, max(new[-1]+2, n-1+(new[-1]-old[-2]))]
    count = int(new[-1])+1
    t = np.arange(count, dtype=float)
    poses = [dict(frame=int(new[0]))]+[dict(frame=b, accent=power) for _, b, power, *_ in rows]+[dict(frame=count-1)]
    s = np.interp(motion_timeline.clock(t, poses), new, old)
    i = np.minimum(np.floor(s+1e-9).astype(int), n-1)
    j, w = np.minimum(i+1, n-1), (s-i)[:, None]
    return mix(r[i], r[j], w[..., None]), p[i]+(p[j]-p[i])*w, s, poses


# ---------------------------------------------------------------- the body around its contacts

def _delta(before, after):
    """World rotation from one set of (yaw, pitch, roll) degrees to another."""
    from motion_keys_solve import body, inv
    return body(*after.T) @ inv(body(*before.T))


def restyle(r, p, sk, args, poses, touch):
    """The take with its life and style. touch are (joint, first, end, holder) of hands on the scene or on a thing that the other hand holds.

    Returns rotations, pelvis and how far each foot and hand is from where it was."""
    import numpy as np
    from motion_edit import solve_limb
    from motion_keys_solve import NECK, SIDES, SPINE, apply, attitude, body, chain, forward, inv, matrix, offsets_of, vector
    n = len(r)
    layer = dict(poses=poses, layers=dict(alive=args.get("alive", 0.)), ballistic=args.get("ballistic", ()), **({"style": args["style"]} if "style" in args else {}))
    life = motion_alive.Life(layer, n)
    if not life.on:
        return r, p, life, {}
    parents, rest = sk.joint_parents.tolist(), offsets_of(sk)

    def seen(rotations, root):
        turned, at = forward(rotations, root, sk, rest)
        return dict(posed_joints=at, global_rot_mats=turned)
    old = seen(r, p)
    xyz, world = old["posed_joints"], old["global_rot_mats"]
    out, place = r.copy(), p.copy()
    turned, _ = attitude(r[:, 0])
    turned[:, 0] = np.degrees(np.unwrap(np.radians(turned[:, 0])))
    goal, place = life.pelvis(turned, place)
    out[:, 0] = _delta(turned, goal) @ r[:, 0]

    def spread(weights, change):
        way = vector(change)
        for j, weight in weights.items():
            out[:, j] = matrix(way*weight) @ out[:, j]
    # yaw, pitch and roll of the chest against the pelvis are twist, lean and side.
    spine, _ = attitude(inv(world[:, 0]) @ world[:, 3])
    lean, side, twist = life.torso(spine[:, 1].copy(), spine[:, 2].copy(), spine[:, 0].copy())
    spread(SPINE, _delta(spine, np.stack((twist, lean-life.inhale, side), axis=1)))
    neck, _ = attitude(inv(world[:, 3]) @ world[:, 6])
    # A head that never moves was not animated by anybody. Then it looks around like that of a new take.
    acted = float(np.ptp(neck[:, [0, 2]], axis=0).max(initial=0.)) > 4.
    spread(NECK, _delta(neck, life.head(neck.copy(), acted, False)+np.stack((0*lean, .6*life.inhale, 0*lean), axis=1)))
    chest = chain(out[:, 0], place, out, (1, 2, 3), rest)
    moved = {}
    for name, spec in SIDES.items():
        joint, (clavicle, upper, lower, hand), sign = name+"-hand", spec["arm"], spec["sign"]
        up, ahead = np.radians(life.shoulders(name)).T*sign
        out[:, clavicle] = matrix(np.stack((0.*up, -ahead, up), axis=1)) @ out[:, clavicle]
        turn_top, top = chain(*chest, out, (clavicle, upper), rest)
        # An arm that hangs goes on hanging over a chest that bends. One that is up stays with the chest.
        hangs = np.clip(-(inv(world[:, 0]) @ (xyz[:, hand]-xyz[:, upper])[..., None])[:, 1, 0]/.5, 0., 1.)
        swing, wide = np.radians(life.hang(name, top, chest[0])-life.hang(name, xyz[:, upper], world[:, 3])+[0., life.look["out"]]).T*hangs
        turning = matrix(-swing[:, None]*life.left+(sign*wide)[:, None]*life.front)
        out[:, upper] = inv(turn_top @ inv(out[:, upper])) @ turning @ turn_top
        free = np.ones(n)
        for who, a, b, _ in touch:
            if who == joint:
                free = np.minimum(free, motion_alive.ease(np.maximum(a-life.t, life.t-b+1)/10.))
        now, at = chain(*chest, out, spec["arm"], rest)
        want, _ = life.hand(name, at, chest, free*.999, np.zeros(n))
        moved[joint] = want-at, free
    data = seen(out, place)
    for name, spec in SIDES.items():
        joint = name+"-hand"
        delta, free = moved[joint]
        xyz2, turned2 = data["posed_joints"], data["global_rot_mats"]
        hand = HANDS[joint]
        delta = delta.copy()
        goal_turn = turned2[:, hand].copy()
        for who, a, b, holder in touch:
            if who != joint:
                continue
            w = motion_alive.ease(1.-np.maximum(a-life.t, life.t-b+1)/10.)
            if holder:
                # The other hand carries the thing. This one keeps its place on it.
                other = HANDS[holder]
                change = turned2[:, other] @ inv(world[:, other])
                target, facing = xyz2[:, other]+apply(change, xyz[:, hand]-xyz[:, other]), change @ world[:, hand]
            else:
                target, facing = xyz[:, hand], world[:, hand]
            delta += (target-xyz2[:, hand]-delta)*w[:, None]
            goal_turn = matrix(vector(facing @ inv(goal_turn))*w[:, None]) @ goal_turn
        out[:, hand] = inv(turned2[:, parents[hand]]) @ goal_turn
        data = seen(out, place)
        solve_limb(out, data, sk, joint, delta)
        data = seen(out, place)
    for joint, foot in FEET.items():
        # Feet keep their place and direction in every frame, in the air as well: every step is the step it was.
        turned2 = data["global_rot_mats"]
        out[:, foot] = inv(turned2[:, parents[foot]]) @ world[:, foot]
        data = seen(out, place)
        solve_limb(out, data, sk, joint, xyz[:, foot]-data["posed_joints"][:, foot])
        data = seen(out, place)
    final, kept = data["posed_joints"], {}
    for joint, foot in FEET.items():
        kept[joint] = float(np.linalg.norm(final[:, foot]-xyz[:, foot], axis=1).max())
    for who, a, b, holder in touch:
        span = slice(a, min(b, n))
        if holder:
            other = HANDS[holder]
            rel = lambda x, g: np.einsum("nji,nj->ni", g[span, other], x[span, HANDS[who]]-x[span, other])  # noqa: E731
            off = rel(final, data["global_rot_mats"])-rel(xyz, world)
        else:
            off = final[span, HANDS[who]]-xyz[span, HANDS[who]]
        kept[who] = max(kept.get(who, 0.), float(np.linalg.norm(off, axis=1).max(initial=0.)))
    return out, place, life, kept


# ---------------------------------------------------------------- what the take stands on

def flights(labels, xyz, names, ground=0.):
    """(startFrame, endFrame) of real leaps: no foot is near the floor for a while."""
    import numpy as np
    feet = [names.index(n) for n in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")]
    low = (xyz[:, feet, 1]-[.02, .02, .071, .071]).min(axis=1)-ground
    off = (low > .045) & ~(np.asarray(labels) > .5).any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, off, False])).reshape(-1, 2)
    return [dict(startFrame=max(0, int(a)-1), endFrame=min(len(off)-1, int(b))) for a, b in edges if b-a >= 5]


def floor_of(name):
    """The height of the floor that the job of this take was made for, in metres."""
    import motion_origin
    origin = motion_origin.of(name)
    if origin is None:
        return 0.
    known = origin.performer if origin.performer else origin.args if isinstance(origin.args, dict) else {}
    height = known.get("groundMetres", 0.)
    return float(height) if type(height) in (int, float) and abs(height) <= 1000 else 0.


def history(name, n):
    """What the makers of this take know: the poses for seats, which hand is on what, the size of the body, and whether they would
    know of a hand on something. (poses, touch, size, known)"""
    import motion_origin
    origin = motion_origin.of(name)
    if origin is None:
        return [], [], 1., False
    try:
        objects, _, size = origin.things()
        hands = origin.hands()
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return [], [], origin.args.get("characterScale", 1.), False
    holds = [(hold["joint"], hold["startFrame"], hold["endFrame"], row["name"]) for row in objects for hold in row.get("held", ()) if hold["joint"] in HANDS]
    touch, poses = [], origin.args.get("poses", []) if origin.performer or origin.operation == "motion_keyframe" else []
    for row in hands:
        if row.get("body") or row["joint"] not in HANDS:
            continue
        a, b, other = row["startFrame"], min(row["endFrame"], n), next(h for h in HANDS if h != row["joint"])
        # A hand on a thing that the other one carries at that time goes with it.
        spaces = {p.get(row["joint"].split("-")[0]+"Hand", {}).get("space") for p in poses if a <= p["frame"] < b}
        held = next((h for h in holds if h[0] == other and h[1] < b and a < h[2] and h[3] in spaces), None)
        touch.append((row["joint"], a, b, other if held else None))
    return poses, touch, size, bool(touch) or origin.knows_hands()


# ---------------------------------------------------------------- the job

def perform(job, args, progress):
    """motion.npz with the same length unless tempo moved its hits, edit.json, and chains.json, face.json and objects.json where they apply."""
    import numpy as np
    import torch
    from compose import ROOT_DROPPED, derive, export, load_clip, promote, skeleton
    from engine import arrays, timed
    from kimodo.exports.motion_io import save_kimodo_npz
    from motion_keys import extras
    from motion_quality import evidence, motion_profile, pose_tracks
    progress("reading the take")
    native = {}
    r, p, clip = load_clip(dict(source=args["source"]), native=native)
    _require(r.shape[1] != 34, "This take is a G1 robot. A performance needs a human skeleton.")
    r, sk = promote(r), skeleton(77)
    args = dict(args, groundMetres=args.get("groundMetres", floor_of(args["source"])))
    n, names, ground = len(p), list(sk.bone_order_names), args["groundMetres"]
    poses, touch, size, known = history(args["source"], n)
    known = known or "keep" in args
    touch += [(row["joint"], row["startFrame"], min(row["endFrame"], n), None) for row in args.get("keep", ()) if row["startFrame"] < n]
    notes, when, moved = [], None, []
    tracks = pose_tracks(r, p, sk, FPS, ground)
    accents = args.get("accents") or (hits(tracks["posed_joints"], names) if "tempo" in args else [])
    outside = [("accents", row["frame"]) for row in args.get("accents", ()) if row["frame"] >= n-1]+[("keep", row["startFrame"]) for row in args.get("keep", ()) if row["startFrame"] >= n]
    if outside:
        notes.append(f"The take has the frames 0 to {n-1}. Left out: {', '.join(f'{what} at {frame}' for what, frame in outside[:6])}.")
    if "tempo" in args and not accents:
        notes.append("No hit was found in this take, so tempo moved nothing. Name the frames that belong on beats in accents.")
    accents = [row for row in accents if row["frame"] < n-1]
    beats = list(poses)
    if accents:
        progress("moving hits onto their frames")
        rows = onto_beats(accents, args["tempo"], n) if "tempo" in args else [(row["frame"], row["frame"], row.get("strength", .7), None) for row in accents]
        if "tempo" in args and len(rows) < len(accents):
            notes.append(f"{len(accents)-len(rows)} of {len(accents)} hits have no beat of their own near them and keep their place. Name their beat in accents to insist.")
        if rows:
            r, p, when, beats = retimed(r, p, rows, n)
            back = lambda f: int(round(float(np.interp(f, when, np.arange(len(when))))))  # noqa: E731
            touch = [(who, back(a), back(b-1)+1, holder) for who, a, b, holder in touch]
            moved = [dict(frame=b, was=a, strength=power, **({"beat": beat} if beat is not None else {})) for a, b, power, beat in rows]
            poses = [dict(row, frame=back(row["frame"])) for row in poses if row["frame"] < n]
            n = len(p)
            tracks = pose_tracks(r, p, sk, FPS, ground)
    progress("performing")
    leaps = flights(tracks["foot_contacts"], tracks["posed_joints"], names, ground)
    if sum(row["endFrame"]-row["startFrame"] for row in leaps) > .9*n:
        notes.append(f"The feet are above the floor at {ground:g} m in all of the take, so it counts as one leap: styles hardly move it and it has no foot contacts. Write groundMetres if it stands higher.")
    seat = [{k: row[k] for k in ("frame", "support") if k in row} for row in poses]
    low = tracks["posed_joints"][:, 0, 1]-ground
    if not seat and np.median(low) < .7:
        # Nobody wrote down that it sits. A pelvis this low rests on something.
        seat = [dict(frame=0, support=["pelvis"]), dict(frame=n-1, support=["pelvis"])]
    r2, p2, life, kept = restyle(r, p, sk, dict(args, ballistic=leaps), seat, touch)
    # Sizes and places of loose parts are metres of the scene, as in the job that made the take.
    args = dict(args, characterScale=size)
    # The face and the loose parts that the take has go along, unless this request makes them anew.
    old = motion_carry.faces([clip], [], n, notes, when) if args.get("face") is not False else None
    if motion_carry.has(args["source"]):
        r2 = motion_face.calm(r2, args if args.get("face") is not False else dict(face=True, speech=True))
    r2, face = motion_face.act(r2, p2, args, sk)
    face = motion_face.over(old, face, args)
    motion = derive(r2, p2, sk, ground, torch.float32)
    if when is None and np.array_equal(p2, p):
        motion.update({key: torch.from_numpy(track) for key, track in native.items()})
    elif native:
        notes.append(ROOT_DROPPED)
    with timed(progress, "exportMs"):
        save_kimodo_npz(str(job / "motion.npz"), motion)
    values = arrays(job / "motion.npz")
    if (worst := max(kept.values(), default=0.)) > .01:
        who = max(kept, key=kept.get)
        notes.append(f"The {who.replace('-', ' ')} is up to {worst:.2f} m from where it was, because the limb does not reach there any more. Use a weaker style, or keep less.")
    report = dict(skeleton=sk.name, joints=77, fps=FPS, frames=n, clips=[dict(clip, frames=n)], seams=[], inputs=[clip["input"]], rootMotion=args.get("rootMotion", "travel"),
                  unreal=args.get("unreal", False), metrics=evidence(values, sk, ground=ground), profile=motion_profile(values, sk, FPS),
                  kept={name: round(value, 4) for name, value in kept.items()}, handsKnown=known, warnings=notes)
    from motion_origin import loop_mode
    if mode := loop_mode(args["source"]):
        # Under a name of its own: with loop in its receipt a take is delivered as a closed cycle.
        from motion_quality import cycle_evidence
        report["loopCheck"] = cycle_evidence(values, sk, FPS, mode)
    if size != 1.:
        report["characterScale"] = size
    if moved:
        asked = dict(args, poses=[dict(frame=0), *(dict(frame=row["frame"], accent=row["strength"]) for row in moved), dict(frame=n-1)])
        found = motion_timeline.landed(pose_tracks(r2, p2, sk, FPS), sk, asked)
        report["accents"] = [dict(row, **{k: v for k, v in got.items() if k in ("part", "topMetresPerSecond", "stopsAfterFrames", "framesBesideBeat")}) for row, got in zip(moved, found)]
    hands = [dict(joint=who, startFrame=a, endFrame=min(b, n)) for who, a, b, _ in touch if a < min(b, n)]
    if hands:
        report["hands"] = hands
    report.update(extras(job, args, values, sk, face))
    if "chains" not in args:
        report.update(motion_carry.along(job, [clip], [], values, sk, notes, face=False))
    try:
        from compose_objects import carry
        if things := carry([clip], [], values, sk, notes, job, **({"when": when} if when is not None else {})):
            report["objects"] = things
        elif (job / "objects.json").is_file():
            report["solids"] = True
    except (OSError, ValueError, LookupError, TypeError) as error:
        notes.append(f"What the hands hold was left out: {error}")
    if not notes:
        report.pop("warnings")
    export(job, motion, sk, report, progress, unreal=args.get("unreal", False), blender=args.get("blender", False))
    return report

