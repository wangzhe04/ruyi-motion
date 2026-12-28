"""Type-aware craft notes on one reconstructed motion. Advisory only, never a gate or an approval.

Reads the same source-rate FK as the hard checks. Thresholds were tuned on generated clips in
the canonical human rig. They say where an animator should look, not what a body can do.
"""
import math

VERSION = "ruyi.motion.craft.v1"
TYPES = ("functional", "everyday", "burst", "locomotion", "loop", "interaction", "additive", "transition", "multi")
WHOLE_CLIP = ("loop", "additive", "multi")
EFFECTORS = ("left-hand", "right-hand", "left-foot", "right-foot")
GROUPS = ("pelvis", "torso", "head", "left-arm", "right-arm", "left-leg", "right-leg")
HUMANS = ("smplx22", "somaskel30", "somaskel77")
CLIPS = ("partner", "approved", "previous", "next")
_FRAMES = ("cueFrame", "keyFrame", "impactFrame", "referenceFrame")
MAX_NOTES, MAX_KEEP, MAX_LOOK = 4, 4, 8
# An option that its type would never read is a mistake in the request, not a preference.
OWNERS = dict(cueFrame=("functional", "burst"), keyFrame=("functional",), effector=("burst", "multi"),
              impactFrame=("burst", "interaction", "multi"), partner=("multi",), partnerAt=("multi",),
              previous=("transition",), next=("transition",),
              bases=("additive",), weights=("additive",), referenceFrame=("additive",))
_FILE = dict(type="string")
_FRAME = dict(type="integer", minimum=0, maximum=9599)
# Listed once, on motion_analyze. validate() holds every tool to all of it.
SCHEMA = dict(
    type="object", additionalProperties=False, required=["types"],
    description="Advisory animator review by motion type. Notes never change a gate or eligibility, and no notes is "
                "not an approval. A declared burst can raise the soft biomechanics score. Frames are absolute source frames for analysis, output frames for editing.",
    properties=dict(
        types=dict(type="array", minItems=1, uniqueItems=True, items=dict(type="string", enum=list(TYPES)),
                   description="All that apply, checks merge. burst: only a real strike, throw or kick. functional: only "
                               "an action that answers a cue or gives a signal. interaction: reads scene contacts."),
        cueFrame=dict(_FRAME, description="functional, burst: trigger. Default first."),
        keyFrame=dict(_FRAME, description="functional: pose that must read. Default detected."),
        impactFrame=dict(_FRAME, description="burst, interaction, multi: intended hit."),
        effector=dict(type="string", enum=list(EFFECTORS), description="Striking limb. Default detected."),
        partner=dict(_FILE, description="multi: second NPZ, same frame rate."),
        partnerAt=dict(type="object", additionalProperties=False, minProperties=1,
                       description="Partner in this clip's world: turn about +Y, then move.",
                       properties=dict(position=dict(type="array", minItems=3, maxItems=3,
                                                     items=dict(type="number", minimum=-10000, maximum=10000)),
                                       yawDegrees=dict(type="number", minimum=-360, maximum=360),
                                       startFrame=dict(type="integer", minimum=-9599, maximum=9599))),
        approved=dict(_FILE, description="Version a person approved. Lists what this one fixes, introduces and changes."),
        previous=dict(_FILE, description="transition: clip before."),
        next=dict(_FILE, description="transition: clip after."),
        bases=dict(type="array", minItems=1, maxItems=2, items=dict(
            type="object", additionalProperties=False, required=["source"],
            properties=dict(source=_FILE, frame=_FRAME)), description="additive: real base poses."),
        weights=dict(type="array", minItems=1, maxItems=3, items=dict(type="number", exclusiveMinimum=0, maximum=1),
                     description="additive: blend weights. Default [1]."),
        referenceFrame=dict(_FRAME, description="additive: pose subtracted. Default first.")))


def _brief(text, types):
    """The full schema costs 3 KB in every chat turn, so the other tools only name the types."""
    return dict(type="object", required=["types"], description=text, properties=dict(
        types=dict(type="array", items=dict(type="string", enum=list(types)))))


BRIEF = _brief("Advisory review by motion type. Options: see motion_analyze craft.", TYPES)
# A phase is a window of one clip. Loops, base poses and other characters belong to the whole clip.
PHASE = _brief("Also takes cueFrame, keyFrame, impactFrame and effector, see motion_analyze craft.",
               [t for t in TYPES if t not in WHOLE_CLIP])

EYES = {
    "functional": "Whether a first-time viewer understands it at game camera distance, and whether the hand shape "
                  "and prop say the same thing.",
    "everyday": "Motive, gaze, breath and character. Play it ten times in a row and note what becomes annoying.",
    "burst": "Whether the hit feels heavy at full speed, with the target, sound and camera in place.",
    "locomotion": "Weight and attitude of the walk on the real character, shoes and ground.",
    "loop": "Play at least five cycles on the target character (motion_compose, repeat 5 in the clip). Watch for the one move that gives it away.",
    "interaction": "Palm direction, finger wrap, prop surface and whether the object moves with the hand.",
    "additive": "Every real base state in the engine, with its own layer mask, weight curve and additive space.",
    "transition": "The actual blend in the engine, entered from several phases of the previous state.",
    "multi": "Who leads, eye lines and whether the reaction fits the force. Both real meshes.",
}


def _whole(value, low):
    return type(value) is int and low <= value <= 9599


def _numbers(values, least, most, bound):
    return (isinstance(values, list) and least <= len(values) <= most
            and all(type(v) in (int, float) and -bound <= v <= bound for v in values))


def validate(spec, *, phase=None):
    """Reject misspelled or unused options early, in words an agent can act on. A phase is (start, end)."""
    if not isinstance(spec, dict) or set(spec)-SCHEMA["properties"].keys():
        raise ValueError("Unknown craft option. Use types plus " + ", ".join(list(SCHEMA["properties"])[1:]))
    types = spec.get("types")
    if (not isinstance(types, list) or not 1 <= len(types) <= len(TYPES) or any(t not in TYPES for t in types)
            or len(set(types)) != len(types)):
        raise ValueError("craft.types needs distinct values from " + ", ".join(TYPES))
    for key, owners in OWNERS.items():
        if key in spec and not set(owners) & set(types):
            raise ValueError(f"craft.{key} is only read by type {' or '.join(owners)}. Add the type or drop it")
    for key in _FRAMES:
        if key in spec and not _whole(spec[key], 0):
            raise ValueError(f"craft.{key} must be an absolute frame from 0 to 9599")
    # The cue of a signal says nothing about the contact frame of a scene or a partner.
    answers = min(spec.get("keyFrame", 9600), spec.get("impactFrame", 9600) if "burst" in types else 9600)
    if answers < spec.get("cueFrame", 0):
        raise ValueError("craft.cueFrame must not be later than keyFrame, or than impactFrame of a burst")
    if "effector" in spec and spec["effector"] not in EFFECTORS:
        raise ValueError("craft.effector must be one of " + ", ".join(EFFECTORS))
    if ("partnerAt" in spec) > ("partner" in spec):
        raise ValueError("craft.partnerAt needs craft.partner")
    place = spec.get("partnerAt", dict(yawDegrees=0))
    if (not isinstance(place, dict) or not place or set(place)-{"position", "yawDegrees", "startFrame"}
            or not _numbers(place.get("position", [0, 0, 0]), 3, 3, 10000)
            or not _numbers([place.get("yawDegrees", 0)], 1, 1, 360) or not _whole(place.get("startFrame", 0), -9599)):
        raise ValueError("craft.partnerAt takes position [x,y,z] in metres, yawDegrees from -360 to 360 and a whole startFrame")
    if ("weights" in spec or "referenceFrame" in spec) and "bases" not in spec:
        raise ValueError("craft.weights and referenceFrame need craft.bases")
    bases = spec.get("bases", [dict(source="", frame=0)])
    if (not isinstance(bases, list) or not 1 <= len(bases) <= 2 or any(
            not isinstance(row, dict) or "source" not in row or set(row)-{"source", "frame"}
            or not _whole(row.get("frame", 0), 0) for row in bases)):
        raise ValueError("craft.bases needs 1 or 2 rows of source and an optional frame from 0 to 9599")
    weights = spec.get("weights", [1])
    if not _numbers(weights, 1, 3, 1) or min(weights) <= 0:
        raise ValueError("craft.weights needs 1 to 3 numbers above 0 and at most 1")
    for name in [spec[key] for key in CLIPS if key in spec]+[row["source"] for row in spec.get("bases", ())]:
        if not isinstance(name, str) or len(name) > 512 or not name.lower().endswith(".npz"):
            raise ValueError("craft clips must be NPZ masters, named by a relative path")
    if phase and any(not phase[0] <= spec[key] < phase[1] for key in _FRAMES if key in spec):
        raise ValueError("Phase craft frames must lie in the phase in absolute source frames")
    if phase and (set(types) & set(WHOLE_CLIP) or sources(spec)):
        raise ValueError("Per phase, craft cannot use loop, additive, multi or other clips. "
                         "Set those on the whole clip")


def sources(spec):
    """Extra clips to snapshot and bind, in a stable order. They are read, never edited."""
    if not isinstance(spec, dict):
        return []
    names = [spec[key] for key in CLIPS if key in spec]
    names.extend(row.get("source") for row in spec.get("bases", ()) if isinstance(row, dict))
    return list(dict.fromkeys(names))


# ---------------------------------------------------------------- tracks

# Segment shares of body mass and the distance of their centre from the first point,
# after de Leva's adult averages. Good to a few centimetres, not a subject-specific model.
_TRUNK = (("pelvis", "chest", .35, .275), ("chest", "neck", .5, .160), ("neck", "head", 1.3, .069))
_LIMB = (("Shoulder", "Elbow", .577, .027), ("Elbow", "Wrist", .457, .016), ("Wrist", "Tip", .4, .006),
         ("Hip", "Knee", .41, .142), ("Knee", "Ankle", .44, .043), ("Ankle", "Toe", .5, .014))
_KEYS = dict(head="head", chest="torso", leftElbow="left-arm", leftWrist="left-arm", rightElbow="right-arm",
             rightWrist="right-arm", leftKnee="left-leg", leftAnkle="left-leg", rightKnee="right-leg",
             rightAnkle="right-leg")
_GROUP_POINT = {"torso": "chest", "head": "head", "left-arm": "leftWrist", "right-arm": "rightWrist",
                "left-leg": "leftAnkle", "right-leg": "rightAnkle"}
_END = {"left-hand": "leftWrist", "right-hand": "rightWrist", "left-foot": "leftAnkle", "right-foot": "rightAnkle"}


def _norm(v):
    import numpy as np
    return np.linalg.norm(v, axis=-1)


def _spin(matrices):
    """Angle between neighbouring samples in degrees, stable near zero."""
    import numpy as np
    delta = matrices[:-1].swapaxes(-1, -2) @ matrices[1:]
    axis = delta[..., (2, 0, 1), (1, 2, 0)]-delta[..., (1, 2, 0), (2, 0, 1)]
    return np.degrees(np.arctan2(_norm(axis), np.trace(delta, axis1=-2, axis2=-1)-1.))


def _beat(b):
    """Frames in one thirtieth of a second. Limits on sudden change hold for that time, not for one source frame."""
    return max(1, round(b.fps/30.))


def _flow(points, b):
    """Velocity over one beat, so a 60 fps source reads like its 30 fps twin."""
    h = _beat(b)
    return (points[h:]-points[:-h])*(b.fps/h)


def _change(v, b):
    """Change of velocity from one beat to the next, in m/s."""
    h = _beat(b)
    return _norm(v[h:]-v[:-h])


def _runs(mask, least=1):
    import numpy as np
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, dtype=bool), False])).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in edges if b-a >= least]


def prepare(data, sk, fps, *, ground=None, offset=0):
    """Named points, body-relative tracks, centre of mass and floor clearance for a complete clip."""
    import numpy as np
    import motion_biomechanics as bio
    from motion_quality import contact_tracks
    from types import SimpleNamespace
    if sk.name not in HUMANS or data.get("posed_joints") is None:
        return None
    refs, names = bio._references(sk), sk.bone_order_names
    joint = dict(chest=refs["upperSpine"][0], neck=refs["upperSpine"][1],
                 head=names.index("head" if sk.name == "smplx22" else "Head"))
    for side in bio.SIDES:
        for point, bone, end in (("Shoulder", "UpperArm", 0), ("Elbow", "UpperArm", 1), ("Wrist", "Forearm", 1),
                                 ("Tip", "Wrist", 1), ("Hip", "Thigh", 0), ("Knee", "Thigh", 1),
                                 ("Ankle", "Shin", 1), ("Toe", "Ankle", 1)):
            joint[side+point] = refs[side+bone][end]
    xyz = data["posed_joints"].astype(float)
    x = {key: xyz[:, i] for key, i in joint.items() if i is not None}
    for side in bio.SIDES:
        x.setdefault(side+"Tip", x[side+"Wrist"]+.5*(x[side+"Wrist"]-x[side+"Elbow"]))
    x["pelvis"] = .5*(x["leftHip"]+x["rightHip"])
    side = x["leftHip"]-x["rightHip"]+x["leftShoulder"]-x["rightShoulder"]
    side[:, 1] = 0.
    good = _norm(side) > .05
    if not good.any():
        return None
    # Lying or somersaulting bodies have no reliable heading. Hold the nearest one.
    known, at = np.flatnonzero(good), np.arange(len(side))
    after = np.searchsorted(known, at).clip(max=len(known)-1)
    before = np.maximum(after-1, 0)
    nearest = np.where(at-known[before] <= known[after]-at, known[before], known[after])
    side = side[nearest]/_norm(side[nearest])[:, None]
    up = np.broadcast_to([0., 1., 0.], side.shape)
    frame = np.stack([side, up, np.cross(side, up)], axis=1)
    local = {key: np.einsum("tij,tj->ti", frame, x[key]-x["pelvis"]) for key in _KEYS}
    com = sum(m*(x[a]+c*(x[b]-x[a])) for a, b, c, m in _TRUNK)
    com = com+sum(m*(x[s+a]+c*(x[s+b]-x[s+a])) for s in bio.SIDES for a, b, c, m in _LIMB)
    parts = [0, *(refs[name][0] for name in bio.BONES), joint["head"]]
    labels = ["pelvis", "torso", "torso", "torso", "head"]+[
        s+("-arm" if limb in ("UpperArm", "Forearm", "Wrist") else "-leg") for s in bio.SIDES for limb in bio.LIMBS]+["head"]
    feet = np.stack([x[s+p][:, 1] for s in bio.SIDES for p in ("Ankle", "Toe")], axis=1)
    rest = sk.neutral_joints.numpy().astype(float)
    # On clean generated clips a planted toe joint sits 2 cm over the floor, the ankle by the rig above it.
    over = np.array([rest[joint[s+p], 1] for s in bio.SIDES for p in ("Ankle", "Toe")])
    over += .02-over.min()
    # One floor for both feet. Without a given plane the lowest foot names it, so a raised foot never counts as planted.
    floor = float((np.percentile(feet, 5, axis=0)-over).min() if ground is None else ground)
    clear = feet-floor-over
    def length(*chain):
        return sum(float(np.linalg.norm(rest[joint[a]]-rest[joint[b]])) for a, b in zip(chain, chain[1:]))
    leg = length("leftHip", "leftKnee", "leftAnkle")
    contact = contact_tracks(data, sk)[1]
    reach = {s+"Elbow": length(s+"Shoulder", s+"Elbow", s+"Wrist") for s in bio.SIDES}
    return SimpleNamespace(
        data=data, sk=sk, fps=fps, n=len(xyz), offset=offset, ground=ground, x=x, joint=joint, frame=frame,
        local=local, com=com, labels=labels, joints=parts, turn=_spin(data["local_rot_mats"][:, parts])*fps,
        contact=contact, clear=clear, leg=leg, reach=reach, floor=floor, airborne=clear.min(axis=1) > .04,
        yaw=np.degrees(np.unwrap(np.arctan2(side[:, 2], -side[:, 0]))))


def _bend(b, side, kind):
    """Flexion in degrees, zero when straight."""
    import motion_biomechanics as bio
    a, m, c = (b.x[side+name] for name in (("Shoulder", "Elbow", "Wrist") if kind == "Elbow" else ("Hip", "Knee",
        "Ankle")))
    return bio._direction(m-a, c-m)


def _speed(b, name):
    return _norm(_step(b.x[name], b.fps))


def _step(points, fps):
    import numpy as np
    return np.diff(points, axis=0)*fps


def _seated(b):
    """Hips far below standing height with bent knees: a seat, or a very deep squat."""
    hips = b.x["pelvis"][:, 1]-b.floor
    bent = .5*(_bend(b, "left", "Knee")+_bend(b, "right", "Knee"))
    return (hips < .72*b.leg) & (bent > 55.)


def _note(b, kind, span, value, unit, why, fix, *, parts=None, rank=1.):
    """Local [start, end) becomes absolute. Rank only orders notes inside one report."""
    row = dict(kind=kind, frames=[int(span[0])+b.offset, int(span[1])+b.offset],
               value=None if value is None else round(float(value), 3), unit=unit, why=why)
    if parts:
        row["parts"] = list(parts)
    row["try"] = fix
    row["_rank"] = float(rank)
    return row


def _mark(b, frame, why):
    return dict(frame=int(frame)+b.offset, why=why)


# ---------------------------------------------------------------- checks shared by every type

def _moves(speed, b, least=.05):
    """Contiguous travel of one point. Each run holds frame intervals."""
    peak = speed.max() if len(speed) else 0.
    if peak < .25:
        return []
    return _runs(speed > max(least, .08*peak), 5*_beat(b))


def _lockstep(b, lo, hi):
    """Timing spread of the joints in each burst of movement, in ms. Posed-to-posed blends score near zero."""
    import numpy as np
    turn = b.turn[lo:hi-1]
    activity = np.sqrt((turn**2).mean(axis=1))
    if not len(activity) or activity.max() < 15.:
        return []
    rows = []
    for a, c in _runs(activity > .08*activity.max(), 5*_beat(b)):
        path = np.cumsum(turn[a:c], axis=0)/b.fps
        used = path[-1] > 8.
        if used.sum() < 6:
            continue
        share = np.r_[np.zeros((1, used.sum())), path[:, used]/path[-1, used]]
        grid = np.arange(len(share))
        marks = np.array([[np.interp(level, curve, grid) for level in (.1, .25, .5, .75, .9)] for curve in share.T])
        rows.append((lo+a, lo+c+1, float(marks.std(axis=0).mean())*1000./b.fps, int(used.sum())))
    return rows


def _mirror(b, lo, hi):
    """Share of arm movement in which the right arm is the mirror image of the left."""
    import numpy as np
    gap, moved = 0., 0.
    for key in ("Elbow", "Wrist"):
        left, right = b.local["left"+key][lo:hi], b.local["right"+key][lo:hi]*[-1., 1., 1.]
        gap = np.maximum(gap, _norm(left-right))
        moved = np.maximum(moved, np.maximum(_norm(np.diff(left, axis=0)), _norm(np.diff(right, axis=0)))*b.fps)
    moving = moved > .08
    return moving, gap


def _pops(b, lo, hi):
    """One joint leaves and returns at once, or jumps far faster than just before and after."""
    import numpy as np
    r = b.data["local_rot_mats"][lo:hi, b.joints]
    # A heel strike reverses knee and ankle by up to 9 degrees at 30 fps on clean generated runs.
    limit = np.where([part.endswith("-leg") for part in b.labels], 12., 6.)
    between = lambda s: _spin(np.stack([r[:-s], r[s:]]))[0]
    rows = []
    # Single samples, then one beat: above 30 fps a flick of the same length covers several samples.
    for s in sorted({1, _beat(b)}):
        turn, across = between(s), between(2*s)
        small = np.minimum(turn[:-s], turn[s:])
        near, mid = np.maximum(turn[:-2*s], turn[2*s:]), turn[s:-s]
        rows += [(int(lo+t), int(lo+t+2*s+1), float(small[t, j]), b.labels[j], "single_frame_pop", j)
                 for t, j in np.argwhere((small > limit) & (across < .5*small))]
        rows += [(int(lo+t+s), int(lo+t+2*s+1), float(mid[t, j]), b.labels[j], "pose_jump", j)
                 for t, j in np.argwhere((mid > 12.) & (mid > 4.*near+1.))]
    if _beat(b) > 1:
        # Both readings see the same event. The stronger one stays.
        rows, found = [], sorted(rows, key=lambda row: -row[2])
        for row in found:
            if not any(row[5] == other[5] and row[0] < other[1] and row[1] > other[0] for other in rows):
                rows.append(row)
    return [row[:5] for row in rows]


def _general(b, lo, hi, types, strike, scene=()):
    import numpy as np
    notes, look, h = [], [], _beat(b)
    inside = lambda a, c: strike is not None and a < strike["stop"]+2 and c > strike["start"]
    turn = b.turn[lo:hi-1]
    points = np.stack([b.x[key][lo:hi] for key in ("pelvis", *_KEYS)], axis=1)
    speed = _norm(np.diff(points, axis=0))*b.fps
    still = (turn.max(axis=1) < .5) & (speed.max(axis=1) < .002)
    if still.all():
        notes.append(_note(b, "no_motion", (lo, hi), 0., "m/s", "Nothing moves in this range.",
                           "Check that the right clip and frame range were delivered.", rank=9))
    else:
        for a, c in _runs(still, max(4, math.ceil(.33*b.fps))):
            notes.append(_note(b, "dead_hold", (lo+a, lo+c+1), (c-a)/b.fps, "s",
                               "Every joint is exactly still. It reads as a paused playback.",
                               "If the stop is meant, carry it with a small settle, breath and weight. "
                               "Keep the stop itself sharp.", rank=5))
    rows = _lockstep(b, lo, hi)
    spread = min((row[2] for row in rows), default=None)
    for a, c, value, count in rows:
        if value < 11.7:
            notes.append(_note(b, "moves_in_lockstep", (a, c), value, "ms",
                               f"{count} joints start, peak and arrive together. It reads as one pose morphing "
                               "into the next.", "Let the cause lead: weight or hips, then chest, then arms, then "
                               "hands. Offset arrivals by structure, not one equal delay for all.", rank=7))
    for name, part in (("leftWrist", "left-arm"), ("rightWrist", "right-arm"), ("leftAnkle", "left-leg"),
                       ("rightAnkle", "right-leg")):
        hand = name.endswith("Wrist")
        path = b.local[name][lo:hi] if hand else b.x[name][lo:hi]
        pace = _norm(np.diff(path, axis=0))*b.fps
        for a, c in _moves(pace, b):
            segment, peak = pace[a:c], pace[a:c].max()
            chord = path[c]-path[a]
            length = float(_norm(chord))
            if length < .12 or not hand and np.ptp(path[a:c+1, 1]) < .03:
                continue
            flat = float((segment >= .75*peak).mean())
            edge = float((segment[0]+segment[-1])/(2.*peak))
            # A move cut by the clip edge has no start or end to judge.
            if flat >= .8 and edge >= .6 and a > 0 and c < len(pace) and c-a >= .25*b.fps:
                notes.append(_note(b, "constant_speed_move", (lo+a, lo+c+1), flat, "share",
                                   f"{name} keeps nearly one speed and starts and ends without accelerating.",
                                   "Accelerate into the move and give the last part to aiming or arriving. "
                                   "Keep the contact frame.", parts=[part], rank=6))
            bow = path[a:c+1]-path[a]
            bow = _norm(bow-np.outer(bow @ chord/length**2, chord)).max()/length
            if bow < .012 and not inside(lo+a, lo+c+1):
                notes.append(_note(b, "ruler_straight_path", (lo+a, lo+c+1), bow, "share of distance",
                                   f"{name} travels {length:.2f} m on a straight line. Joints carry a hand on an arc.",
                                   "Add one in-between off the line, or move the shoulder and torso with it.",
                                   parts=[part], rank=4))
    moving, gap = _mirror(b, lo, hi)
    if moving.sum() >= 6*h:
        share = float((gap[1:][moving] < .025).mean())
        if share >= .85:
            f = np.flatnonzero(moving)
            notes.append(_note(b, "mirrored_arms", (lo+f[0], lo+f[-1]+2), share, "share of movement",
                               "Both arms do the same thing at the same time.",
                               "Unless the action is truly two-handed, lead with one side and vary height and elbow.",
                               parts=["left-arm", "right-arm"], rank=5))
    pops = sorted(_pops(b, lo, hi), key=lambda row: -row[2])
    burst_parts = {row[3] for row in pops if inside(row[0], row[1])}
    for a, c, value, part, kind in pops[:6]:
        # A real hit shows in several parts. One lonely part inside it is still a data error.
        if kind == "pose_jump" and inside(a, c) and len(burst_parts) > 2:
            continue
        notes.append(_note(b, kind, (a, c), value, "degrees",
                           "One joint flicks out and back within a single frame." if kind == "single_frame_pop" else
                           "One joint turns far faster than on the frames around it.",
                           "Look for a stray key, an IK flip or a bad seam. Repair this joint and these frames only.",
                           parts=[part], rank=8))
    for side in ("left", "right"):
        for kind, limb in (("Elbow", "-arm"), ("Knee", "-leg")):
            bend = _bend(b, side, kind)[lo:hi]
            drop = bend[:-h]-bend[h:]
            hit = (bend[h:] < 2.5) & (drop > 15.) & (bend[h:] < np.r_[bend[h+1:], 180.]+1e-9)
            for t in np.flatnonzero(hit)[:2]:
                if not inside(lo+t, lo+t+h+1):
                    notes.append(_note(b, "limb_snap", (lo+t, lo+t+h+1), drop[t]*b.fps/h, "degrees per second",
                                       f"{side} {kind.lower()} hits full extension at speed. A real joint slows first.",
                                       "Keep a few degrees of bend: bring the target closer or lower the pelvis.",
                                       parts=[side+limb], rank=6))
    for kind, row, why, fix in _bodily(b, lo, hi):
        if kind == "stop_and_go" and strike is not None:
            continue                                   # A guard, a wind-up and a hit stop on purpose.
        side = row.get("side")
        parts = [side+("-leg" if kind == "ankle_wrung" else "-arm")] if side else ["left-leg", "right-leg"] if kind == "legs_through" else None
        value, unit = ((row["degrees"], "degrees") if side else (row["metres"], "m") if kind == "legs_through" else (len(row["spans"]), "stops"))
        first = -b.offset if kind == "stop_and_go" else lo     # The sentence about stops already counts whole frames.
        notes.append(_note(b, kind, (first+row["startFrame"], first+row["endFrame"]), value, unit, why, fix, parts=parts,
                           rank=dict(stop_and_go=5, legs_through=8).get(kind, 7)))
        if kind != "stop_and_go":
            look.append(_mark(b, lo+row["peakFrame"], why))
    facts = dict(seconds=round((hi-lo-1)/b.fps, 3), timingSpreadMilliseconds=None if spread is None else round(spread, 1),
                 groundInferred=b.ground is None, groundMetres=b.floor)
    if b.sk.name == "smplx22":
        facts["unavailableChecks"] = "Wrist and ankle twist, leg crossing and stops need a SOMA rig."
    elif _missing_rotations(b):
        facts["unavailableChecks"] = "Leg crossing needs global rotations."
    elif (hi-lo-1)*30/b.fps < 59-1e-6:
        facts["unavailableChecks"] = "Stop-and-go needs about two seconds of motion."
    facts.update(_fingers(b, lo, hi, notes))
    _balance(b, lo, hi, types, scene, facts, notes, look)
    return facts, notes, look


def _missing_rotations(b):
    import motion_rules
    return motion_rules.rule() >= 6 and b.data.get("global_rot_mats") is None


def _bodily(b, lo, hi):
    """Joints turned farther than people can, legs in each other and a body that keeps stopping. Same numbers as the key pose report."""
    import motion_readback as read
    if b.sk.name == "smplx22":
        return []
    part = {key: b.data[key][lo:hi] for key in ("local_rot_mats", "posed_joints")}
    crossed = []
    if not _missing_rotations(b):
        part["global_rot_mats"] = b.data["global_rot_mats"][lo:hi]
        crossed = read.crossed(part, b.sk, fps=b.fps)
    spans = read.stops(part, b.sk, fps=b.fps)
    return [*read.wringing(read.wrung(part, b.sk, fps=b.fps), advisory=True), *read.crossing(crossed),
            *read.resting([(a+lo+b.offset, c+lo+b.offset) for a, c in spans], fps=b.fps)]


def _fingers(b, lo, hi, notes):
    """Only SOMA 77 carries finger joints. Generated clips usually hold one constant hand pose."""
    import numpy as np
    if b.sk.name != "somaskel77":
        return dict(fingers="not_in_rig")
    names = b.sk.bone_order_names
    chains = {s: [names.index(f"{s}Hand{f}{i}") for f in ("Index", "Middle", "Ring", "Pinky") for i in (2, 3, 4)]
              for s in ("Left", "Right")}
    r = b.data["local_rot_mats"][lo:hi]
    flat = []
    for side, ids in chains.items():
        fold = np.degrees(np.arccos(np.clip((np.trace(r[:, ids], axis1=-2, axis2=-1)-1.)/2., -1., 1.)))
        if fold.mean(axis=1).max() < 3.:
            flat.append(side.lower()+"-arm")
    if flat:
        notes.append(_note(b, "flat_hands", (lo, hi), 0., "degrees",
                           "The fingers are straight boards for the whole clip.",
                           "Use a relaxed hand, curling more toward the little finger, then pose the action.",
                           parts=flat, rank=3))
    moves = _spin(r[:, chains["Left"]+chains["Right"]]).max() > .2 if hi-lo > 1 else False
    return dict(fingers="animated" if moves else "constant_pose")


# ---------------------------------------------------------------- weight and flight

def _outside(b, points, lo, hi):
    """Signed distance of a floor point to the support outline of the feet. Positive is outside."""
    import numpy as np
    angle = np.arange(0., 360., 7.5)*math.pi/180.
    rays = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    reach = np.full((hi-lo, len(rays)), -np.inf)
    for i, side in enumerate(("left", "right")):
        down = b.clear[lo:hi, 2*i:2*i+2].min(axis=1) < .03
        if b.contact is not None:
            down |= b.contact[lo:hi, 2*i:2*i+2].any(axis=1)
        ankle, toe = (b.x[side+p][lo:hi][:, [0, 2]] for p in ("Ankle", "Toe"))
        along = toe-ankle
        along = along/np.maximum(_norm(along), 1e-6)[:, None]
        across = along[:, ::-1]*[-1., 1.]
        # The rig has joints only. Add a plain shoe outline: 5 cm heel, 7 cm toe, 9 cm wide.
        for end in (ankle-.05*along, toe+.07*along):
            for half in (-.045, .045):
                reach = np.where(down[:, None], np.maximum(reach, (end+half*across) @ rays.T), reach)
    with np.errstate(invalid="ignore"):
        value = (points[:, [0, 2]] @ rays.T-reach).max(axis=1)
    return np.where(np.isfinite(value), value, np.nan)


def _contact_track(b, joint):
    from motion_quality import target_points, uses_palm
    if uses_palm(b.sk, joint) and b.data.get("global_rot_mats") is None:
        return None
    return target_points(b.data, b.sk, joint)


def _carried(b, scene):
    """Frames with another support: something to lean on, and something that can hold the whole body up."""
    import numpy as np
    low = np.stack([b.x[s+p][:, 1] for s in ("left", "right") for p in ("Knee", "Elbow", "Wrist")]+[b.x["head"][:, 1]])
    down = (low.min(axis=0) < b.floor+.12) | (b.x["pelvis"][:, 1] < b.floor+.25)
    lean, hold = down.copy(), down.copy()
    from motion_scene import _constraint, _signals
    for index, row in enumerate(scene):
        if row.get("mode") == "contact":
            span = slice(max(0, row.get("startFrame", 0)-b.offset), max(0, row.get("endFrame", 9600)-b.offset))
            if span.start >= min(span.stop, b.n):
                continue
            rule = _constraint(row, index, b.offset, b.offset+b.n)
            track = _contact_track(b, row["joint"])
            if track is None:
                continue
            touch = _signals(track[span], rule)[0] <= rule["toleranceMetres"]
            lean[span] |= touch
            # A hand on a door handle steadies a body. Only a seat, a foothold or an overhead grip carries it.
            side, part = row["joint"].split("-") if "-" in row["joint"] else ("", "")
            if part == "hand":
                touch &= b.x[side+"Wrist"][span, 1] > b.x[side+"Shoulder"][span, 1]
            hold[span] |= touch
    return lean, hold


def _gravity(b, y):
    """Fall of the centre of mass against free fall: 1 is a real flight, 0 hangs in the air."""
    import numpy as np
    return float(-2.*np.polyfit(np.arange(len(y))/b.fps, y, 2)[0]/9.81) if len(y) >= 4 else None


def _balance(b, lo, hi, types, scene, facts, notes, look):
    import numpy as np
    com = b.com[lo:hi]
    n = len(com)
    if n < 4 or "additive" in types:
        return
    v = np.gradient(com, axis=0)*b.fps
    seated = _seated(b)[lo:hi]
    lean, hold = (mask[lo:hi] for mask in _carried(b, scene))
    air = b.airborne[lo:hi] & ~hold
    margin = _outside(b, com, lo, hi)
    slow = _norm(v[:, [0, 2]]) < .08
    least = max(3, math.ceil(.2*b.fps))
    off = [(a, c) for a, c in _runs(slow & (margin > .05) & ~air & ~lean, least)]
    facts["massOutsideFeetMetres"] = None
    for a, c in off:
        worst = a+int(np.nanargmax(margin[a:c]))
        facts["massOutsideFeetMetres"] = max(facts["massOutsideFeetMetres"] or 0., round(float(margin[worst]), 3))
        if seated[a:c].mean() > .5:
            # Correct with a chair, impossible without one. The clip cannot tell.
            facts["leansOnSomething"] = [lo+a+b.offset, lo+c+b.offset]
            continue
        notes.append(_note(b, "static_imbalance", (lo+a, lo+c), margin[worst], "m",
                           "Nearly still with the centre of mass outside the feet.",
                           "Bring the hips over the feet or widen the stance. If a hand, wall or seat carries the "
                           "weight, say so with a scene contact.", parts=["pelvis"], rank=6))
        look.append(_mark(b, lo+worst, "weight outside the feet"))
    _recovery(b, lo, com, v, air | lean, seated, least, notes)
    for a, c in _runs(air, 3*_beat(b)):
        if seated[a:c].any():
            continue
        ratio = _gravity(b, com[a:c, 1])
        whole = 0 < a and c < n
        # A jump cut by the clip edge cannot be judged. Hanging over a floor that the request gave can.
        if (whole or b.ground is not None) and ratio is not None and ratio < .12 and c-a >= max(5, round(.3*b.fps)):
            # Three times too long for its height. Retiming cannot help, the body never jumped.
            notes.append(_note(b, "hovers", (lo+a, lo+c), b.clear[lo+a:lo+c].min(axis=1).max(), "m",
                               "Both feet hang off the floor and the body does not fall.",
                               "Lower the hips onto the feet or plant the feet again. If a seat, step or overhead grip carries "
                               "the body, add its scene contact.", parts=["pelvis", "left-leg", "right-leg"], rank=9))
            look.append(_mark(b, lo+(a+c)//2, "nothing holds the body up"))
        elif whole:
            _flight(b, lo, a, c, com, v, ratio, facts, notes, look)


def _recovery(b, lo, com, v, air, seated, least, notes):
    """Momentum carried past the feet must be caught by a step, a hand or a fall."""
    import numpy as np
    height = np.maximum(com[:, 1]-b.floor, .3)
    reach = com+v*np.sqrt(height/9.81)[:, None]
    margin = _outside(b, reach, lo, lo+len(com))
    feet = np.concatenate([b.x[s+"Ankle"][lo:lo+len(com)][:, [0, 2]] for s in ("left", "right")], axis=1)
    for a, c in _runs((margin > .12) & ~air & ~seated, least):
        if a == 0 or c >= len(com)-1:
            continue
        if _norm((feet[c]-feet[a]).reshape(2, 2)).max() < .05:
            worst = a+int(np.nanargmax(margin[a:c]))
            notes.append(_note(b, "no_catch_step", (lo+a, lo+c), margin[worst], "m",
                               "Momentum carries the body past its feet, then it comes back with no step or hand.",
                               "Slow the approach, add a catch step, or let the torso and arms visibly counter.",
                               parts=["pelvis"], rank=5))


def _flight(b, lo, a, c, com, v, ratio, facts, notes, look):
    """Only whole flights between two supports. Gravity is fitted to the centre of mass."""
    rise = float(com[a:c, 1].max()-com[a-1, 1])
    apex = a+int(com[a:c, 1].argmax())
    row = dict(takeoffFrame=lo+a+b.offset, landingFrame=lo+c+b.offset,
               gravityRatio=None if ratio is None else round(ratio, 2),
               riseMetres=round(rise, 3))
    facts.setdefault("flights", [])
    if len(facts["flights"]) < 3:
        facts["flights"].append(row)
    if rise > .08:
        look.extend([_mark(b, lo+a, "take-off"), _mark(b, lo+apex, "top of the jump"), _mark(b, lo+c, "landing")])
    # The flight phase of a run rises two or three centimetres. Too little to fit gravity at 30 fps.
    if ratio is not None and c-a >= 5*_beat(b) and rise > .06 and not .6 <= ratio <= 1.6:
        seconds = (c-a)/b.fps
        fit = seconds*math.sqrt(max(ratio, .05))
        notes.append(_note(b, "floaty_flight" if ratio < .6 else "snapped_flight", (lo+a, lo+c), ratio, "x gravity",
                           "The body falls slower than gravity allows." if ratio < .6 else
                           "The body is pulled down harder than gravity.",
                           f"Keep the height and retime the flight from {seconds:.2f} s to about {fit:.2f} s. "
                           "Leave push-off and landing poses alone.", rank=8))
    down = -float(v[c-1, 1])
    after = com[c:c+max(3, round(.5*b.fps)), 1]
    if down > .8 and len(after) >= 4:
        sink = float(com[c, 1]-after.min())
        row["landingSinkMetres"] = round(sink, 3)
        if sink < .02:
            notes.append(_note(b, "stiff_landing", (lo+c, lo+c+len(after)), sink, "m",
                               f"Lands at {down:.1f} m/s but the body sinks less than 2 cm.",
                               "Let ankles, knees and hips keep folding for 0.1 to 0.3 s after touchdown.",
                               parts=["pelvis", "left-leg", "right-leg"], rank=7))
    before = com[max(0, a-round(.8*b.fps)):a, 1]
    if rise > .12 and len(before) >= 5:
        dip = float(before[0]-before.min())
        row["crouchMetres"] = round(dip, 3)
        if dip < .03 and _norm(v[max(0, a-5*_beat(b)):a][:, [0, 2]]).mean() < 1.:
            notes.append(_note(b, "jump_without_push", (lo+a-len(before), lo+a), dip, "m",
                               "Leaves the ground without gathering first.",
                               "Add a crouch and a faster push before take-off.", parts=["left-leg", "right-leg"],
                               rank=7))


# ---------------------------------------------------------------- burst

def _strike(b, lo, hi, spec):
    """The hit near impactFrame. A wrong impactFrame must not hide a clear hit elsewhere in the range."""
    near = _accent(b, lo, hi, spec)
    if "impactFrame" not in spec or near and near["clear"]:
        return near
    other = _accent(b, lo, hi, {k: v for k, v in spec.items() if k != "impactFrame"})
    return other if other and other["clear"] or near is None else near


def _accent(b, lo, hi, spec):
    """Locate the accent: the named effector, or the one with the sharpest body-relative peak."""
    import numpy as np
    h = _beat(b)
    window = slice(lo, hi-h)
    if "impactFrame" in spec:
        hit = spec["impactFrame"]-b.offset
        window = slice(max(lo, hit-round(.35*b.fps)), min(hi-h, hit+max(2, round(.12*b.fps))))
    if window.stop-window.start < 3:
        return None
    def peak(name):
        return float(_norm(_flow(b.x[name]-b.x["pelvis"], b))[window].max())
    effector = spec.get("effector")
    if effector is None:
        best = {key: peak(point) for key, point in _END.items()}
        hand = max(EFFECTORS[:2], key=best.get)
        foot = max(EFFECTORS[2:], key=best.get)
        effector = foot if best[foot] > 1.5*best[hand] and "locomotion" not in spec["types"] else hand
    v = _flow(b.x[_END[effector]]-b.x["pelvis"], b)
    s = _norm(v)
    k = window.start+int(s[window].argmax())
    if s[k] < .5:
        return None
    way = v[max(lo, k-h):min(hi-h, k+h+1)].mean(axis=0)
    way = way/max(_norm(way), 1e-9)
    along = v @ way
    # The strike begins after the last lull: almost still, or a clear dip between wind-up and hit.
    start = next((t for t in range(k-1, lo-1, -1) if s[t] <= .15*s[k] or t > lo and s[t] < .5*s[k] and s[t-1] > s[t]),
                 lo)
    # A rebound can cross zero between two samples, so reversed travel also counts as stopped.
    stop = next((t for t in range(k+1, hi-h) if s[t] <= .3*s[k] or along[t] <= .1*along[k]), None)
    left = next((t+1 for t in range(k, lo-1, -1) if s[t] < .5*s[k]), lo)
    right = next((t for t in range(k, hi-h) if s[t] < .5*s[k]), hi-1)
    stopped, stop = stop is not None, hi-1 if stop is None else stop
    others = np.r_[s[lo:max(lo, start-2)], s[min(hi-1, stop+2):hi-1]]
    ratio = float(s[k])/max(.2, float(np.percentile(others, 90))) if len(others) > 4 else None
    return dict(effector=effector, way=way, speed=s, along=along, peak=k, start=start, stop=stop, stopped=stopped,
                width=right-left, ratio=ratio, clear=bool(s[k] >= 2. and (ratio is None or ratio >= 1.3)))


def _chain(b, strike):
    """Peak times of segment rotation from the hips outward, with sub-frame interpolation."""
    import numpy as np
    side, hand = strike["effector"].split("-")
    bones = (("pelvis", 0), ("chest", b.joint["chest"]))
    if hand == "hand":
        bones += tuple((name, b.joint[side+point]) for name, point in (
            ("upper arm", "Shoulder"), ("forearm", "Elbow"), ("hand", "Wrist")))
    else:
        bones = bones[:1]+tuple((name, b.joint[side+point]) for name, point in (
            ("thigh", "Hip"), ("shin", "Knee"), ("foot", "Ankle")))
    spin = _spin(b.data["global_rot_mats"][:, [j for _, j in bones]])*b.fps
    a, c = max(0, strike["start"]-round(.1*b.fps)), min(len(spin), strike["peak"]+round(.14*b.fps)+1)
    rows = []
    for i, (name, _) in enumerate(bones):
        w = spin[a:c, i]
        k = int(w.argmax())
        shift = 0.
        if 0 < k < len(w)-1 and (bow := w[k-1]-2.*w[k]+w[k+1]) < 0:
            shift = float(np.clip(.5*(w[k-1]-w[k+1])/bow, -.5, .5))
        rows.append((name, a+k+shift, float(w[k])))
    return rows


# Notes that need a hit to exist. Without one they are skipped, which is not the same as fixed.
_HIT_NOTES = {"no_wind_up", "force_all_at_once", "force_out_of_order", "peak_misses_impact", "no_snap",
              "force_bleeds_off", "freezes_on_the_hit", "no_release"}


def _burst(b, lo, hi, spec, strike):
    import numpy as np
    facts = {} if strike is None else dict(
        effector=strike["effector"], peakFrame=strike["peak"]+b.offset,
        peakSpeedMetresPerSecond=round(float(strike["speed"][strike["peak"]]), 2),
        accentRatio=None if strike["ratio"] is None else round(strike["ratio"], 2))
    if strike is None or not strike["clear"]:
        # Judging the wind-up or release of a strike that is not there only adds noise.
        k, part = (lo, None) if strike is None else (strike["peak"], strike["effector"])
        return dict(facts=facts, look=[] if part is None else [_mark(b, k, "fastest frame, but no clear strike")], keep=[],
                    notes=[_note(b, "no_accent", (lo, hi) if part is None else (strike["start"], strike["stop"]+1),
                                 facts.get("peakSpeedMetresPerSecond"), "m/s",
                                 "Declared as burst, but no hand or foot makes a hit that stands out. Speeds are seen from the "
                                 "pelvis, so a hit by the whole body shows little. The other strike checks were skipped.",
                                 "Drop burst if this is not a strike, throw or kick. If it is, hold back before the hit and "
                                 "compress the hit itself. Check effector and impactFrame too.",
                                 parts=None if part is None else [part.replace("hand", "arm").replace("foot", "leg")],
                                 rank=8)])
    k, a, c = strike["peak"], strike["start"], strike["stop"]
    part = strike["effector"].replace("hand", "arm").replace("foot", "leg")
    notes, look, keep = [], [], []
    # Wider than a hit would be a way to hide noise from the style score.
    early = max(lo, min(max(a, k-round(.35*b.fps)), k-round(.2*b.fps)))
    facts.update(strikeFrames=[a+b.offset, c+1+b.offset], halfWidthFrames=int(strike["width"]),
                 styleScoreSkips=[early+b.offset, min(hi-1, c+2, k+round(.25*b.fps))+1+b.offset])
    # Wind-up: the hand draws back against the body, the chest turns away or the weight drops.
    name = _END[strike["effector"]]
    for seconds in (.9, 1.8):                                 # A slow take loads just as much, only longer before.
        w0 = max(lo, a-round(seconds*b.fps))
        q = (b.x[name]-b.x["pelvis"])[w0:k+1] @ strike["way"]
        low = int(q.argmin())
        back = float(q[:low+1].max()-q[low])
        chest = b.yaw[w0:k+2]
        swing = chest[-1]-chest[low] if low < len(chest) else 0.
        coil = float(max(0., (np.sign(swing)*(chest[:low+1]-chest[low])).max())) if abs(swing) > 4. else 0.
        dip = float(b.com[w0, 1]-b.com[w0:k+1, 1].min())
        if not (back < .05 and coil < 8. and dip < .05):
            break
    lead = low-int(q[:low+1].argmax())
    facts.update(windUp=dict(drawBackMetres=round(back, 3), chestCoilDegrees=round(coil, 1),
                             weightDropMetres=round(dip, 3),
                             frames=lead))
    if back < .05 and coil < 8. and dip < .05:
        notes.append(_note(b, "no_wind_up", (w0, a+1), back, "m", "Nothing loads before the strike: no draw back, "
                           "chest coil or weight drop.",
                           "Add a short move against the strike, hips first. A fast game "
                           "attack can do it in 3 to 6 frames.", parts=[part, "torso"], rank=7))
    look.append(_mark(b, w0+low, "end of the wind-up"))
    look.append(_mark(b, k, "fastest frame of the strike"))
    rows = _chain(b, strike)
    times = [t for _, t, _ in rows]
    facts["chain"] = [dict(part=name, lagFrames=round(t-times[0], 1), degreesPerSecond=round(w)) for name, t,
                      w in rows]
    spread = max(times)-min(times)
    late = [(rows[i][0], rows[i+1][0], times[i]-times[i+1]) for i in range(len(rows)-1) if times[i]-times[i+1] > b.fps/15.]
    if spread <= .04*b.fps:
        notes.append(_note(b, "force_all_at_once", (a, k+2), spread, "frames",
                           "Hips, chest and arm peak on the same frame. The force does not travel.",
                           "Start the hips 2 to 4 frames earlier and let each next part catch up. Keep the hit frame.",
                           parts=["pelvis", "torso", part], rank=6))
    elif late:
        first, second, gap = max(late, key=lambda row: row[2])
        notes.append(_note(b, "force_out_of_order", (a, k+3), gap, "frames",
                           f"The {second} peaks before the {first} that should drive it.",
                           f"Advance the {first} or hold back the {second}. Keep the hit frame and the pose on it.",
                           parts=["torso", part], rank=5))
    if "impactFrame" in spec:
        away, early = k-(spec["impactFrame"]-b.offset), max(1, round(.07*b.fps))
        facts["peakToImpactFrames"] = -away
        if not -early <= away <= 0:
            notes.append(_note(b, "peak_misses_impact", (min(k, k-away), max(k, k-away)+1), abs(away), "frames",
                               "Top speed is not at the intended hit frame.",
                               f"Shift the strike so its fastest frame is on the hit or up to {early} frames before, or "
                               "correct impactFrame. Review each hit of a combination as its own phase.",
                               parts=[part], rank=7))
    if strike["width"] > .3*b.fps:
        notes.append(_note(b, "no_snap", (max(a, k-strike["width"]//2), min(hi, k+strike["width"]//2+1)),
                           strike["width"]/b.fps, "s",
                           "The fast part lasts as long as an ordinary reach.",
                           "Squeeze the strike into 3 to 6 frames and give the saved time to the wind-up and recovery.",
                           parts=[part], rank=6))
    # A hard stop is the point of a hit. It is listed to be kept, never as a fault.
    if strike["stopped"]:
        facts["stopFrames"] = c-k
        if c-k <= round(.17*b.fps):
            keep.append(dict(frames=[k+b.offset, c+2+b.offset], parts=[part],
                             why=f"The hit stops within {c-k} frames. That is the force. Do not smooth or blend it."))
        elif c-k > round(.33*b.fps):
            notes.append(_note(b, "force_bleeds_off", (k, c+1), (c-k)/b.fps, "s",
                               "The strike fades out instead of landing.",
                               "Shorten the braking after the fastest frame. A sharp stop is wanted here.",
                               parts=[part], rank=5))
        look.append(_mark(b, c, "strike has stopped"))
        after = np.stack([b.x[key][c:hi] for key in ("pelvis", "chest", "head", "leftWrist", "rightWrist")], axis=1)
        if len(after) >= max(5, round(.2*b.fps)):
            settle = float(_norm(after[:round(.5*b.fps)+1]-after[:1]).max())
            facts["settleMetres"] = round(settle, 3)
            if settle < .012:
                notes.append(_note(b, "freezes_on_the_hit", (c, min(hi, c+round(.5*b.fps))), settle, "m",
                                   "The whole body stops dead with the hand. The force has nowhere to go.",
                                   "Keep the hand's stop. Let chest, hips and the free arm take up the rest over the "
                                   "next 4 to 10 frames.", parts=["torso", "pelvis"], rank=5))
    if not strike["stopped"] or hi-1-c < round(.12*b.fps):
        notes.append(_note(b, "no_release", (k, hi), (hi-1-k)/b.fps, "s",
                           "The clip ends before the strike has been absorbed.",
                           "Keep at least 0.2 to 0.4 s after the hit, or name the follow-up clip in transition.",
                           parts=[part], rank=6))
    return dict(facts=facts, notes=notes, look=look, keep=keep)


# ---------------------------------------------------------------- functional, everyday, locomotion

def _readable(b, start, hi):
    """Displacement of the parts an onlooker reads, against the pose on the cue frame."""
    import numpy as np
    keys = ("head", "chest", "pelvis", "leftWrist", "rightWrist")
    points = np.stack([b.x[key][start:hi] for key in keys], axis=1)
    moved = _norm(points-points[:1])
    r = b.data["global_rot_mats"][start:hi, [b.joint["head"], b.joint["chest"]]]
    turned = np.stack([_spin(np.stack([np.broadcast_to(r[0, i], r[:, i].shape), r[:, i]]))[0] for i in range(2)],
                      axis=1)
    return keys, points, moved, turned.max(axis=1)


def _functional(b, lo, hi, spec):
    import numpy as np
    cue = min(max(lo, spec.get("cueFrame", lo+b.offset)-b.offset), hi-2)
    keys, points, moved, turned = _readable(b, cue, hi)
    notes, look = [], []
    seen = _runs((moved.max(axis=1) > .05) | (turned > 10.), 3*_beat(b))
    if not seen:
        return dict(facts=dict(cueFrame=cue+b.offset), notes=[_note(b, "nothing_reads", (cue, hi), moved.max(), "m",
                    "No part moves enough after the cue to be seen at game distance.",
                    "Drop functional if no cue or signal is meant. Otherwise make one clear change of silhouette: "
                    "arm away from the body, head turn or weight change.",
                                                                    rank=8)], look=[])
    first = seen[0][0]
    pace = np.r_[0., _norm(np.diff(points, axis=0)).max(axis=1)]*b.fps
    pace = np.maximum(pace, np.r_[pace[1:], 0.])
    distinct = np.maximum(moved[:, [0, 3, 4]].max(axis=1), moved[:, 1:3].max(axis=1))
    if "keyFrame" in spec:
        key = min(max(0, spec["keyFrame"]-b.offset-cue), hi-cue-1)
    else:
        key = int((distinct*np.exp(-pace/.5)).argmax())
    near = _norm(points-points[key:key+1]).max(axis=1) < .05
    a, c = next(run for run in _runs(near) if run[0] <= key < run[1])
    hold = (c-a-1)/b.fps
    strongest = keys[int(moved[key].argmax())]
    facts = dict(cueFrame=cue+b.offset, firstReadableFrame=cue+first+b.offset, responseSeconds=round(first/b.fps, 3),
                 keyFrame=cue+key+b.offset, secondsToKey=round(key/b.fps, 3), keyHoldSeconds=round(hold, 3),
                 keyPoseChangeMetres=round(float(distinct[key]), 3), keyPoseTurnDegrees=round(float(turned[key]), 1),
                 mostChanged=strongest)
    look.extend([_mark(b, cue+first, "first readable movement"), _mark(b, cue+key, "key pose: read the silhouette")])
    if first/b.fps > .4:
        notes.append(_note(b, "slow_response", (cue, cue+first+1), first/b.fps, "s",
                           "The player waits before anything answers the cue.",
                           "Trim the start or put a small head, hand or weight move on the first frames.", rank=6))
    if distinct[key] < .15 and turned[key] < 20.:
        notes.append(_note(b, "weak_key_pose", (cue+key, cue+key+1), distinct[key], "m",
                           "The key pose is close to the starting pose.",
                           "Push the pose that carries the meaning and simplify the others.", rank=6))
    elif hold < .2 and "burst" not in spec["types"]:
        notes.append(_note(b, "key_pose_not_held", (cue+a, cue+c), hold, "s",
                           "The key pose passes by before it can be read.",
                           "Hold it for 0.2 to 0.4 s with a small settle. Take the time from the travel, not the response.",
                           rank=5))
    return dict(facts=facts, notes=notes, look=look)


def _tremor(points, b):
    """Median alternation from sample to sample, or beat to beat, in metres. Smooth acceleration scores zero."""
    import numpy as np
    out = 0.
    for s in {1, _beat(b)}:
        bend = points[s:-s]-.5*(points[:-2*s]+points[2*s:])
        flip = np.maximum(0., -np.sum(bend[:-s]*bend[s:], axis=-1))
        out = max(out, float(np.median(np.sqrt(flip).max(axis=1))))
    return out


def _sway(points):
    """Widest extent on the floor in any direction, so the answer does not depend on where the clip faces."""
    import numpy as np
    angle = np.arange(0., 180., 2.)*math.pi/180.
    return float(np.ptp(points[:, [0, 2]] @ np.stack([np.cos(angle), np.sin(angle)]), axis=0).max())


def _everyday(b, lo, hi, spec):
    import numpy as np
    notes, look = [], []
    com = b.com[lo:hi]
    points = np.stack([b.x[key][lo:hi] for key in ("pelvis", "chest", "head", "leftWrist", "rightWrist")], axis=1)
    speed = _norm(np.diff(points, axis=0))*b.fps
    quiet = speed.max(axis=1) < .012
    longest = max(_runs(quiet), key=lambda r: r[1]-r[0], default=(0, 0))
    planted = (b.clear[lo:hi].reshape(-1, 2, 2).min(axis=2) < .03).all()
    sway = _sway(com-.5*(b.x["leftAnkle"]+b.x["rightAnkle"])[lo:hi])
    noise = _tremor(points, b)*1000.
    moving, gap = _mirror(b, lo, hi)
    facts = dict(weightShiftMetres=round(sway, 3),
                 quietestSeconds=round((longest[1]-longest[0])/b.fps, 2),
                 tremorMillimetres=round(noise, 2), armAsymmetryMetres=round(float(np.median(gap)), 3))
    if longest[1]-longest[0] >= b.fps:
        notes.append(_note(b, "too_still", (lo+longest[0], lo+longest[1]+1), facts["quietestSeconds"], "s",
                           "Head, chest and hands all but stop for a second or more.",
                           "Add breath in the ribs and a slow settle of weight. No random noise on every bone.",
                           rank=5))
        look.append(_mark(b, lo+sum(longest)//2, "quietest moment: alive or paused?"))
    if noise > .6:
        notes.append(_note(b, "tremor", (lo, hi), noise, "mm",
                           "Parts jitter from frame to frame. It reads as shaking, not as life.",
                           "Filter only the noisy joints and keep the real accents. Then add slow, directed variation.",
                           rank=6))
    if planted and hi-lo >= 3*b.fps and sway < .008:
        notes.append(_note(b, "weight_never_shifts", (lo, hi), sway, "m",
                           "Both feet planted and the weight never moves.",
                           "Let the weight drift slowly, with one small change of support in longer clips.",
                           parts=["pelvis"], rank=4))
    if (gap < .025).mean() > .85 and moving.sum() < 6*_beat(b):
        notes.append(_note(b, "symmetrical_pose", (lo, hi), float((gap < .025).mean()), "share of frames",
                           "Both arms hold mirrored shapes. It reads as a default pose.",
                           "Put the weight on one leg and give each arm its own place.",
                           parts=["left-arm", "right-arm"], rank=4))
    if "loop" not in spec["types"]:
        _repeats(b, lo, hi, facts, notes, loop=False)
    return dict(facts=facts, notes=notes, look=look)


def _locomotion(b, lo, hi, spec):
    import numpy as np
    from motion_intent import step_events
    notes, look = [], []
    root = b.x["pelvis"][lo:hi]
    pace = _norm(np.diff(root[:, [0, 2]], axis=0))*b.fps
    going = pace > .5
    facts = dict(travelSpeedMetresPerSecond=round(float(pace[going].mean()), 2) if going.any() else 0.)
    window = {key: value[lo:hi] for key, value in b.data.items()}
    steps = step_events(window, b.sk, offset=lo+b.offset) if hi-lo >= 4 else dict(steps=None, stepFrames=[])
    facts.update(steps=steps["steps"], stepFrames=steps["stepFrames"])
    spans = _runs(going, max(6, round(.4*b.fps)))
    a, c = max(spans, key=lambda r: r[1]-r[0], default=(0, 0))
    # Footfalls around a pause belong to different walks and say nothing about rhythm.
    frames = [f for f in steps["stepFrames"] if a <= f-b.offset-lo <= c]
    if len(frames) >= 3:
        gaps = np.diff(frames)/b.fps
        facts.update(stepSeconds=round(float(gaps.mean()), 3),
                     stepLengthMetres=round(facts["travelSpeedMetresPerSecond"]*float(gaps.mean()), 2))
        leaps = _runs(b.airborne[lo+a:lo+c], round(.2*b.fps))
        if len(gaps) >= 4 and gaps.max() < 1.3 and not leaps:
            even, odd = float(gaps[::2].mean()), float(gaps[1::2].mean())
            ratio = max(even, odd)/max(min(even, odd), 1e-3)
            facts["leftRightStepRatio"] = round(ratio, 2)
            if ratio > 1.45:
                notes.append(_note(b, "uneven_steps", (frames[0]-b.offset, frames[-1]-b.offset+1), ratio, "ratio",
                                   "One foot's step takes much longer than the other's. It reads as a limp.",
                                   "Even out footfall times unless the limp is intended.",
                                   parts=["left-leg", "right-leg"], rank=5))
    if not spans:
        return dict(facts=facts, notes=notes, look=look)
    y = b.com[lo+a:lo+c+1, 1]
    bob = float(np.ptp(y-np.polyval(np.polyfit(np.arange(len(y)), y, 1), np.arange(len(y)))))
    facts["bodyBobMetres"] = round(bob, 3)
    if bob < .01 and pace[a:c].mean() > .7 and len(y) > .8*b.fps:
        notes.append(_note(b, "gliding_body", (lo+a, lo+c+1), bob, "m", "The body travels level, as if on rails.",
                           "Let it drop a little on each double support and rise over the standing leg.",
                           parts=["pelvis"], rank=5))
    # Support labels need a slow foot, so a skating foot loses its label. Look at height instead.
    pace_feet = np.stack([_norm(np.diff(b.x[s+p][lo:hi][:, [0, 2]], axis=0))*b.fps
                          for s in ("left", "right") for p in ("Ankle", "Toe")], axis=1)
    low = (b.clear[lo:hi-1] < .03) & (b.clear[lo+1:hi] < .03)
    steady = np.where(low, pace_feet, np.inf).min(axis=1)
    # A foot that stands still on a step or a tilted sole carries the weight too.
    rests = ((pace_feet < .35) & (b.clear[lo:hi-1] < .15)).any(axis=1)
    skating = going & low.any(axis=1) & (steady > .5) & ~rests
    # Between two running supports a low foot passes the floor at full speed for a few frames.
    brief = .25 if facts["travelSpeedMetresPerSecond"] > 2.2 else .15
    for s, e in _runs(skating, max(4, math.ceil(brief*b.fps)))[:2]:
        path = float(steady[s:e].sum()/b.fps)
        if path < .1:
            continue
        notes.append(_note(b, "no_planted_foot", (lo+s, lo+e+1), path, "m",
                           "The body travels while no foot on the floor holds still.",
                           "Pin the standing foot and move the hips over it. Skip this note for a deliberate slide.",
                           parts=["left-leg", "right-leg"], rank=7))
        look.append(_mark(b, lo+(s+e)//2, "which foot carries the weight?"))
    swings = [b.local[key][lo+a:lo+c+1, 2] for key in ("leftWrist", "leftAnkle", "rightWrist", "rightAnkle")]
    if min(np.ptp(v) for v in swings) > .12 and c-a > .9*b.fps:
        same = float(np.mean([np.corrcoef(swings[0], swings[1])[0, 1], np.corrcoef(swings[2], swings[3])[0, 1]]))
        facts["armLegCorrelation"] = round(same, 2)
        if same > .5:
            notes.append(_note(b, "arm_swings_with_same_leg", (lo+a, lo+c+1), same, "correlation",
                               "Each arm swings with the leg on its own side.",
                               "Offset the arms by half a stride.", parts=["left-arm", "right-arm"], rank=6))
    return dict(facts=facts, notes=notes, look=look)


# ---------------------------------------------------------------- loop and transition

def _stack(b, lo, hi):
    """Heading-relative pose plus hip height, so travel and turning do not hide the body."""
    import numpy as np
    pose = np.stack([b.local[key][lo:hi] for key in _KEYS], axis=1)
    hips = np.zeros((hi-lo, 1, 3))
    hips[:, 0, 1] = b.x["pelvis"][lo:hi, 1]
    return np.concatenate([hips, pose], axis=1), ["pelvis", *_KEYS.values()]


def _repeats(b, lo, hi, facts, notes, *, loop):
    """Find a shorter copy of the motion inside the clip."""
    import numpy as np
    pose, _ = _stack(b, lo, hi)
    n = len(pose)
    size = _norm(pose-pose.mean(axis=0)).mean(axis=0)
    if size.max() < .01 or n < b.fps:
        return
    first, last = max(6, round(.35*b.fps)), n//2
    track = np.ascontiguousarray(pose.transpose(1, 2, 0))
    def differs(lag):
        gap = track[:, :, lag:]-track[:, :, :-lag]
        return float(np.sqrt(np.einsum("jct,jct->jt", gap, gap)).mean(axis=1).sum()/(1.414*size.sum()))
    # The first dip is the shortest cycle. Longer lags only find its multiples, so the search ends there.
    before, error, lag = None, None, None
    for trial in range(first, last+1):
        after = differs(trial)
        if before is not None and error < before and error <= after and error < .22:
            lag = trial-1
            break
        before, error = error, after
    if lag is None:
        return
    facts["innerCycleSeconds"] = round(lag/b.fps, 2)
    facts["innerCopies"] = round((n-1)/lag, 1)
    copies = (n-1)/lag
    if error < (.10 if loop else .12) and copies > 1.8:
        notes.append(_note(b, "repeats_itself", (lo, lo+min(n, 2*lag)), error, "share of the motion",
                           f"The same {lag/b.fps:.2f} s of movement comes back almost unchanged.",
                           "Trim to one cycle, or make one repeat differ in size, timing or weight.", rank=4))


def _loop(b, lo, hi, spec, mode):
    import numpy as np
    from motion_quality import cycle_evidence
    notes, look, h = [], [], _beat(b)
    pose, groups = _stack(b, lo, hi)
    v = _flow(pose, b)
    root = np.einsum("tij,tj->ti", b.frame[lo:hi-h], _flow(b.x["pelvis"][lo:hi], b))
    v[:, 0, [0, 2]] = root[:, [0, 2]]
    step = _norm(np.diff(pose, axis=0))
    gap = _norm(pose[-1]-pose[0])
    # motion_loop ends on a copy of the first pose. A plain export is one step short of it.
    closed = bool(gap.max() <= max(.01, .5*float(np.median(step.max(axis=1)))))
    usual = np.percentile(_change(v, b), 95, axis=0)
    if closed:
        kick = _norm(v[0]-v[-1])
    else:
        bridge = (pose[0]-pose[-1])*b.fps
        bridge[0, [0, 2]] = .5*(v[0, 0]+v[-1, 0])[[0, 2]]
        kick = np.maximum(_norm(bridge-v[-1]), _norm(v[0]-bridge))
    evidence = cycle_evidence({key: value[lo:hi] for key, value in b.data.items()}, b.sk, b.fps, mode)
    worst = int((kick-2.*usual).argmax())
    facts = dict(seconds=round((hi-lo-int(closed))/b.fps, 2), endsOnCopyOfFirstPose=closed,
                 seamPoseGapMetres=round(float(gap.max()), 3),
                 seamKickMetresPerSecond=round(float(kick[worst]), 2), seamKickPart=groups[worst],
                 rootVelocityGapMetresPerSecond=round(evidence["rootVelocityGapMetresPerSecond"], 3), mode=mode)
    look.append(_mark(b, lo, "loop seam: play last and first frames together"))
    if gap.max() > max(.04, 3.*h*float(np.percentile(step.max(axis=1), 95))):
        notes.append(_note(b, "open_loop", (hi-2, hi), gap.max(), "m",
                           f"The last pose does not meet the first, worst at the {groups[int(gap.argmax())]}.",
                           "Close it with motion_loop, or choose a window that ends on the same phase.",
                           parts=[groups[int(gap.argmax())]], rank=8))
    elif kick[worst] > max(.3, 2.*usual[worst]):
        notes.append(_note(b, "seam_kick", (hi-2, hi), kick[worst], "m/s",
                           f"The {groups[worst]} changes speed at the seam more than anywhere else in the cycle.",
                           "Match velocity as well as pose. Use more blendFrames, or move the seam to a calmer moment.",
                           parts=[groups[worst]], rank=6))
    # A head turn hardly moves any joint, yet it catches the eye like a moving hand.
    energy = _norm(v).sum(axis=1)+.35*np.radians(b.turn[lo:hi-h, -1])
    peak = int(energy.argmax())
    facts["accentRatio"] = round(float(energy[peak]/max(np.median(energy), .05)), 2)
    if energy[peak] > 3.5*np.median(energy) and energy[peak] > 1.5 and facts["seconds"] < 8.:
        notes.append(_note(b, "accent_repeats", (max(lo, lo+peak-2), lo+peak+3), facts["seconds"], "s",
                           "One movement stands out and returns every cycle.",
                           "Keep it only if it is the point of the loop. Otherwise soften this one event or move it to a "
                           "rarer variant clip.", rank=4))
        look.append(_mark(b, lo+peak, "the move a viewer will start to count"))
    _repeats(b, lo, hi, facts, notes, loop=True)
    return dict(facts=facts, notes=notes, look=look)


def _edge(b, frame, forward):
    """Pose and velocity of each part group on one end of a clip."""
    import numpy as np
    other = frame+1 if forward else frame-1
    sign = b.fps if forward else -b.fps
    pose = {group: b.local[point][frame] for group, point in _GROUP_POINT.items()}
    move = {group: (b.local[point][other]-b.local[point][frame])*sign for group, point in _GROUP_POINT.items()}
    pose["pelvis"] = np.array([0., b.x["pelvis"][frame, 1]-b.floor, 0.])
    move["pelvis"] = b.frame[frame] @ (b.x["pelvis"][other]-b.x["pelvis"][frame])*sign
    return pose, move


def _transition(b, lo, hi, spec, context):
    notes, look = [], []
    ends = dict(entry=_edge(b, lo, True), exit=_edge(b, hi-1, False))
    facts = {name+"MetresPerSecond": {group: round(float(_norm(move[group])), 2) for group in GROUPS}
             for name, (_, move) in ends.items()}
    for name, key, frame in (("entry", "previous", lo), ("exit", "next", hi-1)):
        other = context.get(key)
        pose, move = ends[name]
        span = (frame, frame+1)
        look.append(_mark(b, frame, name+" pose and speed"))
        if other is None:
            # A clip cut from a walk or run is expected to be moving. A limb flying off a quiet body is not.
            limbs = [g for g in GROUPS[3:] if _norm(move[g]) > 1. and _norm(move["pelvis"]) < .5]
            if limbs and not {"loop", "locomotion"} & set(spec["types"]):
                notes.append(_note(b, name+"_mid_swing", span, max(_norm(move[g]) for g in limbs), "m/s",
                                   f"The {' and '.join(limbs)} still travels fast on the {name} frame.",
                                   f"Give craft.{key} the neighbouring clip to check the join, or leave room to settle.",
                                   parts=limbs, rank=4))
            continue
        there, speed = _edge(other, 0 if key == "next" else other.n-1, key == "next")
        apart = {g: float(_norm(there[g]-pose[g])) for g in GROUPS}
        kick = {g: float(_norm(speed[g]-move[g])) for g in GROUPS}
        far, hard = max(apart, key=apart.get), max(kick, key=kick.get)
        facts[name+"Join"] = dict(poseGapMetres=round(apart[far], 3), poseGapPart=far,
                                  speedGapMetresPerSecond=round(kick[hard], 2), speedGapPart=hard)
        if apart[far] > .10:
            notes.append(_note(b, name+"_pose_gap", span, apart[far], "m",
                               f"The {far} is far from where the {key} clip has it.",
                               "Start the blend where the poses are closest, or build this end from that pose with pins.",
                               parts=[g for g in GROUPS if apart[g] > .10], rank=7))
        if kick[hard] > .8:
            notes.append(_note(b, name+"_speed_gap", span, kick[hard], "m/s",
                               f"The {hard} changes speed abruptly at the {name}.",
                               "Continue the incoming motion for a few frames before redirecting it. "
                               "Do not slow the whole body.",
                               parts=[g for g in GROUPS if kick[g] > .8], rank=6))
    _seams(b, lo, hi, context.get("seams", ()), facts, notes, look)
    return dict(facts=facts, notes=notes, look=look)


# Sudden speed change in m/s within one thirtieth of a second, and against the usual one of that part.
# On 249 windows inside untouched clips 7% draw a seam note, on 120 random crossfades 82%.
_JOLT = (.35, 2.)


def _seams(b, lo, hi, seams, facts, notes, look):
    """Check each part inside a real crossfade against its own behaviour elsewhere in the clip."""
    import numpy as np
    rows, h = [], _beat(b)
    for a, c in [(max(lo, s-h), min(hi, e+h)) for s, e in seams][:8]:
        if c-a < 4*h:
            continue
        for group in GROUPS:
            track = b.x["pelvis"] if group == "pelvis" else b.local[_GROUP_POINT[group]]
            v = _flow(track[lo:hi], b)
            change = _change(v, b)
            i, j = a-lo, c-lo-2*h
            rest = np.r_[change[:i], change[j:]]
            usual = float(np.percentile(rest, 98)) if len(rest) > 8 else 0.
            peak = float(change[i:j].max())
            at = i+int(change[i:j].argmax())
            if peak > max(_JOLT[0], _JOLT[1]*usual):
                rows.append((peak/max(usual, .2), _note(
                    b, "seam_jolt", (lo+at, lo+at+2*h+1), peak, "m/s", f"The {group} jolts inside the blend.",
                    "Move the blend to a calmer phase with phaseSearchFrames, or lengthen it for this part only.",
                    parts=[group], rank=6)))
            pace = _norm(v)
            mid = pace[i:j+h]
            before, after = v[max(0, i-6*h):i], v[j+h:j+7*h]
            if len(before) < 4*h or len(after) < 4*h:
                continue
            before, after = before.mean(axis=0), after.mean(axis=0)
            flow = min(_norm(before), _norm(after))
            # A swing that turns around passes zero speed by nature. Only a halted travel is a stall.
            if flow > .5 and before @ after > .7*_norm(before)*_norm(after) and mid.min() < .25*flow:
                at = i+int(mid.argmin())
                rows.append((1., _note(b, "seam_stall", (lo+at-h, lo+at+2*h), mid.min(), "m/s",
                                       f"The {group} nearly stops inside the blend and starts again.",
                                       "Join phases that move the same way, or shorten the blend.", parts=[group],
                                       rank=5)))
        look.append(_mark(b, (a+c)//2, "middle of the blend"))
    facts["seamsChecked"] = len(seams)
    notes.extend(row for _, row in sorted(rows, key=lambda item: -item[0])[:3])


# ---------------------------------------------------------------- interaction

def _interaction(b, lo, hi, spec, context):
    import numpy as np
    from motion_scene import _constraint, _signals
    rules = [(i, row) for i, row in enumerate(context.get("scene", ()), 1) if row.get("mode") == "contact"]
    notes, look, rows, h = [], [], [], _beat(b)
    missing_palm = False
    for index, raw in rules[:6]:
        rule = _constraint(raw, index, lo+b.offset, hi+b.offset)
        a, c = max(lo, rule["startFrame"]-b.offset), min(hi, rule["endFrame"]-b.offset)
        if c-a < 1:
            continue
        name = rule["joint"]
        track = _contact_track(b, name)
        if track is None:
            missing_palm = True
            continue
        track = track.astype(float)
        part = name.replace("hand", "arm").replace("foot", "leg")
        error = _signals(track[lo:hi], rule)[0]
        touch = error <= rule["toleranceMetres"]
        pace = _norm(np.diff(track, axis=0))*b.fps
        held = touch[a-lo:c-lo]
        dwell = max((e-s for s, e in _runs(held)), default=0)
        arrive = next((t for t in range(a-lo, c-lo) if touch[t]), None)
        row = dict(index=index, joint=name, heldFrames=int(dwell), requestedFrames=c-a)
        rows.append(row)
        if arrive is None:
            notes.append(_note(b, "never_touches", (a, c), error[a-lo:c-lo].min(), "m",
                               f"The {name} does not reach the target in its window.",
                               "Fix this first: it is a functional error. Use a target key or repairScene.",
                               parts=[part], rank=9))
            continue
        arrive += lo
        # Speed over the last travel before touching, not the already-resting hand.
        entry = float(pace[max(lo, arrive-2*h):arrive].max()) if arrive > lo else None
        reach = pace[max(lo, arrive-round(.5*b.fps)):arrive]
        # Staying inside the requested tolerance is not sliding. A lost contact has its own note.
        slide = float(_norm(track[arrive:c]-track[arrive]).max())
        leave = float(pace[c-1:min(hi-1, c+2)].max()) if c < hi-1 else None
        row.update(firstTouchFrame=arrive+b.offset, approachMetresPerSecond=None if entry is None else round(entry,
            2),
                   slideMetres=round(slide, 3), releaseMetresPerSecond=None if leave is None else round(leave, 2))
        look.append(_mark(b, arrive, f"{name} touches"))
        if c < hi-1:
            look.append(_mark(b, c, f"{name} lets go"))
        soft = "burst" not in spec["types"]
        if soft and entry is not None and entry > 1. and len(reach) > 3 and entry > .7*reach.max():
            notes.append(_note(b, "slams_into_target", (max(lo, arrive-3), arrive+1), entry, "m/s",
                               f"The {name} arrives near top speed with no aiming phase.",
                               "Give the last third of the reach to slowing down. Keep the touch frame.",
                               parts=[part], rank=6))
        lost = dwell < min(5*h, c-a)
        if lost:
            notes.append(_note(b, "contact_not_held", (a, c), dwell/b.fps, "s",
                               "The touch is lost again almost at once.",
                               "Hold the contact through its window before the next move.", parts=[part], rank=7))
        if not lost and slide > max(.03, 1.5*rule["toleranceMetres"]):
            notes.append(_note(b, "slides_on_target", (arrive, c), slide, "m",
                               f"The {name} drifts along the target while holding it.",
                               "Pin the hand to the target and let the elbow, shoulder and hips absorb the motion.",
                               parts=[part], rank=6))
        away = pace[max(lo, c-2*h):min(hi-1, c+3*h)]
        snap = away[h:]-away[:-h]
        if soft and leave is not None and len(snap) and snap.max() > 1.5:
            notes.append(_note(b, "snaps_off_target", (c-h, c+3*h), snap.max(), "m/s",
                               f"The {name} leaves at full speed within one frame.",
                               "Loosen first: fingers, then a few slow frames of hand, then the move away.",
                               parts=[part], rank=5))
    facts = dict(contacts=rows)
    if b.sk.name != "somaskel77" or _fingers(b, lo, hi, [])["fingers"] != "animated":
        facts["grip"] = "fingers_not_animated"
    if missing_palm:
        facts["unavailableChecks"] = "Palm contacts need global rotations."
    return dict(facts=facts, notes=notes, look=look)


# ---------------------------------------------------------------- additive and partner

def _bends(points, joint):
    """The angles an additive layer can overdrive, without the full biomechanics report."""
    import numpy as np
    from motion_biomechanics import SIDES, _direction
    at = lambda name: points[:, joint[name]]
    rows = {s+name+"Flexion": _direction(at(s+mid)-at(s+top), at(s+end)-at(s+mid)) for s in SIDES
            for name, top, mid, end in (("Elbow", "Shoulder", "Elbow", "Wrist"), ("Knee", "Hip", "Knee", "Ankle"))}
    trunk = .5*(at("leftShoulder")+at("rightShoulder")-at("leftHip")-at("rightHip"))
    return dict(rows, trunkLean=_direction(trunk, np.broadcast_to([0., 1., 0.], trunk.shape)))


def _additive(b, lo, hi, spec, context):
    """Parent-space delta, as a UE local-space additive. Other layer setups give other results."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from motion_quality import pose_tracks
    ref = min(max(lo, spec.get("referenceFrame", lo+b.offset)-b.offset), hi-1)
    r, p = b.data["local_rot_mats"][lo:hi], b.data["root_positions"][lo:hi]
    origin = r[ref-lo]
    delta = Rotation.from_matrix((r @ origin.swapaxes(-1, -2)).reshape(-1, 3, 3)).as_rotvec().reshape(len(r), -1, 3)
    size = np.degrees(_norm(delta)).max(axis=0)
    notes, look, rows = [], [], []
    facts = dict(space="parent_local", referenceFrame=ref+b.offset, deltaPeakDegrees=round(float(size.max()), 1),
                 trials=rows)
    if size.max() < 1.:
        notes.append(_note(b, "empty_delta", (lo, hi), size.max(), "degrees",
                           "The clip barely differs from its reference pose.",
                           "Pick the pose the action starts from as referenceFrame.", rank=6))
    # Ordinary end of range in degrees. Beyond it only a pose that was already there is accepted.
    ranges = dict(leftElbowFlexion=140., rightElbowFlexion=140., leftKneeFlexion=145., rightKneeFlexion=145.,
                  trunkLean=50.)
    own = _bends(b.data["posed_joints"], b.joint)
    for number, base in enumerate(context.get("bases", ()), 1):
        for weight in spec.get("weights", [1.]):
            turn = Rotation.from_rotvec((weight*delta).reshape(-1, 3)).as_matrix().reshape(r.shape)
            pose = turn @ base["rotations"][None]
            root = base["root"]+weight*(p-p[ref-lo])
            data = pose_tracks(pose, root, b.sk, b.fps, b.ground)
            angles = _bends(data["posed_joints"], b.joint)
            excess = {key: float(np.nanmax(angles[key])-max(np.nanmax(own[key][lo:hi]), base["angles"][key], limit))
                      for key, limit in ranges.items()}
            tight = max(excess, key=excess.get)
            feet = [i for i in (*b.sk.left_foot_joint_idx[:2], *b.sk.right_foot_joint_idx[:2])]
            moved = _norm(data["posed_joints"][:, feet]-base["points"][feet])
            t, j = np.unravel_index(moved.argmax(), moved.shape)
            sunk = float((base["points"][feet, 1]-data["posed_joints"][:, feet, 1]).max())
            rows.append(dict(base=number, weight=weight, footMovesMetres=round(float(moved.max()), 3),
                             footSinksMetres=round(max(0., sunk), 3),
                             overRangeDegrees=round(max(0., excess[tight]), 1), overRangeJoint=tight))
            where = f"base {number} at weight {weight:g}"
            if moved.max() > .03:
                notes.append(_note(b, "additive_moves_feet", (lo+t, lo+t+1), moved.max(), "m",
                                   f"On {where} a planted foot is pushed off its spot.",
                                   "Mask the legs and pelvis out of this layer, or add foot IK after it.",
                                   parts=["left-leg" if j < 2 else "right-leg"], rank=6))
            if excess[tight] > 5.:
                notes.append(_note(b, "additive_over_range", (lo, hi), excess[tight], "degrees",
                                   f"On {where} {tight} goes past both source poses and past an ordinary joint.",
                                   "Lower the weight for this base or author a delta from a pose closer to it.",
                                   rank=6))
    return dict(facts=facts, notes=notes, look=look)


_CAPSULES = (("pelvis", "neck", .13, "torso"), ("neck", "head", .10, "head"),
             *((s+a, s+c, radius, s+limb) for s in ("left", "right") for a, c, radius, limb in (
                 ("Shoulder", "Elbow", .045, "-arm"), ("Elbow", "Wrist", .04, "-arm"), ("Wrist", "Tip", .035, "-arm"),
                 ("Hip", "Knee", .07, "-leg"), ("Knee", "Ankle", .05, "-leg"), ("Ankle", "Toe", .04, "-leg"))))


def _segments(p, q, r, s):
    """Closest distance between two batches of line segments, after Ericson."""
    import numpy as np
    d1, d2, w = q-p, s-r, p-r
    a, e = np.sum(d1*d1, -1), np.sum(d2*d2, -1)
    f, c, d = np.sum(d2*w, -1), np.sum(d1*w, -1), np.sum(d1*d2, -1)
    a, e = np.maximum(a, 1e-12), np.maximum(e, 1e-12)
    den = a*e-d*d
    u = np.where(den > 1e-12, np.clip((d*f-c*e)/np.where(den > 1e-12, den, 1.), 0., 1.), 0.)
    t = (d*u+f)/e
    u = np.where(t < 0., np.clip(-c/a, 0., 1.), np.where(t > 1., np.clip((d-c)/a, 0., 1.), u))
    t = np.clip(t, 0., 1.)
    return _norm(p+u[..., None]*d1-r-t[..., None]*d2)


def _partner(b, lo, hi, spec, context):
    import numpy as np
    other, shift = context["partner"], context.get("shift", 0)
    a, c = max(lo, shift), min(hi, shift+other.n)
    notes, look = [], []
    if c-a < 4:
        return dict(facts=dict(sharedFrames=max(0, c-a)), notes=[_note(b, "never_together", (lo, hi), 0., "frames",
                                                                       "The two clips do not overlap in time.",
                    "Set craft.partnerAt.startFrame.", rank=8)], look=[])
    gaps = []
    for p, q, radius, part in _CAPSULES:
        for r, s, width, where in _CAPSULES:
            gaps.append((_segments(b.x[p][a:c], b.x[q][a:c], other.x[r][a-shift:c-shift],
                                   other.x[s][a-shift:c-shift])-radius-width, part, where))
    distance = np.stack([row[0] for row in gaps], axis=1)
    near = distance.min(axis=1)
    t, pair = np.unravel_index(distance.argmin(), distance.shape)
    hit = next((a+i for i in range(len(near)) if near[i] <= .01), None)
    if "impactFrame" in spec:
        hit = spec["impactFrame"]-b.offset
    facing = lambda body, frame, to: float(np.degrees(np.arccos(np.clip(np.dot(body.frame[frame, 2][[0, 2]],
                                                                               to/max(_norm(to), 1e-9)), -1., 1.))))
    at = min(max(a, a+int(t) if hit is None else hit), c-1)
    line = (other.x["pelvis"][at-shift]-b.x["pelvis"][at])[[0, 2]]
    facts = dict(sharedFrames=c-a, closestMetres=round(float(near[t]), 3), closestFrame=a+int(t)+b.offset,
                 closestParts=[gaps[pair][1], gaps[pair][2]],
                 contactFrame=None if hit is None else hit+b.offset, hipDistanceMetres=round(float(_norm(line)), 2),
                 facingDegrees=[round(facing(b, at, line)), round(facing(other, at-shift, -line))])
    look.append(_mark(b, a+int(t), "closest moment of the two bodies"))
    deep = [i for i, (_, part, where) in enumerate(gaps) if distance[:, i].min() < -.04]
    if deep:
        worst = min(deep, key=lambda i: distance[:, i].min())
        frames = np.flatnonzero(distance[:, deep].min(axis=1) < -.04)
        notes.append(_note(b, "bodies_overlap", (a+frames[0], a+frames[-1]+1), -distance[:, worst].min(), "m",
                           f"The {gaps[worst][1]} passes into the partner's {gaps[worst][2]}.",
                           "Move or turn one character for these frames. Keep the contact frame.",
                           parts=[gaps[worst][1]], rank=8))
    if hit is None:
        notes.append(_note(b, "never_meet", (a, c), near.min(), "m", "The two bodies never touch.",
                           "If they should, close the distance with craft.partnerAt or give impactFrame for a ranged cause.",
                           rank=6))
        return dict(facts=facts, notes=notes, look=look)
    _reaction(b, other, shift, hit, c, facts, notes, look)
    return dict(facts=facts, notes=notes, look=look)


def _reaction(b, other, shift, hit, end, facts, notes, look):
    """The partner's answer: first frame on which its upper body clearly leaves its own earlier motion."""
    import numpy as np
    h = hit-shift
    body = np.stack([other.x[key] for key in ("chest", "head", "pelvis")], axis=1)
    v = np.diff(body, axis=0)*b.fps
    first, last = max(1, h-round(.5*b.fps)), min(len(v), h+round(1.*b.fps), end-shift-1)
    if last-first < 4:
        return
    change = _norm(v[first:last]-v[first-1:first].mean(axis=0)).max(axis=1)
    if change.max() < .25:
        facts["reactionFrame"] = None
        notes.append(_note(b, "no_reaction", (hit, min(hit+round(b.fps), end)), change.max(), "m/s",
                           "The partner does not answer the contact.",
                           "Start a head or chest reaction within 0.05 to 0.2 s, in the direction of the force.",
                           rank=7))
        return
    start = first+next(iter(_runs(change > .25*change.max(), 2*_beat(b))), (int(change.argmax()), 0))[0]
    lag = start-h
    # The partner may start before this clip. The frame stays inside, the seconds tell the truth.
    facts.update(reactionFrame=max(0, start+shift)+b.offset, reactionSeconds=round(lag/b.fps, 3))
    look.append(_mark(b, min(b.n-1, max(0, start+shift)), "partner starts to react"))
    if lag/b.fps < -.07:
        notes.append(_note(b, "reacts_before_the_cause", (start+shift, hit+1), -lag/b.fps, "s",
                           "The partner moves before being touched.",
                           "Delay the reaction to the contact frame, or show what the partner saw coming.", rank=8))
    elif lag/b.fps > .3:
        notes.append(_note(b, "late_reaction", (hit, start+shift+1), lag/b.fps, "s",
                           "The body answers long after the contact.",
                           "Bring the first head or chest movement to within 0.2 s. The full reaction can take longer.",
                           rank=6))


# ---------------------------------------------------------------- report

def _load(name, fps, ground=None, *, frame=None):
    from compose import load_clip, skeleton
    from motion_quality import pose_tracks
    r, p, _ = load_clip(dict(source=name, sourceFps=fps), analysis=True)
    sk = skeleton(r.shape[1])
    if frame is not None:
        if frame >= len(p):
            raise ValueError("craft.bases frame is outside its clip")
        r, p = r[frame:frame+1], p[frame:frame+1]
    return pose_tracks(r, p, sk, fps, ground), sk


def _context(b, spec, scene, seams):
    """Read the other clips named in the request. Missing ones leave their type uncovered."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    starts = [(row["startFrame"]-b.offset, row["frames"]) for row in seams or ()]
    context = dict(scene=scene or (), seams=[(start, start+frames) for start, frames in starts])
    for key in ("previous", "next", "partner"):
        if key not in spec:
            continue
        data, sk = _load(spec[key], b.fps, b.ground)
        if key == "partner" and "partnerAt" in spec:
            place = spec["partnerAt"]
            turn = Rotation.from_euler("y", place.get("yawDegrees", 0.), degrees=True).as_matrix()
            data = dict(data, posed_joints=data["posed_joints"] @ turn.T+np.asarray(place.get("position",
                [0., 0., 0.])),
                        global_rot_mats=turn @ data["global_rot_mats"])
            context["shift"] = place.get("startFrame", 0)-b.offset
        elif key == "partner":
            context["shift"] = -b.offset
        context[key] = prepare(data, sk, b.fps, ground=b.ground)
        if context[key] is None:
            raise ValueError(f"craft.{key} needs a human motion")
    if "bases" in spec:
        context["bases"] = []
        for row in spec["bases"]:
            data, sk = _load(row["source"], b.fps, b.ground, frame=row.get("frame", 0))
            if sk.name != b.sk.name:
                raise ValueError("craft.bases must use the same skeleton as the clip")
            context["bases"].append(dict(rotations=data["local_rot_mats"][0], root=data["root_positions"][0],
                                         points=data["posed_joints"][0],
                                         angles={k: float(v[0]) for k, v in _bends(data["posed_joints"],
                                                                                   b.joint).items()}))
    return context


def _approved(b, sk, fps, spec, ground, offset, cut):
    if "approved" not in spec:
        return None
    from motion_quality import pose_tracks
    data, rig = _load(spec["approved"], fps, ground)
    if cut:
        # A fault outside the analyzed frames is not one that the new version fixed.
        r, p = (data[key][offset:offset+b.n] for key in ("local_rot_mats", "root_positions"))
        if len(p) < 8*_beat(b):
            raise ValueError("craft.approved ends before this frame window")
        data = pose_tracks(r, p, rig, fps, ground)
    old = prepare(data, rig, fps, ground=ground, offset=offset)
    if old is None or rig.name != sk.name:
        raise ValueError("craft.approved must use the same human skeleton as the clip")
    return old


def unavailable(spec, reason):
    """Same shape, no measurements. An unread clip is never a quiet pass."""
    return dict(schema=VERSION, types=list(spec["types"]), advisoryOnly=True, reviewRequired=True,
                status="unavailable",
                reason=reason, reading="Not measured. Review this clip by eye.", findingCount=0,
                general=dict(facts={}, findings=[]),
                checks=[dict(type=t, coverage="not_covered", reason=reason, facts={}, findings=[], needsEyes=EYES[t])
                        for t in spec["types"]], keep=[], look=[])


_NEEDS = {"interaction": ("scene", "Supply scene contacts for the hand, foot or pelvis."),
          "additive": ("bases", "Supply craft.bases with one or two real base poses."),
          "multi": ("partner", "Supply craft.partner, and partnerAt if it was authored at the origin.")}


def _measure(b, lo, hi, spec, context, mode):
    types = [t for t in TYPES if t in spec["types"]]
    strike = _strike(b, lo, hi, spec) if "burst" in types else None
    # Only a hit that is really there may excuse what the general checks would flag.
    facts, notes, look = _general(b, lo, hi, types, strike if strike and strike["clear"] else None, context["scene"])
    general, checks, keep = dict(facts=facts, findings=notes), [], []
    for kind in types:
        row = dict(type=kind, coverage="partial", facts={}, findings=[], needsEyes=EYES[kind])
        checks.append(row)
        if kind in ("functional", "burst") and _missing_rotations(b):
            row.update(coverage="not_covered", facts=dict(unavailableChecks="This check needs global rotations."))
            continue
        need = _NEEDS.get(kind)
        if need and not (context.get(need[0]) and (kind != "interaction" or any(
                s.get("mode") == "contact" for s in context["scene"]))):
            row.update(coverage="not_covered", reason=need[1])
            continue
        found = (_functional(b, lo, hi, spec) if kind == "functional" else _everyday(b, lo, hi,
            spec) if kind == "everyday" else
                 _burst(b, lo, hi, spec, strike) if kind == "burst" else _locomotion(b, lo, hi,
                     spec) if kind == "locomotion" else
                 _loop(b, lo, hi, spec, mode or "travel") if kind == "loop" else
                 _interaction(b, lo, hi, spec, context) if kind == "interaction" else
                 _additive(b, lo, hi, spec, context) if kind == "additive" else
                 _transition(b, lo, hi, spec, context) if kind == "transition" else
                 _partner(b, lo, hi, spec, context))
        row.update(facts=found["facts"], findings=found["notes"])
        if kind == "interaction" and "unavailableChecks" in row["facts"] and not row["facts"]["contacts"]:
            row["coverage"] = "not_covered"
        look.extend(found["look"])
        keep.extend(found.get("keep", ()))
    return general, checks, keep, look


def _bounded(rows):
    rows = sorted(rows, key=lambda row: (-row["_rank"], row["frames"]))
    kept, seen = [], {}
    for row in rows:
        # A third copy of the same remark adds length, not information.
        seen[row["kind"]] = seen.get(row["kind"], 0)+1
        if seen[row["kind"]] <= 2 and len(kept) < MAX_NOTES:
            kept.append({key: value for key, value in row.items() if key != "_rank"})
    return kept, len(rows)


def _frames(look, notes, offset, end):
    """Events first, then the middle of each note. Near duplicates share one entry."""
    picks = [dict(row) for row in look]
    for row in sorted(notes, key=lambda row: -row["_rank"]):
        picks.append(dict(frame=(row["frames"][0]+row["frames"][1]-1)//2, why=row["kind"]))
    out = []
    for row in picks:
        row["frame"] = min(max(offset, row["frame"]), end-1)
        twin = next((item for item in out if abs(item["frame"]-row["frame"]) <= 1), None)
        if twin is None and len(out) < MAX_LOOK:
            out.append(row)
    return sorted(out, key=lambda row: row["frame"])


def _versus(b, old, kinds, before):
    """What a person gains and loses by leaving the approved version."""
    import numpy as np
    row = dict(decision="keep_approved_until_a_person_decides", fixes=sorted(before-kinds),
               introduces=sorted(kinds-before), unchanged=sorted(kinds & before), changed=None)
    if old.n == b.n:
        moved = {g: _norm(b.local[point]-old.local[point]) for g, point in _GROUP_POINT.items()}
        moved["pelvis"] = _norm(b.x["pelvis"]-old.x["pelvis"])
        row["changed"] = [dict(part=g, metres=round(float(v.max()), 3), frame=int(v.argmax())+b.offset,
                               frames=[int(np.flatnonzero(v > .01)[0])+b.offset,
                                       int(np.flatnonzero(v > .01)[-1])+1+b.offset])
                          for g, v in moved.items() if v.max() > .01]
    return row


def _reading(count, status, types, checks):
    text = (f"{count} craft notes. They are suggestions, and passing numbers would not approve the performance."
            if count else "No craft notes. That is not an approval: the acting, the intent and the target rig "
                          "were not judged.")
    if status in ("failed", "inconclusive"):
        text = f"Hard checks are {status}. Settle those first: craft cannot make up for a functional error. "+text
    missing = [row["type"] for row in checks if row["coverage"] == "not_covered"]
    if missing:
        text += " Not covered: "+", ".join(missing)+"."
    return text+" Watch the listed frames at playback speed."


def _usable(data):
    import numpy as np
    tracks = (data.get(key) for key in ("posed_joints", "root_positions", "local_rot_mats", "global_rot_mats",
                                        "foot_contacts"))
    return all(v is None or np.isfinite(v).all() and np.abs(v).max(initial=0) <= 1e5 for v in tracks)


def _clamp(rows, start, end):
    """Search margins can reach past the reviewed range. A reader must be able to open every named frame."""
    for row in rows:
        a = min(max(row["frames"][0], start), end-1)
        row["frames"] = [a, min(max(row["frames"][1], a+1), end)]


def _plain(value):
    """Reports are strict JSON. A number that cannot be measured is null."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    value = value.item() if hasattr(value, "item") else value
    return None if isinstance(value, float) and not math.isfinite(value) else value


def review(data, sk, fps, spec, *, offset=0, ground=None, scene=None, seams=None, mode=None, estimated=False,
           start=None, end=None, cut=False):
    """Measure a whole clip, or an absolute [start, end) window that keeps its neighbours as context.

    Set cut when data is itself a window of its source, so that an approved version is cut the same way.
    """
    validate(spec, phase=None if start is None else (start, end))
    if estimated:
        return unavailable(spec, "estimated_pose")
    if not _usable(data):
        return unavailable(spec, "invalid_motion_values")
    b = prepare(data, sk, fps, ground=ground, offset=offset)
    if b is None:
        return unavailable(spec, "unsupported_human_skeleton")
    lo, hi = (0, b.n) if start is None else (start-offset, end-offset)
    if hi-lo < 8*_beat(b) or hi > b.n or lo < 0:
        return unavailable(spec, "too_short" if hi <= b.n and lo >= 0 else "window_outside_motion")
    for key in _FRAMES:
        if key in spec and not lo <= spec[key]-offset < hi:
            return unavailable(spec, key+"_outside_window")
    try:
        context = _context(b, spec, scene, seams)
        old = _approved(b, sk, fps, spec, ground, offset, cut or offset > 0)
    except ValueError as exc:
        # An edit must not be lost because a clip named only for comparison cannot be read.
        return unavailable(spec, "other_clip_unusable: "+str(exc)[:160])
    general, checks, keep, look = _measure(b, lo, hi, spec, context, mode)
    notes = general["findings"]+[note for row in checks for note in row["findings"]]
    _clamp([*notes, *keep], lo+offset, hi+offset)
    report = dict(schema=VERSION, types=[row["type"] for row in checks], advisoryOnly=True, reviewRequired=True,
                  status="review", reading=_reading(len(notes), None, spec["types"], checks),
                  findingCount=len(notes), general=general, checks=checks,
                  keep=keep[:MAX_KEEP], look=_frames(look, notes, lo+offset, hi+offset))
    for row in (general, *checks):
        row["findings"], total = _bounded(row["findings"])
        if total > len(row["findings"]):
            row["moreFindings"] = total-len(row["findings"])
    if old is not None:
        found = lambda measured: {n["kind"] for row in (measured[0], *measured[1]) for n in row["findings"]}
        # Named frames mean the same moment only while both versions have the same length.
        shared = spec if old.n == b.n else {k: v for k, v in spec.items() if k not in _FRAMES}
        kinds = {note["kind"] for note in notes} if shared is spec else found(_measure(b, lo, hi, shared, context,
            mode))
        before = found(_measure(old, 0, old.n, shared, dict(context, seams=()), mode))
        if "no_accent" in kinds | before:
            kinds, before = kinds-_HIT_NOTES, before-_HIT_NOTES
        report["versusApproved"] = _versus(b, old, kinds, before)
    return _plain(report)


def accents(*reports):
    """Windows of declared hits. The style score must not read their force as roughness."""
    return [tuple(row["facts"]["styleScoreSkips"]) for report in reports if report for row in report["checks"]
            if "styleScoreSkips" in row["facts"]]


def hard_status(report):
    """Worst explicit check of an edit. Craft is not one of them."""
    states = [report[key]["status"] for key in ("scene", "space", "biomechanics") if key in report]
    if "targets" in report:
        states.append("passed" if all(row["passed"] for row in report["targets"]) else "failed")
    if report.get("timeMap", {}).get("status") == "reverted":
        states.append("failed")
    return next((key for key in ("failed", "inconclusive", "passed") if key in states), "measured")


def finish(report, status):
    """Name the hard result in the reading. Craft never edits that result."""
    report["hardStatus"] = status
    if report["status"] != "unavailable":
        report["reading"] = _reading(report["findingCount"], status, report["types"], report["checks"])
    return report


def compact(report, limit=4):
    """Small form for one audition candidate, one phase or one master in a receipt."""
    checks = [("general", report["general"]["findings"]), *((r["type"], r["findings"]) for r in report["checks"])]
    # The strongest note of every check first, so one noisy check cannot hide the others.
    rows = [dict(type=name, **{k: notes[i][k] for k in ("kind", "frames", "value", "unit", "try")})
            for i in range(MAX_NOTES) for name, notes in checks if i < len(notes)]
    short = {k: report[k] for k in ("schema", "types", "advisoryOnly", "reviewRequired", "status", "reason", "hardStatus",
                                    "reading", "findingCount", "versusApproved") if k in report}
    short.update(findings=rows[:limit], keep=report["keep"][:2], look=report["look"][:limit],
                 notCovered=[r["type"] for r in report["checks"] if r["coverage"] == "not_covered"])
    return short


def missing(spec, reason, status):
    return compact(finish(unavailable(spec, reason), status))


def verify(spec, report, status=None):
    """Before publishing: the right types, advisory wording and bounded size, full or compact."""
    if (not isinstance(report, dict) or report.get("schema") != VERSION or report.get("advisoryOnly") is not True
            or report.get("reviewRequired") is not True or set(report.get("types", ())) != set(spec["types"])
            or report.get("status") not in ("review", "unavailable") or type(report.get("findingCount")) is not int
            or status is not None and report.get("hardStatus") != status):
        raise ValueError("Invalid craft review")
    lists = [report["findings"]] if "findings" in report else [
        row["findings"] for row in (report["general"], *report["checks"])]
    if len(report["look"]) > MAX_LOOK or any(len(rows) > MAX_NOTES for rows in lists):
        raise ValueError("Craft review is longer than its bound")
