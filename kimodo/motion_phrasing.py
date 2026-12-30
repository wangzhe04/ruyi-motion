"""Changes of effort inside an authored span. The key times and clip duration stay fixed.

Resample a solved motion on a monotone clock. Omit spans with reservations instead of
retiming an arm independently of a prop, a foot independently of its step, or a flight.
"""
from dataclasses import dataclass

import numpy as np


def supported(row):
    return any(s.partition("@")[0] == "pelvis" for s in row.get("support", ()))


def _timed(row):
    return any(k in row for k in ("accent", "ease", "hit", "holdFrames", "beat")) or "source" in row.get("pose", {})


def _hand_lock(row):
    # A hand key by itself marks a desired point in time. An anchor, an object
    # reference or explicit support also reserves the intervening path.
    return any("anchor" in hand or hand.get("space", "world") not in ("world", "pelvis", "chest")
               for hand in (row.get(side+"Hand", {}) for side in ("left", "right"))) or any(
        "-hand" in s for s in row.get("support", ()))


def _reserved(args, still):
    protected = list(still)
    for collection in ("contacts", "surfaceChecks"):
        for item in args.get(collection, ()):
            part = item.get("joint", item.get("part", ""))
            if part.endswith("-foot") and "object" not in item:
                continue
            protected.append((item["startFrame"]-5, item["endFrame"]+5))
    for obj in args.get("objects", ()):
        for h in obj.get("held", ()):
            protected.append((h["startFrame"]-6, h["endFrame"]+6))
        # An animated door can be reached without a hold or contact entry.
        if obj.get("keys") or obj.get("drive") or obj.get("flights"):
            protected.append((0, float("inf")))
    return protected


def _bell(x):
    """Unit pulse with value, slope and curvature zero at both ends."""
    u = np.clip(x, 0., 1.)
    return (4.*u*(1.-u))**3


def _sigh(t, length, peak):
    """A single rise and slower release, with no rebound after the weight settles."""
    u = np.clip(t/length, 0., 1.)
    v = np.where(u < peak, u/peak, (1.-u)/(1.-peak))
    return v**3*(10.+v*(-15.+6.*v))


@dataclass
class Phrasing:
    clock: np.ndarray
    chest: np.ndarray
    head: np.ndarray
    shoulders: np.ndarray


def plan(args, clock, relief, still=(), loop=False):
    style, layers = args.get("style", {}), args.get("layers", {})
    power = layers.get("phrasing", 0.)
    if (not power or loop or any(key in args for key in
            ("base", "continues", "offsets", "rides", "partners", "tempo", "speech", "ballistic"))):
        return None
    tired, heavy, uneasy = (power*style.get(key, 0.) for key in ("tired", "heavy", "nervous"))
    if not (tired or heavy or uneasy):
        return None
    poses = args["poses"]
    if len(poses) < 2 or any(p.get("hit") for p in poses):
        return None
    t = np.arange(len(clock), dtype=float)
    moved = np.asarray(clock, dtype=float).copy()
    chest, head, shoulder = (np.zeros_like(t) for _ in range(3))
    reserved = _reserved(args, still)
    seated = list(map(supported, poses))
    changed = False

    for i, (left, right) in enumerate(zip(poses, poses[1:])):
        a, b = left["frame"], right["frame"]
        duration = b-a
        if (duration < 11 or a < 0 or b >= len(clock) or _timed(left) or _timed(right)
                or _hand_lock(left) or _hand_lock(right)
                or any(a < end and start < b for start, end in reserved)):
            continue
        index = slice(a, b+1)
        # A local recovery of clearance must be able to turn off this entire timing change.
        gain = np.min(relief[index])
        if gain < .01 or not np.array_equal(clock[index], t[index]):
            continue
        start, end = left.get("pelvis", {}), right.get("pelvis", {})
        drop = 0.
        if isinstance(start.get("position"), (tuple, list)) and isinstance(end.get("position"), (tuple, list)):
            drop = start["position"][1]-end["position"][1]
        turning = abs(end.get("yawDegrees", 0.)-start.get("yawDegrees", 0.)) if "yawDegrees" in start and "yawDegrees" in end else 0.
        arriving = not seated[i] and seated[i+1]
        rising = seated[i] and not seated[i+1]
        u = (t[index]-a)/duration
        # The middle gives way later than a neutral ease. Leave a ramp at both keys.
        pause = min(.105, .088*tired+.062*heavy)
        loading = min(.095, .07*heavy+.058*tired)
        if arriving or drop > .105 and not seated[i]:
            bias = -pause
        elif rising or drop < -.105 and not seated[i+1]:
            bias = -loading
        elif turning > 22.:
            # A short check before committing, with a bounded strictly forward clock.
            bias = .062*uneasy*(1.-3.*u)-.04*tired
        else:
            bias = 0.
        if np.any(bias):
            delta = min(duration, 48)*gain*_bell(u)*bias
            if np.max(np.abs(np.diff(delta))) <= .44:
                moved[index] += delta
                changed = True
        if not arriving or not pause:
            continue
        # Do not cross a pose key, standing up, a contact, or a prescribed gaze.
        last = min(b+38, len(t)-1)
        if i+2 < len(poses):
            last = min(last, poses[i+2]["frame"])
            if _timed(poses[i+2]) or _hand_lock(poses[i+2]) or not seated[i+2]:
                continue
        if last-b < 12 or any(b < hi and lo < last for lo, hi in reserved):
            continue
        span = slice(b, last+1)
        age, length = t[span]-b, last-b
        weight = min(1., tired+.6*heavy)*min(1., length/22.)
        if np.min(relief[span]) < .05:
            continue
        # Follow-through and one exhale. Each channel has its own onset.
        chest[span] += 4.9*weight*_sigh(age, length, .34)
        if not any("lookAt" in p.get("head", {}) for p in poses):
            head[span] += 4.2*weight*_sigh(age-2., length-2., .36)
        shoulder[span] -= 3.7*weight*_sigh(age-1., length-1., .40)
        changed = True
    return Phrasing(moved, chest, head, shoulder) if changed else None


def _sample(local, clock):
    """Spherical interpolation on each joint. Untouched and keyed frames are byte-identical."""
    from scipy.spatial.transform import Rotation
    t = np.arange(len(clock))
    active = np.flatnonzero(np.abs(clock-t) > 1.e-9)
    early = np.minimum(clock[active].astype(int), len(t)-2)
    weight = clock[active]-early
    r = local.copy()
    if len(active):
        a, b = local[early], local[early+1]
        step = Rotation.from_matrix((a.swapaxes(-1, -2) @ b).reshape(-1, 3, 3)).as_rotvec()
        step *= np.repeat(weight, local.shape[1])[:, None]
        r[active] = a @ Rotation.from_rotvec(step).as_matrix().reshape(a.shape)
    return r, active, early, weight


def _release(r, phrase, stage, sk):
    """Let the head follow the chest in unoccupied recovery spans. Avoid keyed or planted arms."""
    from scipy.spatial.transform import Rotation
    names = list(sk.bone_order_names)
    def tip(index, power):
        active = np.flatnonzero(abs(power) > 1.e-9)
        if len(active):
            r[active, index] = r[active, index] @ Rotation.from_euler("x", power[active, None], degrees=True).as_matrix()
    poses = stage["poses"]
    if not any("head" in p for p in poses):
        tip(names.index("Head"), phrase.head)
    if any("leftHand" in p or "rightHand" in p or "shoulders" in p for p in poses):
        return
    if any(c.get("joint", "").endswith("-hand") for c in stage.get("contacts", ())):
        return
    if stage.get("objects") or stage.get("surfaceChecks"):
        return
    # Two spine joints share the small release. The later peak follows the upper back.
    tip(2, .50*phrase.chest)
    tip(3, .50*phrase.chest-.25*phrase.shoulders)


def _hand_guard(args, sk, sourced, detours, r, p, rt, pt, keys, kept):
    """Read the same in-between hand targets as the published receipt, in scene metres."""
    import motion_keys_solve as solver
    if not any("leftHand" in row or "rightHand" in row for row in args["poses"]):
        return []
    def measured(rot, pos):
        tracks = solver.replay(dict(local_rot_mats=rot.astype("f"), root_positions=pos.astype("f")), sk)
        clamps = solver.trace(args, None, len(p), sourced, tracks, detours)["clamps"]
        return {part: np.asarray(v)*args.get("characterScale", 1.) for part, v in clamps.items() if part.endswith("-hand")}
    trial = measured(rt, pt)
    if all(np.max(v, initial=0.) <= solver.TARGET for v in trial.values()):
        return []
    initial, guarded = measured(r, p), []
    for a, b in zip(keys, keys[1:]):
        if b <= a+1 or np.array_equal(kept[a:b], np.arange(a, b)):
            continue
        for part, after in trial.items():
            before = initial.get(part, np.zeros(len(p)))
            worse = np.where((after > solver.TARGET) & (after > before+.00005), after, 0.)
            peak = int(a+1+np.argmax(worse[a+1:b]))
            if worse[peak]:
                rt[a:b], pt[a:b] = r[a:b], p[a:b]
                kept[a:b] = np.arange(a, b)
                guarded.append(dict(startFrame=int(a), endFrame=int(b), joint=part, peakFrame=peak,
                                    trialMissMetres=round(float(after[peak]), 6),
                                    originalMissMetres=round(float(before[peak]), 6)))
                break
    return guarded


def adjust(args, r, p, sk, *, sourced=None, detours=()):
    """Apply a phrasing request to the already solved take. Check IK interpolation error using FK."""
    from motion_alive import Life
    import motion_rules
    from motion_keys_solve import replay
    n = len(p)
    pulse = Life(args, n).phrase
    if pulse is None:
        return r, p, dict(applied=False, why="No free span. Check holds, accents, motion sources and the time between poses.")
    rt, frames, i, u = _sample(r, pulse.clock)
    pt = p.copy()
    pt[frames] = p[i]+u[:, None]*(p[i+1]-p[i])
    _release(rt, pulse, args, sk)
    keys = np.asarray([k["frame"] for k in args["poses"] if 0 <= k["frame"] < n], int)
    if not (np.array_equal(p[keys], pt[keys]) and np.array_equal(r[keys], rt[keys])):
        return r, p, dict(applied=False, why="A keyed frame would move. Leave a longer interval.")
    if np.array_equal(pt, p) and np.array_equal(rt, r):
        return r, p, dict(applied=False, why="No free motion in these spans.")
    error, kept, protected = 0., pulse.clock.copy(), []
    if len(frames):
        feet = [list(sk.bone_order_names).index(s+x) for s in ("Left", "Right") for x in ("Foot", "ToeBase")]
        def locations(rot, pos):
            return replay(dict(local_rot_mats=rot, root_positions=pos), sk)["posed_joints"][:, feet]
        before, after = locations(r, p), locations(rt, pt)
        guess = before[i]+u[:, None, None]*(before[i+1]-before[i])
        linear = np.linalg.norm(guess-after[frames], axis=2).max(1)
        shifted = np.linalg.norm(before[frames]-after[frames], axis=2).max(1)
        # A moving foot can be almost perfectly interpolated yet be centimetres away
        # from where that same frame should be. Keep such spans at their original pace.
        unsafe = (linear > .00075) | (shifted > .002)
        for a, b in zip(keys, keys[1:]):
            inside = (frames > a) & (frames < b)
            if (unsafe & inside).any():
                protected.append(dict(startFrame=int(a), endFrame=int(b), maxFootShiftMetres=round(float(shifted[inside].max()), 7)))
                rt[a:b], pt[a:b] = r[a:b], p[a:b]
                kept[a:b] = np.arange(a, b)
                linear[inside] = 0.
        error = float(linear.max(initial=0.))
    hands = []
    if motion_rules.rule() >= 29 and len(frames):
        hands = _hand_guard(args, sk, sourced, detours, r, p, rt, pt, keys, kept)
        error = float(linear[kept[frames] != frames].max(initial=0.))
    changed = np.any(rt != r, axis=(1,2,3)) | np.any(pt != p, axis=1)
    report = dict(applied=bool(changed.any()), changedFrames=int(changed.sum()), soleErrorMetres=round(error, 7),
                  maxShiftFrames=round(float(abs(kept-np.arange(n)).max()), 4))
    if protected:
        report.update(protectedFeet=protected[:8], protectedWindows=len(protected))
    if hands:
        report.update(protectedHands=hands[:8], protectedHandWindows=len(hands))
    if not changed.any():
        report["why"] = ("Kept the original timing to preserve hand targets." if hands else
                         "Kept foot timing. The trial moved a foot by over 2 mm or exceeded 0.75 mm interpolation error.")
    return rt, pt, report
