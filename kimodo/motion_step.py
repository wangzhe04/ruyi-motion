"""Single-foot transfer cues for an explicit one-step phase on an approximately level floor."""
import math

EXTRA = ("stepFoot", "takeoffFrame", "landingFrame", "swingLiftMetres", "swingTravelMetres", "stanceDriftMetres")
# Ordinal ranking bands, not statistical confidence. Exact step count remains
# an independently checked criterion, never inferred from the soft cue.
RESULTS = {
    "single_step": ("supported", 90.),
    "subtle_step": ("weak", 55.),
    "in_place": ("weak", 45.),
    "stance_unsteady": ("weak", 35.),
    "step_count": ("conflict", 0.),
    "apex_contact": ("conflict", 0.),
    "two_foot_takeoff": ("conflict", 0.),
    "sliding_foot": ("conflict", 0.),
    "ground_conflict": ("conflict", 0.),
    "missing_evidence": ("inconclusive", None),
    "support_uncertain": ("inconclusive", None),
    "step_window": ("inconclusive", None),
}


def _report(signals, reason, **measures):
    status, score = RESULTS[reason]
    values = dict(signals, **dict.fromkeys(EXTRA))
    values.update(measures)
    return dict(activity="step", status=status, score=score, reasons=[reason],
                signals={k: round(v, 6) if type(v) is float else v for k, v in values.items()})


def missing():
    from motion_intent import missing as missing_intent
    return _report(missing_intent("step")["signals"], "missing_evidence")


def _apex_frames(on, floor, length):
    """Flag suspicious contacts strictly inside this phase. Never rewrite a measured step.

    Near a low swing apex both vertical speed and absolute height can fall
    inside the contact prior. A landing on a higher surface may be equally
    high, but it will usually be approached from above, then left upwards.
    """
    import numpy as np
    from motion_quality import support_runs
    suspect = set()
    for side in range(2):
        y = floor[:, side]
        holds = [(a, b) for _, a, b in support_runs(on[:, side:side+1])]
        for previous, (a, b), following in zip(holds, holds[1:], holds[2:]):
            if (a-previous[1] < 2 or following[0]-b < 2
                    or on[a-2:a, side].any() or on[b:b+2, side].any()):
                continue
            if y[a]-y[a-2] <= .003*length or y[b-1]-y[b+1] <= .003*length:
                continue
            before = np.median(y[max(previous[0], previous[1]-4):previous[1]])
            after = np.median(y[following[0]:min(following[1], following[0]+4)])
            if y[a:b].min()-max(before, after) > .015*length:
                suspect.add(a)
    return suspect


def assess(data, sk, rate, evidence, events, *, ground, offset):
    """A stable launch AND landing must fit inside the original window.

    Context may assign a footfall at an exact boundary to this phase. That
    does not prove that the preceding swing also took place here.
    """
    import numpy as np
    from motion_quality import contact_tracks

    signals = evidence["signals"]
    n = len(data["root_positions"])
    if not evidence["ready"]:
        short = n < 11 or (n-1)/rate < .35
        return _report(signals, "step_window" if short else "missing_evidence")
    length = evidence["length"]
    feet, labels = contact_tracks(data, sk)
    feet = feet.reshape(n, 2, 2, 3)
    floor = feet[..., 1].min(axis=2)
    # The support classifier is one-sided in height. An explicit ground
    # above both feet can otherwise turn a submerged clip into a clean step.
    if ground is not None and (evidence["floorConflict"] or np.max(floor.min(axis=1)) < ground-.08*length):
        return _report(signals, "ground_conflict")
    if (labels is None or signals["supportStatus"] != "estimated" or events["steps"] is None
            or events["stepSupportStatus"] != "estimated"):
        return _report(signals, "support_uncertain")
    on = labels.reshape(n, 2, 2).any(axis=2)
    count = events["steps"]
    if count > 1:
        apex = _apex_frames(on, floor, length)
        suspected = any(frame-offset in apex for frame in events["stepFrames"])
        return _report(signals, "apex_contact" if suspected else "step_count")
    hold = max(2, math.ceil(.08*rate))
    # A single plane cannot verify a landing on a stair. A large sustained
    # height difference or a partly observed onset is missing evidence.
    levels = np.stack([np.median(floor[:hold], axis=0), np.median(floor[-hold:], axis=0)])
    if (np.ptp(levels) > .065*length
            or ground is not None and np.max(np.abs(levels-ground)) > .085*length):
        return _report(signals, "support_uncertain")
    if count == 0:
        return _report(signals, "step_count" if on.all() else "step_window")
    land = events["stepFrames"][0]-offset
    if not hold+2 <= land <= n-hold:
        return _report(signals, "step_window")
    onset = (~on[land-2:land]).all(axis=0) & on[land:land+2].all(axis=0)
    if onset.all():
        return _report(signals, "two_foot_takeoff")
    if not onset.any() or not on[:hold].all() or not on[-hold:].all():
        return _report(signals, "step_window")
    foot = int(onset.argmax())
    other = 1-foot
    off = int(np.flatnonzero(on[:land, foot])[-1])+1
    if off < hold or not on[off-hold:off].all() or not on[land:land+hold].all():
        return _report(signals, "step_window")
    if not on[:, other].all() or not on[:off, foot].all() or not on[land:, foot].all():
        # Avoid equating one noisy contact label to a jump. Corroborate
        # simultaneous loss of support with both feet visibly clearing it.
        high = (~on.any(axis=1)) & ((floor-levels.max(axis=0)) > .025*length).all(axis=1)
        return _report(signals, "two_foot_takeoff" if (high[1:] & high[:-1]).any() else "support_uncertain")

    centers = feet[..., [0, 2]].mean(axis=2)
    anchor = np.median(centers[:hold, other], axis=0)
    drift = float(np.linalg.norm(centers[:, other]-anchor, axis=1).max())
    before = np.median(centers[off-hold:off, foot], axis=0)
    after = np.median(centers[land:land+hold, foot], axis=0)
    delta = after-before
    travel = float(np.linalg.norm(delta))
    clear = floor[off:land, foot]-max(np.median(floor[off-hold:off, foot]), np.median(floor[land:land+hold, foot]))
    lift = max(0., float(clear.max()))
    # Compare progress in the performed direction, never a fixed world Z.
    pelvis = data["root_positions"][:, [0, 2]]
    shift = np.median(pelvis[-hold:], axis=0)-np.median(pelvis[:hold], axis=0)
    advance = float(shift @ delta)/max(travel, 1e-8)
    movement = np.diff(centers[off-1:land+1, foot], axis=0)
    spike = float(np.linalg.norm(movement, axis=1).max())
    # A brief toe lift followed by a long ground slide (or the reverse)
    # must not turn a contact event into a walking transfer.
    clearance = np.r_[0., clear, 0.]
    lifted = np.minimum(clearance[1:], clearance[:-1]) >= .006*length
    carried = float(movement[lifted].sum(axis=0) @ delta)/max(travel**2, 1e-8)
    pelvis_spike = float(np.linalg.norm(np.diff(pelvis, axis=0), axis=1).max())
    underway = np.median(pelvis[land:land+hold], axis=0)-np.median(pelvis[off-hold:off], axis=0)
    concurrent = float(underway @ delta)/max(travel**2, 1e-8)
    consistent_lift = float(np.minimum(clear[1:], clear[:-1]).max())
    if drift > .12*length or (travel >= .16*length and lift < .006*length):
        reason = "sliding_foot"
    elif drift > .04*length:
        reason = "stance_unsteady"
    elif travel < .08*length or advance < .03*length:
        reason = "in_place"
    elif (travel < .16*length or consistent_lift < .012*length or land-off < max(3, math.ceil(.1*rate))
          or not .1*travel <= advance <= 1.7*travel or spike > .55*travel or pelvis_spike > .4*travel
          or carried < .4 or concurrent < .05):
        reason = "subtle_step"
    else:
        reason = "single_step"
    return _report(signals, reason, stepFoot=("left", "right")[foot], takeoffFrame=off+offset, landingFrame=land+offset,
                   swingLiftMetres=lift, swingTravelMetres=travel, stanceDriftMetres=drift)


def verify(row, incomplete):
    """Reject conflicting identities, fabricated windows and partial evidence at publication."""
    from motion_intent import missing as missing_intent
    item = row["intent"]
    values = item.get("signals", {})
    reasons = item.get("reasons")
    if (not isinstance(values, dict) or set(values) != set(missing_intent("step")["signals"]).union(EXTRA)
            or not isinstance(reasons, list) or len(reasons) != 1 or type(reasons[0]) is not str
            or reasons[0] not in RESULTS or "score" not in item
            or (item.get("status"), item["score"]) != RESULTS[reasons[0]]
            or type(item["score"]) is bool or incomplete and item != missing()):
        raise ValueError("Invalid single-step cue")
    metrics = row["metrics"]
    reason = reasons[0]
    complete = reason in ("single_step", "subtle_step", "stance_unsteady", "in_place", "sliding_foot")
    if not complete:
        if (any(values[key] is not None for key in EXTRA)
                or reason == "step_count" and metrics.get("steps") in (1, None)
                or reason == "apex_contact" and (metrics.get("steps") or 0) < 2
                or reason == "two_foot_takeoff" and metrics.get("steps") != 1):
            raise ValueError("Single-step cue disagrees with support")
        return
    a, b = values["takeoffFrame"], values["landingFrame"]
    if (metrics.get("steps") != 1 or metrics.get("stepFrames") != [b]
            or values["supportStatus"] != "estimated" or values["stepFoot"] not in ("left", "right")
            or type(a) is not int or type(b) is not int or not row["startFrame"]+2 <= a <= b-2 <= row["endFrame"]-4
            or any(type(values[k]) not in (int, float) or not math.isfinite(values[k]) or values[k] < 0
                   for k in EXTRA[3:])
            or reason == "single_step" and (min(values[k] for k in EXTRA[3:5]) <= 0 or b-a < 3)):
        raise ValueError("Invalid single-foot transfer evidence")
