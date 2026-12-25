"""Optional CPU audition cues. Only caller-provided numerical criteria are hard gates.

These are ranking heuristics in a canonical rig, not action recognition. Never
infer author intent, ground reaction forces or a universal speed for a gait.
"""
from motion_rules import AUDITION

ACTIVITIES = ("idle", "walk", "run", "turn", "stop", "jump", "slide")
ORDER = tuple(AUDITION.cues)
RULES = {
    "startSpeedMin": (0, 1000, "startSpeedMetresPerSecond", "measurements", "min"),
    "endSpeedMax": (0, 1000, "endSpeedMetresPerSecond", "measurements", "max"),
    "brakingMinFraction": (0, 1, "brakingFraction", "measurements", "min"),
    "sidewaysMinFraction": (0, 1, "sidewaysFraction", "measurements", "min"),
    "forwardMinFraction": (-1, 1, "forwardFraction", "measurements", "min"),
    "forwardMaxFraction": (-1, 1, "forwardFraction", "measurements", "max"),
    "apexMinMetres": (0, 1000, "apexMetres", "measurements", "min"),
    "absTurnMinDegrees": (0, 36000, "absTurnDegrees", "measurements", "min"),
}
_SIGNALS = ("startSpeedMetresPerSecond", "middleSpeedMetresPerSecond", "endSpeedMetresPerSecond",
            "brakingFraction", "apexMetres", "sidewaysFraction", "absTurnDegrees", "footLiftMetres",
            "stepAlternations", "doubleSupportFraction", "forwardFraction")
DESCRIPTIONS = {
    "startSpeedMin": "Minimum mean horizontal root speed over the first 20% of elapsed time, in m/s.",
    "endSpeedMax": "Maximum mean horizontal root speed over the last 20% of elapsed time, in m/s.",
    "brakingMinFraction": "Minimum fraction lost between those speeds, clamped to 0–1. Undefined at zero start.",
    "sidewaysMinFraction": "Minimum absolute net sideways travel in the moving hip frame divided by horizontal path.",
    "forwardMinFraction": "Minimum signed forward travel in the moving hip frame / horizontal path. "
                          "+1 forward, -1 backward, 0 lateral or balanced. Inconclusive for tiny motion.",
    "forwardMaxFraction": "Maximum signed travel fraction. Set a negative limit for backward travel. "
                          "Ambiguous heading or insufficient motion is inconclusive.",
    "apexMinMetres": "Minimum root elevation above the higher of the first and last root positions.",
    "absTurnMinDegrees": "Minimum absolute net change of unwrapped hip heading in degrees, either direction.",
}


def _blank():
    return dict.fromkeys(_SIGNALS) | {"supportStatus": "unavailable"}


def missing(activity, signals=None):
    return dict(activity=activity, status="inconclusive", score=None, signals=signals or _blank(),
                reasons=["missing_evidence"])


def _ramp(value, low, high):
    """Smooth preference band, never an acceptance limit."""
    return float(max(0., min(1., (value-low)/(high-low))))


def _leg_length(sk):
    import numpy as np
    if sk.name not in ("smplx22", "somaskel30", "somaskel77"):
        return None
    rest = sk.neutral_joints.numpy().astype(float)
    lengths = []
    for group in (sk.left_foot_joint_idx, sk.right_foot_joint_idx):
        ankle = int(group[0])
        knee = int(sk.joint_parents[ankle])
        hip = int(sk.joint_parents[knee])
        lengths.append(np.linalg.norm(rest[ankle]-rest[knee])+np.linalg.norm(rest[knee]-rest[hip]))
    return float(np.mean(lengths)) if np.isfinite(lengths).all() and min(lengths) > 1e-5 else None


def _fifths(speed):
    """Equal elapsed time, including partial boundary intervals. Avoid rounding bias at odd lengths."""
    import numpy as np
    if len(speed) < 10:
        return None
    distance = np.r_[0., np.cumsum(speed, dtype=float)]
    grid = np.linspace(0., len(speed), 6)
    return np.diff(np.interp(grid, np.arange(len(distance)), distance))*5./len(speed)


def _alternations(lead):
    """Count persistent changes in which foot leads. Ignore chatter around a narrow neutral band."""
    import numpy as np
    signs = np.where(abs(lead) > .12, np.sign(lead), 0.)
    stable = signs[1:][(signs[1:] == signs[:-1]) & (signs[1:] != 0)]
    return int(np.count_nonzero(np.diff(stable)))


STEP_CONTEXT = "source_2off_2on_v1"
# Predicted contact labels can drop out at a seam or in a settled stance. A footfall needs
# the same foot to have left the floor or to have travelled, looking back at most one second.
# A long slide still counts, so that a dragged foot is reported instead of hidden.
_STEP_LIFT_METRES = .01
_STEP_TRAVEL_METRES = .1
_STEP_LOOKBACK = 30


def _moved(feet, contact, onset, side):
    """Whether one foot was raised or transferred between its last support and this landing."""
    import numpy as np
    off = onset
    while off > 0 and onset-off < _STEP_LOOKBACK and not contact[off-1, side]:
        off -= 1
    path = feet[max(0, off-1):onset+1, 2*side:2*side+2]
    lift = path[:, :, 1].max(axis=0)-path[[0, -1], :, 1].min(axis=0)
    travel = np.linalg.norm((path[-1]-path[0])[:, [0, 2]], axis=1)
    return bool(lift.max() > _STEP_LIFT_METRES or travel.max() > _STEP_TRAVEL_METRES)


def step_events(data, sk, *, estimated=False, offset=0, source=None):
    """Stable support onsets, excluding opening stance. Simultaneous footfalls count once."""
    import numpy as np
    from motion_quality import contact_evidence, contact_tracks
    feet, labels = contact_tracks(data, sk)
    status = contact_evidence(labels, "fk_velocity_height")["status"]
    result = dict(steps=None, stepFrames=[], stepSupportStatus=status)
    if source is not None:
        result["stepContext"] = STEP_CONTEXT
    if (status != "estimated" or estimated or len(labels) < 4
            or sk.name not in ("smplx22", "somaskel30", "somaskel77")):
        return result
    begin, end = offset, offset+len(labels)
    # Local indices of the samples used only to look back for a lift.
    history, lead = labels, 0
    if source is not None:
        # Use only the neighbouring support samples needed for a 2-off,
        # 2-on transition. Its first contact frame owns the event.
        begin = max(0, offset-2)
        _, labels = contact_tracks(source, sk, begin, end+1)
        if labels is None or begin+len(labels) < end:
            return dict(result, stepSupportStatus="unavailable")
        earlier = max(0, begin-_STEP_LOOKBACK)
        feet, history = contact_tracks(source, sk, earlier, end+1)
        lead = begin-earlier
    contact = labels.reshape(len(labels), 2, 2).any(axis=2)
    history = history.reshape(len(history), 2, 2).any(axis=2)
    onset = ~contact[:-3] & ~contact[1:-2] & contact[2:-1] & contact[3:]
    for row, side in np.argwhere(onset):
        onset[row, side] = _moved(feet, history, int(row)+2+lead, int(side))
    frames = np.flatnonzero(onset.any(axis=1))+2+begin
    if source is not None:
        # A partial change at the physical source edge cannot prove zero
        # steps. Opening stance by itself is still excluded as before.
        if ((begin == 0 and offset <= 1 and (~contact[0] & contact[1] & contact[2]).any())
                or (end == len(source["root_positions"]) and
                    (~contact[-3] & ~contact[-2] & contact[-1]).any())):
            return dict(result, stepSupportStatus="unavailable")
        frames = frames[(frames >= offset) & (frames < end)]
    result.update(steps=len(frames), stepFrames=frames[:12].tolist())
    return result


def measure(data, sk, fps, *, estimated=False, ground=None):
    """Read the same immutable, source-rate FK as scene, grip and reference checks."""
    import numpy as np
    from motion_quality import contact_evidence, contact_tracks, heading_tracks
    p = data["root_positions"]
    feet, labels = contact_tracks(data, sk)
    n = len(p)
    seconds = (n-1)/fps
    delta = np.diff(p[:, [0, 2]], axis=0)
    step = np.linalg.norm(delta, axis=1)
    path = float(step.sum())
    windows = _fifths(step*fps)
    signals = _blank()
    result = dict(signals=signals, ready=False)
    if windows is not None:
        start, middle, end = (float(windows[i]) for i in (0, 2, 4))
        signals.update(startSpeedMetresPerSecond=start, middleSpeedMetresPerSecond=middle,
                       endSpeedMetresPerSecond=end,
                       brakingFraction=max(0., min(1., 1.-end/start)) if start > 1e-6 else None)
    y = p[:, 1]
    apex = y.max()-max(y[0], y[-1])
    signals["apexMetres"] = float(apex)
    support = contact_evidence(labels, "fk_velocity_height")["status"]
    signals["supportStatus"] = support
    if support == "estimated":
        signals["doubleSupportFraction"] = float(np.mean(labels[:, :2].any(axis=1) & labels[:, 2:].any(axis=1)))
    length = _leg_length(sk)
    if length is None or estimated:
        return result
    bottom = feet[:, :, 1].min(axis=1)
    lifted = bottom-max(bottom[0], bottom[-1])
    signals["footLiftMetres"] = float(lifted.max())
    heading = heading_tracks(data, sk)
    if heading is None:
        return result
    side, yaw = heading
    forward = np.column_stack((side[:, 1], -side[:, 0]))
    excursion = float(np.linalg.norm(p[:, [0, 2]]-p[0, [0, 2]], axis=1).max())
    if path >= .1*length and excursion >= .05*length:
        fraction = float(np.clip(np.sum(delta*forward[:-1])/path, -1., 1.))
        signals["forwardFraction"] = 0. if abs(fraction) < 1e-12 else fraction
    turn = float(abs(yaw[-1]-yaw[0]))
    signals["absTurnDegrees"] = turn
    lateral = np.sum(delta*side[:-1], axis=1)
    if path > 1e-6:
        signals["sidewaysFraction"] = min(1., float(abs(lateral.sum())/path))
    if windows is None or seconds < .35:
        return result
    # Foot lead in a moving heading frame stays comparable across world yaw.
    centers = feet.reshape(n, 2, 2, 3).mean(axis=2)[:, :, [0, 2]]
    local = np.sum((centers-p[:, None, [0, 2]])*forward[:, None], axis=-1)
    lead = local[:, 0]-local[:, 1]
    changes = _alternations(lead/length)
    signals["stepAlternations"] = changes
    # Lateral translation must be accompanied by at least one low moving foot.
    # The estimate describes direction and height, not actual floor friction.
    heights = feet[:, :, 1].reshape(n, 2, 2).min(axis=2)
    low = heights < np.percentile(bottom, 5)+.09*length
    # Repeatedly crossing one stationary leg can mimic alternating steps.
    # Also check that a low foot counters some of the current root motion.
    # The latter works for backward travel and skips airborne intervals.
    swing = np.ptp(local, axis=0)/length
    bilateral = min(swing) >= max(.08, .15*max(swing))
    near = low[:-1] & low[1:]
    moving = near.any(axis=1) & (step*fps > .03*length)
    relative = np.diff(centers, axis=0)-delta[:, None, :]
    counters = (-np.sum(relative*delta[:, None], axis=-1) >= .3*step[:, None]**2) & near
    traction = moving.sum() >= 2 and counters[moving].any(axis=1).mean() >= .5
    feet_quiet = (max(swing) <= .35 and np.ptp(heights, axis=0).max() <= .3*length
                  and abs(heights[:, 0]-heights[:, 1]).max() <= .25*length)
    # An explicit ground plane is optional. Do not reinterpret floor-free
    # motion, and do not modify source support tracks used by other stages.
    floor_conflict = ground is not None and (bottom.min() > ground+.2*length
                                             or bottom.max() < ground-.2*length)
    dx = np.sum(np.diff(centers, axis=0)*side[:-1, None], axis=-1)
    follows = np.maximum(0., dx*np.sign(lateral[:, None]))*(low[:-1] & low[1:])
    glide = np.minimum(abs(lateral), follows.max(axis=1)).sum()/max(path, 1e-6)
    # Corroborate an upward excursion with feet lifting at the same time and
    # supported samples on either side. A single discontinuous frame is weak.
    airborne = ((y-max(y[0], y[-1]) > .06*length) & (lifted > .05*length))
    span = np.flatnonzero(airborne[1:] & airborne[:-1])
    contact = labels if ground is None or labels is None else (labels & (feet[:, :, 1] >= ground-.2*length))
    landed = (support == "estimated" and len(span) > 0 and bool(contact[:span[0]].any())
              and bool(contact[span[-1]+2:].any()))
    entry = step[:max(2, (n-1)//5)]*fps
    sustained = (start > 1e-6 and np.mean(entry >= .35*start) >= .5)
    return dict(signals=signals, ready=True, length=length, path=path, duration=seconds,
                plausibleSteps=bool(bilateral and traction), feetQuiet=bool(feet_quiet),
                floorConflict=bool(floor_conflict),
                windows=windows, cadence=changes/seconds, glide=float(glide), landed=landed,
                sustained=bool(sustained), excursion=excursion,
                verticalRange=float(np.ptp(y)), yawTravel=float(abs(np.diff(yaw)).sum()))


def assess(activity, evidence):
    """Separate movement cues from actor-specific requirements and human approval."""
    if activity not in ACTIVITIES:
        raise ValueError("Unknown motion intent")
    s = evidence["signals"]
    compact = {k: round(v, 6) if type(v) is float else v for k, v in s.items()}
    if not evidence["ready"]:
        return missing(activity, compact)
    length = evidence["length"]
    distance = evidence["path"]/length
    pace = distance/evidence["duration"]
    windows = evidence["windows"]/length
    start, end = float(windows[0]), float(windows[-1])
    # Soft widths in leg lengths and seconds. They affect ranking only. A high
    # cue requires agreement of several observations, never one velocity test.
    travel = min(_ramp(distance, .18, 1.), _ramp(pace, .08, .45))
    cycle = _ramp(s["stepAlternations"], 0., 2.)
    quick = min(_ramp(pace, 1.8, 3.5), _ramp(evidence["cadence"], 1.7, 3.))
    braking = min(_ramp(s["brakingFraction"] or 0., .2, .8), _ramp(start, .25, 1.),
                  1.-_ramp(end, .3, 1.4), _ramp((start-end)/max(.01, float(max(windows))), .2, .75))
    turn = min(_ramp(s["absTurnDegrees"], 10., 60.),
               _ramp(s["absTurnDegrees"]/max(evidence["yawTravel"], .1), .2, .8))
    arc = min(_ramp(s["apexMetres"]/length, .035, .2), _ramp(s["footLiftMetres"]/length, .04, .2))
    sideways = _ramp(s["sidewaysFraction"] or 0., .45, .8)
    support = s["supportStatus"] == "estimated"
    if activity == "idle":
        value = min(1.-travel, 1.-turn, 1.-cycle, 1.-_ramp(evidence["verticalRange"]/length, .06, .25),
                    1.-_ramp(evidence["excursion"]/length, .2, .7))
        reasons = ["quiet_root" if value >= .7 else "travelling" if travel > .5 else "weak_cues"]
        if not support:
            value = min(value, .6)
    elif activity in ("walk", "run"):
        value = min(travel, cycle, quick if activity == "run" else 1.-quick, 1.-braking, 1.-arc)
        reasons = ["alternating_steps" if cycle else "no_alternation",
                   "travelling" if travel >= .5 else "little_travel"]
        if braking >= .5:
            reasons.append("slowing")
        elif travel >= .5:
            reasons.append("fast_pace" if quick >= .5 else "steady_pace")
        # A treadmill cycle could be appropriate in place. Do not reject that
        # interpretation outright when root travel is the only missing cue.
        if cycle >= .5 and travel < .25 and not arc:
            value = .35
    elif activity == "stop":
        value = min(travel, braking)
        reasons = ["travelling" if travel >= .5 else "little_travel",
                   "slowing" if braking >= .5 else "still_moving" if end > .3 else "weak_cues"]
        if not evidence["sustained"] or (not cycle and evidence["verticalRange"] < .01*length):
            # A one-frame jump in position or a perfectly rigid sliding rig
            # gives little evidence of performed braking.
            if value >= .7:
                reasons.append("weak_cues")
            value = min(value, .6)
    elif activity == "turn":
        value = turn
        reasons = ["clear_turn" if turn >= .7 else "little_turn" if s["absTurnDegrees"] < 20. else "weak_cues"]
    elif activity == "jump":
        value = arc if evidence["landed"] else min(arc, .6)
        reasons = ["lift_and_land" if value >= .7 else "little_lift" if arc < .25 else "weak_cues"]
    else:
        value = min(travel, sideways, _ramp(evidence["glide"], .05, .45), 1.-arc)
        reasons = ["travelling" if travel >= .5 else "little_travel",
                   "lateral_motion" if sideways >= .5 else "little_lateral"]
        if travel >= .5 and sideways >= .5 and value < .7:
            reasons.append("weak_cues")
        if not support:
            value = min(value, .6)
    if value >= .7 and (evidence["floorConflict"] or (activity == "idle" and not evidence["feetQuiet"])
                        or (activity in ("walk", "run") and not evidence["plausibleSteps"])):
        value = .6
        reasons = (reasons[:2] if activity in ("walk", "run") else []) + ["weak_cues"]
    if not support:
        reasons.append("support_uncertain")
    score = round(float(value)*100., 3)
    status = next((name for name, least in AUDITION.cueScore.items() if score >= least), "conflict")
    return dict(activity=activity, status=status, score=score, signals=compact, reasons=reasons)
