"""Phase-local gesture cues on reconstructed FK. No gaze, finger pose or intent recognition."""
import math

KINDS = ("stop-hand", "wave", "lower-hand", "look-up", "point")
HANDS = ("left", "right")
HUMANS = ("smplx22", "somaskel30", "somaskel77")
REASONS = dict(zip(KINDS, ("sustained_raise", "lateral_reversals", "sustained_drop", "head_pitch",
                           "forward_extension")))
GESTURE = dict(type="string", enum=list(KINDS),
               description="Advisory body-relative pose evidence. No inference about fingers, gaze or emotion.")
HAND = dict(type="string", enum=list(HANDS), description="Default right. Omit for look-up.")


def validate(phase):
    if "gesture" in phase and phase["gesture"] not in KINDS:
        raise ValueError("Unknown phase gesture")
    if "hand" in phase and (phase["hand"] not in HANDS or phase.get("gesture") in (None, "look-up")):
        raise ValueError("Choose a left or right hand for an arm gesture only")


def missing(kind, hand, reason):
    return dict(kind=kind, hand=None if kind == "look-up" else hand, status="inconclusive", reason=reason, metrics={})


def _unit(v):
    import numpy as np
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or (length <= 1e-6).any():
        raise ValueError("Missing gesture axis")
    return v/length


def _dot(a, b):
    import numpy as np
    return np.sum(a*b, axis=-1)


def _basis(points, names, smplx):
    """Left, up and forward move with the torso, not with the camera or root."""
    import numpy as np
    left, right, neck, hip_l, hip_r = (("left_shoulder", "right_shoulder", "neck", "left_hip", "right_hip")
                                       if smplx else ("LeftArm", "RightArm", "Neck1", "LeftLeg", "RightLeg"))
    l, r, n, a, b = (points[..., names.index(name), :] for name in (left, right, neck, hip_l, hip_r))
    up = _unit(n-(a+b)*.5)
    lateral = _unit(l-r)
    if (abs(_dot(lateral, up)) > .95).any():
        raise ValueError("Shoulder axis is unreliable")
    front = _unit(np.cross(lateral, up))
    return np.cross(up, front), up, front


def _axis(data, index, neutral):
    import numpy as np
    rotations = data.get("global_rot_mats")
    if rotations is None or rotations.shape != data["posed_joints"].shape+(3,):
        return None
    matrices = rotations[:, index]
    if (not np.isfinite(matrices).all() or np.min(np.linalg.det(matrices)) < .998
            or np.max(np.abs(matrices.transpose(0, 2, 1) @ matrices-np.eye(3))) > .002):
        return None
    return matrices @ neutral


def _runs(mask):
    import numpy as np
    change = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in change.reshape(-1, 2)]


def _longest(mask):
    return max(_runs(mask), key=lambda span: span[1]-span[0], default=(0, 0))


def _peak(values, start, end):
    """Use a witness inside the selected hold, even if a separate twitch is higher."""
    return start+int(values[start:end].argmax()) if end > start else int(values.argmax())


def _stable(values, fps):
    """Require a low-speed neighbourhood, without copying the next phase's first sample."""
    import numpy as np
    speed = np.linalg.norm(np.diff(values, axis=0), axis=1)*fps
    return np.maximum(np.r_[0., speed], np.r_[speed, 0.]) <= 1.5


def _turns(x, fps):
    """Count alternating lateral sweeps after median filtering and an excursion dead band."""
    import numpy as np
    if len(x) < 3:
        return 0
    filtered = np.median(np.stack([x[:-2], x[1:-1], x[2:]]), axis=0)
    gap = max(2, math.ceil(.065*fps))
    sign, turns = 0, 0
    high = low = 0
    for i, v in enumerate(filtered):
        if v > filtered[high]:
            high = i
        if v < filtered[low]:
            low = i
        if sign >= 0 and i-high >= gap and filtered[high]-v >= .15:
            turns += int(sign > 0)
            sign, low = -1, i
        elif sign <= 0 and i-low >= gap and v-filtered[low] >= .15:
            turns += int(sign < 0)
            sign, high = 1, i
    return turns


def _head(data, names, rest, basis, fps, start):
    import numpy as np
    # The neutral eye pair calibrates a forward axis attached to the head.
    # Eye rotations, eye movements and the direction of gaze are not used.
    if not all(k in names for k in ("Head", "LeftEye", "RightEye")):
        return None
    head, a, b = (names.index(k) for k in ("Head", "LeftEye", "RightEye"))
    _, up0, forward0 = _basis(rest, names, False)
    face = .5*(rest[a]+rest[b])-rest[head]
    face = face-_dot(face, up0)*up0
    if (np.linalg.norm(rest[a]-rest[b]) < .005 or np.linalg.norm(face) < .005
            or _dot(_unit(face), forward0) < .7):
        return None
    facing = _axis(data, head, _unit(face))
    if facing is None:
        return None
    pitch = np.degrees(np.arcsin(np.clip(_dot(facing, basis[1]), -1., 1.)))
    raised = (pitch >= 18.) & (facing[:, 1] >= math.sin(math.radians(8.)))
    a, b = _longest(raised)
    hold = b-a
    peak = _peak(pitch, a, b)
    if hold >= max(4, math.ceil(.23*fps), math.ceil(.18*len(pitch))):
        status, reason = "supported", "head_pitch"
    elif raised.any():
        status, reason = "weak", "transient"
    elif pitch.max() > 8.:
        status, reason = "weak", "partial_cues"
    else:
        status, reason = "conflict", "no_match"
    return status, reason, dict(peakFrame=start+peak, holdFrames=hold, peakPitchDegrees=round(float(pitch[peak]), 6))


def _arm(data, names, rest, basis, fps, start, kind, hand, smplx):
    import numpy as np
    xyz = data["posed_joints"]
    joints = ([hand+"_"+key for key in ("shoulder", "elbow", "wrist")] if smplx else
              [hand.title()+key for key in ("Arm", "ForeArm", "Hand")])
    a, b, c = (names.index(k) for k in joints)
    upper, lower = np.linalg.norm(rest[a]-rest[b]), np.linalg.norm(rest[b]-rest[c])
    length = upper+lower
    if not np.isfinite(length) or min(upper, lower) < 1e-5:
        raise ValueError("Missing arm reference")
    arm = (xyz[:, c]-xyz[:, a])/length
    forearm = (xyz[:, c]-xyz[:, b])/length
    if not np.isfinite(arm).all() or not np.isfinite(forearm).all():
        raise ValueError("Missing arm tracks")
    side, up, _ = basis
    local = np.stack([_dot(arm, v) for v in basis], axis=1)
    x, height, forward = local.T
    reach = np.linalg.norm(local, axis=1)
    palm = None
    tip = hand.title()+"HandMiddleEnd"
    if not smplx and tip in names:
        # A rigid wrist direction measured from the neutral skeleton. No
        # articulated finger positions or inferred palm shape enter the test.
        neutral = rest[names.index(tip)]-rest[c]
        if .05*length <= np.linalg.norm(neutral) <= .55*length:
            palm = _axis(data, c, neutral)
    hand_up = _dot(_unit(palm), up) if palm is not None else None
    lateral = x if palm is None else x+_dot(palm, side)/length
    raised = _dot(forearm, up) >= .15
    if hand_up is not None:
        raised |= hand_up >= .45
    stable = _stable(local, fps)
    n = len(arm)
    hold_min = max(4, math.ceil(.23*fps), math.ceil(.18*n))
    high = (height >= -.15) & raised
    # Treat raises separately. A static hold cannot hide a shorter wave,
    # and isolated pulses cannot be added together to manufacture one.
    wave_min = max(8, math.ceil(.38*fps))
    def sweep(a, b):
        turns = _turns(lateral[a:b], fps)
        span = float(np.ptp(lateral[a:b]))
        return b-a >= wave_min and turns >= 2 and span >= .24, b-a, turns, span, a
    waving, duration, turns, span, raised_at = max((sweep(a, b) for a, b in _runs(high)),
                                                  default=(False, 0, 0, 0., 0))
    edge = max(2, math.ceil(.16*n))
    first, last = float(np.median(height[:edge])), float(np.median(height[-edge:]))
    drop = first-last
    peak = int(height.argmax())
    if kind == "wave":
        hold, match = duration, waving
        transient = 0 < hold < wave_min
        partial = hold > 0 and (turns > 0 or span >= .15)
        peak = _peak(height, raised_at, raised_at+hold)
    elif kind == "stop-hand":
        pose = (height >= -.23) & (forward >= .32) & raised
        a, b = _longest(pose & stable)
        hold = b-a
        match = hold >= hold_min and not waving
        transient = pose.any() and hold < hold_min
        partial = (not waving and (height >= -.3).any() and forward.max() >= .25)
        peak = _peak(height, a, b)
    elif kind == "point":
        pose = (height >= -.33) & (forward >= .55) & (reach >= .9) & ~raised
        a, b = _longest(pose & stable)
        hold = b-a
        peak = _peak(forward, a, b)
        match = hold >= hold_min
        transient = pose.any() and hold < hold_min
        partial = ((reach >= .8) & (forward >= .45)).any()
    else:
        low = (height <= -.35) & stable
        hold = next((v-u for u, v in _runs(low) if v == n), 0)
        peak = _peak(-height, n-hold, n)
        changes = abs(np.diff(height))
        smooth = changes.max() <= .32*drop and drop >= .6*changes.sum()
        match = first >= -.15 and last <= -.35 and drop >= .48 and smooth and hold >= hold_min
        transient = drop >= .48 and not match and (not smooth or hold < hold_min)
        partial = drop >= .25
    if match:
        status, reason = "supported", REASONS[kind]
    elif transient:
        status, reason = "weak", "transient"
    elif partial:
        status, reason = "weak", "partial_cues"
    else:
        status, reason = "conflict", "no_match"
    metrics = dict(peakFrame=start+peak, holdFrames=hold, reversals=turns,
                   maxHeight=round(float(height.max()), 6), maxForward=round(float(forward.max()), 6),
                   maxReach=round(float(reach.max()), 6), heightDrop=round(drop, 6), lateralSpan=round(span, 6),
                   handUp=None if hand_up is None else round(float(hand_up[peak]), 6))
    return status, reason, metrics


def measure(data, sk, fps, kind, *, hand="right", start=0, estimated=False):
    """Provide conservative evidence on the named side; never substitute the opposite arm."""
    import numpy as np
    if kind not in KINDS or hand not in HANDS:
        raise ValueError("Invalid gesture or hand")
    if estimated:
        return missing(kind, hand, "estimated_source")
    if sk.name not in HUMANS:
        return missing(kind, hand, "unsupported_skeleton")
    n = len(data["root_positions"])
    minimum = .45 if kind in ("wave", "lower-hand") else .32
    if n < 8 or (n-1)/fps < minimum:
        return missing(kind, hand, "insufficient_samples")
    xyz = data.get("posed_joints")
    if xyz is None:
        return missing(kind, hand, "missing_reference")
    try:
        names, rest = sk.bone_order_names, sk.neutral_joints.numpy().astype(float)
        if (xyz.shape != (n, len(names), 3) or rest.shape != (len(names), 3)
                or not np.isfinite(rest).all()):
            return missing(kind, hand, "missing_reference")
        smplx = sk.name == "smplx22"
        basis = _basis(xyz, names, smplx)
        if kind == "look-up":
            head = _head(data, names, rest, basis, fps, start)
            if head is None:
                return missing(kind, hand, "head_orientation_unknown")
            status, reason, metrics = head
        else:
            status, reason, metrics = _arm(data, names, rest, basis, fps, start, kind, hand, smplx)
            if status != "supported":
                other = "left" if hand == "right" else "right"
                if _arm(data, names, rest, basis, fps, start, kind, other, smplx)[0] == "supported":
                    status, reason = "conflict", "opposite_hand"
    except (KeyError, ValueError, AttributeError, IndexError, TypeError):
        return missing(kind, hand, "missing_reference")
    return dict(kind=kind, hand=None if kind == "look-up" else hand, status=status, reason=reason, metrics=metrics)


def verify(row, phase, incomplete):
    """Require a side, a supported explanation and source-frame witnesses before delivery."""
    kind = phase["gesture"]
    head = kind == "look-up"
    hand = None if head else phase.get("hand", "right")
    reasons = {"supported": (REASONS[kind],), "weak": ("partial_cues", "transient"),
               "conflict": ("no_match",) if head else ("no_match", "opposite_hand"),
               "inconclusive": ("window_outside_motion", "insufficient_samples", "estimated_source",
                                "unsupported_skeleton", "missing_reference", "head_orientation_unknown")}
    if (not isinstance(row, dict) or set(row) != {"kind", "hand", "status", "reason", "metrics"}
            or row["kind"] != kind or row["hand"] != hand or row["reason"] not in reasons.get(row["status"], ())
            or row["reason"] == "head_orientation_unknown" and not head
            or (row["reason"] == "window_outside_motion") != incomplete):
        raise ValueError("Inconsistent gesture identity or reason")
    metrics = row["metrics"]
    if row["status"] == "inconclusive":
        if metrics != {}:
            raise ValueError("Unobserved gestures cannot have measured evidence")
        return
    keys = {"peakFrame", "holdFrames"}
    keys.update(("peakPitchDegrees",) if head else (
        "reversals", "maxHeight", "maxForward", "maxReach", "heightDrop", "lateralSpan", "handUp"))
    start, end = phase["startFrame"], phase["endFrame"]
    if (not isinstance(metrics, dict) or set(metrics) != keys
            or any((type(value) not in (float, int) or not math.isfinite(value))
                   and not (key == "handUp" and value is None) for key, value in metrics.items())
            or type(metrics["peakFrame"]) is not int or not start <= metrics["peakFrame"] < end
            or type(metrics["holdFrames"]) is not int or not 0 <= metrics["holdFrames"] <= end-start
            or head and abs(metrics["peakPitchDegrees"]) > 90.
            or not head and (type(metrics["reversals"]) is not int or not 0 <= metrics["reversals"] < end-start
                             or metrics["handUp"] is not None and abs(metrics["handUp"]) > 1.
                             or metrics["maxReach"] < 0. or metrics["lateralSpan"] < 0.)):
        raise ValueError("Invalid gesture measurements")
