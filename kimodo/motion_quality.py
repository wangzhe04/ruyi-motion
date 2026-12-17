"""Common generation and seam evidence. Frame indices refer to the original clip."""
import math


# Kept import-light for JSON schema discovery and preflight in the stdio process.
LIMITS = dict(maxRootStepMetres=10, peakRotationDegrees=180, maxContactStepMetres=5,
              maxContactDriftMetres=20, maxContactPathMetres=1000, maxPenetrationMetres=10,
              maxRootAcceleration=10000, peakAngularSpeedDegrees=5400)


def quality_policy(policy, samples):
    """Check quality budgets before creating a job or taking an accelerator lease."""
    mode = policy.get("mode", "strict")
    options = {"mode", "attempts", "groundMetres"}
    if mode == "per_candidate":
        options.update(("targetAccepted", "maxTotalSamples", "maxSeconds"))
    if mode not in ("strict", "per_candidate") or set(policy) - options - LIMITS.keys():
        raise ValueError("Unknown quality mode or incompatible quality options")
    limits = {k: v for k, v in policy.items() if k in LIMITS}
    if not limits or any(isinstance(v, bool) or not math.isfinite(v) or not 0 <= v <= LIMITS[k]
                         for k, v in limits.items()):
        raise ValueError("An explicit finite quality threshold is required")
    ground = policy.get("groundMetres")
    if "maxPenetrationMetres" in limits and ground is None:
        raise ValueError("Supply a groundMetres reference plane for penetration limits")
    if ground is not None and not -10000 <= ground <= 10000:
        raise ValueError("Invalid groundMetres")
    attempts = policy.get("attempts", 4 if mode == "per_candidate" else 1)
    target = policy.get("targetAccepted", samples)
    budget = policy.get("maxTotalSamples", attempts * samples)
    seconds = policy.get("maxSeconds")
    if (any(type(n) is not int for n in (samples, attempts, target, budget)) or not 1 <= samples <= 8
            or not 1 <= attempts <= 4 or not 1 <= target <= 8 or not max(samples, target) <= budget <= 32
            or target > samples * attempts or seconds is not None and not 1 <= seconds <= 86400):
        raise ValueError("Invalid or unreachable quality target, sample or time budget")
    return dict(mode=mode, limits=limits, groundMetres=ground, targetAccepted=target,
                maxTotalSamples=budget, maxSeconds=seconds, maxAttempts=attempts)


def contact_tracks(data, sk, start=0, end=None):
    """Normalize ankle/toe channels. Some SOMA sources also store toe-end contacts."""
    import numpy as np
    posed = data["posed_joints"]
    n = len(data["root_positions"])
    ids = list(sk.left_foot_joint_idx[:2]) + list(sk.right_foot_joint_idx[:2])
    if (posed.ndim != 3 or posed.shape[0] != n or posed.shape[2] != 3 or len(ids) != 4
            or min(ids) < 0 or max(ids) >= posed.shape[1]):
        raise ValueError("Foot tracks do not match the motion skeleton")
    feet = posed[start:end, ids].astype(float)
    if not np.isfinite(feet).all() or np.max(np.abs(feet)) > 1e5:
        raise ValueError("Invalid foot coordinates")
    labels = data.get("foot_contacts")
    if labels is None:
        return feet, None
    if labels.shape not in ((n, 4), (n, 6)) or not np.isfinite(labels).all():
        raise ValueError("Expected four (or six SOMA) foot contact tracks")
    mask = labels[start:end] > .5
    if mask.shape[1] == 6:
        mask = mask[:, [0, 1, 3, 4]]
    return feet, mask


def support_runs(mask):
    """Yield non-singleton [start, end) support intervals independently for each landmark."""
    import numpy as np
    for channel, column in enumerate(mask.T):
        transitions = np.flatnonzero(np.diff(np.r_[False, column, False]))
        for a, b in transitions.reshape(-1, 2):
            if b - a > 1:
                yield channel, int(a), int(b)


def contact_drift(feet, contact, start):
    """A slow, sustained slide can pass a per-frame bound. Never bridge an airborne gap."""
    import numpy as np
    worst = None
    path = net = 0.
    count = 0
    for channel, a, b in support_runs(contact):
        count += 1
        xz = feet[a:b, channel][:, [0, 2]]
        offsets = np.linalg.norm(xz - xz[0], axis=1)
        peak = int(offsets.argmax())
        if worst is None or offsets[peak] > worst["maxContactDriftMetres"]:
            worst = dict(maxContactDriftMetres=float(offsets[peak]), driftPeakFrame=start+a+peak,
                         driftChannel=int(channel), driftWindow=[start+a, start+b])
        path = max(path, float(np.linalg.norm(np.diff(xz, axis=0), axis=1).sum()))
        net = max(net, float(offsets[-1]))
    if worst:
        worst.update(maxContactPathMetres=path, maxContactNetMetres=net, supportRuns=count)
    return worst or {}


def evidence(data, sk, start=0, end=None, *, fps=30, ground=None):
    """Continuous frame pairs and per-channel pairs have different denominators."""
    import numpy as np
    p = data["root_positions"][start:end].astype(float)
    r = data["local_rot_mats"][start:end].astype(float)
    if (len(p) < 2 or len(r) != len(p) or not np.isfinite(p).all() or not np.isfinite(r).all()
            or np.max(np.abs(p)) > 1e5 or np.max(np.abs(r)) > 1.01):
        raise ValueError("Invalid evidence interval")
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    trace = np.sum(r[:-1] * r[1:], axis=(-2, -1))
    angles = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    def pair(i):
        a = start + int(i)
        return [a, a + 1]
    rot_frame, joint = np.unravel_index(angles.argmax(), angles.shape)
    if not 1 <= fps <= 240 or ground is not None and not -10000 <= ground <= 10000:
        raise ValueError("Invalid evidence frame rate or ground")
    report = dict(maxRootStepMetres=float(step.max()), peakPair=pair(step.argmax()),
                  peakRotationDegrees=float(angles.max()), rotationPeakPair=pair(rot_frame),
                  rotationJoint=int(joint), contactPairs=0, contactChannelPairs=0,
                  peakAngularSpeedDegrees=float(angles.max()) * fps,
                  maxRootAcceleration=None, accelerationFrame=None,
                  maxContactStepMetres=None, contactPeakPair=None, minFootHeightMetres=None,
                  maxContactDriftMetres=None, maxContactNetMetres=None, maxContactPathMetres=None,
                  supportRuns=0, groundMetres=ground, maxPenetrationMetres=None)
    if len(p) >= 3:
        acceleration = np.linalg.norm(np.diff(p, n=2, axis=0), axis=1) * fps**2
        report.update(maxRootAcceleration=float(acceleration.max()),
                      accelerationFrame=int(acceleration.argmax()) + start + 1)
    if sk is None or "posed_joints" not in data:
        return report
    feet, contact = contact_tracks(data, sk, start, end)
    report["minFootHeightMetres"] = float(feet[..., 1].min())
    if ground is not None:
        i, j = np.unravel_index(feet[..., 1].argmin(), feet.shape[:2])
        penetration = max(0., ground - report["minFootHeightMetres"])
        report.update(maxPenetrationMetres=penetration)
        if penetration:
            report.update(penetrationFrame=int(i)+start, penetrationChannel=int(j))
    if contact is None:
        return report
    both = contact[:-1] & contact[1:]
    report.update(contactPairs=int(both.any(axis=1).sum()), contactChannelPairs=int(both.sum()))
    if both.any():
        distances = np.linalg.norm(np.diff(feet[..., [0, 2]], axis=0), axis=-1)
        i, j = np.unravel_index(np.where(both, distances, -1).argmax(), distances.shape)
        report.update(maxContactStepMetres=float(distances[i, j]), contactPeakPair=pair(i),
                      contactPeakChannel=int(j))
        report.update(contact_drift(feet, contact, start))
    return report
