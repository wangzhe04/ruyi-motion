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


def contact_evidence(labels, source):
    """Describe coverage, without interpreting sparse or missing labels as a clean stance."""
    import numpy as np
    if labels is None:
        return dict(source="unavailable", status="unavailable", supportedFrames=None,
                    sustainedFrames=None, coverage=None, longestRunFrames=None)
    supported = int(labels.any(axis=1).sum())
    longest = int(bool(supported))
    sustained = np.zeros(len(labels), dtype=bool)
    for _, a, b in support_runs(labels):
        longest = max(longest, b-a)
        if b-a >= 3:
            sustained[a:b] = True
    count = int(sustained.sum())
    status = "no_support" if not supported else "sparse" if count < max(3, math.ceil(len(labels)*.1)) else "estimated"
    return dict(source=source, status=status, supportedFrames=supported, sustainedFrames=count,
                coverage=supported/len(labels), longestRunFrames=longest)


def insufficient_contact(metrics, name):
    return name.startswith("maxContact") and metrics["contactEvidence"]["status"] != "estimated"


def contact_drift(feet, contact, start):
    """A slow, sustained slide can pass a per-frame bound. Never bridge an airborne gap."""
    import numpy as np
    worst = None
    path = net = 0.
    path_window = None
    count = 0
    for channel, a, b in support_runs(contact):
        count += 1
        xz = feet[a:b, channel][:, [0, 2]]
        offsets = np.linalg.norm(xz - xz[0], axis=1)
        peak = int(offsets.argmax())
        if worst is None or offsets[peak] > worst["maxContactDriftMetres"]:
            worst = dict(maxContactDriftMetres=float(offsets[peak]), driftPeakFrame=start+a+peak,
                         driftChannel=int(channel), driftWindow=[start+a, start+b])
        distance = float(np.linalg.norm(np.diff(xz, axis=0), axis=1).sum())
        if path_window is None or distance > path:
            path, path_window = distance, [start+a, start+b]
        net = max(net, float(offsets[-1]))
    if worst:
        worst.update(maxContactPathMetres=path, pathWindow=path_window, maxContactNetMetres=net, supportRuns=count)
    return worst or {}


def evidence(data, sk, start=0, end=None, *, fps=30, ground=None, contact_source="fk_velocity_height"):
    """Continuous frame pairs and per-channel pairs have different denominators."""
    import numpy as np
    p = data["root_positions"][start:end].astype(float)
    r = data["local_rot_mats"][start:end].astype(float)
    if (len(p) < 2 or len(r) != len(p) or not np.isfinite(p).all() or not np.isfinite(r).all()
            or np.max(np.abs(p)) > 1e5 or np.max(np.abs(r)) > 1.01):
        raise ValueError("Invalid evidence interval")
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    # atan2 avoids spurious motion on a constant, float32-quantized orientation.
    delta = r[:-1].swapaxes(-1, -2) @ r[1:]
    trace = np.trace(delta, axis1=-2, axis2=-1)
    twist = delta[..., (2, 0, 1), (1, 2, 0)] - delta[..., (1, 2, 0), (2, 0, 1)]
    angles = np.degrees(np.arctan2(np.linalg.norm(twist, axis=-1), trace-1.))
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
                  supportRuns=0, groundMetres=ground, maxPenetrationMetres=None,
                  contactEvidence=contact_evidence(None, contact_source))
    if len(p) >= 3:
        acceleration = np.linalg.norm(np.diff(p, n=2, axis=0), axis=1) * fps**2
        report.update(maxRootAcceleration=float(acceleration.max()),
                      accelerationFrame=int(acceleration.argmax()) + start + 1)
    if sk is None or "posed_joints" not in data:
        return report
    feet, contact = contact_tracks(data, sk, start, end)
    report["contactEvidence"] = contact_evidence(contact, contact_source)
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


def foot_indices(sk):
    return list(sk.left_foot_joint_idx[:2]) + list(sk.right_foot_joint_idx[:2])


def pose_tracks(r, p, sk, fps, ground=None):
    """Derive evidence from rotations and root motion. Never trust a stale auxiliary FK channel."""
    import numpy as np
    import torch
    global_r, local_xyz, _ = sk.fk(torch.as_tensor(r, dtype=torch.float64),
                                   torch.zeros((len(r), 3), dtype=torch.float64))
    xyz = local_xyz.numpy() + p[:, None]
    feet = xyz[:, foot_indices(sk)]
    speed = np.linalg.norm(np.diff(feet, axis=0), axis=-1) * fps
    speed = np.concatenate((speed, speed[-1:]))
    # Match Kimodo's ankle/toe classifier. The height prior is not evidence of the actual ground.
    mask = (feet[..., 1] < (0. if ground is None else ground) + .10) & (speed < .15)
    return dict(root_positions=p, local_rot_mats=r, global_rot_mats=global_r.numpy(),
                posed_joints=xyz, foot_contacts=mask)


def cycle_evidence(data, sk, fps, mode):
    """Compare a terminal closure key with the first key and discrete endpoint velocities."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    if mode not in ("travel", "inPlace"):
        raise ValueError("Unsupported loopMode")
    p, r = data["root_positions"].astype(float), data["local_rot_mats"].astype(float)
    travel = p[-1] - p[0]
    if mode == "inPlace":
        travel[:] = 0.
    travel[1] = 0.
    delta = np.diff(p, axis=0)
    gap = Rotation.from_matrix(r[0].swapaxes(-1, -2) @ r[-1]).magnitude()
    first = Rotation.from_matrix(r[0].swapaxes(-1, -2) @ r[1]).as_rotvec()
    last = Rotation.from_matrix(r[-2].swapaxes(-1, -2) @ r[-1]).as_rotvec()
    foot, contact = contact_tracks(data, sk)
    phase = int((contact[0] != contact[-1]).sum()) if contact is not None else None
    return dict(mode=mode, travelMetres=travel.tolist(), rootGapMetres=float(np.linalg.norm(p[-1]-p[0]-travel)),
                rootVelocityGapMetresPerSecond=float(np.linalg.norm(delta[0]-delta[-1]) * fps),
                rotationGapDegrees=float(np.degrees(gap.max())), contactMismatchChannels=phase,
                angularVelocityGapDegreesPerSecond=float(np.degrees(np.linalg.norm(first-last, axis=1).max()) * fps),
                footGapMetres=float(np.linalg.norm(foot[-1]-foot[0]-travel, axis=-1).max()))


def effector_index(sk, joint):
    left = joint.startswith("left-")
    names = ((sk.left_hand_joint_names if left else sk.right_hand_joint_names) if joint.endswith("-hand")
             else (sk.left_foot_joint_names if left else sk.right_foot_joint_names))
    return sk.bone_order_names.index(names[0])


def target_evidence(data, sk, targets, *, offset=0):
    import numpy as np
    xyz = data["posed_joints"]
    rows, seen = [], set()
    for target in targets:
        frame, joint = target["frame"], target["joint"]
        key = (frame, joint)
        if not 0 <= frame - offset < len(xyz) or key in seen:
            raise ValueError("Target frame outside selected clip or duplicate effector at the same frame")
        seen.add(key)
        point = xyz[frame-offset, effector_index(sk, joint)]
        error = float(np.linalg.norm(point - np.asarray(target["position"])))
        tolerance = target.get("toleranceMetres", .02)
        rows.append(dict(frame=frame, joint=joint, errorMetres=error, toleranceMetres=tolerance,
                         passed=error <= tolerance))
    return rows


def motion_profile(data, sk, fps):
    """Small descriptive fields for local asset search. A planted phase is a prediction."""
    import numpy as np
    p = data["root_positions"]
    contact = contact_tracks(data, sk)[1] if sk is not None and "posed_joints" in data else None
    def phase(i):
        if contact is None:
            return "unknown"
        left, right = contact[i, :2].any(), contact[i, 2:].any()
        return "both" if left and right else "left" if left else "right" if right else "none"
    turn = None
    if sk is not None and "posed_joints" in data:
        lateral = data["posed_joints"][:, sk.hip_joint_idx[0]] - data["posed_joints"][:, sk.hip_joint_idx[1]]
        if np.min(np.linalg.norm(lateral[:, [0, 2]], axis=1)) > 1e-5:
            heading = np.unwrap(np.arctan2(lateral[:, 2], -lateral[:, 0]))
            turn = float(np.degrees(heading[-1]-heading[0]))
    length = float(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1).sum())
    return dict(startSupport=phase(0), endSupport=phase(-1), horizontalPathMetres=length,
                averageSpeedMetresPerSecond=length*fps/(len(p)-1),
                turnDegrees=turn)


def assess(metrics, limits, targets):
    """Separate measurements from checks. A missing signal cannot count as a pass."""
    markers = {
        "maxRootStepMetres": ("peakPair", "review_root"),
        "maxRootAcceleration": ("accelerationFrame", "review_acceleration"),
        "peakAngularSpeedDegrees": ("rotationPeakPair", "review_rotation"),
        "peakRotationDegrees": ("rotationPeakPair", "review_rotation"),
        "maxContactStepMetres": ("contactPeakPair", "review_contact"),
        "maxContactDriftMetres": ("driftWindow", "review_support"),
        "maxContactPathMetres": ("pathWindow", "review_support"),
        "maxPenetrationMetres": ("penetrationFrame", "review_ground"),
    }
    issues = []
    for name, limit in limits.items():
        value = metrics.get(name)
        if insufficient_contact(metrics, name) and (value is None or value <= limit):
            issues.append(dict(metric=name, value=None, observedValue=value, limit=limit, frames=None,
                               action="missing_evidence" if value is None else "sparse_evidence"))
            continue
        if value is not None and value <= limit:
            continue
        key, action = markers[name]
        marker = metrics.get(key)
        span = None
        if marker is not None:
            if isinstance(marker, list):
                span = [marker[0], marker[1] + int(key.endswith("Pair"))]
            else:
                span = [marker, marker+1]
        issues.append(dict(metric=name, value=value, limit=limit, frames=span,
                           action=action if value is not None else "missing_evidence"))
    for target in targets:
        if not target["passed"]:
            issues.append(dict(metric="targetErrorMetres", value=target["errorMetres"],
                               limit=target["toleranceMetres"], frames=[target["frame"], target["frame"]+1],
                               action="review_effector", joint=target["joint"]))
    status = ("measured" if not limits and not targets else "passed" if not issues
              else "failed" if any(item["value"] is not None for item in issues) else "inconclusive")
    return dict(status=status, issues=issues)


def analyze(job, args, progress):
    """Read a source-rate interval and publish a separate, non-destructive motion report."""
    from compose import load_clip, skeleton
    from plugin import save
    progress("reading original skeleton")
    r, p, spec = load_clip(args, retain_rate=True)
    sk = skeleton(r.shape[1])
    rate, ground = spec["sourceFps"], args.get("groundMetres")
    progress("evaluating contacts and constraints")
    data = pose_tracks(r, p, sk, rate, ground)
    metrics = evidence(data, sk, fps=rate, ground=ground)
    offset = spec["startFrame"]
    for key, value in tuple(metrics.items()):
        if value is not None and key.endswith(("Pair", "Window")):
            metrics[key] = [i+offset for i in value]
        elif value is not None and key.endswith("Frame"):
            metrics[key] += offset
    targets = target_evidence(data, sk, args.get("targets", []), offset=offset)
    limits = args.get("limits", {})
    report = dict(schema="ruyi.motion.analysis.v1", skeleton=sk.name, frames=len(p), fps=rate,
                  joints=len(sk.bone_order_names), sourceStart=offset, sourceEnd=spec["endFrame"],
                  contactSource="fk_velocity_height", metrics=metrics, targets=targets, limits=limits,
                  profile=motion_profile(data, sk, rate), **assess(metrics, limits, targets))
    if "loopMode" in args:
        report["loop"] = cycle_evidence(data, sk, rate, args["loopMode"])
    if "scene" in args:
        from motion_scene import issues, measure
        scene = measure(data, sk, args["scene"], offset=offset)
        report.update(scene=scene, numericStatus=report["status"])
        report["issues"].extend(issues(scene))
        statuses = (report["numericStatus"], scene["status"])
        report["status"] = ("failed" if "failed" in statuses else "inconclusive"
                            if "inconclusive" in statuses else "passed")
    save(job / "analysis.json", report)
    return report
