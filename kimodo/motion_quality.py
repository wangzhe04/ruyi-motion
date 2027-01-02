"""Common generation and seam evidence. Frame indices refer to the original clip."""
import math
from pathlib import Path

import motion_rules as rules


# Kept import-light for JSON schema discovery and preflight in the stdio process.
ANALYSIS_MAX_FRAMES = 9600
LIMITS = dict(maxRootStepMetres=10, peakRotationDegrees=180, maxContactStepMetres=5,
              maxContactDriftMetres=20, maxContactPathMetres=1000, maxPenetrationMetres=10,
              maxRootAcceleration=10000, peakAngularSpeedDegrees=5400)


def requirements(args):
    return {k: args[k] for k in ("biomechanics", "scene", "space") if k in args}


def selection_gates(args):
    """Only retain the device lease during checks which can affect sampling."""
    checks = requirements(args)
    if ("quality" in args or "scene" in checks or "space" in checks
            or any(row["kind"] == "hard" for row in checks.get("biomechanics", {}).get("limits", ()))):
        return checks
    return {}


def estimated_source(name):
    """A fitted 15-point source does not identify the original local twist of each bone."""
    if name.lower().endswith(".json"):
        return True
    if not name.startswith("jobs/"):
        return False
    from plugin import HOME, source
    from motion_hyperlink import sha256, source_fidelity
    digest = sha256(source(name, {".npz"}))
    return source_fidelity(HOME, name, digest) == "contains_estimated_pose"


def generation_window(args, frames):
    """Scene and space are always expressed on the whole output timeline."""
    for group in ("scene", "space"):
        for row in args.get(group, ()):
            if row.get("startFrame", 0) >= frames or row.get("endFrame", frames) > frames:
                raise ValueError(f"{group} constraint lies outside the generated motion")


def generation_preflight(args, model):
    """Reject constraints known to be impossible before loading a model or taking a device lease."""
    if "space" in args:
        from motion_space import generation_preflight as check_space
        check_space(args["space"], model)
    hard = [row for row in args.get("biomechanics", {}).get("limits", []) if row["kind"] == "hard"]
    if hard and "-G1-" in model:
        raise ValueError("Human joint limits cannot be verified on G1")
    if "-SMPLX-" in model and any("Wrist" in row["metric"] for row in hard):
        raise ValueError("SMPL-X 22 has no distal reference for local wrist limits")
    if hard:
        from motion_biomechanics import check_hard_ranges
        check_hard_ranges(hard)
    points = []
    for row in args.get("scene", ()):
        if row.get("mode") != "contact" or "position" not in row:
            continue
        # A single point cannot occupy two disjoint tolerance balls at
        # once. Do not guess a project-specific IK or anatomical limit.
        for other in points:
            if (row["joint"] == other["joint"]
                    and row.get("startFrame", 0) < other.get("endFrame", 9600)
                    and other.get("startFrame", 0) < row.get("endFrame", 9600)
                    and math.dist(row["position"], other["position"])
                    > row.get("toleranceMetres", rules.at("reach.scene"))+other.get("toleranceMetres", rules.at("reach.scene"))+1e-9):
                raise ValueError("Disjoint point contacts for the same joint and time")
        points.append(row)
    if "replaceRange" not in args:
        lengths = [int(segment["seconds"] * 30 + 1e-8) for segment in args["segments"]]
        frames = min(lengths) if "promptBatch" in args else sum(lengths)
        generation_window(args, frames)


def quality_policy(policy, samples, *, external=False):
    """Check quality budgets before creating a job or taking an accelerator lease."""
    mode = policy.get("mode", "strict")
    options = {"mode", "attempts", "groundMetres"}
    if mode == "per_candidate":
        options.update(("targetAccepted", "maxTotalSamples", "maxSeconds"))
    if mode not in ("strict", "per_candidate") or set(policy) - options - LIMITS.keys():
        raise ValueError("Unknown quality mode or incompatible quality options")
    limits = {k: v for k, v in policy.items() if k in LIMITS}
    if (not limits and not external) or any(isinstance(v, bool) or not math.isfinite(v) or not 0 <= v <= LIMITS[k]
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
            report.update(penetrationFrame=int(i)+start, penetrationChannel=int(j),
                          penetrationRuns=below_ground(feet, ground, start))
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


def below_ground(feet, ground, start=0, limit=6):
    """The deepest stretches of frames with a foot more than 1 mm under the ground, in time order."""
    import numpy as np
    depth = ground-feet[..., 1].min(axis=1)
    edge = np.flatnonzero(np.diff(np.r_[False, depth > .001, False]))
    rows = [dict(firstFrame=int(a)+start, lastFrame=int(b)-1+start, depthMetres=round(float(depth[a:b].max()), 4))
            for a, b in zip(edge[::2], edge[1::2])]
    return sorted(sorted(rows, key=lambda row: -row["depthMetres"])[:limit], key=lambda row: row["firstFrame"])


def foot_indices(sk):
    return list(sk.left_foot_joint_idx[:2]) + list(sk.right_foot_joint_idx[:2])


def pose_tracks(r, p, sk, fps, ground=None):
    """Derive evidence from rotations and root motion. Never trust a stale auxiliary FK channel."""
    import numpy as np
    import torch
    global_r, local_xyz, _ = sk.fk(torch.as_tensor(r, dtype=torch.float64),
                                   torch.zeros((len(r), 3), dtype=torch.float64))
    xyz = local_xyz.numpy() + p[:, None]
    return dict(root_positions=p, local_rot_mats=r, global_rot_mats=global_r.numpy(),
                posed_joints=xyz, foot_contacts=contact_mask(xyz, sk, fps, ground))


def contact_mask(xyz, sk, fps, ground):
    """Derive support from only the samples in this interval, including the last key."""
    import numpy as np
    feet = xyz[:, foot_indices(sk)]
    speed = np.linalg.norm(np.diff(feet, axis=0), axis=-1) * fps
    speed = np.concatenate((speed, speed[-1:]))
    # Match Kimodo's ankle/toe classifier. The height prior is not evidence of the actual ground.
    return (feet[..., 1] < (0. if ground is None else ground) + .10) & (speed < .15)


def candidate_checks(data, requested, fps, *, edit=None, ground=None):
    """Check exported transforms on CPU. Keep only compact evidence in a batch receipt."""
    from compose import skeleton
    r, p = data["local_rot_mats"], data["root_positions"]
    sk = skeleton(r.shape[1])
    tracks = pose_tracks(r, p, sk, fps, ground)
    result, failed = {}, []
    if "biomechanics" in requested:
        import motion_biomechanics as bio
        a = max(0, edit["startFrame"]-1) if edit else 0
        b = min(len(r), edit["endFrame"]+1) if edit else len(r)
        subset = tracks if a == 0 and b == len(r) else pose_tracks(r[a:b], p[a:b], sk, fps, ground)
        result["biomechanics"] = bio.evaluate(subset, sk, fps, requested["biomechanics"],
                                                offset=a, ground=ground, fk=True,
                                                estimated=bool(edit and estimated_source(edit.get("source", ""))))
        if not result["biomechanics"]["eligible"]:
            failed.append("biomechanics")
    # Spatial windows always use absolute output indices, including on a patch.
    for key in ("scene", "space"):
        if key not in requested:
            continue
        if key == "scene":
            from motion_scene import issues, measure
        else:
            from motion_space import issues, measure
        report = measure(tracks, sk, requested[key])
        summary = {k: report[k] for k in ("status", "failedCount", "unknownCount", "maxPenetrationMetres",
                                           "maxContactErrorMetres", "maxHoverMetres", "maxReachErrorMetres")
                   if k in report}
        result[key+"Summary"] = summary
        if report["status"] != "passed":
            failed.append(key)
            # Rejected samples have no published file for later inspection.
            # Retain a small location and cause rather than a full report per draw.
            from itertools import islice
            summary["issues"] = list(islice(issues(report), 2))
    return result, failed


def lateral_drift(feet, contact, data, sk, mode):
    """Measure the range across the walk, never the backwards stroke of an in-place step.

    The planted feet of a walk in place go back along the line that is walked. People face some degrees beside it, and who walks
    sideways far beside it, so the hips only say where the side is when nobody walks."""
    import numpy as np
    flat = feet[:, :, [0, 2]]
    if mode == "inPlace":
        # On a treadmill horizontal speed is high even at full support. Follow each
        # ankle/toe near its own low point, separating successive plants at lift-off.
        y = feet[:, :, 1]
        low = y.min(axis=0)
        contact = (y <= low+.02) & (low <= low.min()+.09)
        strokes = [flat[b-1, channel]-flat[a, channel] for channel, a, b in support_runs(contact)]
        way = np.sum(strokes, axis=0) if strokes else np.zeros(2)
        if (length := np.linalg.norm(way)) > .1*max(1, len(strokes)):
            # A foot that skims the floor the other way is in the air.
            contact = contact & (np.gradient(flat, axis=0) @ way > 0)
            across = flat @ (way[::-1]*[-1., 1.]/length)
            return max((float(np.ptp(across[a:b, channel])) for channel, a, b in support_runs(contact)), default=None)
    if contact is None:
        return None
    heading = heading_tracks(data, sk) if hasattr(sk, "hip_joint_idx") else None
    side = heading[0].mean(axis=0) if heading is not None else np.array([1., 0.])
    if np.linalg.norm(side) < .5:
        return None
    across = flat @ (side/np.linalg.norm(side))
    return max((float(np.ptp(across[a:b, channel])) for channel, a, b in support_runs(contact)), default=None)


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
    xyz = data["posed_joints"]
    return dict(mode=mode, sidewaysDriftMetres=lateral_drift(foot, contact, data, sk, mode),
                poseGapMetres=float(np.linalg.norm(xyz[-1]-xyz[0]-travel, axis=-1).max()),
                travelMetres=travel.tolist(), rootGapMetres=float(np.linalg.norm(p[-1]-p[0]-travel)),
                rootVelocityGapMetresPerSecond=float(np.linalg.norm(delta[0]-delta[-1]) * fps),
                rotationGapDegrees=float(np.degrees(gap.max())), contactMismatchChannels=phase,
                angularVelocityGapDegreesPerSecond=float(np.degrees(np.linalg.norm(first-last, axis=1).max()) * fps),
                footGapMetres=float(np.linalg.norm(foot[-1]-foot[0]-travel, axis=-1).max()))


def effector_index(sk, joint):
    left = joint.startswith("left-")
    names = ((sk.left_hand_joint_names if left else sk.right_hand_joint_names) if joint.endswith("-hand")
             else (sk.left_foot_joint_names if left else sk.right_foot_joint_names))
    return sk.bone_order_names.index(names[0])


# SOMA palm centres in each wrist's local frame. SMPL-X 22 has no fingers, so this is an estimate there.
PALM = {"left": (.085, -.02, 0.), "right": (-.085, -.02, 0.)}


def uses_palm(sk, joint):
    return rules.rule() >= 6 and joint.endswith("-hand") and getattr(sk, "name", None) in ("somaskel77", "somaskel30", "smplx22")


def target_points(data, sk, joint, frames=slice(None)):
    """World targets of analysis and IK. Bone indices themselves always refer to the wrist or ankle."""
    idx = 0 if joint == "pelvis" else effector_index(sk, joint)
    points = data["posed_joints"][frames, idx]
    if uses_palm(sk, joint):
        if data.get("global_rot_mats") is None:
            raise TargetWindowError(f"{joint} is measured at the palm, and this clip has no rotations to say where the palm is. Give the clip with its rotations.")
        points = points + data["global_rot_mats"][frames, idx] @ PALM[joint.split("-")[0]]
    return points


class TargetWindowError(ValueError):
    """A valid key cannot be measured on this particular source interval."""

    def __init__(self, message, metric="targetErrorMetres"):
        super().__init__(message)
        self.metric = metric


def target_evidence(data, sk, targets, *, offset=0):
    import numpy as np
    xyz = data["posed_joints"]
    rows, seen, paths = [], set(), {}
    for index, target in enumerate(targets):
        frame, joint = target["frame"], target["joint"]
        key = (frame, joint)
        if not 0 <= frame - offset < len(xyz):
            raise TargetWindowError(f"targets[{index}] ({joint}) frame {frame} is outside the selected clip. "
                                    f"Choose a source frame from {offset} to {offset+len(xyz)-1} or change the clip window.")
        if key in seen:
            raise ValueError("Target has duplicate effector at the same frame")
        seen.add(key)
        if joint not in paths:
            paths[joint] = target_points(data, sk, joint)
        point = paths[joint][frame-offset]
        error = float(np.linalg.norm(point - np.asarray(target["position"])))
        tolerance = target.get("toleranceMetres", rules.at("reach.target"))
        rows.append(dict(frame=frame, joint=joint, errorMetres=error, toleranceMetres=tolerance,
                         passed=error <= tolerance))
        if uses_palm(sk, joint):
            wrist = xyz[frame-offset, effector_index(sk, joint)]
            distance = float(np.linalg.norm(wrist - np.asarray(target["position"])))
            rows[-1].update(position=point.tolist(), wrist=dict(position=wrist.tolist(), errorMetres=distance))
    return rows


def closest_approach(a, b):
    """Minimum norm and witness fraction along each straight relative displacement."""
    import numpy as np
    delta = b-a
    length2 = np.sum(delta*delta, axis=1)
    fraction = np.divide(-np.sum(a*delta, axis=1), length2, out=np.zeros(len(a)), where=length2 > 0)
    fraction.clip(0., 1., out=fraction)
    return np.linalg.norm(a+fraction[:, None]*delta, axis=1), fraction


def heading_tracks(data, sk):
    """Projected right-minus-left hip axis and signed, unwrapped +Y heading in degrees."""
    import numpy as np
    if sk is None or data.get("posed_joints") is None:
        return None
    right, left = sk.hip_joint_idx[:2]
    hip = (data["posed_joints"][:, right] - data["posed_joints"][:, left]).astype(float)
    flat = hip[:, [0, 2]]
    width = np.linalg.norm(flat, axis=1)
    if (not np.isfinite(hip).all()
            or (width <= np.maximum(1e-5, .1*np.linalg.norm(hip, axis=1))).any()):
        return None
    side = flat/width[:, None]
    yaw = np.degrees(np.unwrap(np.arctan2(side[:, 1], -side[:, 0])))
    # An abrupt hip flip cannot be interpreted as a reliable signed turn.
    if (abs(np.diff(yaw)) >= 90.-1e-7).any():
        return None
    return side, yaw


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
    heading = heading_tracks(data, sk)
    turn = None if heading is None else float(heading[1][-1]-heading[1][0])
    length = float(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1).sum())
    return dict(startSupport=phase(0), endSupport=phase(-1), horizontalPathMetres=length,
                averageSpeedMetresPerSecond=length*fps/(len(p)-1),
                turnDegrees=turn)


LEAP = 9.       # m/s. Faster travel warrants review even if it is smooth.


def leaps(p, fps, offset=0, *, warnings=None):
    """Short velocity spikes and extreme bursts with abrupt starts and stops."""
    import numpy as np
    delta = np.diff(np.asarray(p, float), axis=0)
    step = np.linalg.norm(delta, axis=1)
    speed = step*fps
    fast = speed > LEAP + 1e-4  # allow roundoff in float32 source positions
    if not fast.any():
        return []
    # Split at abrupt changes in velocity, including reversals. A short interval
    # must stand out from the velocities on both sides (one at a clip edge).
    change = np.linalg.norm(np.diff(delta, axis=0), axis=1)*fps
    edges = np.r_[0, np.flatnonzero(change > LEAP/2)+1, len(step)]
    jumps = np.zeros(len(step), dtype=bool)
    short = max(3, round(.1*fps))
    for a, b in zip(edges, edges[1:]):
        if b-a == len(step) or not fast[a:b].all():
            continue
        peak = speed[a:b].max()
        # A longer burst needs both an abrupt start and an abrupt stop, and lasts half a second at most:
        # what goes on for longer is travel, and only the speed is worth a word.
        if b-a <= short:
            jumps[a:b] = (not a or peak >= speed[a-1]) and (b == len(step) or peak >= speed[b])
        elif b-a <= .5*fps and a and b < len(step) and peak > 2*LEAP:
            jumps[a:b] = speed[a]-speed[a-1] > LEAP and speed[b-1]-speed[b] > LEAP
    if warnings is not None and (fast & ~jumps).any():
        i = int(np.where(fast & ~jumps, speed, 0.).argmax())
        warnings.append(f"Root speed reaches {speed[i]:.2f} m/s in frames {i+offset} to {i+offset+1}. Check travel and sourceFps.")
    edge = np.flatnonzero(np.diff(np.r_[False, jumps, False]))
    return [dict(metric="rootLeapMetres", value=float(step[a:b].max()), limit=LEAP/fps, frames=[int(a)+offset, int(b)+1+offset],
                 action="review_root") for a, b in zip(edge[::2], edge[1::2])]


def leap_warning(p, fps, cure):
    """What a job says about them: a list with one sentence, or an empty one."""
    warnings = []
    found = leaps(p, fps, warnings=warnings)
    if not found:
        return warnings
    worst = max(found, key=lambda row: row["value"])
    a, b = worst["frames"]
    more = f" There are {len(found)} such places." if len(found) > 1 else ""
    return [f"The character teleports: its root moves {worst['value']:.2f} m in one frame, in frames {a} to {b-1}. "
            f"Review this jump before using the clip.{more} {cure}"]


def assess(metrics, limits, targets, *, drift_gap=None):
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
        gap = drift_gap if name == "maxContactDriftMetres" else None
        if (gap or insufficient_contact(metrics, name)) and (value is None or value <= limit):
            issues.append(dict(metric=name, value=None, observedValue=value, limit=limit, frames=gap,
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


def analysis_input(args, progress):
    """Read one master and evaluate its source-rate FK exactly once."""
    from compose import load_clip, skeleton
    progress("reading original skeleton")
    r, p, spec = load_clip(args, analysis=True)
    sk = skeleton(r.shape[1])
    rate, ground = spec["sourceFps"], args.get("groundMetres")
    progress("evaluating contacts and constraints")
    data = pose_tracks(r, p, sk, rate, ground)
    return data, sk, rate, spec["startFrame"]


def analyze_tracks(data, sk, rate, args, offset, *, probe=None, accents=()):
    """Shared measurements on an already evaluated full motion or source-frame window."""
    p, ground = data["root_positions"], args.get("groundMetres")
    metrics = evidence(data, sk, fps=rate, ground=ground)
    # Auditions request six-point evidence explicitly in their shared probe.
    # Only standalone analyses include this descriptive supplement by default.
    standalone = probe is None and "source" in args and Path(__file__).with_name("motion_footprint.py").is_file()
    needs_fidelity = standalone and sk.name == "somaskel77" or "biomechanics" in args or "craft" in args
    estimated = estimated_source(args["source"]) if needs_fidelity else False
    supports = {}
    if standalone:
        from motion_footprint import measure
        metrics["footClearance"] = measure(data, sk, ground=ground, offset=offset, estimated=estimated)
        if "interaction" in args:
            from engine import arrays
            from motion_interaction import of_file
            from plugin import source
            interaction = of_file(args["source"], arrays(source(args["source"], {".npz"})), args, supports=supports)
    limits = args.get("limits", {})
    drift = limits.get("maxContactDriftMetres")
    if args.get("intent") == "slide" or args.get("biomechanics", {}).get("activity") == "slide":
        drift = None
    gap = None
    if standalone or drift is not None:
        from motion_join import slide_summary, slide_evidence
        feet, labels = contact_tracks(data, sk)
        slides, gap, coverage = slide_evidence(feet.reshape(-1, 2, 2, 3), rate, offset, ground, labels, drift,
                                               supports=supports, with_part=standalone)
        metrics.update(slides)
    for key, value in tuple(metrics.items()):
        if value is not None and key.endswith(("Pair", "Window")):
            metrics[key] = [i+offset for i in value]
        elif value is not None and key.endswith("Frame"):
            metrics[key] += offset
    for run in metrics.get("penetrationRuns", ()):
        run["firstFrame"] += offset
        run["lastFrame"] += offset
    targets = target_evidence(data, sk, args.get("targets", []), offset=offset)
    report = dict(schema="ruyi.motion.analysis.v1", skeleton=sk.name, frames=len(p), fps=rate,
                  joints=len(sk.bone_order_names), sourceStart=offset, sourceEnd=offset+len(p),
                  contactSource="fk_velocity_height", **(dict(footSlide=slide_summary(metrics, coverage)) if standalone else {}),
                  metrics=metrics, targets=targets, limits=limits,
                  profile=motion_profile(data, sk, rate), **assess(metrics, limits, targets, drift_gap=gap))
    if "source" in args:
        warnings = []
        if found := leaps(p, rate, offset, warnings=warnings):
            report["issues"], report["status"] = found[:6]+report["issues"], "failed"
        if warnings:
            report["warnings"] = warnings
    if standalone and ground is not None and sk.name in ("somaskel77", "somaskel30", "smplx22"):
        from motion_readback import grounded
        if estimated:
            report["bodyFloor"] = dict(advisoryOnly=True, unavailable="Estimated pose. Check a native motion instead.")
        else:
            notes, frames = grounded(data, sk, ground=ground, offset=offset, fixed=True)
            report["bodyFloor"] = dict(advisoryOnly=True, notes=notes, frames=frames)
            if sk.name == "smplx22":
                report["bodyFloor"]["unavailable"] = "No finger joints. Hand depth uses the wrist only."
    if "loopMode" in args or "loop" in args.get("craft", {}).get("types", ()):
        away = math.hypot(*(p[-1]-p[0])[[0, 2]]) > .25
        report["loop"] = cycle_evidence(data, sk, rate, args.get("loopMode", "travel" if away else "inPlace"))
    craft = None
    if "craft" in args:
        import motion_craft
        craft = motion_craft.review(data, sk, rate, args["craft"], offset=offset, ground=ground, scene=args.get("scene"),
                                    mode=args.get("loopMode"), estimated=estimated, cut="endFrame" in args)
        accents = [*accents, *motion_craft.accents(craft)]
    if "scene" in args or "space" in args or "biomechanics" in args:
        report["numericStatus"] = report["status"]
        statuses = [report["numericStatus"]]
        if "scene" in args:
            import motion_scene
            report["scene"] = motion_scene.measure(data, sk, args["scene"], offset=offset)
            report["issues"].extend(motion_scene.issues(report["scene"]))
            statuses.append(report["scene"]["status"])
        if "space" in args:
            import motion_space
            report["space"] = motion_space.measure(data, sk, args["space"], offset=offset)
            report["issues"].extend(motion_space.issues(report["space"]))
            statuses.append(report["space"]["status"])
        if "biomechanics" in args:
            import motion_biomechanics as bio
            report["biomechanics"] = bio.evaluate(data, sk, rate, args["biomechanics"],
                                                   offset=offset, detail=True, ground=ground, fk=True,
                                                   estimated=estimated, accents=accents)
            report["issues"].extend(bio.issues(report["biomechanics"]))
            statuses.append(report["biomechanics"]["status"])
        report["status"] = next(key for key in ("failed", "inconclusive", "passed", "measured") if key in statuses)
    if craft is not None:
        # Written after every hard status is known, and read by none of them.
        report["craft"] = motion_craft.finish(craft, report["status"])
    if "interaction" in args and standalone:
        report["interaction"] = interaction
    if probe is not None:
        report["measurements"] = probe(data, sk, rate)
    return report


def analyze(job, args, progress, *, persist=True, probe=None):
    """Read a source-rate interval and publish a separate, non-destructive motion report."""
    from plugin import save
    data, sk, rate, offset = analysis_input(args, progress)
    if not {"startFrame", "endFrame", "loopMode"} & args.keys() and probe is None:
        from motion_origin import loop_mode
        if mode := loop_mode(args.get("source")):
            args = dict(args, loopMode=mode)
    report = analyze_tracks(data, sk, rate, args, offset, probe=probe)
    if persist:
        save(job / "analysis.json", report)
    return report
