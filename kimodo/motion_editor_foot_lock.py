"""Opt-in, source-relative foot stabilization on a traveling Godot target."""
import numpy as np
from scipy.spatial.transform import Rotation

from motion_editor_comparison import Comparison, CONTACT_ROLES
from motion_quality import support_runs


def _flat(v, up):
    return v-(v @ up)[..., None]*up


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _metrics(points, runs, up):
    """Peak drift, peak step and total horizontal path for every fixed source contact."""
    out = []
    for channel, start, end in runs:
        p = _flat(points[start:end, channel], up)
        steps = _norm(np.diff(p, axis=0))
        out.append([_norm(p-p[:1]).max(), steps.max(), steps.sum()])
    return np.asarray(out)


def _seam_window(seam, frames):
    """Compose saves a length. HyperLink records the equivalent exclusive end."""
    if not isinstance(seam, dict):
        return None
    start = seam.get("startFrame")
    if type(start) is not int or not 0 <= start < frames:
        return None
    end = seam.get("endExclusive")
    if "frames" in seam:
        length = seam["frames"]
        if type(length) is not int or length <= 0:
            return None
        if "endExclusive" not in seam:
            end = start + length
        elif end != start + length:
            return None
    if type(end) is not int or not start < end <= frames:
        return None
    return slice(max(0, start-1), min(frames, end+1))


def _protected(status, frames):
    protected = np.zeros(frames, bool)
    protected[[0, -1]] = True
    # No reliable record of the source restrictions. Do not infer permission.
    if not status or status.get("state") != "done" or "result" not in status:
        return np.ones(frames, bool)
    data = status["result"]
    if ("biomechanics" in data or data.get("rootMotion") == "inPlace"
            or data.get("loop", {}).get("after", {}).get("mode") == "inPlace"
            or any(item.get("fidelity") == "contains_estimated_pose"
                   for item in status.get("rlink", {}).get("artifacts", ()))):
        return np.ones(frames, bool)
    if data.get("loop"):
        protected[[1, -2]] = True
    for target in data.get("targets", ()):
        protected[target["frame"]] = True
    seams = data.get("seams", ())
    if not isinstance(seams, (tuple, list)):
        return np.ones(frames, bool)
    for seam in seams:
        window = _seam_window(seam, frames)
        if window is None:
            return np.ones(frames, bool)
        protected[window] = True
    for family in ("space", "scene"):
        if family in data:
            rows = data[family].get("constraints")
            if not rows:
                return np.ones(frames, bool)
            for row in rows:
                protected[row.get("startFrame", 0):row.get("endFrame", frames)] = True
    return protected


def _proposal(source, target, mask, up, first, last):
    # Match motion relative to the start of support, not a fixed world-space
    # pin. Average only channels that were planted at BOTH ends of a step.
    shared = mask[:-1] & mask[1:]
    steps = (np.diff(source-target, axis=0)*shared[..., None]).sum(axis=1)
    steps = _flat(steps, up)/np.maximum(1, shared.sum(axis=1))[:, None]
    delta = np.vstack((np.zeros(3), steps.cumsum(axis=0)))
    if first and last:
        delta -= np.linspace(delta[0], delta[-1], len(delta))
    elif last:
        delta -= delta[-1]
    elif not first:
        delta -= delta.mean(axis=0)
    # Bound both sides of the transition to unedited keys. Do not spend
    # frames outside the source contact smoothing an unreachable proposal.
    velocity = np.diff(np.vstack((np.zeros(3), delta, np.zeros(3))), axis=0)
    factor = max(1., _norm(delta).max()/.03, _norm(velocity).max()/.01,
                 _norm(np.diff(velocity, axis=0)).max()/.012)
    return delta/factor


def _turn(a, b):
    a, b = a/_norm(a)[:, None], b/_norm(b)[:, None]
    return Rotation.from_quat(np.column_stack((np.cross(a, b), 1+(a*b).sum(axis=1)))).as_matrix()


def _transpose(matrix):
    return matrix.swapaxes(-1, -2)


def _angles(matrix):
    return np.degrees(Rotation.from_matrix(matrix).magnitude())


def _solve(joints, rest, bind, poses, tracks, units, original, frames, delta):
    """Exact two-bone IK. Rotate only three local channels, preserving world ankle orientation."""
    hip, knee, ankle = joints

    def segment(a, b):
        return poses[a][frames] @ (bind[a].T @ (rest[b]-rest[a])) * units

    shin, thigh = segment(knee, ankle), segment(hip, knee)
    base = original - shin - thigh
    goal = original + delta
    radius = _norm(goal-base)
    upper, lower = _norm(thigh), _norm(shin)
    if ((radius >= upper+lower-1e-6) | (radius <= np.abs(upper-lower)+1e-6)).any():
        return None
    axis = (goal-base)/radius[:, None]
    plane = thigh-(axis*thigh).sum(axis=1)[:, None]*axis
    bend = _norm(plane)
    if (bend < 1e-5).any():
        return None
    x = (upper**2-lower**2+radius**2)/(2.*radius)
    y = np.sqrt(np.maximum(upper**2-x**2, 0.))
    bent = x[:, None]*axis+(y/bend)[:, None]*plane
    if _norm(bent-thigh).max() > .03:
        return None
    first, second = _turn(thigh, bent), _turn(shin, goal-base-bent)
    updates, maximum = {}, 0.
    for joint, swing in zip(joints, (first, _transpose(first) @ second, _transpose(second))):
        quats = tracks[joint][frames]
        local = Rotation.from_quat(quats).as_matrix()
        parent = poses[joint][frames] @ _transpose(local)
        change = _transpose(parent) @ swing @ parent
        maximum = max(maximum, float(_angles(change).max()))
        # A change in the correction itself bounds the additional angular
        # step between consecutive keys, including entry and release.
        padded = np.tile(np.eye(3), (frames[-1]-frames[0]+3, 1, 1))
        padded[frames-frames[0]+1] = change
        if maximum > 5. or _angles(_transpose(padded[:-1]) @ padded[1:]).max() > 2.:
            return None
        rotations = Rotation.from_matrix(change @ local).as_quat()
        rotations[(rotations*quats).sum(axis=1) < 0] *= -1
        updates[joint] = rotations
    return updates, maximum


def stabilize(data, sk, rig, source, dst, rest, bind, poses, origin, tracks):
    """Keep only bounded edits that improve measured stance drift and pass full FK re-evaluation."""
    def plan(values):
        items = [dict(index=i, rotations=rotations) for i, rotations in values.items()]
        return Comparison(data, sk, rig, dict(origin=origin, tracks=items))

    base = plan(tracks)
    before = base._support(base.expected)["targetDriftMetres"]
    report = dict(schema="ruyi.motion.foot-lock.v1", status="skipped", reason="no_sustained_contact",
                  adjustedFrames=0, adjustedRuns=0, maxCorrectionMetres=0., maxRotationDegrees=0.,
                  beforeDriftMetres=before, afterDriftMetres=before)
    if not base.travel:
        return tracks, dict(report, reason="unsupported_pose")
    if before is None or not any(b-a >= 4 for _, a, b in support_runs(base.mask)):
        return tracks, report
    protected = _protected(source, base.frames)
    changed = np.zeros(base.frames, bool)
    updated = dict(tracks)
    maximum, angle, runs = 0., 0., 0
    reason = "no_extra_drift"
    for side, prefix in enumerate(("left", "right")):
        channels = [j for j in (side*2, side*2+1) if CONTACT_ROLES[j] in base.roles]
        ids = [base.roles.index(CONTACT_ROLES[j]) for j in channels]
        mask = base.mask[:, channels]
        sustained = np.zeros_like(mask)
        for channel, a, b in support_runs(mask):
            if b-a >= 4:
                sustained[a:b, channel] = True
        joints = [dst[prefix+part] for part in ("upperleg", "lowerleg", "foot")]
        for _, start, end in support_runs(sustained.any(axis=1)[:, None]):
            active = mask[start:end]
            groups = list(support_runs(active))
            if not any(b-a >= 4 for _, a, b in groups):
                continue
            src, target = base.source[start:end, ids], base.expected[start:end, ids]
            old, reference = _metrics(target, groups, base.up), _metrics(src, groups, base.up)
            if not any(b-a >= 4 and d > .005 and d-r > .002
                       for (_, a, b), d, r in zip(groups, old[:, 0], reference[:, 0])):
                continue
            proposal = _proposal(src, target, sustained[start:end], base.up, start == 0, end == base.frames)
            moving = _norm(proposal) > 1e-9
            if not moving.any() or protected[start:end][moving].any():
                reason = "protected"
                continue
            frames = np.flatnonzero(moving)+start
            for gain in (1., .75, .5, .25, .1):
                delta = gain*proposal
                measured = _metrics(target+delta[:, None], groups, base.up)
                if (measured > old+1e-8).any() or old[:, 0].max()-measured[:, 0].max() < .0005:
                    reason = "quality_guard"
                    continue
                solution = _solve(joints, rest, bind, poses, tracks, base.units,
                                  target[moving, 0], frames, delta[moving])
                if solution is None:
                    reason = "unreachable"
                    continue
                corrections, degrees = solution
                for joint, rotations in corrections.items():
                    if updated[joint] is tracks[joint]:
                        updated[joint] = tracks[joint].copy()
                    updated[joint][frames] = rotations
                changed[frames] = True
                runs += 1
                maximum, angle = max(maximum, float(_norm(delta).max())), max(angle, degrees)
                break
    if not runs:
        state = "rejected" if reason in ("quality_guard", "unreachable") else "skipped"
        return tracks, dict(report, status=state, reason=reason)
    actual = plan(updated).expected
    after = base._support(actual)["targetDriftMetres"]
    channels = [i for i, name in enumerate(CONTACT_ROLES) if name in base.roles]
    ids = [base.roles.index(CONTACT_ROLES[i]) for i in channels]
    all_runs = list(support_runs(base.mask[:, channels]))
    original = _metrics(base.expected[:, ids], all_runs, base.up)
    checked = _metrics(actual[:, ids], all_runs, base.up)
    deviation = actual-base.expected
    if (before-after < .0005 or (checked > original+1e-7).any()
            or np.abs(deviation @ base.up).max() > 1e-6 or _norm(deviation[:, :3]).max() > 1e-6
            or _norm(deviation).max() > .030001):
        return tracks, dict(report, status="rejected", reason="quality_guard")
    return updated, dict(report, status="applied", reason="improved", adjustedFrames=int(changed.sum()),
                         adjustedRuns=runs, maxCorrectionMetres=maximum, maxRotationDegrees=angle,
                         afterDriftMetres=after)


def verify(planned, comparison):
    """Only publish a successful correction if native replay confirms the improvement."""
    value = comparison["targetDriftMetres"]
    if planned["status"] == "applied" and (value is None or value >= planned["beforeDriftMetres"]
            or comparison["nativePositionMaxMetres"] > .0001
            or abs(value-planned["afterDriftMetres"]) > .0002):
        raise ValueError("Foot lock improvement was not confirmed by native playback")
    return dict(planned, afterDriftMetres=value)
