"""Opt-in angular-velocity closure for already closed, verified 30 fps motion_loop masters."""
import numpy as np
from scipy.spatial.transform import Rotation

from motion_hyperlink import delivery_digest

# Numerical replay tolerances for this opt-in profile. These are not perceptual thresholds.
RATE = 30
GAP = .05
MAX_ANGLE = .01
MAX_NATIVE_ERROR = .001
TRUNK = ("spine", "spine2", "chest", "neck", "neck2", "head")


def check_source(status, ident, hashes, stamp, edit):
    """Bind the exact loop flags and protected intervals to the pinned companion export."""
    link = status.get("rlink", {})
    if (status.get("state") != "done" or status.get("id") != ident
            or stamp != {"sha256": delivery_digest(status)}
            or link.get("operation") not in ("motion_loop", "motion_compose", "motion_keyframe")
            or {a["path"]: a["sha256"] for a in link["artifacts"]} != hashes
            or not isinstance(edit, dict) or edit != status.get("result")):
        raise ValueError("Target cycle requires the original verified source receipt and edit report")


def edges(tracks):
    return np.stack([x[[0, 1, -2, -1]] for x in tracks.values()], axis=1)


def _measure(rotations):
    a, b, c, d = rotations
    incoming = (c.inv() * d).as_rotvec()
    outgoing = (a.inv() * b).as_rotvec()
    gap = np.degrees(np.linalg.norm(incoming-outgoing, axis=1))*RATE
    return float(np.degrees((a.inv()*d).magnitude()).max()), gap, .5*(incoming+outgoing)


def _angles(values):
    return _measure([Rotation.from_quat(row) for row in values])


def _closed(data, result, n):
    loop = result.get("loop")
    if (not isinstance(loop, dict) or loop.get("terminalClosureKey") is not True
            or n < 6 or type(loop.get("periodFrames")) is not int or loop["periodFrames"] != n-1
            or result.get("fps") != RATE or result.get("frames") != n):
        return False
    after = loop.get("after")
    if not isinstance(after, dict) or after.get("mode") not in ("travel", "inPlace"):
        return False
    for key, maximum in (("rotationGapDegrees", GAP), ("angularVelocityGapDegreesPerSecond", GAP),
                         ("rootGapMetres", .0001), ("footGapMetres", .0001),
                         ("rootVelocityGapMetresPerSecond", .001), ("contactMismatchChannels", 0)):
        value = after.get(key)
        if type(value) not in (float, int) or not 0 <= value <= maximum:
            return False
    # Check the source keys themselves, in addition to the reported closure.
    p = np.asarray(data["root_positions"], float)
    r = np.asarray(data["local_rot_mats"], float)
    gap, speeds, _ = _measure([Rotation.from_matrix(r[i]) for i in (0, 1, -2, -1)])
    displacement = p[-1]-p[0]
    if after["mode"] == "travel":
        displacement[[0, 2]] = 0.
    return (gap <= GAP and speeds.max() <= GAP and np.linalg.norm(displacement) <= .0001
            and np.linalg.norm((p[-1]-p[-2])-(p[1]-p[0]))*RATE <= .001)


def _eligible(roles, parents):
    # A custom skeleton might have an unusual hierarchy. Never rotate a leg ancestor.
    excluded = set()
    for joint, role in roles.items():
        if role == "hips" or role.endswith(("upperleg", "lowerleg", "foot", "toes")):
            while joint >= 0 and joint not in excluded:
                excluded.add(joint)
                joint = parents[joint]
    return {index for index, role in roles.items() if role in TRUNK} - excluded


def plan(tracks, roles, parents, data, source):
    """Align only adjacent inner keys. The closure pair, root and leg tracks remain untouched."""
    report = dict(schema="ruyi.motion.target-cycle.v1", periodFrames=None, adjustedTracks=0, maxCorrectionDegrees=0.,
                  beforeAngularVelocityGapDegreesPerSecond=None, afterAngularVelocityGapDegreesPerSecond=None,
                  nativeBoundaryErrorDegrees=None)

    def unchanged(reason, status="rejected"):
        return tracks, dict(report, status=status, reason=reason)

    link = (source or {}).get("rlink", {})
    if link.get("operation") != "motion_loop":
        return unchanged("not_motion_loop", "skipped")
    result = source.get("result")
    n = len(data["root_positions"])
    if source.get("state") != "done" or not isinstance(result, dict) or not _closed(data, result, n):
        return unchanged("source_not_closed")
    original = edges(tracks)
    angle, gaps, means = _angles(original)
    report.update(periodFrames=n-1, beforeAngularVelocityGapDegreesPerSecond=float(gaps.max()),
                  afterAngularVelocityGapDegreesPerSecond=float(gaps.max()))
    if (any(k in result for k in ("scene", "space", "biomechanics")) or result.get("targets") or result.get("seams")
            or any(a.get("fidelity") == "contains_estimated_pose" for a in link.get("artifacts", ()))):
        return unchanged("protected", "skipped")
    if angle > 1e-5:
        return unchanged("target_not_closed")
    if gaps.max() <= GAP:
        return unchanged("already_closed", "skipped")
    changed = [joint for i, joint in enumerate(tracks) if gaps[i] > GAP]
    if not set(changed) <= _eligible(roles, parents):
        return unchanged("outside_scope")
    updated = dict(tracks)
    maximum = 0.
    for i, joint in enumerate(tracks):
        if joint not in changed:
            continue
        # The midpoint of the two local rotation vectors gives equal and
        # opposite corrections, with no global smoothing or resampling.
        endpoint = Rotation.from_quat(original[[0, 3], i])
        adjacent = Rotation.from_quat(original[[1, 2], i])
        fixed = endpoint * Rotation.from_rotvec(np.stack((means[i], -means[i])))
        maximum = max(maximum, float(np.degrees((adjacent.inv()*fixed).magnitude()).max()))
        if maximum > MAX_ANGLE:
            return unchanged("correction_limit")
        q = fixed.as_quat()
        q[(q*adjacent.as_quat()).sum(axis=1) < 0] *= -1
        updated[joint] = tracks[joint].copy()
        updated[joint][[1, -2]] = q
    _, after, _ = _angles(edges(updated))
    if not 0 < maximum <= MAX_ANGLE or after.max() > GAP or (after > gaps+1e-8).any():
        return unchanged("quality_guard")
    return updated, dict(report, status="applied", reason="improved", adjustedTracks=len(changed),
                         maxCorrectionDegrees=maximum, afterAngularVelocityGapDegreesPerSecond=float(after.max()))


def _error(a, b):
    delta = Rotation.from_quat(a.reshape(-1, 4)).inv() * Rotation.from_quat(b.reshape(-1, 4))
    return float(np.degrees(delta.magnitude()).max())


def verify(plan, expected, original, values):
    """Verify all local rotations on the four native boundary keys after a separate reload."""
    if plan["periodFrames"] is None:
        return plan
    raw = np.asarray(values)
    if (raw.shape != expected.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all()
            or np.abs(np.linalg.norm(raw, axis=2)-1.).max() > .0001):
        raise ValueError("Missing native target cycle rotation evidence")
    maximum = _error(expected, raw)
    angle, gaps, _ = _angles(raw)
    if (maximum > MAX_NATIVE_ERROR or plan["reason"] in ("improved", "already_closed") and
            (angle > MAX_NATIVE_ERROR or gaps.max() > GAP or _error(original, raw) > MAX_ANGLE)):
        raise ValueError("Target cycle was not confirmed by native boundary readback")
    return dict(plan, nativeBoundaryErrorDegrees=maximum, afterAngularVelocityGapDegreesPerSecond=float(gaps.max()))
