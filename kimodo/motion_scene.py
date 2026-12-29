"""Explicit point/sphere constraints in the same Y-up world as the motion master."""
import math

import numpy as np

from motion_quality import effector_index, foot_indices, pose_tracks, target_points, uses_palm
import motion_rules as rules


MAX_STEP = .08
JOINTS = ("pelvis", "left-hand", "right-hand", "left-foot", "right-foot")


def _vector(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.max(abs(v)) > 10000:
        raise ValueError("Expected a finite Y-up scene position in metres")
    return v


def _constraint(raw, index, offset, stop):
    start, end = raw.get("startFrame", offset), raw.get("endFrame", stop)
    radius, tolerance = raw.get("radiusMetres", 0.), raw.get("toleranceMetres", rules.at("reach.scene"))
    if (type(start) is int and type(end) is int and 0 <= start < 9600 and 0 < end <= 9600
            and start >= end and ("startFrame" not in raw or "endFrame" not in raw)):
        from motion_quality import TargetWindowError
        metric = "sceneContactErrorMetres" if raw["mode"] == "contact" else "scenePenetrationMetres"
        raise TargetWindowError("Scene window outside selected clip", metric=metric)
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= 9600
            or raw["joint"] not in JOINTS or raw["mode"] not in ("contact", "avoid")
            or not 0 <= radius <= .25 or not 0 <= tolerance <= .25):
        raise ValueError("Invalid scene constraint or frame range")
    row = dict(index=index, joint=raw["joint"], mode=raw["mode"], startFrame=start, endFrame=end,
               radiusMetres=radius, toleranceMetres=tolerance)
    if "position" in raw:
        if raw["mode"] != "contact" or radius or "boxMin" in raw or "boxMax" in raw:
            raise ValueError("Scene position requires a point contact without a box or radius")
        row["position"] = _vector(raw["position"]).tolist()
    else:
        lo, hi = _vector(raw.get("boxMin")), _vector(raw.get("boxMax"))
        if np.any(lo >= hi):
            raise ValueError("Each boxMin coordinate must be smaller than boxMax")
        row.update(boxMin=lo.tolist(), boxMax=hi.tolist())
    return row


def _signals(points, row):
    """Return error, penetration, optional top-face air gap and signed IK correction."""
    if "position" in row:
        delta = row["position"] - points
        return np.linalg.norm(delta, axis=1), None, None, delta
    lo, hi = np.array(row["boxMin"]), np.array(row["boxMax"])
    outward = points - np.clip(points, lo, hi)
    distance = np.linalg.norm(outward, axis=1)
    normal = np.divide(outward, distance[:, None], out=np.zeros_like(outward), where=distance[:, None] > 0)
    # At or inside the surface the closest point from clipping equals the joint.
    # Pick the nearest face instead. Ties use deterministic -X, -Y, -Z, +X, +Y, +Z.
    inside = distance == 0
    faces = np.concatenate((points[inside]-lo, hi-points[inside]), axis=1)
    face = faces.argmin(axis=1)
    normal[inside] = np.eye(3)[face % 3] * np.where(face[:, None] < 3, -1., 1.)
    distance[inside] = -faces.min(axis=1)
    gap = distance - row["radiusMetres"]
    penetration = np.maximum(0., -gap)
    if row["mode"] == "avoid":
        # Slight outward margin avoids a false residual after float32 export.
        return penetration, penetration, None, (penetration[:, None]+1e-5)*normal
    hover = None
    if row["joint"].endswith("-foot"):
        over = ((points[:, [0, 2]] >= lo[[0, 2]]) & (points[:, [0, 2]] <= hi[[0, 2]])).all(axis=1)
        above = over & (points[:, 1] >= hi[1])
        if above.any():
            hover = np.where(above, np.maximum(0., gap), -1.)
    return np.abs(gap), penetration, hover, -gap[:, None]*normal


def _peak(values, start):
    if values is None:
        return None, None
    i = int(values.argmax())
    return float(values[i]), start+i


def _sweep(points, row):
    """Maximum penetration for each interval under straight world-space interpolation.

    Distance to a point or the outside of a convex box cannot exceed both endpoint
    distances. A deeper *inside* penetration can be missed even with clear endpoints.
    """
    from motion_space import _distances
    radius = row["radiusMetres"]
    distance, at = _distances(points[:-1], points[1:], np.array(row["boxMin"]),
                              np.array(row["boxMax"]), radius)
    return np.maximum(0., radius-distance), at


def _row(data, sk, row, offset):
    start, end = row["startFrame"], row["endFrame"]
    low, high = max(start, offset), min(end, offset+len(data["root_positions"]))
    posed = data.get("posed_joints")
    joint = row["joint"]
    idx = 0 if joint == "pelvis" else effector_index(sk, joint)
    available = (posed is not None and posed.ndim == 3 and posed.shape[-1] == 3
                 and posed.shape[0] == len(data["root_positions"]) and idx < posed.shape[1])
    if uses_palm(sk, joint) and data.get("global_rot_mats") is None:
        available = False
    points = target_points(data, sk, joint)[low-offset:high-offset] if available and high > low else None
    if points is not None and not np.isfinite(points).all():
        points = None
    measured = 0 if points is None else len(points)
    missing = end-start-measured
    row.update(status="inconclusive", measuredFrames=measured, missingFrames=missing,
               violatedFrames=None, violatedIntervals=0, peakFrame=None, peakFraction=None,
               maxPenetrationMetres=None, penetrationFraction=None,
               maxContactErrorMetres=None, maxHoverMetres=None)
    if missing:
        row["reason"] = "window_outside_motion" if low > start or high < end else "missing_evidence"
    if points is None:
        return
    points = points.astype(float)
    errors, penetration, hover, _ = _signals(points, row)
    value, peak = _peak(errors, low)
    tolerance = row["toleranceMetres"]
    failed = errors > tolerance
    count = int(failed.sum())
    fraction = 0.
    if penetration is not None:
        depth, frame = _peak(penetration, low)
        row.update(maxPenetrationMetres=depth, penetrationFrame=frame, penetrationFraction=0.)
        if len(points) > 1:
            swept, at = _sweep(points, row)
            interior = (at > 0.) & (at < 1.)
            # Intervals count only additional violations between two clear samples.
            # The peak still includes deeper penetration next to failing samples.
            row["violatedIntervals"] = int((interior & ~failed[:-1] & ~failed[1:] & (swept > tolerance)).sum())
            i = int(np.where(interior, swept, -1.).argmax())
            if interior[i] and swept[i] > depth:
                row.update(maxPenetrationMetres=float(swept[i]), penetrationFrame=low+i,
                           penetrationFraction=float(at[i]))
                if swept[i] > value:
                    value, peak, fraction = float(swept[i]), low+i, float(at[i])
    row.update(violatedFrames=count, peakFrame=peak, peakFraction=fraction,
               status="failed" if count or row["violatedIntervals"] else "inconclusive" if missing else "passed")
    if row["mode"] == "contact":
        row.update(maxContactErrorMetres=value, contactPeakFrame=peak)
    if hover is not None:
        row["maxHoverMetres"], row["hoverFrame"] = _peak(hover, low)


def _summary(rows):
    failed = sum(row["status"] == "failed" for row in rows)
    unknown = sum(row["status"] == "inconclusive" for row in rows)
    summary = dict(status="failed" if failed else "inconclusive" if unknown else "passed",
                   failedCount=failed, unknownCount=unknown)
    for key in ("maxPenetrationMetres", "maxContactErrorMetres", "maxHoverMetres"):
        summary[key] = max((row[key] for row in rows if row[key] is not None), default=None)
    return summary


def measure(data, sk, scene, *, offset=0, repair=None):
    """Missing samples cannot make a constraint pass. Explicit violations remain actionable."""
    if not 1 <= len(scene) <= 24:
        raise ValueError("Expected 1 to 24 scene constraints")
    rows = [_constraint(raw, i, offset, offset+len(data["root_positions"]))
            for i, raw in enumerate(scene, 1)]
    for row in rows:
        _row(data, sk, row, offset)
    result = _summary(rows)
    if repair is None:
        repair = dict(requested=False, status="not_requested", affectedFrames=0,
                      maxCorrectionMetres=0., before=result)
    return dict(schema="ruyi.motion.scene.v1", unit="m", up="Y", constraints=rows,
                repair=dict(repair, after=result), **result)


def issues(scene):
    for row in scene["constraints"]:
        if row["status"] == "passed":
            continue
        contact = row["mode"] == "contact"
        value = row["maxContactErrorMetres" if contact else "maxPenetrationMetres"]
        frame = row["peakFrame"]
        missing = row["status"] == "inconclusive"
        yield dict(metric="sceneContactErrorMetres" if contact else "scenePenetrationMetres",
                   value=None if missing else value, limit=row["toleranceMetres"],
                   frames=None if missing else [frame, frame+(2 if row.get("peakFraction") else 1)],
                   joint=row["joint"], index=row["index"],
                   action="missing_evidence" if missing else "review_scene_contact" if contact
                   else "review_scene_collision")


def _proposal(points, rows, args, support):
    """Average overlapping requests, ease one-sided edits over four neighbouring frames."""
    n = len(points)
    joint = rows[0]["joint"]
    total, weight = np.zeros((n, 3)), np.zeros(n)
    for row in rows:
        if row["status"] != "failed":
            continue
        span = slice(row["startFrame"], row["endFrame"])
        error, _, _, correction = _signals(points[span], row)
        adjust = (error > row["toleranceMetres"]) | (row["mode"] == "contact")
        total[span] += correction * adjust[:, None]
        weight[span] += adjust
    frames = np.arange(n)
    protected = np.zeros(n, dtype=bool)
    for target in args.get("targets", ()):
        if target["joint"] == joint:
            protected |= np.abs(frames-target["frame"]) < target.get("falloffFrames", 6)
    if args.get("loopMode"):
        protected[[0, 1, -2, -1]] = True
    if args.get("lockFeet") and joint.endswith("-foot"):
        channels = slice(0, 2) if joint.startswith("left") else slice(2, 4)
        protected |= support[:, channels].any(axis=1)
    # Protected frames cannot drive a correction into adjacent frames.
    total[protected] = 0.
    anchors = np.flatnonzero((weight > 0) & ~protected)
    if not len(anchors):
        return total, 0
    keys = total[anchors] / weight[anchors, None]
    # Limit keys before the fade. Clipping after it would flatten the transition
    # into a full eight-centimetre step on a distant, unreachable request.
    length = np.linalg.norm(keys, axis=1, keepdims=True)
    bound = MAX_STEP-1e-5  # the hard bound applies after float32 export
    keys *= np.minimum(1., bound / np.maximum(length, 1e-12))
    # Distance to the nearest requested frame, capped at the end of the fade.
    right = np.searchsorted(anchors, frames)
    distance = np.minimum(np.abs(frames-anchors[np.maximum(0, right-1)]),
                          np.abs(frames-anchors[np.minimum(right, len(anchors)-1)]))
    fade = np.clip(1.-distance/5., 0., 1.)
    total = np.stack([np.interp(frames, anchors, axis) for axis in keys.T], axis=1)
    total *= (fade*fade*(3.-2.*fade))[:, None]
    total[protected] = 0.
    return total, int((length > bound).sum())


def _guard(before, candidate, sk, rows, ground):
    """Check each requested frame, so an improvement cannot hide new collisions elsewhere."""
    joint = rows[0]["joint"]
    idx = effector_index(sk, joint)
    src, dst = before["posed_joints"], candidate["posed_joints"]
    if not np.isfinite(dst).all():
        return "invalid_pose"
    old_points, new_points = target_points(before, sk, joint), target_points(candidate, sk, joint)
    moved = np.linalg.norm(old_points-new_points, axis=1)
    if moved.max() > MAX_STEP:
        return "displacement_limit"
    if ground is not None and joint.endswith("-foot"):
        feet = foot_indices(sk)
        if (dst[:, feet, 1] < np.minimum(src[:, feet, 1], ground)-1e-5).any():
            return "ground_penetration"
    parents = sk.joint_parents.tolist()
    chain = [idx, parents[idx], parents[parents[idx]]]
    def angular_step(data):
        delta = np.diff(data["local_rot_mats"][:, chain], axis=0)
        return np.degrees(2.*np.arcsin(np.clip(np.linalg.norm(delta, axis=(2, 3))/math.sqrt(8.), 0., 1.)))
    if (angular_step(candidate) > np.maximum(25., angular_step(before)+10.)).any():
        return "angular_limit"
    improved = False
    for row in rows:
        span = slice(row["startFrame"], row["endFrame"])
        old, old_depth, _, _ = _signals(old_points[span], row)
        new, new_depth, _, _ = _signals(new_points[span], row)
        limit = row["toleranceMetres"]
        # A smaller absolute surface error could still mean crossing through
        # the surface into the box. Check signed penetration separately.
        if new_depth is not None and (new_depth > np.maximum(limit, old_depth+1e-6)).any():
            return "regressed_penetration"
        if new_depth is not None and len(new_depth) > 1:
            old_sweep, _ = _sweep(old_points[span].astype(float), row)
            new_sweep, _ = _sweep(new_points[span].astype(float), row)
            if ((new_sweep > limit) & ((old_sweep <= limit) | (new_sweep > old_sweep+1e-6))).any():
                return "regressed_penetration"
        if ((new > limit) & ((old <= limit) | (new > old+1e-6))).any():
            return "regressed_constraint"
        improved |= bool(((old > limit) & ((new <= limit) | (new < old-1e-6))).any())
    return None if improved else "no_measured_improvement"


def repair_scene(r, p, sk, args, *, support=None):
    """Opt-in human IK in final output space. Never rewrite the source or the root."""
    from motion_edit import solve_limb
    ground = args.get("groundMetres")
    # Evaluate the same quantized transforms a subsequent motion_analyze will load.
    root = p.astype(np.float32).astype(float)
    def tracks(value):
        return pose_tracks(value.astype(np.float32).astype(float), root, sk, 30, ground)
    original = tracks(r)
    initial = measure(original, sk, args["scene"])
    rows = initial["constraints"]
    stages = []
    report = dict(requested=True, status="unchanged", affectedFrames=0, maxCorrectionMetres=0.,
                  before=_summary(rows), stages=stages, limitMetres=MAX_STEP, fadeFrames=4)
    affected = np.zeros(len(r), dtype=bool)
    output = r.copy()
    for joint in dict.fromkeys(row["joint"] for row in rows if row["status"] != "passed"):
        constraints = [row for row in rows if row["joint"] == joint]
        stage = dict(joint=joint, status="unchanged")
        stages.append(stage)
        if joint == "pelvis" or sk.name == "g1skel34":
            stage.update(reason="diagnostic_only")
            continue
        if any(row["missingFrames"] for row in constraints):
            stage.update(reason="missing_evidence")
            continue
        if not any(row["violatedFrames"] for row in constraints):
            # Endpoint IK cannot recover an interval-only collision without
            # choosing a route or adding a key. Preserve it as a diagnostic.
            stage.update(reason="diagnostic_only")
            continue
        points = target_points(original, sk, joint)
        delta, limited = _proposal(points, constraints, args,
                                   original["foot_contacts"] if support is None else support)
        stage.update(displacementLimitedFrames=limited)
        if not (np.linalg.norm(delta, axis=1) > 1e-9).any():
            stage.update(reason="protected_or_conflicting_frames")
            continue
        for scale in (1., .5, .25):
            proposal = output.copy()
            clamped = solve_limb(proposal, original, sk, joint, scale*delta)
            actual = tracks(proposal)
            reason = _guard(original, actual, sk, constraints, ground)
            if not reason and "space" in args:
                from motion_space import guard
                reason = guard(original, actual, sk, args["space"])
            if reason:
                continue
            moved = np.linalg.norm(points-target_points(actual, sk, joint), axis=1)
            changed = moved > 0.
            affected |= changed
            stage.update(status="applied", scale=scale, reachClampedFrames=int(clamped.sum()),
                         peakFrame=int(moved.argmax()),
                         affectedFrames=int(changed.sum()), maxCorrectionMetres=float(moved.max()))
            report.update(status="applied", affectedFrames=int(affected.sum()),
                          maxCorrectionMetres=max(report["maxCorrectionMetres"], float(moved.max())))
            output = proposal
            break
        else:
            stage.update(status="rejected", reason=reason)
    if report["status"] != "applied":
        rejected = next((s for s in stages if s["status"] == "rejected"), None)
        if rejected:
            report.update(status="rejected", reason=rejected["reason"])
        else:
            report.update(reason=stages[0]["reason"] if stages else "already_satisfied")
    return output, report
