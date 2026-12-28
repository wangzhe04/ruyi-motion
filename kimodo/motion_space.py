"""Explicit Y-up motion-space checks. Schema discovery loads no numerical runtime."""
EFFECTORS = ("left-hand", "right-hand", "left-foot", "right-foot")
PARTS = ("head", "torso", "left-arm", "right-arm", "left-leg", "right-leg")
JOINTS = ("body", *PARTS, "pelvis", *EFFECTORS)
XYZ = dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=-10000, maximum=10000))
SPACE = dict(type="array", minItems=1, maxItems=24,
             description="Static Y-up world, metres. Avoid AABBs or stay inside them with explicit capsule "
                         "radii. Reach checks palm/ankle range with fixed bone lengths and straight shoulder/hip "
                         "travel between samples. Use scene.contact for actual contact. Windows are [startFrame,endFrame).",
             items=dict(type="object", additionalProperties=False, required=["joint", "mode"],
                        properties=dict(joint=dict(type="string", enum=list(JOINTS)),
                                        mode=dict(type="string", enum=["avoid", "inside", "reach"]),
                                        boxMin=XYZ, boxMax=XYZ, position=XYZ,
                                        radiusMetres=dict(type="number", exclusiveMinimum=0, maximum=.5),
                                        toleranceMetres=dict(type="number", minimum=0, maximum=.25),
                                        startFrame=dict(type="integer", minimum=0, maximum=9599),
                                        endFrame=dict(type="integer", minimum=1, maximum=9600)),
                        oneOf=[
                            {"required": ["boxMin", "boxMax", "radiusMetres"],
                             "properties": {"mode": {"enum": ["avoid", "inside"]}, "position": False}},
                            {"properties": {"mode": {"const": "reach"}, "joint": {"enum": list(EFFECTORS)},
                                            "radiusMetres": False},
                             "oneOf": [{"required": ["position"], "properties": {"boxMin": False, "boxMax": False}},
                                       {"required": ["boxMin", "boxMax"], "properties": {"position": False}}]}]))


def validate(space):
    """Check geometry before starting a worker, and again on direct numerical use."""
    if not isinstance(space, list) or not 1 <= len(space) <= 24:
        raise ValueError("Expected 1 to 24 space constraints")
    for row in space:
        if (not isinstance(row, dict) or set(row) - SPACE["items"]["properties"].keys()
                or row.get("joint") not in JOINTS or row.get("mode") not in ("avoid", "inside", "reach")):
            raise ValueError("Invalid space constraint")
        start, end = row.get("startFrame", 0), row.get("endFrame", 9600)
        tol = row.get("toleranceMetres", 0.)
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= 9600
                or type(tol) not in (float, int) or not 0 <= tol <= .25):
            raise ValueError("Invalid space window or tolerance")
        if row["mode"] == "reach":
            if row["joint"] not in EFFECTORS or "radiusMetres" in row:
                raise ValueError("Reach needs a wrist or ankle without a capsule radius")
        else:
            radius = row.get("radiusMetres")
            if "position" in row or type(radius) not in (float, int) or not 0 < radius <= .5:
                raise ValueError("Specify an explicit positive capsule radius up to 0.5 m")
        keys = ("position",) if "position" in row else ("boxMin", "boxMax")
        if "position" in row and ("boxMin" in row or "boxMax" in row):
            raise ValueError("Choose either a point or a box")
        for key in keys:
            point = row.get(key)
            if (not isinstance(point, (list, tuple)) or len(point) != 3
                    or any(type(v) not in (float, int) or not -10000 <= v <= 10000 for v in point)):
                raise ValueError("Use finite [x,y,z] world coordinates in metres")
        if "boxMin" in row and any(a >= b for a, b in zip(row["boxMin"], row["boxMax"])):
            raise ValueError("Each boxMin must be smaller than boxMax")


# Endpoints are resolved by name. In particular, SOMA 30 and 77 do not share
# indices and robot wrists have more than one roll / pitch / yaw joint.
_ANCHORS = {
    "smplx22": ("neck", "head", "left_shoulder", "left_hip", "left_foot"),
    "somaskel30": ("Neck2", "Head", "LeftArm", "LeftLeg", "LeftToeBase"),
    "somaskel77": ("Neck2", "HeadEnd", "LeftArm", "LeftLeg", "LeftToeEnd"),
    "g1skel34": ("waist_pitch_skel", None, "left_shoulder_pitch_skel", "left_hip_pitch_skel", "left_toe_base"),
}
_EPS = 1e-9  # Ignore sub-nanometre rounding at exact tangencies.
_MAX_DEPTH = 14
_MAX_PROBES = 131072  # per box; never turn exhausted precision into a pass


def generation_preflight(space, model):
    """Reject only static contradictions, before loading weights or acquiring a device ticket."""
    validate(space)
    rooms = []
    for row in space:
        if "-G1-" in model and (row["mode"] == "reach" or row["joint"] in ("body", "head")):
            raise ValueError("G1 lacks evidence for this head, full body or human reach check")
        if row["mode"] != "inside":
            continue
        margin = row["radiusMetres"]-row.get("toleranceMetres", 0.)-_EPS
        lo = [x+margin for x in row["boxMin"]]
        hi = [x-margin for x in row["boxMax"]]
        if any(x > y for x, y in zip(lo, hi)):
            raise ValueError("Space box too small for the requested capsule diameter")
        for other, low, high in rooms:
            if (row["joint"] == other["joint"]
                    and row.get("startFrame", 0) < other.get("endFrame", 9600)
                    and other.get("startFrame", 0) < row.get("endFrame", 9600)
                    and any(a > d or c > b for a, b, c, d in zip(lo, hi, low, high))):
                raise ValueError("Disjoint space boxes for the same body part and time")
        rooms.append((row, lo, hi))


def _edges(sk, joint, reach=False):
    names = sk.bone_order_names
    parents = sk.joint_parents
    neck, head, shoulder, hip, toe = _ANCHORS[sk.name]
    if joint == "pelvis":
        return [(0, 0)]

    def side(name, right):
        return name.replace("left", "right").replace("Left", "Right") if right else name

    def path(first, last):
        child = names.index(last)
        stop = names.index(first) if first else 0
        edges = []
        while child != stop:
            parent = int(parents[child])
            if not 0 <= parent < len(names) or len(edges) >= len(names):
                raise ValueError("Missing skeleton chain")
            edges.append((parent, child))
            child = parent
        return edges[::-1]

    def effector(name):
        return getattr(sk, name.replace("-", "_") + "_joint_names")[0]

    if joint in EFFECTORS:
        end = effector(joint)
        if reach:
            if sk.name == "g1skel34":
                raise ValueError("Robot joint limits require a dedicated reach model")
            return path(side(shoulder if joint.endswith("hand") else hip, joint.startswith("right")), end)
        i = names.index(end)
        return [(i, i)]
    edges = []
    if joint in ("body", "head"):
        if head is None:
            raise ValueError("No head evidence")
        edges.extend(path(neck, head))
    if joint in ("body", "torso"):
        edges.extend(path(None, neck))
        for name in (shoulder, hip):
            for right in (False, True):
                edges.extend(path(None, side(name, right)))
    for right, prefix in ((False, "left"), (True, "right")):
        if joint in ("body", prefix+"-arm"):
            edges.extend(path(side(shoulder, right), effector(prefix+"-hand")))
        if joint in ("body", prefix+"-leg"):
            edges.extend(path(side(hip, right), side(toe, right)))
    return list(dict.fromkeys(edges))


def _lower(low, high, lo, hi):
    """Lower bound on the signed distance of every point in [low,high] to the box."""
    import numpy as np
    gap = np.maximum(lo-high, low-hi)
    return np.linalg.norm(np.maximum(gap, 0), axis=-1) + np.minimum(gap.max(axis=-1), 0)


def _segment_distance(a, b, lo, hi):
    """Exact minimum signed Euclidean distance along each segment, with witness parameter.

    Outside: partition at the six slab boundaries. On each piece squared
    distance is a quadratic, including degenerate edges and point segments.
    Inside: maximize the common inset of all six box faces that the segment
    can still meet. Intersection of the three slab intervals and [0,1] is
    equivalent to their pairwise intersections, yielding the bounds below.
    """
    import numpy as np
    delta = b-a
    speed = np.abs(delta)
    half = (hi-lo)*.5
    center = lo+half-a
    # The segment must meet each individual expanded slab within [0,1].
    signed = np.maximum(lo-np.maximum(a, b), np.minimum(a, b)-hi).max(axis=1)
    signed = np.maximum(signed, -half.min())
    for i, j in ((0, 1), (1, 2), (2, 0)):
        denom = speed[:, i]+speed[:, j]
        separation = (np.abs(center[:, i]*delta[:, j]-center[:, j]*delta[:, i])
                      - half[i]*speed[:, j] - half[j]*speed[:, i])
        np.maximum(signed, np.divide(separation, denom, out=np.full(len(a), -np.inf), where=denom > 0), out=signed)
    left = np.where(delta >= 0, lo-a, a-hi) - signed[:, None]
    right = np.where(delta >= 0, hi-a, a-lo) + signed[:, None]
    start = np.divide(left, speed, out=np.zeros_like(speed), where=speed > 0).max(axis=1)
    stop = np.divide(right, speed, out=np.ones_like(speed), where=speed > 0).min(axis=1)
    t = np.clip((np.maximum(start, 0.)+np.minimum(stop, 1.))*.5, 0., 1.)
    outside = signed > 0
    if outside.any():
        orig, v = a[outside], delta[outside]
        count = len(orig)
        times = np.empty((count, 8))
        times[:, 0], times[:, 7] = 0., 1.
        for i, bound in ((1, lo), (4, hi)):
            times[:, i:i+3] = np.divide(bound-orig, v, out=np.zeros_like(v), where=v != 0)
        times.clip(0., 1., out=times)
        times.sort(axis=1)
        best, at = np.full(count, np.inf), np.zeros(count)
        for i in range(7):
            begin, end = times[:, i], times[:, i+1]
            mid = (begin+end)*.5
            xyz = orig + v*mid[:, None]
            gap = xyz - np.clip(xyz, lo, hi)
            curvature = np.sum(np.where(gap != 0., v*v, 0.), axis=1)
            step = np.divide(np.sum(gap*v, axis=1), curvature, out=np.zeros(count), where=curvature > 0.)
            probe = np.clip(mid-step, begin, end)
            xyz = orig + v*probe[:, None]
            value = np.sum((xyz-np.clip(xyz, lo, hi))**2, axis=1)
            keep = value < best
            best[keep], at[keep] = value[keep], probe[keep]
        signed[outside], t[outside] = np.sqrt(best), at
    return signed, t


def _distances(a, b, lo, hi, radius):
    """Cull separated pairs; return exact distances wherever penetration is possible."""
    import numpy as np
    dist = _lower(np.minimum(a, b), np.maximum(a, b), lo, hi)
    at = np.zeros_like(dist)
    pairs = np.flatnonzero((dist < radius) & (a != b).any(axis=-1))
    a, b = a.reshape(-1, 3), b.reshape(-1, 3)
    for start in range(0, len(pairs), 8192):
        indices = pairs[start:start+8192]
        dist.flat[indices], at.flat[indices] = _segment_distance(a[indices], b[indices], lo, hi)
    return dist, at


def _sweep(a, b, lo, hi, radius, tolerance, distances, passed, sphere):
    """Certify each pair of clear samples under linear joint interpolation.

    Every point of the moving segment lies in the box of its four endpoints.
    Also, minimum signed distance to a static box changes at most as quickly
    as the faster endpoint. These bounds can certify a whole time interval.
    Ambiguous intervals are divided, never reported as collisions without a
    witness and never reported as clear on the strength of sampling alone.
    """
    import numpy as np
    eligible = passed[:-1] & passed[1:]
    limit = radius-tolerance-_EPS
    peak = (0., 0, 0., 0)
    if not eligible.any():
        return 0, 0, peak
    if sphere:
        distance, when = _distances(a[:-1, 0], a[1:, 0], lo, hi, radius)
        bad = eligible & (distance < limit)
        if bad.any():
            i = int(np.argmin(np.where(bad, distance, np.inf)))
            peak = (float(radius-distance[i]), i, float(when[i]), 0)
        return int(bad.sum()), 0, peak
    low, high = np.minimum(a, b), np.maximum(a, b)
    bound = _lower(np.minimum(low[:-1], low[1:]), np.maximum(high[:-1], high[1:]), lo, hi)
    da, db = np.diff(a, axis=0), np.diff(b, axis=0)
    speed = np.maximum(np.linalg.norm(da, axis=-1), np.linalg.norm(db, axis=-1))
    frame, segment = np.nonzero(eligible[:, None] & (bound < limit)
                                & (distances[:-1]+distances[1:]-speed < 2*limit))
    bad, unresolved = np.zeros_like(eligible), np.zeros_like(eligible)
    start = np.zeros(len(frame))
    d0, d1 = distances[frame, segment], distances[frame+1, segment]
    budget = _MAX_PROBES
    for depth in range(_MAX_DEPTH):
        if not len(frame):
            break
        if len(frame) > budget:
            unresolved[frame[budget:]] = True
            frame, segment, start = frame[:budget], segment[:budget], start[:budget]
            d0, d1 = d0[:budget], d1[:budget]
        if not len(frame):
            break
        budget -= len(frame)
        half = .5**(depth+1)
        mid = start + half
        idx = frame, segment
        u, v = a[idx]+mid[:, None]*da[idx], b[idx]+mid[:, None]*db[idx]
        dm, _ = _distances(u, v, lo, hi, radius)
        hit = dm < limit
        if hit.any():
            bad[frame[hit]] = True
            i = int(dm.argmin())
            if radius-dm[i] > peak[0]:
                peak = (float(radius-dm[i]), int(frame[i]), float(mid[i]), int(segment[i]))
        threshold = 2*limit + half*speed[idx]
        left = (~bad[frame]) & (d0+dm < threshold)
        right = (~bad[frame]) & (dm+d1 < threshold)
        frame = np.concatenate((frame[left], frame[right]))
        segment = np.concatenate((segment[left], segment[right]))
        start = np.concatenate((start[left], mid[right]))
        d0, d1 = np.concatenate((d0[left], dm[right])), np.concatenate((dm[left], d1[right]))
    unresolved[frame] = True
    return int(bad.sum()), int((unresolved & ~bad).sum()), peak


def _reach(row, a, b):
    """Necessary geometric reach from a fixed anchor; no claim about joint limits."""
    import numpy as np
    length = np.linalg.norm(b-a, axis=-1)
    maximum = length.sum(axis=1)
    minimum = np.maximum(2.*length.max(axis=1)-maximum, 0.)
    anchor = a[:, 0]
    if "position" in row:
        nearest = farthest = np.linalg.norm(anchor-row["position"], axis=-1)
    else:
        lo, hi = np.asarray(row["boxMin"]), np.asarray(row["boxMax"])
        # If an anchor is inside, the nearest point on the *surface* is on a face.
        nearest = np.abs(_lower(anchor, anchor, lo, hi))
        farthest = np.linalg.norm(np.maximum(np.abs(lo-anchor), np.abs(hi-anchor)), axis=-1)
    error = np.maximum(np.maximum(nearest-maximum, minimum-farthest), 0.)
    return error, minimum, maximum


def _nearest_farthest_corner(a, b, lo, hi):
    """Minimum over time of the distance to the farthest box corner.

    The farthest corner changes only at a center plane. Each of the at
    most four pieces can therefore be solved by one point projection.
    """
    import numpy as np
    center = .5*(lo+hi)
    v = b-a
    length2 = np.sum(v*v, axis=1)
    times = np.zeros((len(a), 5))
    times[:, -1] = 1.
    np.divide(center-a, v, out=times[:, 1:4], where=v != 0.)
    times.clip(0., 1., out=times)
    times.sort(axis=1)
    best, at = np.full(len(a), np.inf), np.zeros(len(a))
    for left, right in zip(times.T[:-1], times.T[1:]):
        midpoint = a+(.5*(left+right))[:, None]*v
        corner = np.where(midpoint < center, hi, lo)
        t = np.divide(np.sum((corner-a)*v, axis=1), length2,
                      out=np.zeros(len(a)), where=length2 > 0.)
        np.clip(t, left, right, out=t)
        p = a+t[:, None]*v
        distance = np.linalg.norm(np.maximum(np.abs(lo-p), np.abs(hi-p)), axis=1)
        keep = distance < best
        best[keep], at[keep] = distance[keep], t[keep]
    return best, at


def _reach_sweep(row, a, b, minimum, maximum, valid, failed):
    """Find reach deficits missed between source samples, retaining a time witness."""
    import numpy as np
    from motion_quality import closest_approach
    complete = valid[1:] & valid[:-1]
    # A moving shoulder/hip is interpolated directly. Interpolating the
    # elbow as well would shorten the arm during a turn. Allow sub-micron
    # roundoff in FK, but do not guess how a changing-length limb deforms.
    lengths = np.linalg.norm(a-b, axis=2)
    fixed = (np.abs(np.diff(lengths, axis=0)) <= 1e-6).all(axis=1)
    row["unresolvedIntervals"] = int((complete & ~fixed & ~failed[:-1] & ~failed[1:]).sum())
    i = np.flatnonzero(complete & fixed)
    if not len(i):
        return None
    left, right = a[i, 0], a[i+1, 0]
    inner, outer = (minimum[i]+minimum[i+1])*.5, (maximum[i]+maximum[i+1])*.5
    if "position" in row:
        nearest, at = closest_approach(left-row["position"], right-row["position"])
        error = inner-nearest
    else:
        lo, hi = np.asarray(row["boxMin"]), np.asarray(row["boxMax"])
        # Within a box the nearest surface can be too far away. Outside,
        # the largest distance to the box is attained at an endpoint.
        signed, at = _segment_distance(left, right, lo, hi)
        error = -signed-outer
        far, when = _nearest_farthest_corner(left, right, lo, hi)
        shortfall = inner-far
        replace = shortfall > error
        error[replace], at[replace] = shortfall[replace], when[replace]
    inside = (at > 0.) & (at < 1.)
    bad = inside & (error > row["toleranceMetres"]+_EPS)
    row["violatedIntervals"] = int((bad & ~failed[i] & ~failed[i+1]).sum())
    j = int(np.where(inside, error, -1.).argmax())
    if not inside[j] or error[j] <= 0.:
        return None
    value = float(error[j]) if bad[j] else min(float(error[j]), row["toleranceMetres"])
    return value, int(i[j]), float(at[j]), float(inner[j]), float(outer[j])


def _measure_row(row, sk, xyz, low, high, offset, *, edges=None, palms=None):
    import numpy as np
    from motion_quality import uses_palm, PALM
    start, end = row["startFrame"], row["endFrame"]
    reach, avoid = row["mode"] == "reach", row["mode"] == "avoid"
    row.update(status="inconclusive", measuredFrames=0, missingFrames=end-start, violatedFrames=None,
               violatedIntervals=0, unresolvedIntervals=0, peakFrame=None, peakFraction=None, peakSegment=None,
               maxPenetrationMetres=None, maxReachErrorMetres=None)
    if high <= low:
        row["reason"] = "window_outside_motion"
        return
    try:
        if edges is None:
            edges = _edges(sk, row["joint"], reach)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        row["reason"] = "unsupported_skeleton"
        return
    if not edges or xyz is None or max(max(p) for p in edges) >= xyz.shape[1]:
        row["reason"] = "missing_evidence"
        return
    indices = np.asarray(edges)
    local = xyz[low-offset:high-offset]
    a, b = local[:, indices[:, 0]], local[:, indices[:, 1]]
    if uses_palm(sk, row["joint"]):
        if reach:
            # Reach is geometric. The hand adds one fixed length, whatever its current orientation.
            a = np.concatenate((a, b[:, -1:]), axis=1)
            b = np.concatenate((b, b[:, -1:]+PALM[row["joint"].split("-")[0]]), axis=1)
        elif palms is None:
            row["reason"] = "missing_evidence"
            return
        else:
            a = b = palms[low-offset:high-offset, None].copy()
    valid = (np.isfinite(a) & np.isfinite(b)).all(axis=(1, 2))
    if reach:
        valid &= (np.linalg.norm(a-b, axis=2) > _EPS).all(axis=1)
    if not valid.any():
        row["reason"] = "missing_evidence"
        return
    if not valid.all():
        # Missing samples interrupt the path. Do not interpolate across a gap.
        a[~valid] = b[~valid] = 0.
    count = int(valid.sum())
    row.update(measuredFrames=count, missingFrames=end-start-count)
    tolerance = row["toleranceMetres"]
    if reach:
        error, minimum, maximum = _reach(row, a, b)
    else:
        lo, hi = np.asarray(row["boxMin"]), np.asarray(row["boxMax"])
        radius = row["radiusMetres"]
        if avoid:
            distances, _ = _distances(a, b, lo, hi, radius)
            depths = np.maximum(radius-distances, 0.)
        else:
            # An inset box is convex. Keeping both endpoints inside at both
            # keys proves containment of the entire linearly swept capsule.
            overlap = np.maximum(lo-np.minimum(a, b), np.maximum(a, b)-hi)
            depths = np.maximum(overlap.max(axis=-1)+radius, 0.)
            if np.any(hi-lo < 2.*(radius-tolerance-_EPS)):
                row["reason"] = "box_too_small"
        error = depths.max(axis=1)
    error[~valid] = -1.
    failed = error > tolerance+_EPS
    row["violatedFrames"] = int(failed.sum())
    f = int(error.argmax())
    value, fraction = float(error[f]), 0.
    if not failed[f]:
        value = min(value, tolerance)
    if reach:
        inner, outer = float(minimum[f]), float(maximum[f])
        peak = _reach_sweep(row, a, b, minimum, maximum, valid, failed)
        if peak and peak[0] > value:
            value, f, fraction, inner, outer = peak
        row.update(minReachMetres=inner, maxReachMetres=outer, maxReachErrorMetres=value,
                   peakSegment=[edges[0][0], edges[-1][1]])
        if failed.any() or row["violatedIntervals"]:
            row["reason"] = "out_of_reach"
    else:
        s = int(depths[f].argmax())
        if avoid:
            bad, unknown, peak = _sweep(a, b, lo, hi, radius, tolerance, distances,
                                        valid & ~failed, len(edges) == 1 and edges[0][0] == edges[0][1])
            row.update(violatedIntervals=bad, unresolvedIntervals=unknown)
            if peak[0] > value:
                value, f, fraction, s = peak
        row.update(maxPenetrationMetres=value, peakSegment=list(edges[s]))
    row.update(peakFrame=low+f, peakFraction=fraction)
    if row["violatedFrames"] or row["violatedIntervals"]:
        row["status"] = "failed"
    elif row["missingFrames"]:
        row["reason"] = "window_outside_motion" if end > high or start < low else "missing_evidence"
    elif row["unresolvedIntervals"]:
        row["reason"] = "sweep_uncertain"
    else:
        row["status"] = "passed"


def _palms(data, sk, row):
    from motion_quality import uses_palm, target_points
    if row["mode"] != "reach" and uses_palm(sk, row["joint"]):
        try:
            return target_points(data, sk, row["joint"])
        except (KeyError, IndexError, TypeError, ValueError):
            return None


def measure(data, sk, space, *, offset=0):
    """Measure FK joint positions in source-frame coordinates without modifying inputs."""
    import numpy as np
    validate(space)
    count = len(data["root_positions"])
    if type(offset) is not int or offset < 0 or count < 1 or count+offset > 9600:
        raise ValueError("Invalid motion interval for space measurement")
    xyz = data.get("posed_joints")
    if xyz is not None:
        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim != 3 or xyz.shape[0] != count or xyz.shape[-1] != 3:
            xyz = None
    rows = []
    for i, raw in enumerate(space, 1):
        start, end = raw.get("startFrame", offset), raw.get("endFrame", offset+count)
        if start >= end:
            # Explicitly reversed requests already failed validation. A single
            # bound may be valid for a longer candidate in this same audition.
            from motion_quality import TargetWindowError
            metric = "spaceReachErrorMetres" if raw["mode"] == "reach" else "spacePenetrationMetres"
            raise TargetWindowError("Space window outside selected clip", metric=metric)
        row = dict(raw, index=i, startFrame=start, endFrame=end, toleranceMetres=raw.get("toleranceMetres", 0.))
        _measure_row(row, sk, xyz, max(offset, start), min(offset+count, end), offset, palms=_palms(data, sk, row))
        rows.append(row)
    failed = sum(row["status"] == "failed" for row in rows)
    unknown = sum(row["status"] == "inconclusive" for row in rows)
    result = dict(schema="ruyi.motion.space.v1", unit="m", up="Y", interpolation="linear_joint_positions",
                  failedCount=failed, unknownCount=unknown, constraints=rows,
                  status="failed" if failed else "inconclusive" if unknown else "passed")
    for key in ("maxPenetrationMetres", "maxReachErrorMetres"):
        result[key] = max((row[key] for row in rows if row[key] is not None), default=None)
    return result


def issues(report):
    for row in report["constraints"]:
        if row["status"] == "passed":
            continue
        reach = row["mode"] == "reach"
        missing = row["status"] == "inconclusive"
        frame = row["peakFrame"]
        yield dict(index=row["index"], joint=row["joint"], limit=row["toleranceMetres"],
                   metric="spaceReachErrorMetres" if reach else "spacePenetrationMetres",
                   value=None if missing else row["maxReachErrorMetres" if reach else "maxPenetrationMetres"],
                   frames=None if missing else [frame, frame+(2 if row["peakFraction"] else 1)],
                   action="missing_evidence" if missing else "review_reach" if reach else "review_space_collision")


def guard(before, candidate, sk, space):
    """Require clearance on each edited bone and both intervals touching an edited key.

    Unrelated collisions elsewhere in the clip remain visible in the final
    report. Never let their peak depth conceal a smaller new violation.
    """
    import numpy as np
    from motion_quality import uses_palm
    validate(space)
    old, new = before["posed_joints"], candidate["posed_joints"]
    if new.shape != old.shape or not np.isfinite(new).all():
        return "space_inconclusive"
    moved = (np.abs(new-old) > _EPS).any(axis=2)
    for raw in space:
        start = raw.get("startFrame", 0)
        end = min(len(new), raw.get("endFrame", len(new)))
        if start >= end:
            continue
        reach = raw["mode"] == "reach"
        try:
            edges = _edges(sk, raw["joint"], reach)
        except (KeyError, TypeError, AttributeError, IndexError, ValueError):
            return "space_inconclusive"
        # Reach depends on the complete chain. Each individual capsule must
        # independently clear a room or an obstacle.
        groups = [edges] if reach else [[pair] for pair in edges]
        palms = _palms(candidate, sk, raw)
        if not reach and uses_palm(sk, raw["joint"]) and (palms is None or not np.isfinite(palms[start:end]).all()):
            return "space_inconclusive"
        for group in groups:
            indices = list({i for edge in group for i in edge})
            changed = moved[start:end, indices].any(axis=1)
            if palms is not None:
                previous = _palms(before, sk, raw)
                if previous is None:
                    return "space_inconclusive"
                changed |= (np.abs(palms[start:end]-previous[start:end]) > _EPS).any(axis=1)
            if not changed.any():
                continue
            boundaries = np.flatnonzero(np.diff(np.r_[False, changed, False])) + start
            extra = 1 if raw["mode"] in ("avoid", "reach") else 0
            for left, right in boundaries.reshape(-1, 2):
                lo = max(start, int(left)-extra)
                hi = min(end, int(right)+extra)
                row = dict(raw, startFrame=lo, endFrame=hi, toleranceMetres=raw.get("toleranceMetres", 0.))
                _measure_row(row, sk, new, lo, hi, 0, edges=group, palms=palms)
                if row["status"] != "passed":
                    return "space_conflict" if row["status"] == "failed" else "space_inconclusive"
    return None
