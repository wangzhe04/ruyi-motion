"""Kinematic evidence for authored character motion. No anatomical or clinical cutoffs."""
import math

ACTIVITIES = ("general", "idle", "walk", "run", "turn", "stop", "slide", "jump", "interaction", "dance")
STYLES = ("neutral", "restrained", "expressive")
SIDES = ("left", "right")
LIMBS = ("UpperArm", "Forearm", "Wrist", "Thigh", "Shin", "Ankle")
TORSO = ("lowerSpine", "middleSpine", "upperSpine", "neck")
BONES = TORSO + tuple(side+name for side in SIDES for name in LIMBS)
METRICS = (tuple(side+name for side in SIDES for name in ("ElbowFlexion", "KneeFlexion"))
           + ("trunkLean", "pelvisTilt", "shoulderTilt", "shoulderPelvisYaw")
           + tuple(name+kind for name in BONES for kind in ("Swing", "Twist")))
BOUNDS = dict(minDegrees=(-180, 180), maxDegrees=(-180, 180),
              maxSpeedDegreesPerSecond=(0, 43200), maxChangeDegreesPerFrame=(0, 180))
LIMIT = dict(type="object", additionalProperties=False, required=["metric", "kind"],
             properties=dict(metric=dict(type="string", enum=list(METRICS)),
                             kind=dict(type="string", enum=["hard", "soft"]),
                             weight=dict(type="number", minimum=.1, maximum=10),
                             **{key: dict(type="number", minimum=a, maximum=b)
                                for key, (a, b) in BOUNDS.items()}),
             anyOf=[dict(required=[key]) for key in BOUNDS])
SCHEMA = dict(type="object", additionalProperties=False,
              description="Human motion evidence. Degrees relative to the skeleton rest pose. Elbows and knees "
                          "are 0 when straight. Only explicit hard limits gate generation. A soft score is "
                          "a style heuristic. On SOMA, neckSwing measures Neck1. Its hard maxDegrees also "
                          "bounds Neck2 and Head separately. Use motion_analyze for peaks and evidence.",
              properties=dict(activity=dict(type="string", enum=list(ACTIVITIES), default="general"),
                              style=dict(type="string", enum=list(STYLES), default="neutral"),
                              limits=dict(type="array", minItems=1, maxItems=24, items=LIMIT)))
VERSION = "ruyi.motion.biomechanics.v1"


def validate(policy):
    if (not isinstance(policy, dict) or set(policy)-SCHEMA["properties"].keys()
            or policy.get("activity", "general") not in ACTIVITIES
            or policy.get("style", "neutral") not in STYLES):
        raise ValueError("Invalid biomechanics activity or style")
    limits = policy.get("limits", [])
    if not isinstance(limits, list) or not int("limits" in policy) <= len(limits) <= 24:
        raise ValueError("Expected 1 to 24 biomechanics limits")
    seen = set()
    for row in limits:
        if (not isinstance(row, dict) or set(row)-LIMIT["properties"].keys()
                or row.get("metric") not in METRICS or row.get("kind") not in ("hard", "soft")
                or not row.keys() & BOUNDS.keys()):
            raise ValueError("Specify a metric and at least one explicit hard or soft bound")
        key = (row["metric"], row["kind"])
        if key in seen:
            raise ValueError("Duplicate biomechanics metric and kind")
        seen.add(key)
        if "weight" in row and row["kind"] != "soft":
            raise ValueError("Only a soft preference has a weight")
        for name, (low, high) in dict(BOUNDS, weight=(.1, 10.)).items():
            if name in row and (type(row[name]) not in (int, float) or not low <= row[name] <= high):
                raise ValueError("Invalid biomechanics " + name)
        if row.get("minDegrees", -180) > row.get("maxDegrees", 180):
            raise ValueError("Biomechanics minimum exceeds maximum")


def check_hard_ranges(hard):
    """Reject empty intersections with the measurement's mathematical range at generation only."""
    for row in hard:
        name = row["metric"]
        low, high = row.get("minDegrees", -180.), row.get("maxDegrees", 180.)
        if name.endswith(("Flexion", "Swing")) or name == "trunkLean":
            possible, domain = high >= 0., "[0,180]"
        elif name in ("pelvisTilt", "shoulderTilt"):
            possible, domain = high >= -90. and low <= 90., "[-90,90]"
        else:
            # _wrap maps a positive half-turn to -180.
            possible, domain = low < 180., "[-180,180)"
        if not possible:
            raise ValueError(f"Hard angle range for {name} cannot intersect {domain} degrees")


def _references(sk):
    """Static child axes in the joint's neutral coordinates. Never guess a missing hand axis."""
    from motion_quality import effector_index
    names = sk.bone_order_names
    parents = sk.joint_parents.tolist()
    human = sk.name == "smplx22"
    spine = (("spine1", "spine2", "spine3", "neck", "head") if human else
             ("Spine1", "Spine2", "Chest", "Neck1", "Neck2"))
    result = {key: (names.index(a), names.index(b)) for key, a, b in zip(TORSO, spine, spine[1:])}
    for side in SIDES:
        wrist = effector_index(sk, side+"-hand")
        elbow = parents[wrist]
        ankle = effector_index(sk, side+"-foot")
        knee = parents[ankle]
        tip = next((i for i, name in enumerate(names)
                    if parents[i] == wrist and "middle" in name.lower()), None)
        toes = sk.left_foot_joint_idx if side == "left" else sk.right_foot_joint_idx
        refs = [(parents[elbow], elbow), (elbow, wrist), (wrist, tip),
                (parents[knee], knee), (knee, ankle), (ankle, int(toes[1]))]
        result.update({side+name: pair for name, pair in zip(LIMBS, refs)})
    return result


def _direction(a, b):
    import numpy as np
    cross = np.linalg.norm(np.cross(a, b), axis=1)
    dot = np.sum(a*b, axis=1)
    return np.where(np.hypot(cross, dot) > 1e-8, np.degrees(np.arctan2(cross, dot)), np.nan)


def _wrap(angle):
    return (angle+180.) % 360.-180.


def _swing_twist(matrices, axis):
    """Decompose R = swing @ twist about the neutral axis, without Euler-angle subtraction."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(matrices).as_quat()
    axial = q[:, :3] @ axis
    radial = np.linalg.norm(q[:, :3]-axial[:, None]*axis, axis=1)
    length = np.hypot(q[:, 3], axial)
    swing = np.degrees(2.*np.arctan2(radial, length))
    twist = _wrap(np.degrees(2.*np.arctan2(axial, q[:, 3])))
    # A half turn perpendicular to the bone has no unique twist.
    twist[length < 1e-5] = np.nan
    return swing, twist


def neck_bends(local, names, rest):
    """SOMA neck segments swing about their neutral bone axes. Head uses neutral up on both skeletons."""
    import numpy as np
    for joint, child in (("Neck1", "Neck2"), ("Neck2", "Head"), ("Head", None)):
        axis = rest[names.index(child)]-rest[names.index(joint)] if child else np.array([0., 1., 0.])
        length = np.linalg.norm(axis)
        rotation = local(joint)
        yield joint, _swing_twist(rotation, axis/length)[0] if length >= 1e-6 else np.full(len(rotation), np.nan)


def _angles(data, sk):
    import numpy as np
    points, rotations = data["posed_joints"], data["local_rot_mats"]
    refs = _references(sk)
    rest = sk.neutral_joints.numpy().astype(float)
    values = {}
    for bone, (joint, child) in refs.items():
        axis = rest[child]-rest[joint] if child is not None else np.zeros(3)
        length = np.linalg.norm(axis)
        if length < 1e-6:
            values[bone+"Swing"] = values[bone+"Twist"] = np.full(len(points), np.nan)
        else:
            values[bone+"Swing"], values[bone+"Twist"] = _swing_twist(rotations[:, joint], axis/length)
    for side in SIDES:
        for name, first, second in (("Elbow", "UpperArm", "Forearm"), ("Knee", "Thigh", "Shin")):
            top, mid = refs[side+first]
            _, end = refs[side+second]
            values[side+name+"Flexion"] = _direction(points[:, mid]-points[:, top], points[:, end]-points[:, mid])
    hips = points[:, [refs[side+"Thigh"][0] for side in SIDES]]
    shoulders = points[:, [refs[side+"UpperArm"][0] for side in SIDES]]
    trunk = shoulders.mean(axis=1)-hips.mean(axis=1)
    values["trunkLean"] = _direction(trunk, np.broadcast_to([0., 1., 0.], trunk.shape))
    lateral = []
    reliable = np.ones(len(points), dtype=bool)
    for key, pair in (("pelvisTilt", hips), ("shoulderTilt", shoulders)):
        v = pair[:, 0]-pair[:, 1]
        flat = np.linalg.norm(v[:, [0, 2]], axis=1)
        length = np.linalg.norm(v, axis=1)
        values[key] = np.where(length > 1e-6, np.degrees(np.arctan2(v[:, 1], flat)), np.nan)
        reliable &= flat > np.maximum(.1*length, 1e-6)
        lateral.append(v[:, [0, 2]])
    a, b = lateral
    yaw = np.arctan2(a[:, 1]*b[:, 0]-a[:, 0]*b[:, 1], np.sum(a*b, axis=1))
    values["shoulderPelvisYaw"] = np.where(reliable, _wrap(np.degrees(yaw)), np.nan)
    return values


def _extreme(values, start, *, low=False):
    import numpy as np
    if not np.isfinite(values).any():
        return None, None
    i = int((np.nanargmin if low else np.nanargmax)(values))
    return float(values[i]), i+start


def _track(name, values, fps, offset):
    import numpy as np
    valid = np.isfinite(values)
    step = np.diff(values)
    angular = name.endswith("Twist") or name == "shoulderPelvisYaw"
    if angular:
        step = _wrap(step)
    runs = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    span = None
    if len(runs):
        # No gap interpolation. A 179° to −179° crossing spans 2°, not 358°.
        span = max(float(np.ptp(np.unwrap(values[a:b], period=360.) if angular else values[a:b]))
                   for a, b in runs)
    low, low_frame = _extreme(values, offset, low=True)
    high, high_frame = _extreme(values, offset)
    _, peak = _extreme(abs(values), offset)
    change, change_frame = _extreme(abs(step), offset+1)
    acceleration, accel_frame = _extreme(abs(np.diff(step))*fps**2, offset+1)
    pair = np.isfinite(step[:-1]) & np.isfinite(step[1:])
    reverse = np.where(pair, np.where(step[:-1]*step[1:] < 0., np.minimum(abs(step[:-1]), abs(step[1:])), 0.),
                       np.nan)
    reversal, reversal_frame = _extreme(reverse, offset+1)
    row = dict(metric=name, measuredFrames=int(valid.sum()), minDegrees=low, minFrame=low_frame,
               maxDegrees=high, maxFrame=high_frame, spanDegrees=span, peakFrame=peak,
               maxChangeDegreesPerFrame=change, changePeakFrame=change_frame,
               peakSpeedDegreesPerSecond=change*fps if change is not None else None, speedPeakFrame=change_frame,
               peakAccelerationDegreesPerSecondSquared=acceleration, accelerationPeakFrame=accel_frame,
               peakReversalDegrees=reversal, reversalFrame=reversal_frame)
    return row, step


def _support(data, sk, offset):
    import numpy as np
    from motion_quality import contact_evidence, contact_tracks
    _, labels = contact_tracks(data, sk)
    evidence = contact_evidence(labels, "fk_velocity_height")
    info = dict(source=evidence["source"], status=evidence["status"], leftFraction=None, rightFraction=None,
                doubleFraction=None, airFraction=None, transitions=None, runs=[], truncated=False)
    if evidence["status"] != "estimated":
        return info
    code = labels[:, :2].any(axis=1).astype(int) + 2*labels[:, 2:].any(axis=1)
    names = ("none", "left", "right", "both")
    borders = np.r_[0, np.flatnonzero(np.diff(code))+1, len(code)]
    info.update(leftFraction=float(np.mean(code == 1)), rightFraction=float(np.mean(code == 2)),
                doubleFraction=float(np.mean(code == 3)), airFraction=float(np.mean(code == 0)),
                transitions=len(borders)-2, truncated=len(borders) > 49,
                runs=[dict(state=names[code[a]], startFrame=int(a)+offset, endFrame=int(b)+offset)
                      for a, b in zip(borders[:48], borders[1:49])])
    return info


def _neck_tracks(data, sk, rules):
    if sk.name in ("somaskel30", "somaskel77") and any(
            one["metric"] == "neckSwing" and one["kind"] == "hard" and "maxDegrees" in one for one in rules):
        names = sk.bone_order_names
        return dict(neck_bends(lambda joint: data["local_rot_mats"][:, names.index(joint)], names, sk.neutral_joints.numpy().astype(float)))


def _neck_peak(neck, rule, bound):
    import numpy as np
    if neck and (rule["metric"], rule["kind"], bound) == ("neckSwing", "hard", "maxDegrees"):
        return np.fmax.reduce(list(neck.values()))


def _checks(policy, angles, steps, fps, offset, neck=None):
    import numpy as np
    rows = []
    for rule in policy.get("limits", ()):
        name = rule["metric"]
        for bound in BOUNDS:
            if bound not in rule:
                continue
            limit = rule[bound]
            speed = bound == "maxSpeedDegreesPerSecond"
            pair = speed or bound == "maxChangeDegreesPerFrame"
            values = abs(steps[name])*(fps if speed else 1.) if pair else angles[name]
            peak = _neck_peak(neck, rule, bound)
            if peak is not None:
                # Preserve the Neck1 reading on a pass. On a breach cite the worst offending segment.
                values = np.where(peak > limit, peak, values)
            finite = np.isfinite(values)
            low = bound == "minDegrees"
            violated = (values < limit if low else values > limit) & finite
            if peak is not None:
                finite = np.isfinite(list(neck.values())).all(axis=0)
            value, frame = _extreme(values, offset+int(pair), low=low)
            status = "failed" if violated.any() else "inconclusive" if not finite.all() else "passed"
            if status == "inconclusive":
                value, frame = None, None
            action = ("missing_evidence" if status == "inconclusive" else "review_speed" if speed
                      else "review_change" if pair else "review_angle")
            rows.append(dict(metric=name, kind=rule["kind"], bound=bound, limit=limit, value=value,
                             peakFrame=frame, status=status, action=action, weight=rule.get("weight", 1.),
                             measuredFrames=int(finite.sum()), violatedFrames=int(violated.sum())))
            if peak is not None:
                rows[-1]["localPeaks"] = {part: _extreme(track, offset)[0] for part, track in neck.items()}
                if frame is not None:
                    rows[-1]["part"] = next(part for part, track in neck.items() if track[frame-offset] == value)
    return rows


def _skip(delta, change, windows):
    """Worst reversal outside declared hits, and second differences with those hits set to zero."""
    import numpy as np
    hit = np.zeros(len(delta), dtype=bool)
    for start, end in windows:
        hit[max(0, start):max(0, end)] = True
    hit = hit[:-1] | hit[1:]
    pair = delta[:-1]*delta[1:]
    reverse = np.where((pair < 0.) & ~hit, np.minimum(abs(delta[:-1]), abs(delta[1:])), 0.)
    return float(reverse.max()), int(reverse.argmax()) + 1, np.where(hit & np.isfinite(change), 0., change)


def _style(activity, style, data, sk, fps, rows, steps, checks, support, *, accents=()):
    """Transparent editing preferences. These signals never impose implicit hard limits."""
    import numpy as np
    from motion_quality import motion_profile
    by_name = {row["metric"]: row for row in rows}
    factor = {"restrained": 1.35, "neutral": 1., "expressive": .65}[style]
    factor *= {"run": .8, "jump": .75, "dance": .6}.get(activity, 1.)
    hints, deductions = [], {}
    worst, spike = 0., None
    roughness = []
    for name, delta in steps.items():
        reverse, at = (by_name[name][key] for key in ("peakReversalDegrees", "reversalFrame"))
        if reverse is None:
            continue
        change = abs(np.diff(delta))
        if accents:
            # The measured track keeps its real peaks. A skipped hit can only raise the score.
            reverse, at, change = _skip(delta, change, accents)
        d = np.abs(delta[np.isfinite(delta)])
        reference = max(1., 4.*float(np.median(d)))
        if reverse-reference > worst:
            worst, spike = reverse-reference, (name, reference, reverse, at)
        roughness.append(float(np.nanmean(change)) * (fps/30.)**2)
    if spike is not None:
        name, reference, reverse, at = spike
        hints.append(dict(metric=name, kind="soft", status="failed", action="review_reversal",
                          value=reverse, limit=reference, peakFrame=at))
    deductions["reversals"] = min(30., factor*worst)
    deductions["roughness"] = min(15., factor*float(np.mean(roughness))) if roughness else 0.
    profile = motion_profile(data, sk, fps)
    duration = (len(data["root_positions"])-1)/fps
    # Optional motion intent. Do not require ground contact during flight or
    # world-space travel from a treadmill cycle.
    expectation = None
    if duration >= .5:
        if activity == "idle":
            expectation = ("averageSpeedMetresPerSecond", profile["averageSpeedMetresPerSecond"], .1, True)
        elif activity == "stop":
            tail = data["root_positions"][-max(2, round(.25*fps)):, [0, 2]]
            terminal = float(np.linalg.norm(np.diff(tail, axis=0), axis=1).mean()*fps)
            expectation = ("terminalSpeedMetresPerSecond", terminal, .2, True)
        elif activity in ("walk", "run"):
            knee = max((by_name[s+"KneeFlexion"]["spanDegrees"] or 0., s+"KneeFlexion") for s in SIDES)
            expectation = (knee[1], knee[0], 10., False)
        elif activity == "turn" and profile["turnDegrees"] is not None:
            expectation = ("turnDegrees", abs(profile["turnDegrees"]), 15., False)
        elif activity == "jump":
            expectation = ("rootVerticalSpanMetres", float(np.ptp(data["root_positions"][:, 1])), .08, False)
    if expectation:
        metric, value, limit, upper = expectation
        excess = (value-limit if upper else limit-value)/limit
        if excess > 0:
            deductions["activity"] = min(20., 20.*excess)
            hints.append(dict(metric=metric, value=value, limit=limit, kind="soft", status="failed",
                              action="review_activity", peakFrame=None))
    if activity == "walk" and support["airFraction"] is not None and support["airFraction"] > .25:
        hints.append(dict(metric="airFraction", value=support["airFraction"], limit=.25, kind="soft",
                          status="failed", action="review_support", peakFrame=None))
        deductions["support"] = 10.*support["airFraction"]
    soft = [row for row in checks if row["kind"] == "soft"]
    if any(row["status"] == "inconclusive" for row in soft):
        return None, hints, deductions
    if soft:
        loss = 0.
        for row in soft:
            if row["status"] == "failed":
                excess = abs(row["value"]-row["limit"])/max(1., abs(row["limit"]))
                loss += row["weight"]*(.5*min(1., excess)+.5*row["violatedFrames"]/row["measuredFrames"])
        deductions["preferences"] = 45.*loss/sum(row["weight"] for row in soft)
    score = round(max(0., 100.-sum(deductions.values())), 4)
    return score, hints, deductions


def compact(report):
    fields = ("schema", "activity", "style", "status", "eligible", "score", "hardFailures", "unknownCount",
              "softWarnings", "highlights", "reason", "sourceStart", "sourceEnd", "repair", "accentFrames")
    summary = {k: report[k] for k in fields if k in report}
    summary["support"] = {k: v for k, v in report["support"].items() if k not in ("runs", "truncated")}
    return summary


def rank_key(report):
    """Sort ascending. Ties preserve caller order, and unscored results follow scored peers."""
    tier = {"passed": 0, "measured": 1, "inconclusive": 2, "failed": 3}[report["status"]]
    return tier, report["score"] is None, -(report["score"] or 0.)


def ranking(candidates):
    ordered = sorted(candidates, key=lambda item: rank_key(item["biomechanics"]))
    return [dict(rank=rank, candidate=item["candidate"],
                 **{k: item["biomechanics"][k] for k in ("status", "eligible", "score")})
            for rank, item in enumerate(ordered, 1)]


def issues(report):
    for row in report["limits"]:
        if row["kind"] != "hard" or row["status"] == "passed":
            continue
        frame = row["peakFrame"]
        pair = row["bound"] in ("maxSpeedDegreesPerSecond", "maxChangeDegreesPerFrame")
        yield dict(metric=row["metric"], value=row["value"], limit=row["limit"], bound=row["bound"],
                   frames=None if frame is None else [frame-int(pair), frame+1], action=row["action"],
                   **({"part": row["part"]} if "part" in row else {}))


def evaluate(data, sk, fps, policy, *, offset=0, detail=False, ground=None, fk=False, estimated=False, accents=()):
    """Evaluate fresh master-space FK. Only pass fk=True immediately after pose_tracks."""
    import numpy as np
    from motion_quality import pose_tracks
    validate(policy)
    size = len(data["root_positions"])
    if not 2 <= size <= 9600 or not 1 <= fps <= 240 or not 0 <= offset <= 9599:
        raise ValueError("Invalid biomechanics window or frame rate")
    if not fk:
        data = pose_tracks(data["local_rot_mats"], data["root_positions"], sk, fps, ground)
    activity, style = policy.get("activity", "general"), policy.get("style", "neutral")
    supported = sk.name in ("smplx22", "somaskel30", "somaskel77")
    angles = _angles(data, sk) if supported else {key: np.full(size, np.nan) for key in METRICS}
    if estimated:
        for metric in METRICS:
            if metric.endswith(("Swing", "Twist")):
                angles[metric] = np.full(size, np.nan)
    rows, steps = [], {}
    for metric in METRICS:
        row, steps[metric] = _track(metric, angles[metric], fps, offset)
        if row["measuredFrames"] < size:
            row["reason"] = ("estimated_pose" if estimated else "unsupported_human_skeleton" if not supported
                             else "missing_or_singular_reference")
        rows.append(row)
    support = _support(data, sk, offset)
    neck = None if estimated else _neck_tracks(data, sk, policy.get("limits", ()))
    checks = _checks(policy, angles, steps, fps, offset, neck)
    hard = [row for row in checks if row["kind"] == "hard"]
    failed = [row for row in hard if row["status"] == "failed"]
    unknown = [row for row in hard if row["status"] == "inconclusive"]
    status = "failed" if failed else "inconclusive" if unknown else "passed" if hard else "measured"
    if supported:
        score, hints, deductions = _style(activity, style, data, sk, fps, rows, steps, checks, support,
                                          accents=[(a-offset, b-offset) for a, b in accents])
        if accents:
            for hint in hints:
                if hint["action"] == "review_reversal":
                    hint["peakFrame"] += offset
    else:
        score, hints, deductions = None, [], {}
    warnings = [row for row in checks if row["kind"] == "soft" and row["status"] != "passed"] + hints
    highlights = [{k: row[k] for k in ("metric", "kind", "status", "peakFrame", "value", "limit", "action", "bound", "part")
                   if k in row} for row in (failed+unknown+warnings)[:4]]
    report = dict(schema=VERSION, activity=activity, style=style, status=status, eligible=not failed and not unknown,
                  score=None if unknown else score, hardFailures=len(failed),
                  unknownCount=sum(c["status"] == "inconclusive" for c in checks),
                  softWarnings=len(warnings), highlights=highlights, sourceStart=offset, sourceEnd=offset+size,
                  support=support, angles=rows, limits=checks, deductions=deductions, hints=hints,
                  reference=dict(up="Y", angleUnit="degree", fps=fps, groundMetres=ground,
                                 flexion="incoming_to_outgoing_straight_zero",
                                 yaw="hip_to_shoulder_right_to_left_about_world_Y",
                                 swingTwist="local_neutral_bone_axis_swing_times_twist",
                                 twistRange="[-180,180)", velocity="shortest_step_absolute"))
    if accents:
        report["accentFrames"] = [list(row) for row in accents]
    if not supported:
        report["reason"] = "unsupported_human_skeleton"
    elif estimated:
        report.update(reason="estimated_pose", score=None)
    return report if detail else compact(report)


def _steps(metric, values):
    import numpy as np
    change = np.diff(values)
    return _wrap(change) if metric.endswith("Twist") or metric == "shoulderPelvisYaw" else change


def _request_change(rule, values):
    """Bounded angular corrections, plus isolated reversals when a speed bound was requested."""
    import numpy as np
    low, high = rule.get("minDegrees", -180.), rule.get("maxDegrees", 180.)
    gap = min(.002, (high-low)/2.)
    goal = np.where(values < low, low+gap, np.where(values > high, high-gap, values))
    limit = min(rule.get("maxChangeDegreesPerFrame", 180.), rule.get("maxSpeedDegreesPerSecond", 5400.)/30.)
    if limit < 180.:
        d = _steps(rule["metric"], values)
        reverse = (d[:-1]*d[1:] < 0.) & (np.maximum(abs(d[:-1]), abs(d[1:])) > limit)
        center = values[1:-1] + .5*(d[1:]-d[:-1])
        goal[1:-1] = np.where(reverse, np.clip(center, low, high), goal[1:-1])
    return np.nan_to_num(np.clip(goal-values, -4.99, 4.99))


def _protected(n, args):
    import numpy as np
    frames = np.arange(n)
    mask = np.zeros(n, dtype=bool)
    for key in args.get("targets", ()):
        mask |= abs(frames-key["frame"]) < key.get("falloffFrames", 6)
    for group, margin in (("scene", 4), ("space", 0)):
        for row in args.get(group, ()):
            mask[max(0, row.get("startFrame", 0)-margin):row.get("endFrame", n)+margin] = True
    if args.get("loopMode"):
        mask[[0, 1, -2, -1]] = True
    return mask


def _propose(data, sk, args, rules, angles, support):
    import numpy as np
    refs = _references(sk)
    rest = sk.neutral_joints.numpy().astype(float)
    rotations = data["local_rot_mats"]
    fixed = _protected(len(rotations), args)
    edits = {}
    for rule in rules:
        metric = rule["metric"]
        bone = metric.removesuffix("Swing").removesuffix("Twist")
        if metric.endswith("Flexion"):
            bone = metric.replace("ElbowFlexion", "Forearm").replace("KneeFlexion", "Shin")
        # Derived global angles and spine axes move other chains and have no
        # unique local solution. Leave them for explicit authoring.
        if bone not in refs or bone in TORSO:
            continue
        joint, child = refs[bone]
        if child is None:
            continue
        axis = rest[child]-rest[joint]
        if np.linalg.norm(axis) < 1e-6:
            continue
        axis /= np.linalg.norm(axis)
        direction = rotations[:, joint] @ axis
        if not metric.endswith("Twist"):
            if metric.endswith("Flexion"):
                axis = rest[joint]-rest[int(sk.joint_parents[joint])]
            direction = np.cross(axis, direction)
        norm = np.linalg.norm(direction, axis=1, keepdims=True)
        unit = np.divide(direction, norm, out=np.zeros_like(direction), where=norm > 1e-6)
        change = _request_change(rule, angles[metric])
        change[fixed] = 0.
        if bone.endswith(("Thigh", "Shin", "Ankle")):
            channels = slice(0, 2) if bone.startswith("left") else slice(2, 4)
            planted = support[:, channels].any(axis=1)
            change[planted | np.r_[False, planted[:-1]]] = 0.
        if np.any(change):
            edits.setdefault(joint, np.zeros_like(direction))
            edits[joint] += unit * change[:, None]
    for key in edits:
        length = np.linalg.norm(edits[key], axis=1, keepdims=True)
        edits[key] *= np.minimum(1., 4.99/np.maximum(length, 1e-12))
    return {j: delta for j, delta in edits.items() if np.any(delta)}


def _errors(rules, angles, neck=None):
    """Preserve each frame and each hard bound separately. Never trade between limits."""
    import numpy as np
    errors = []
    for rule in rules:
        name = rule["metric"]
        for key in BOUNDS:
            if key not in rule:
                continue
            peak = _neck_peak(neck, rule, key)
            values = angles[name] if peak is None else peak
            if key in ("maxChangeDegreesPerFrame", "maxSpeedDegreesPerSecond"):
                values = abs(_steps(name, values))*(30. if key == "maxSpeedDegreesPerSecond" else 1.)
            errors.append(np.maximum(0., rule[key]-values if key == "minDegrees" else values-rule[key]))
    return np.concatenate(errors) if errors else np.array([])


def repair_angles(r, p, sk, args, *, support=None, estimated=False):
    """Try a single small correction in output coordinates, then measure the quantized proposal."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from motion_quality import foot_indices, pose_tracks
    rules = [row for row in args["biomechanics"].get("limits", ()) if row["kind"] == "hard"]
    report = dict(requested=True, status="unchanged", affectedFrames=0, maxRotationDegrees=0.,
                  maxDisplacementMetres=0., rotationLimitDegrees=5., displacementLimitMetres=.08)
    if estimated:
        return r, dict(report, reason="estimated_pose")
    if sk.name not in ("smplx22", "somaskel30", "somaskel77") or not rules:
        return r, dict(report, reason="diagnostic_only")
    ground = args.get("groundMetres")
    root = p.astype(np.float32).astype(float)
    def tracks(value):
        return pose_tracks(value.astype(np.float32).astype(float), root, sk, 30, ground)
    base = tracks(r)
    angles = _angles(base, sk)
    before = _errors(rules, angles, _neck_tracks(base, sk, rules))
    count = int((before > 0.).sum())
    report.update(violationsBefore=count, violationsAfter=count)
    if not np.isfinite(before).all():
        return r, dict(report, reason="missing_evidence")
    if not count:
        return r, dict(report, reason="already_satisfied")
    planted = base["foot_contacts"] if support is None else base["foot_contacts"] | support
    edits = _propose(base, sk, args, rules, angles, planted)
    if not edits:
        return r, dict(report, reason="protected_or_diagnostic")
    original = base["posed_joints"]
    joints = list(edits)
    local = base["local_rot_mats"][:, joints]
    feet = foot_indices(sk)
    for scale in (1., .5, .25):
        out = r.copy()
        for joint, delta in edits.items():
            out[:, joint] = Rotation.from_rotvec(np.deg2rad(delta*scale)).as_matrix() @ r[:, joint]
        candidate = tracks(out)
        positions = candidate["posed_joints"]
        movement = np.linalg.norm(positions-original, axis=2)
        relative = local.swapaxes(-1, -2) @ candidate["local_rot_mats"][:, joints]
        changed = np.degrees(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()).reshape(len(r), -1)
        if not np.isfinite(movement).all() or movement.max() > .08 or changed.max() > 5.:
            reason = "displacement_limit"
            continue
        if ground is not None and (positions[:, feet, 1] < np.minimum(ground, original[:, feet, 1])-1e-5).any():
            reason = "ground_penetration"
            continue
        after = _errors(rules, _angles(candidate, sk), _neck_tracks(candidate, sk, rules))
        if not np.isfinite(after).all() or ((after > 0.) & ((before == 0.) | (after > before+1e-4))).any():
            reason = "regressed_constraint"
            continue
        if not ((before > 0.) & ((after == 0.) | (after < before-1e-4))).any():
            reason = "no_measured_improvement"
            continue
        report.update(status="applied", scale=scale, violationsAfter=int((after > 0.).sum()),
                      maxRotationDegrees=float(changed.max()), maxDisplacementMetres=float(movement.max()),
                      affectedFrames=int((changed.max(axis=1) > 1e-7).sum()),
                      peakFrame=int(changed.max(axis=1).argmax()))
        return out, report
    return r, dict(report, status="rejected", reason=reason)
