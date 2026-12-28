"""Compare whole NPZ candidates with one immutable set of local, CPU-only checks.

The returned shortlist is for review. Geometric and numerical feasibility do
not establish prompt fidelity, acting quality or contact on a retargeted mesh.
"""
import math
from pathlib import Path
import re

from motion_hyperlink import audition_support
from motion_quality import ANALYSIS_MAX_FRAMES
from motion_rules import AUDITION


# (low, high, measured field, section, direction). Do not infer natural limits
# from a single clip. An unset condition is deliberately not a hard constraint.
_RULES = {
    "framesMin": (3, ANALYSIS_MAX_FRAMES, "frames", "", "min"),
    "framesMax": (3, ANALYSIS_MAX_FRAMES, "frames", "", "max"),
    "speedMin": (0, 1000, "averageSpeedMetresPerSecond", "profile", "min"),
    "speedMax": (0, 1000, "averageSpeedMetresPerSecond", "profile", "max"),
    "turnMinDegrees": (-36000, 36000, "turnDegrees", "profile", "min"),
    "turnMaxDegrees": (-36000, 36000, "turnDegrees", "profile", "max"),
    "pathMinMetres": (0, 10000, "horizontalPathMetres", "profile", "min"),
    "pathMaxMetres": (0, 10000, "horizontalPathMetres", "profile", "max"),
    "displacementMinMetres": (0, 10000, "displacementMetres", "measurements", "min"),
    "displacementMaxMetres": (0, 10000, "displacementMetres", "measurements", "max"),
    "riseMinMetres": (-1000, 1000, "riseMetres", "measurements", "min"),
    "riseMaxMetres": (-1000, 1000, "riseMetres", "measurements", "max"),
    "maxLoopRootGapMetres": (0, 100, "rootGapMetres", "loop", "max"),
    "maxLoopFootGapMetres": (0, 100, "footGapMetres", "loop", "max"),
    "maxLoopVelocityGap": (0, 1000, "rootVelocityGapMetresPerSecond", "loop", "max"),
    "maxLoopRotationDegrees": (0, 180, "rotationGapDegrees", "loop", "max"),
    "maxLoopContactMismatch": (0, 4, "contactMismatchChannels", "loop", "max"),
}
_STEP_RULES = frozenset(("stepsMin", "stepsMax"))
SIX_POINT = "maxSixPointPenetrationMetres"
if Path(__file__).with_name("motion_footprint.py").is_file():
    _RULES[SIX_POINT] = (0, 10, SIX_POINT, "measurements", "max")
if audition_support("motionIntent"):
    import motion_intent
    _RULES.update(motion_intent.RULES)
    _RULES.update(stepsMin=(0, 9600, "steps", "measurements", "min"),
                  stepsMax=(0, 9600, "steps", "measurements", "max"))
    _INTENT_RULES = frozenset(motion_intent.RULES)
else:
    _INTENT_RULES = frozenset()
CRITERIA = dict(
    type="object", additionalProperties=False, minProperties=1,
    description="Optional hard bounds over full source clips. Speed and velocity in m/s. Path and displacement "
                "are horizontal. Rise is signed end minus start Y. Loop gates require loopMode. "
                "grip checks palm separation over [startFrame,endFrame) in metres, including linear "
                "motion between adjacent samples. It cannot verify hand orientation or grasp.",
    properties={key: dict(type="integer" if key.startswith("frames") or key in _STEP_RULES or key == "maxLoopContactMismatch"
                         else "number", minimum=lo, maximum=hi) for key, (lo, hi, *_) in _RULES.items()})
if _INTENT_RULES:
    for name, description in motion_intent.DESCRIPTIONS.items():
        CRITERIA["properties"][name]["description"] = description
    for key in _STEP_RULES:
        CRITERIA["properties"][key]["description"] = (
            "Count stable new foot support events, excluding initial stance. Both feet landing together count "
            "once. Uncertain support is inconclusive. This is distinct from changes of the leading foot.")
if SIX_POINT in _RULES:
    CRITERIA["properties"][SIX_POINT]["description"] = (
        "Maximum ground penetration in metres at both ankles, toe bases and toe ends. Requires explicit "
        "groundMetres and six independently observed FK landmarks. Unavailable evidence is inconclusive.")
CRITERIA["properties"]["grip"] = dict(
    type="object", required=["distanceMetres", "toleranceMetres"], additionalProperties=False,
    properties=dict(distanceMetres=dict(type="number", minimum=0, maximum=5),
                    toleranceMetres=dict(type="number", minimum=0, maximum=1),
                    startFrame=dict(type="integer", minimum=0, maximum=9599),
                    endFrame=dict(type="integer", minimum=1, maximum=9600)))
if audition_support("carriedBox"):
    from motion_carried_box import SCHEMA as CARRIED_BOX
    CRITERIA["properties"]["carriedBox"] = CARRIED_BOX
if audition_support("trajectoryXZ"):
    import motion_trajectory
    CRITERIA["properties"]["trajectoryXZ"] = motion_trajectory.SCHEMA
PINS = "pinTargets"
if audition_support(PINS):
    import motion_pose_pins
    CRITERIA["properties"][PINS] = dict(
        motion_pose_pins.PIN_TARGETS,
        description=motion_pose_pins.PIN_TARGETS["description"] + " The source is a separate approved NPZ whose "
        "SHA-256 must be bound in expectedSources; it may equal a candidate. Whole clip only, never per phase. "
        "Each key passes, fails or is inconclusive on its own; missing evidence never passes.")


def _pin_source(args):
    pins = args.get("criteria", {}).get(PINS) if isinstance(args.get("criteria"), dict) else None
    return pins.get("source") if isinstance(pins, dict) else None


def _number(value, rule):
    return (type(value) in (int, float) and rule["minimum"] <= value <= rule["maximum"]
            and (rule["type"] != "integer" or type(value) is int))


def validate(args):
    """Also validate when called directly in a worker, before evaluating any candidate."""
    motions = args["motions"]
    if (not isinstance(motions, list) or not 1 <= len(motions) <= 12 or any(
            not isinstance(p, str) or not p.lower().endswith(".npz") for p in motions)
            or len(set(motions)) != len(motions)):
        raise ValueError("Audition needs 1–12 distinct NPZ sources")
    if "reference" in args:
        name = args["reference"]
        if not isinstance(name, str) or not name.lower().endswith(".npz") or name in motions:
            raise ValueError("Reference must be a separate NPZ outside the candidate list")
    if "intent" in args:
        if (not _INTENT_RULES or args["intent"] not in motion_intent.ACTIVITIES
                or args.get("biomechanics", {}).get("activity", "general") not in ("general", args["intent"])):
            raise ValueError("Select one motion intent consistent with the biomechanics activity")
    if "briefId" in args and (not isinstance(args["briefId"], str)
                              or not re.fullmatch("[0-9a-f]{64}", args["briefId"])):
        raise ValueError("Invalid briefId")
    if any(k in args for k in ("source", "startFrame", "endFrame")):
        raise ValueError("Audition always evaluates the complete source")
    if "phases" in args:
        if not audition_support("motionPhases"):
            raise ValueError("Motion phases are unavailable")
        from motion_phases import validate as validate_phases
        validate_phases(args)
    if "suggestTimeMap" in args:
        if not audition_support("suggestTimeMap"):
            raise ValueError("Time map proposals are unavailable")
        from motion_time_suggestion import validate as validate_suggestion
        validate_suggestion(args)
    if "craft" in args:
        if not audition_support("motionCraft"):
            raise ValueError("Craft notes are unavailable")
        from motion_craft import sources as craft_sources, validate as validate_craft
        validate_craft(args["craft"])
        extra = set(craft_sources(args["craft"]))-set(motions)-{args.get("reference")}
        if extra and len(extra | set(motions) | {_pin_source(args)} - {None}) > 12:
            raise ValueError("Audition reads at most 12 clips including the other clips named in craft. Send fewer motions")
    if "maxPenetrationMetres" in args.get("limits", {}) and "groundMetres" not in args:
        raise ValueError("Use groundMetres for floor penetration")
    targets = args.get("targets", [])
    if len({(row["frame"], row["joint"]) for row in targets}) != len(targets):
        raise ValueError("Duplicate effector target")
    criteria = args.get("criteria", {})
    if not isinstance(criteria, dict) or "criteria" in args and not criteria:
        raise ValueError("Expected nonempty criteria")
    if SIX_POINT in criteria:
        ground = args.get("groundMetres")
        if type(ground) not in (int, float) or not -10000 <= ground <= 10000:
            raise ValueError("Supply groundMetres for the six-point foot clearance check")
    for key, bound in criteria.items():
        if key == PINS and key in CRITERIA["properties"]:
            motion_pose_pins.validate(bound)
            if args.get("sourceFps", 30) != motion_pose_pins.FPS:
                raise ValueError("Pose pins compare 30 fps masters")
            continue
        if key == "trajectoryXZ" and key in CRITERIA["properties"]:
            motion_trajectory.validate(bound)
            continue
        if key == "carriedBox" and key in CRITERIA["properties"]:
            from motion_carried_box import validate as validate_box
            validate_box(bound)
            continue
        if key == "grip":
            grip = CRITERIA["properties"]["grip"]
            if not isinstance(bound, dict):
                raise ValueError(f"criteria.grip is {bound!r}. Supply an object with distanceMetres and toleranceMetres.")
            for field in grip["required"]:
                if field not in bound:
                    raise ValueError(f"criteria.grip.{field} is missing. Supply a distance in metres.")
            for field, value in bound.items():
                rule = grip["properties"].get(field)
                if rule is None:
                    raise ValueError(f"criteria.grip.{field} is unknown. Remove this field.")
                if not _number(value, rule):
                    raise ValueError(f"criteria.grip.{field} is {value!r}. Use {rule['type']} values "
                                     f"from {rule['minimum']} to {rule['maximum']}.")
            start, end = bound.get("startFrame", 0), bound.get("endFrame", 9600)
            if start >= end:
                raise ValueError(f"criteria.grip.startFrame is {start} and endFrame is {end}. "
                                 "Set endFrame above startFrame. The end is exclusive.")
            continue
        if key not in _RULES:
            raise ValueError(f"criteria.{key} is unknown. Remove this field.")
        rule = CRITERIA["properties"][key]
        if not _number(bound, rule):
            raise ValueError(f"criteria.{key} is {bound!r}. Use {rule['type']} values from {rule['minimum']} to {rule['maximum']}.")
        if key.startswith("maxLoop") and args.get("loopMode") not in ("inPlace", "travel"):
            raise ValueError("Use loopMode for loop closure criteria")
        high = key.replace("Min", "Max")
        if "Min" in key and type(criteria.get(high)) in (int, float) and bound > criteria[high]:
            raise ValueError(f"criteria.{key} is {bound} and {high} is {criteria[high]}. Set {key} no higher than {high}.")


def _measure(data, sk, grip, carried_box=None, trajectory=None):
    from motion_quality import closest_approach, effector_index, target_points
    import numpy as np
    roots = data["root_positions"]
    delta = roots[-1] - roots[0]
    values = dict(displacementMetres=float(np.linalg.norm(delta[[0, 2]])), riseMetres=float(delta[1]))
    if trajectory is not None:
        values.update(motion_trajectory.measure(data, trajectory))
    if carried_box is not None:
        from motion_carried_box import measure
        values.update(measure(data, sk, carried_box))
    if grip:
        start, end = grip.get("startFrame", 0), grip.get("endFrame", len(roots))
        values.update(gripErrorMetres=None, gripPeakFrame=None, gripPeakFraction=None)
        xyz = data.get("posed_joints")
        if (xyz is not None and xyz.ndim == 3 and xyz.shape[0] == len(roots)
                and xyz.shape[-1] == 3 and start < end <= len(roots)):
            try:
                left, right = (effector_index(sk, hand) for hand in ("left-hand", "right-hand"))
            except (KeyError, AttributeError, IndexError, TypeError, ValueError):
                return values
            if left == right or not (0 <= left < xyz.shape[1] and 0 <= right < xyz.shape[1]):
                return values
            try:
                a, b = (target_points(data, sk, hand, slice(start, end)) for hand in ("left-hand", "right-hand"))
            except (KeyError, IndexError, TypeError, ValueError):
                return values
            separation = a.astype(float) - b.astype(float)
            distance = np.linalg.norm(separation, axis=-1)
            errors = np.abs(distance - grip["distanceMetres"])
            if np.isfinite(errors).all():
                index = int(errors.argmax())
                peak, fraction = float(errors[index]), 0.
                if len(errors) > 1:
                    # Maximum distance is at a key. A closer approach can
                    # occur strictly inside an interval, even for equal keys.
                    nearest, at = closest_approach(separation[:-1], separation[1:])
                    shortfall = np.where((at > 0.) & (at < 1.), grip["distanceMetres"]-nearest, -1.)
                    i = int(shortfall.argmax())
                    if shortfall[i] > peak:
                        index, peak, fraction = i, float(shortfall[i]), float(at[i])
                values.update(gripErrorMetres=peak, gripPeakFrame=index+start, gripPeakFraction=fraction)
    return values


def _probe(data, sk, rate, criteria, intent, *, estimated, ground, offset=0, source=None):
    """Whole-source or per-phase measurements on the same reconstructed pose."""
    values = _measure(data, sk, criteria.get("grip"), criteria.get("carriedBox"), criteria.get("trajectoryXZ"))
    if offset:
        for key, value in values.items():
            if key.endswith("PeakFrame") and value is not None:
                values[key] = value+offset
    import motion_join
    values.update(motion_join.worst(data, sk, rate, offset, ground=ground))
    if criteria.keys() & _STEP_RULES:
        values.update(motion_intent.step_events(data, sk, estimated=estimated, offset=offset, source=source))
    if SIX_POINT in criteria:
        from motion_footprint import measure
        proof = measure(data, sk, ground=ground, offset=offset, estimated=estimated)
        values["footClearance"] = proof
        values[SIX_POINT] = proof["maxPenetrationMetres"]
    names = [_RULES[key][2] for key in criteria if key in _INTENT_RULES]
    if intent or names:
        evidence = motion_intent.measure(data, sk, rate, estimated=estimated, ground=ground)
        values.update({key: evidence["signals"][key] for key in names})
        if intent == "step":
            from motion_step import assess
            values["intent"] = assess(data, sk, rate, evidence, values, ground=ground, offset=offset)
        elif intent:
            values["intent"] = motion_intent.assess(intent, evidence)
    return values


def _gates(report, criteria):
    for key, limit in criteria.items():
        peak, width = None, 1
        if key == PINS:
            yield from motion_pose_pins.gates(report["measurements"][PINS], limit["keys"])
            continue
        if key == SIX_POINT:
            proof = report["measurements"]["footClearance"]
            value, peak = report["measurements"][key], proof["firstPeakFrame"]
            direction = "max"
        elif key == "carriedBox":
            values = report["measurements"]
            value, peak = values["carriedBoxPenetrationMetres"], values["carriedBoxPeakFrame"]
            limit, direction = limit.get("toleranceMetres", 0.), "max"
            if values.get("carriedBoxPeakFraction"):
                width = 2
        elif key in ("grip", "trajectoryXZ"):
            prefix = "grip" if key == "grip" else "trajectory"
            value = report["measurements"][prefix+"ErrorMetres"]
            peak = report["measurements"][prefix+"PeakFrame"]
            if key == "grip" and report["measurements"].get("gripPeakFraction"):
                width = 2
            limit, direction = limit["toleranceMetres"], "max"
        else:
            _, _, metric, section, direction = _RULES[key]
            value = (report.get(section, {}) if section else report).get(metric)
        if value is None or not math.isfinite(value):
            yield dict(metric=key, value=None, limit=limit, action="missing_evidence", frames=None)
        elif (value < limit if direction == "min" else value > limit):
            action = {SIX_POINT: "review_foot_clearance", "trajectoryXZ": "review_trajectory",
                      "carriedBox": "review_carried_box", "grip": "review_grip"}.get(key)
            if not action:
                action = ("review_intent" if key in _INTENT_RULES or key in _STEP_RULES else
                          "review_loop" if key.startswith("maxLoop") else "review_path")
            issue = dict(metric=key, value=value, limit=limit, action=action,
                         frames=None if peak is None else [peak, peak+width])
            if key == SIX_POINT:
                issue["joint"] = proof["joint"]
            yield issue


def _failure(statuses, issues):
    if "failed" in statuses or any(i.get("value") is not None for i in issues):
        return "failed"
    if "inconclusive" in statuses or issues:
        return "inconclusive"
    return "passed" if "passed" in statuses else "measured"


def _compact(report, criteria, index, digest):
    gates = list(_gates(report, criteria))
    components = ["scene", "space", "biomechanics"]
    statuses = {k: report[k]["status"] for k in components if k in report}
    if criteria:
        statuses["criteria"] = _failure(["passed"], gates)
    status = _failure([report["status"], *statuses.values()], gates)
    bio = report.get("biomechanics", {})
    score = bio.get("score")
    if score is not None and not 0 <= score <= 100:
        raise ValueError("Invalid biomechanics score")
    issues = list(report["issues"]) + gates
    decisive = []
    for issue in issues:
        decisive.append({k: issue[k] for k in ("metric", "action", "value", "limit", "bound", "part", "joint", "pin", "quantity",
                                               "frames") if k in issue})
    if status in ("passed", "measured") and (bio.get("eligible") is False or decisive):
        raise ValueError("Inconsistent audition evidence")
    metrics = {k: report["metrics"].get(k) for k in (
        "maxContactDriftMetres", "maxPenetrationMetres", "maxRootAcceleration", "peakAngularSpeedDegrees")}
    metrics.update(report["measurements"])
    metrics.update({k: report["profile"].get(k) for k in ("averageSpeedMetresPerSecond", "turnDegrees")})
    for key in ("scene", "space"):
        for name in ("maxContactErrorMetres", "maxReachErrorMetres", "maxPenetrationMetres"):
            if name in report.get(key, {}):
                metrics[key+name[0].upper()+name[1:]] = report[key][name]
    return dict(index=index, sha256=digest, frames=report["frames"], fps=report["fps"], joints=report["joints"],
                status=status, eligible=status in ("passed", "measured"), checks=statuses, score=score,
                issueCount=len(decisive), issues=decisive[:3], metrics=metrics)


def _cue_status(item):
    tiers = [value for value in (item.get("intent", {}).get("status"), item.get("phaseIntentStatus"),
                                 item.get("phaseGestureStatus")) if value]
    return max(tiers, key=motion_intent.ORDER.index) if tiers else None


def _rank(item):
    # Soft scores only break ties inside the same feasibility tier. Keep a
    # stable input order for exact ties, including clips with the same hash.
    score = item.get("selectionScore", item["score"])
    intent = item.get("intent")
    intent_status = _cue_status(item)
    glides = "slide" in [row["intent"].get("activity") for row in (item, *item.get("phases", ())) if row.get("intent")]
    cue_score = intent["score"] if intent else min(
        (row["intent"]["score"] or 0 for row in item.get("phases", ()) if "intent" in row), default=0)
    return (AUDITION.status.index(item["status"]),
            motion_intent.ORDER.index(intent_status) if intent_status else 0,
            item.get("reference", {}).get("status") == "inconclusive",
            # Joint scores do not see a foot that skates.
            score is None, -(score or 0)+(0 if glides else AUDITION.footSlideCostPerMetre*(item.get("metrics", {}).get("footSlideMetres") or 0)), -(cue_score or 0), item["index"])


def _reference(args):
    from compose import load_clip, skeleton
    from motion_hyperlink import sha256
    from motion_quality import estimated_source, pose_tracks
    from motion_reference_profile import describe, measure
    from plugin import source
    name = args["reference"]
    fps = args.get("sourceFps", 30)
    r, p, _ = load_clip(dict(source=name, sourceFps=fps), analysis=True)
    sk = skeleton(r.shape[1])
    data = pose_tracks(r, p, sk, fps, args.get("groundMetres"))
    features = measure(data, sk, fps, estimated=estimated_source(name))
    return features, describe(features, sha256(source(name, {".npz"})))


def audition(job, args, progress):
    from compose import AnalysisLengthError
    from motion_hyperlink import sha256
    from motion_quality import analyze, estimated_source, TargetWindowError
    from plugin import save, source
    validate(args)
    criteria = args.get("criteria", {})
    intent = args.get("intent")
    phases = args.get("phases")
    if phases:
        import motion_phases
        from motion_quality import analysis_input, analyze_tracks
    use_fidelity = bool(intent or phases or "reference" in args or SIX_POINT in criteria or PINS in criteria
                        or criteria.keys() & (_INTENT_RULES | _STEP_RULES))
    params = {k: args[k] for k in ("sourceFps", "groundMetres", "targets", "scene", "space", "limits",
                                    "biomechanics", "loopMode", "craft") if k in args}
    if "craft" in args:
        import motion_craft
    ref = None
    if "reference" in args:
        import motion_reference_profile as style
        progress("measuring reference motion")
        ref, description = _reference(args)
    pinned = None
    if PINS in criteria:
        progress("measuring pinned poses")
        pinned, pin_summary = motion_pose_pins.prepare(criteria[PINS])

    def probe(data, sk, rate):
        # Use the same source-rate FK as the hard checks. Curves stay in the
        # worker and are discarded immediately after comparing each clip.
        values = _probe(data, sk, rate, criteria, intent, estimated=estimated, ground=args.get("groundMetres"))
        if pinned is not None:
            values[PINS] = motion_pose_pins.compare(pinned, data, sk, estimated=estimated, rate=rate)
        if ref is not None:
            if ref["reason"]:
                comparison = style.unavailable("reference_unavailable")
            elif ref["skeleton"] != sk.name:
                comparison = style.unavailable("skeleton_mismatch")
            else:
                comparison = style.compare(ref, style.measure(data, sk, rate, estimated=estimated))
            values["comparison"] = comparison
        return values

    candidates, warnings = [], []
    for index, path in enumerate(args["motions"], 1):
        progress(f"checking motion {index}/{len(args['motions'])}")
        digest = sha256(source(path, {".npz"}))
        if ref is not None and digest == description["sourceSha256"]:
            raise ValueError("A reference cannot also be a candidate")
        estimated = estimated_source(path) if use_fidelity else False
        request = dict(params, source=path, intent=intent)
        try:
            if phases:
                data, sk, rate, offset = analysis_input(request, progress)
                phase_rows = motion_phases.evaluate(data, sk, rate, phases, estimated=estimated,
                                                    ground=args.get("groundMetres"), progress=progress)
            report = (analyze_tracks(data, sk, rate, request, offset, probe=probe,
                                     accents=motion_phases.accents(phase_rows)) if phases
                      else analyze(job, request, progress, persist=False, probe=probe))
        except (TargetWindowError, AnalysisLengthError) as exc:
            # Only these two missing measurements are local to a candidate.
            row = dict(index=index, sha256=digest, status="inconclusive", eligible=False,
                       score=None, checks={}, metrics={}, issueCount=1,
                       issues=[dict(metric=getattr(exc, "metric", "targetErrorMetres"), action="missing_evidence",
                                    value=None, frames=None)])
            if ref is not None:
                style.attach(row, style.unavailable("insufficient_evidence"))
            if intent:
                row["intent"] = motion_intent.missing(intent)
            if isinstance(exc, AnalysisLengthError):
                warnings.append(f"Candidate {index}: {exc}")
                row.update(frames=exc.frames, fps=exc.rate, joints=exc.joints)
                row["issues"][0].update(limit=ANALYSIS_MAX_FRAMES, observedValue=exc.frames, message=str(exc))
                if phases:
                    data = sk = None
                    row.update(phases=[], checks={"phases": "inconclusive"})
            elif phases:
                row.update(frames=len(data["root_positions"]), fps=rate, joints=len(sk.bone_order_names))
                motion_phases.attach(row, phase_rows)
            if "craft" in args:
                why = "budget_exceeded" if isinstance(exc, AnalysisLengthError) else "targets_outside_motion"
                row["craft"] = motion_craft.missing(args["craft"], why, row["status"])
            candidates.append(row)
            continue
        warnings.extend(f"Candidate {index}: {note}" for note in report.get("warnings", ()))
        if (any(name in params and name not in report for name in ("biomechanics", "scene", "space", "craft"))
                or "loopMode" in params and "loop" not in report):
            raise ValueError("Missing audition evidence")
        if ref is not None:
            comparison = report["measurements"].pop("comparison")
        if intent:
            cues = report["measurements"].pop("intent")
        row = _compact(report, criteria, index, digest)
        if intent:
            row["intent"] = cues
        if ref is not None:
            style.attach(row, comparison)
        if phases:
            motion_phases.attach(row, phase_rows)
        if "craft" in args:
            # Attached last. No gate and no ranking reads these notes. Only a declared burst can raise the soft score.
            row["craft"] = motion_craft.compact(motion_craft.finish(report["craft"], row["status"]))
        candidates.append(row)
    candidates.sort(key=_rank)
    accepted = [row for row in candidates if row["eligible"]]
    # Keep numerical feasibility intact. An explicit movement conflict may
    # still disqualify a recommendation, including an otherwise perfect match.
    recommended = next((row["index"] for row in accepted if _cue_status(row) != "conflict"), None)
    # A shortlist without a requested hard check is measurement only.
    status = ("passed" if accepted and accepted[0]["status"] == "passed" else "inconclusive"
              if accepted or any(row["status"] == "inconclusive" for row in candidates) else "failed")
    report = dict(schema="ruyi.motion.audition.v1", status=status, count=len(candidates),
                  eligibleCount=len(accepted), recommendedIndex=recommended,
                  reviewRequired=True, candidates=candidates)
    if warnings:
        report["warnings"] = warnings
    if "briefId" in args:
        report["briefId"] = args["briefId"]
    if ref is not None:
        report["reference"] = description
    if pinned is not None:
        report[PINS] = pin_summary
    if intent:
        report["intent"] = intent
    if phases:
        report.update(phaseCount=len(phases), phasesSha256=motion_phases.digest(phases))
    if "suggestTimeMap" in args:
        from motion_time_suggestion import suggest

        def recheck(trial):
            # Re-evaluate every requested constraint on one trial, without
            # loading another source, creating a job or changing the ranking.
            from motion_quality import analyze_tracks
            plan = {k: v for k, v in request.items() if k != "craft"}
            analysis = analyze_tracks(trial, sk, rate, plan, offset, probe=probe)
            if ref is not None:
                comparison = analysis["measurements"].pop("comparison")
            assessed = _compact(analysis, criteria, index, digest)
            if ref is not None:
                style.attach(assessed, comparison)
            stages = motion_phases.evaluate(trial, sk, rate, motion_phases.without_craft(phases), estimated=estimated,
                                            ground=args["groundMetres"], progress=progress)
            motion_phases.attach(assessed, stages)
            return assessed

        report["timeMapSuggestion"] = suggest(args, candidates[0], data, sk, estimated=estimated,
                                               recheck=recheck, progress=progress)
    save(job / "audition.json", report)
    return report
