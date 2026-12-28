"""Bounded, absolute-frame phase reviews on one already reconstructed master."""
import hashlib
import json
import math
import struct
from motion_hyperlink import audition_support

MAX_PHASES = 8
MAX_EVALUATIONS = 24
HARD = ("criteria", "limits", "targets", "scene", "space")
FIELDS = ("startFrame", "endFrame", "intent", "gesture", "hand", "craft", *HARD)
STATUS = ("failed", "inconclusive", "passed", "measured")


def schema(inputs, criteria):
    # Pose pins name absolute frames of the whole clip, so they never become phase-local criteria.
    numeric = {name: value for name, value in criteria["properties"].items()
               if not name.startswith("maxLoop") and name != "pinTargets"}
    options = {key: inputs[key] for key in ("intent", "limits", "targets", "scene", "space")}
    options.update(startFrame=dict(type="integer", minimum=0, maximum=9597),
                   endFrame=dict(type="integer", minimum=3, maximum=9600),
                   criteria=dict(type="object", additionalProperties=False, minProperties=1, properties=numeric))
    choices = ["intent", *HARD]
    optional = {}
    if audition_support("phaseGestures"):
        from motion_gestures import GESTURE, HAND
        options.update(gesture=GESTURE, hand=HAND)
        choices.append("gesture")
        optional = {"dependentRequired": {"hand": ["gesture"]},
                    "not": {"required": ["hand", "gesture"], "properties": {"gesture": {"const": "look-up"}}}}
    if audition_support("motionCraft"):
        from motion_craft import PHASE
        options["craft"] = PHASE
        choices.append("craft")
    if audition_support("singleStepIntent"):
        options["intent"] = dict(inputs["intent"], enum=[*inputs["intent"]["enum"], "step"],
                                 description="Use step for one complete single-foot transfer between double "
                                             "stances. Requires stepsMin and stepsMax both 1. Use walk for cycles.")
        optional["if"] = {"required": ["intent"], "properties": {"intent": {"const": "step"}}}
        optional["then"] = {"required": ["criteria"], "properties": {"criteria": {
            "required": ["stepsMin", "stepsMax"], "properties": {"stepsMin": {"const": 1}, "stepsMax": {"const": 1}}}}}
    return dict(type="array", minItems=2, maxItems=MAX_PHASES,
                description="Ordered non-overlapping [startFrame,endFrame) windows, at least 3 frames each. "
                            "All nested frame numbers are absolute source frames. Omitted subwindows use "
                            "the phase bounds. Up to 24 phase/candidate pairs. Use whole-clip scene or space "
                            "checks across boundaries. Choose phase intents or one whole-clip intent.",
                items=dict(type="object", required=["startFrame", "endFrame"], additionalProperties=False,
                           properties=options, anyOf=[dict(required=[k]) for k in choices], **optional))


def digest(phases):
    """Sort keys and canonicalize JSON numbers independently of Python/JS decimal formatting."""
    def normalize(value):
        if type(value) in (float, int):
            if not math.isfinite(value):
                raise ValueError("Non-finite phase value")
            return "@"+struct.pack(">d", value or 0.).hex()
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value
    text = json.dumps(normalize(phases), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def validate(args):
    from motion_audition import validate as validate_candidate
    from motion_space import validate as validate_space
    phases = args["phases"]
    if ("intent" in args or not isinstance(phases, list) or not 2 <= len(phases) <= MAX_PHASES
            or len(phases)*len(args["motions"]) > MAX_EVALUATIONS):
        raise ValueError("Use 2–8 phases without a global intent and at most 24 phase/candidate pairs")
    previous = 0
    for phase in phases:
        if (not isinstance(phase, dict) or set(phase)-set(FIELDS)
                or not any(key in phase for key in ("intent", "gesture", "craft", *HARD))):
            raise ValueError("Each phase needs a gesture, intent, craft types or explicit checks")
        if "gesture" in phase or "hand" in phase:
            if not audition_support("phaseGestures"):
                raise ValueError("Gesture evidence is unavailable")
            from motion_gestures import validate as validate_gesture
            validate_gesture(phase)
        start, end = phase.get("startFrame"), phase.get("endFrame")
        if (type(start) is not int or type(end) is not int or not previous <= start <= end-3 or end > 9600):
            raise ValueError("Phases must be ordered, non-overlapping and at least three frames long")
        previous = end
        if "craft" in phase:
            if not audition_support("motionCraft"):
                raise ValueError("Craft notes are unavailable")
            from motion_craft import validate as validate_craft
            validate_craft(phase["craft"], phase=(start, end))
        rules = {k: v for k, v in phase.items() if k not in ("startFrame", "endFrame", "craft")}
        if rules.get("intent") == "step":
            bounds = rules.get("criteria")
            if (not audition_support("singleStepIntent") or not isinstance(bounds, dict)
                    or any(type(bounds.get(k)) is not int or bounds[k] != 1 for k in ("stepsMin", "stepsMax"))):
                raise ValueError("Single-step evidence needs a supported phase with stepsMin and stepsMax both 1")
            # The phase-only cue is not a whole-clip activity. All criteria
            # still go through the normal audition validation below.
            del rules["intent"]
        if "groundMetres" in args:
            rules["groundMetres"] = args["groundMetres"]
        if "pinTargets" in (rules.get("criteria") if isinstance(rules.get("criteria"), dict) else {}):
            raise ValueError("Pose pins use absolute whole-clip frames. Set them in the audition criteria")
        validate_candidate(dict(rules, motions=args["motions"]))
        if "space" in phase:
            validate_space(phase["space"])
        criteria = phase.get("criteria", {})
        keys = phase.get("targets", []) + criteria.get("trajectoryXZ", {}).get("points", [])
        if any(not start <= item["frame"] < end for item in keys):
            raise ValueError("Phase target and trajectory keys must lie in the phase in absolute source frames")
        windows = [*phase.get("space", []), *phase.get("scene", [])]
        windows.extend(criteria[k] for k in ("grip", "carriedBox") if k in criteria)
        for window in windows:
            if not start <= window.get("startFrame", start) < window.get("endFrame", end) <= end:
                raise ValueError("Phase check window must lie within its phase in absolute source frames")
            if "boxMin" in window and any(a >= b for a, b in zip(window["boxMin"], window["boxMax"])):
                raise ValueError("Invalid phase box")


def _local_criteria(criteria, start, end):
    """Only low-level metric functions take clip-local indices. Never rewrite the request."""
    local = dict(criteria)
    for key in ("grip", "carriedBox"):
        if key in local:
            rule = criteria[key]
            local[key] = dict(rule, startFrame=rule.get("startFrame", start)-start,
                              endFrame=rule.get("endFrame", end)-start)
    if "trajectoryXZ" in local:
        route = criteria["trajectoryXZ"]
        local["trajectoryXZ"] = dict(route, points=[dict(p, frame=p["frame"]-start) for p in route["points"]])
    return local


def _summary(statuses):
    return min(statuses, key=STATUS.index, default="measured")


def _metrics(report, phase):
    """Keep only requested measurements, never copy the raw trajectory, pose or room into a receipt."""
    from motion_audition import _RULES, SIX_POINT
    metrics = {}
    values = report["measurements"]
    for key in phase.get("criteria", {}):
        if key in _RULES:
            _, _, metric, section, _ = _RULES[key]
            metrics[metric] = (report[section] if section else report)[metric]
            if metric == "steps":
                metrics.update(stepFrames=values["stepFrames"], stepSupportStatus=values["stepSupportStatus"],
                               stepContext=values["stepContext"])
            if metric == SIX_POINT:
                metrics["footClearance"] = values["footClearance"]
        else:
            prefix = "trajectory" if key == "trajectoryXZ" else key
            metrics.update({name: value for name, value in values.items() if name.startswith(prefix)})
    for key in phase.get("limits", {}):
        metrics[key] = report["metrics"][key]
    if "targets" in phase:
        metrics["targetErrorMetres"] = max(t["errorMetres"] for t in report["targets"])
    for key in ("scene", "space"):
        for name in ("maxContactErrorMetres", "maxReachErrorMetres", "maxPenetrationMetres"):
            if name in report.get(key, {}):
                metrics[key+name[0].upper()+name[1:]] = report[key][name]
    return metrics


def evaluate(data, sk, rate, phases, *, estimated, ground, progress):
    from motion_audition import _failure, _gates, _probe
    from motion_intent import missing
    from motion_quality import analyze_tracks, assess, contact_mask
    rows = []
    for index, phase in enumerate(phases, 1):
        progress(f"checking phase {index}/{len(phases)}")
        start, end = phase["startFrame"], phase["endFrame"]
        activity = phase.get("intent")
        if activity == "step":
            import motion_step
        kind = phase.get("gesture")
        if kind:
            import motion_gestures
            hand = phase.get("hand", "right")
        if "craft" in phase:
            import motion_craft
        row = dict(index=index, startFrame=start, endFrame=end)
        rows.append(row)
        if end > len(data["root_positions"]):
            row.update(status="inconclusive", metrics={}, issueCount=1,
                       checks={key: "inconclusive" for key in HARD if key in phase},
                       issues=[dict(phaseIndex=index, metric="phaseWindow", value=None,
                                    action="missing_evidence", frames=None)])
            if activity:
                row["intent"] = motion_step.missing() if activity == "step" else missing(activity)
            if kind:
                row["gesture"] = motion_gestures.missing(kind, hand, "window_outside_motion")
            if "craft" in phase:
                row["craft"] = motion_craft.missing(phase["craft"], "window_outside_motion", row["status"])
            continue
        window = {k: v[start:end] for k, v in data.items() if k != "foot_contacts"}
        window["foot_contacts"] = contact_mask(window["posed_joints"], sk, rate, ground)
        criteria = _local_criteria(phase.get("criteria", {}), start, end)
        values = _probe(window, sk, rate, criteria, activity, estimated=estimated, ground=ground, offset=start,
                        source=data)
        plan = {k: v for k, v in phase.items() if k != "craft"}
        report = analyze_tracks(window, sk, rate, dict(plan, groundMetres=ground), start)
        report["measurements"] = values
        gates = list(_gates(report, criteria))
        checks = {}
        if criteria:
            checks["criteria"] = _failure(["passed"], gates)
        if "limits" in phase:
            checks["limits"] = _failure(["passed"], [i for i in report["issues"] if i["metric"] in phase["limits"]])
        if "targets" in phase:
            checks["targets"] = assess(report["metrics"], {}, report["targets"])["status"]
        for key in ("scene", "space"):
            if key in phase:
                checks[key] = report[key]["status"]
        issues = report["issues"]+gates
        fields = ("metric", "value", "action", "limit", "frames", "joint")
        details = [dict(phaseIndex=index, **{k: issue[k] for k in fields if k in issue}) for issue in issues[:3]]
        row.update(status=_summary(checks.values()), checks=checks, metrics=_metrics(report, phase),
                   issueCount=len(issues), issues=details)
        if activity:
            row["intent"] = values["intent"]
        if kind:
            row["gesture"] = motion_gestures.measure(window, sk, rate, kind, hand=hand, start=start, estimated=estimated)
        if "craft" in phase:
            # The full motion stays available, so a wind-up or a landing is not cut at the phase edge.
            notes = motion_craft.review(data, sk, rate, phase["craft"], ground=ground, scene=phase.get("scene"),
                                        estimated=estimated, start=start, end=end)
            row["_accents"] = motion_craft.accents(notes)
            row["craft"] = motion_craft.compact(motion_craft.finish(notes, row["status"]), 2)
    return rows


def accents(rows):
    """Hits declared per phase. Taken out of the rows, they only inform the whole-clip style score."""
    return [window for row in rows for window in row.pop("_accents", ())]


def without_craft(phases):
    """Timing trials recheck constraints. Notes on a discarded trial would help nobody."""
    return [{k: v for k, v in phase.items() if k != "craft"} for phase in phases]


def _worst(rows, key):
    from motion_intent import ORDER
    return max((r[key]["status"] for r in rows if key in r), key=ORDER.index, default=None)


def attach(candidate, rows):
    """A hard failure is decisive. One conflicting cue blocks a recommendation only."""
    candidate["phases"] = rows
    status = _summary(row["status"] for row in rows)
    candidate["checks"]["phases"] = status
    candidate["status"] = _summary([candidate["status"], status])
    candidate["eligible"] = candidate["status"] in ("passed", "measured")
    candidate["issueCount"] += sum(row["issueCount"] for row in rows)
    candidate["issues"] = (candidate["issues"]+[i for row in rows for i in row["issues"]])[:3]
    for row in rows:
        row["issues"] = row["issues"][:2]
    for key, field in (("intent", "phaseIntentStatus"), ("gesture", "phaseGestureStatus")):
        cue = _worst(rows, key)
        if cue:
            candidate[field] = cue


def _verify_measurements(row, phase, incomplete, frames, *, ground=None, joints=None):
    from motion_audition import _failure, _gates, _RULES, SIX_POINT
    metrics = row["metrics"]
    start, end = phase["startFrame"], phase["endFrame"]
    if incomplete:
        if metrics or row.get("intent", {}).get("status", "inconclusive") != "inconclusive":
            raise ValueError("A truncated phase cannot have measured evidence")
        return
    criteria = phase.get("criteria", {})
    required = {_RULES[key][2] for key in criteria if key in _RULES}
    required.update(phase.get("limits", {}))
    if "targets" in phase:
        required.add("targetErrorMetres")
    if not required.issubset(metrics) or metrics.get("frames", end-start) != end-start:
        raise ValueError("Missing or inconsistent phase measurements")
    for key, value in metrics.items():
        if key.endswith("PeakFrame") and value is not None and not start <= value < end:
            raise ValueError("Phase peak outside its window")
    if SIX_POINT in required:
        from motion_footprint import verify_metrics
        verify_metrics(metrics, ground=ground, start=start, end=end, joints=joints)
    if "steps" in required:
        from motion_intent import STEP_CONTEXT
        count, events = metrics.get("steps"), metrics.get("stepFrames")
        low, high = (max(2, start), min(end, frames-1)) if "stepContext" in metrics else (start+2, end-1)
        if (metrics.get("stepContext", STEP_CONTEXT) != STEP_CONTEXT or not isinstance(events, list)
                or events != sorted(set(events)) or any(type(f) is not int or not low <= f < high for f in events)
                or count is None and events or count is not None and (
                    type(count) is not int or count < 0 or len(events) != min(count, 12)
                    or metrics.get("stepSupportStatus") != "estimated")):
            raise ValueError("Invalid phase support events")
    if criteria:
        combined = dict(metrics, measurements=metrics, profile=metrics)
        gates = list(_gates(combined, criteria))
        if _failure(["passed"], gates) != row["checks"]["criteria"]:
            raise ValueError("Phase criteria disagree with the measurements")


def verify(args, result):
    """Validate phase identity and selection before publishing an immutable receipt."""
    from motion_quality import ANALYSIS_MAX_FRAMES
    from motion_audition import _rank, _cue_status
    phases = args["phases"]
    candidates = result["candidates"]
    if result.get("phaseCount") != len(phases) or result.get("phasesSha256") != digest(phases):
        raise ValueError("Wrong audition phase plan")
    for item in candidates:
        rows = item.get("phases", [])
        if item.get("frames", 0) > ANALYSIS_MAX_FRAMES:
            # No phase was read. Its requested keys may be inside the source.
            if (item.get("phases") != [] or item["checks"] != {"phases": "inconclusive"} or item["eligible"]
                    or item["status"] != "inconclusive" or item["metrics"] or item["issueCount"] != 1
                    or len(item["issues"]) != 1 or item["issues"][0].get("metric") != "framesMax"
                    or item["issues"][0].get("limit") != ANALYSIS_MAX_FRAMES):
                raise ValueError("Inconsistent overlength candidate")
            continue
        if len(rows) != len(phases) or "intent" in item:
            raise ValueError("Missing audition phase evidence")
        for i, (row, phase) in enumerate(zip(rows, phases), 1):
            incomplete = phase["endFrame"] > item["frames"]
            checks = row["checks"]
            status = "inconclusive" if incomplete else _summary(checks.values())
            if (row["index"] != i or row["startFrame"] != phase["startFrame"] or row["endFrame"] != phase["endFrame"]
                    or phase.get("intent") != row.get("intent", {}).get("activity")
                    or set(checks) != set(HARD).intersection(phase) or row["status"] != status
                    or any(v not in STATUS[:3] or incomplete and v != "inconclusive" for v in checks.values())
                    or bool(row["issueCount"]) != (status in ("failed", "inconclusive"))
                    or len(row["issues"]) != min(row["issueCount"], 2)
                    or any(issue.get("phaseIndex") != i for issue in row["issues"])):
                raise ValueError("Inconsistent audition phase evidence")
            _verify_measurements(row, phase, incomplete, item["frames"],
                                 ground=args.get("groundMetres"), joints=item.get("joints"))
            if phase.get("intent") == "step":
                from motion_step import verify as verify_step
                verify_step(row, incomplete)
            if "gesture" in phase:
                from motion_gestures import verify as verify_gesture
                verify_gesture(row.get("gesture"), phase, incomplete)
            elif "gesture" in row:
                raise ValueError("Unexpected gesture evidence")
            if "craft" in phase:
                from motion_craft import verify as verify_craft
                verify_craft(phase["craft"], row.get("craft"), row["status"])
            elif "craft" in row:
                raise ValueError("Unexpected craft notes")
        status = _summary(row["status"] for row in rows)
        if (item["checks"].get("phases") != status or item.get("phaseIntentStatus") != _worst(rows, "intent")
                or item.get("phaseGestureStatus") != _worst(rows, "gesture")
                or item["status"] != _summary([item["status"], status])
                or item["eligible"] != (item["status"] in ("passed", "measured"))):
            raise ValueError("Inconsistent phase eligibility")
    eligible = [row for row in candidates if row["eligible"]]
    recommendation = next((r["index"] for r in eligible if _cue_status(r) != "conflict"), None)
    status = ("passed" if any(r["status"] == "passed" for r in eligible) else "inconclusive"
              if eligible or any(r["status"] == "inconclusive" for r in candidates) else "failed")
    if (result.get("recommendedIndex") != recommendation or candidates != sorted(candidates, key=_rank)
            or result["eligibleCount"] != len(eligible) or result["status"] != status):
        raise ValueError("Audition recommendation conflicts with phase evidence")
