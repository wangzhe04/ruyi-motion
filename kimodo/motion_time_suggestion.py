"""Opt-in CPU braking proposals on existing FK. A proposal never edits or selects an asset."""
import math

SCHEMA_ID = "ruyi.motion.time-map-suggestion.v1"
MAX_FRAMES = 600
MAX_WINDOW = 240
MAX_TRIALS = 6
SCHEMA = dict(type="object", additionalProperties=False,
              description="Advisory only. Try bounded timing changes around one stop phase on one pinned 30 fps "
                          "master with groundMetres. Does not edit a clip. Recheck after motion_compose.",
              required=["startFrame", "endFrame", "maxRootOffsetMetres"],
              properties=dict(startFrame=dict(type="integer", minimum=0, maximum=3595),
                              endFrame=dict(type="integer", minimum=5, maximum=3600),
                              maxRootOffsetMetres=dict(type="number", exclusiveMinimum=0, maximum=1)))
REASONS = ("unsupported_source", "window_outside_motion", "budget_exceeded", "already_supported",
           "insufficient_braking", "missing_support", "insufficient_room", "other_conflict",
           "offset_limit", "guard_rejected", "no_progress", "constraints_unmet")
BASE = {"schema", "sourceSha256", "phaseIndex", "authorization", "status", "reason", "trialCount", "rechecked",
        "reviewRequired", "advisoryOnly"}
PROPOSAL = {"timeMap", "maxRootOffsetMetres", "holdFrames", "holdSourceFrame", "before", "after",
            "trialStatus", "phaseIntentStatus"}


def validate(args, hashes=None):
    auth = args.get("suggestTimeMap")
    if not isinstance(auth, dict) or set(auth) != set(SCHEMA["required"]):
        raise ValueError("Authorize the time window and maximum root offset for suggestTimeMap")
    start, end, limit = auth["startFrame"], auth["endFrame"], auth["maxRootOffsetMetres"]
    ground = args.get("groundMetres")
    stops = [i for i, phase in enumerate(args.get("phases", ())) if phase.get("intent") == "stop"]
    if (len(args.get("motions", ())) != 1 or len(stops) != 1 or args.get("sourceFps", 30) != 30
            or type(ground) not in (int, float) or not -10000 <= ground <= 10000):
        raise ValueError("Use one 30 fps source, groundMetres and exactly one stop phase for suggestTimeMap")
    phase = args["phases"][stops[0]]
    if (type(start) is not int or type(end) is not int or type(limit) not in (int, float)
            or not 0 < limit <= 1 or not 5 <= end-start <= MAX_WINDOW
            or not 0 <= start <= phase["startFrame"] < phase["endFrame"] < end <= 3600):
        raise ValueError("Include the stop and recovery in a window of up to 240 frames and allow up to one metre")
    if "craft" in args:
        from motion_craft import sources
        if set(sources(args["craft"]))-set(args["motions"]):
            raise ValueError("Ask for suggestTimeMap without other clips in craft")
    if hashes is not None:
        pins = args.get("criteria", {}).get("pinTargets", {}).get("source")
        names = args["motions"]+[n for n in (pins, args.get("reference")) if n is not None]
        if set(hashes) != set(names):
            raise ValueError("Pin every source for suggestTimeMap in expectedSources")
    return stops[0]


def _evidence(cue):
    return dict(status=cue["status"], score=cue["score"],
                endSpeedMetresPerSecond=cue["signals"]["endSpeedMetresPerSecond"],
                brakingFraction=cue["signals"]["brakingFraction"])


def _improved(before, after):
    return (after["status"] == "supported" and after["score"] >= before["score"]+10.
            and after["endSpeedMetresPerSecond"] <= .8*before["endSpeedMetresPerSecond"]
            and after["brakingFraction"] >= before["brakingFraction"])


def _other_conflict(candidate, stop):
    """Only the stop's explicit end-speed and deceleration gates can start in a failed state."""
    if (candidate["status"] == "inconclusive" or any(key != "phases" and value in ("failed", "inconclusive")
                                                    for key, value in candidate["checks"].items())):
        return True
    for i, row in enumerate(candidate["phases"]):
        if (i != stop and row.get("intent", {}).get("status") in ("inconclusive", "conflict")
                or row.get("gesture", {}).get("status") in ("inconclusive", "conflict")):
            return True
        if row["status"] not in ("passed", "measured"):
            if (i != stop or row["status"] != "failed" or row["issueCount"] != len(row["issues"])
                    or any(issue["metric"] not in ("endSpeedMax", "brakingMinFraction") for issue in row["issues"])):
                return True
    return False


def _safe_recheck(before, after):
    from motion_intent import ORDER
    if not after["eligible"] or after["status"] not in ("passed", "measured"):
        return False
    for a, b in zip(before["phases"], after["phases"], strict=True):
        for field in ("intent", "gesture"):
            if field in a:
                value = b[field]["status"]
                if value not in ("supported", "weak") or ORDER.index(value) > ORDER.index(a[field]["status"]):
                    return False
    return True


def _anchor(data, sk, ground, end):
    """First confirmed two-foot contact interval near the requested stop, with an extra support frame."""
    from motion_quality import contact_tracks, support_runs
    feet, labels = contact_tracks(data, sk)
    if labels is None:
        return None
    # The general contact classifier accepts a point below the floor. It
    # cannot support an automatic hold if it is far from the stated plane.
    near = labels & (abs(feet[..., 1]-ground) <= .10)
    both = near[:, :2].any(1) & near[:, 2:].any(1)
    runs = [a for _, a, b in support_runs(both[:, None]) if end-8 <= a <= end+3 and b-a >= 3]
    return runs[0]+.5 if len(runs) == 1 else None


def _curves(phase, auth, anchor):
    """A six-frame pause. Use up to 1.6 s of approach and 0.8 s of recovery, in the authorized window."""
    from motion_time_map import segments
    start, end = phase["startFrame"], phase["endFrame"]
    length = end-start
    head = end-min(48, round(.8*length))
    aim = end-round(.2*length)
    if length < 30 or aim >= end-4 or aim-head < 6 or end+1 >= auth["endFrame"]-1:
        return
    # Lead by half of the remaining approach at the start of the last
    # speed measurement window. Test adjacent lead times, not repeated edits.
    lead = round(.5*(anchor-aim))
    for shift in (lead, lead-1, lead+1):
        if shift < 1:
            continue
        for power in (3, 4):
            knots = [(head-1, head-1), (head, head)]
            for i in range(1, 7):
                t = i/6.
                frame = round(head+(aim-head)*t)
                knots.append((frame, round(frame+.5+(shift-.5)*t**power, 5)))
            knots.extend([(end-4, anchor), (end+1, anchor)])
            if end+24 < auth["endFrame"]-3:
                knots.append((end+24, end+24))
            spec = dict(startFrame=auth["startFrame"], endFrame=auth["endFrame"],
                        keys=[dict(frame=x, sourceFrame=y) for x, y in knots])
            try:
                segments(spec)
            except ValueError:
                continue
            yield spec


def _precheck(candidate, stop, auth, estimated):
    if estimated or candidate["joints"] not in (22, 30, 77):
        return "unsupported_source"
    if candidate["frames"] > MAX_FRAMES:
        return "budget_exceeded"
    phases = candidate["phases"]
    if max(auth["endFrame"], phases[-1]["endFrame"]) > candidate["frames"]:
        return "window_outside_motion"
    cue = phases[stop]["intent"]
    if _other_conflict(candidate, stop):
        return "other_conflict"
    if cue["status"] == "supported":
        return "already_supported"
    signals = cue["signals"]
    if (cue["status"] == "inconclusive" or (signals["startSpeedMetresPerSecond"] or 0.) < .6
            or (signals["brakingFraction"] or 0.) < .5 or (signals["endSpeedMetresPerSecond"] or 0.) < .3):
        return "insufficient_braking"
    return None


def suggest(args, candidate, data, sk, *, estimated, recheck, progress):
    """At most six cheap guard trials and one full replay, sharing the original FK and all constraints."""
    import motion_time_map
    import motion_intent
    from motion_quality import contact_mask
    stop = validate(args)
    auth, ground = args["suggestTimeMap"], args["groundMetres"]
    out = dict(schema=SCHEMA_ID, advisoryOnly=True, reviewRequired=True, phaseIndex=stop+1, authorization=auth,
               sourceSha256=candidate["sha256"], status="unavailable", trialCount=0, rechecked=False)
    reason = _precheck(candidate, stop, auth, estimated)
    if reason:
        return dict(out, reason=reason)
    phase = candidate["phases"][stop]
    start, end = phase["startFrame"], phase["endFrame"]
    before = _evidence(phase["intent"])
    anchor = _anchor(data, sk, ground, end)
    if anchor is None:
        return dict(out, reason="missing_support")
    reason = "insufficient_room"
    for spec in _curves(phase, auth, anchor):
        out["trialCount"] += 1
        progress(f"checking local timing option {out['trialCount']}/{MAX_TRIALS}")
        trial_args = dict(timeMap=spec, clips=[dict(source=args["motions"][0])], groundMetres=ground)
        proposal, proof = motion_time_map.trial(data, sk, trial_args)
        if proof["status"] != "applied":
            if reason == "insufficient_room":
                reason = "guard_rejected"
            continue
        if proof["maxRootOffsetMetres"] > auth["maxRootOffsetMetres"]:
            if reason != "no_progress":
                reason = "offset_limit"
            continue
        # A real export and reload preserves the quantized transforms and
        # exposes them to the analyzer as float64. Use that same precision.
        for key in ("local_rot_mats", "root_positions"):
            proposal[key] = proposal[key].astype(float, copy=False)
        window = {k: v[start:end] for k, v in proposal.items()}
        window["foot_contacts"] = contact_mask(window["posed_joints"], sk, 30., ground)
        cue = motion_intent.assess("stop", motion_intent.measure(window, sk, 30., ground=ground))
        if not _improved(before, _evidence(cue)):
            reason = "no_progress"
            continue
        progress("rechecking the original phases and constraints")
        after = recheck(proposal)
        out["rechecked"] = True
        if not _safe_recheck(candidate, after) or after["phases"][stop]["intent"] != cue:
            return dict(out, reason="constraints_unmet")
        out.update(status="proposed", reason="improved_stop", timeMap=spec, before=before, after=_evidence(cue),
                   holdFrames=proof["holdFrames"], holdSourceFrame=anchor, maxRootOffsetMetres=proof["maxRootOffsetMetres"],
                   trialStatus=after["status"], phaseIntentStatus=after["phaseIntentStatus"])
        if "phaseGestureStatus" in after:
            out["phaseGestureStatus"] = after["phaseGestureStatus"]
        return out
    return dict(out, reason=reason)


def verify(args, candidate, value):
    """Validate a bounded advisory result independently of the real candidate selection."""
    stop = validate(args)
    auth = args["suggestTimeMap"]
    if (not isinstance(value, dict) or not BASE.issubset(value)
            or value["schema"] != SCHEMA_ID or value["sourceSha256"] != candidate["sha256"]
            or value["authorization"] != auth or type(value["phaseIndex"]) is not int
            or value["phaseIndex"] != stop+1 or value["reviewRequired"] is not True
            or value["advisoryOnly"] is not True or type(value["trialCount"]) is not int
            or not 0 <= value["trialCount"] <= MAX_TRIALS):
        raise ValueError("Invalid time map suggestion identity")
    count = value["trialCount"]
    if value["status"] == "unavailable":
        reason = value["reason"]
        if (set(value) != BASE or reason not in REASONS or value["rechecked"] is not (reason == "constraints_unmet")
                or bool(count) != (reason in ("guard_rejected", "offset_limit", "no_progress", "constraints_unmet"))):
            raise ValueError("Inconsistent unavailable time map suggestion")
        return
    phase = candidate["phases"][stop]
    gesture = "phaseGestureStatus" in candidate
    if (value["status"] != "proposed" or value["reason"] != "improved_stop" or value["rechecked"] is not True
            or set(value) != BASE | PROPOSAL | ({"phaseGestureStatus"} if gesture else set())
            or count < 1 or _precheck(candidate, stop, auth, False) or value["before"] != _evidence(phase["intent"])
            or value["trialStatus"] != ("measured" if candidate["status"] == "measured" else "passed")
            or value["phaseIntentStatus"] not in ("weak", "supported")
            or gesture and value["phaseGestureStatus"] not in ("weak", "supported")
            or type(value["holdFrames"]) is not int or value["holdFrames"] != 6
            or type(value["holdSourceFrame"]) not in (int, float)
            or not phase["endFrame"]-8 <= value["holdSourceFrame"] <= phase["endFrame"]+4
            or value["holdSourceFrame"] % 1. != .5
            or type(value["maxRootOffsetMetres"]) not in (int, float)
            or not 0 <= value["maxRootOffsetMetres"] <= auth["maxRootOffsetMetres"]):
        raise ValueError("Inconsistent proposed time map")
    curves = list(_curves(phase, auth, value["holdSourceFrame"]))
    after = value["after"]
    if (count > len(curves) or curves[count-1] != value["timeMap"] or not isinstance(after, dict)
            or set(after) != set(value["before"])
            or any(type(after[k]) not in (float, int) or not math.isfinite(after[k]) or after[k] < 0
                   for k in ("score", "endSpeedMetresPerSecond", "brakingFraction"))
            or not 70 <= after["score"] <= 100 or after["brakingFraction"] > 1.
            or not _improved(value["before"], after)):
        raise ValueError("Unsupported timing improvement")
