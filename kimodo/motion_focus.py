"""Small, read-only views of verified results for agents with a short first page.

A view never replaces the signed receipt. Frame numbers, goal status (including
None), edits and warnings come from that exact job. No solver in the MCP server.
"""
import json

import motion_findings

LIMIT = 5700  # bytes of the compact JSON reply
FIELDS = "code group status level at frames part object value unit limit text fix"
FIT = ("surfaceFit", "graspFit")


def select(row, names):
    return {key: row[key] for key in names.split() if key in row}


def underhand(row):
    """Keep distance, upward-facing patch and box coverage distinct."""
    item = select(row, "joint object startFrame endFrame toleranceMetres withinFrames distanceFrames evidenceFrames missingFrame missingEndFrame")
    item["palmBelow"] = row.get("passed")
    if p := row.get("palmProjection"):
        item["projection"] = select(p, "solid insideFrames measuredFrames frame leastMarginMetres unmeasured")
    if info := row.get("palmSection"):
        item["section"] = select(info, "frame solid underFacePoints upwardPoints thirdGapMetres liftOnlyMetres predictedGapMetres limitingJoint")
    if row.get("passed") is not True:
        item.update(select(row, "fix why"))
    elif row.get("palmProjection", {}).get("leastMarginMetres", 0.) < 0.:
        item["fix"] = "Box centre outside the palm patch. Move the patch toward the centre, then check wrist, shelf and fingers."
    return item


def shared_areas(task, interaction):
    """Prefer the whole declared interval to a duplicate three-frame endpoint."""
    sources = [row["sharedProjection"] for row in task.get("checks", {}).get("supports", ())
               if "sharedProjection" in row] + list(task.get("sharedSupport", ()))
    for obj in (interaction.get("propSupport") or {}).get("objects", ()):
        for rest in obj.get("restProjections", ()):
            if rest.get("surfaces"):
                sources.append(dict(rest, object=rest["item"]))
    seen = {}
    for area in sources:
        key = area["object"], tuple(sorted(area["surfaces"]))
        start, end = area["startFrame"], area["endFrame"]
        if any(a <= start and b >= end for a, b in seen.get(key, ())):
            continue
        seen.setdefault(key, []).append((start, end))
        note = "Combined geometric support only. No force test."
        if "firstOutside" in area:
            note = "Center outside the combined contacts. Check other supports or move inward. No force test."
        yield dict(select(area, "object surfaces startFrame endFrame measuredFrames insideFrames firstUnknown "
                                "firstOutside minMarginMetres frame toRimXZMetres unmeasured"), note=note)


def support_risks(task, interaction):
    """Show the largest overhang per object and surface without treating it as an authored goal."""
    possible = []
    grouped = {(g["object"], s, g["startFrame"], g["endFrame"]) for g in task.get("sharedSupport", ())
               for s in g["surfaces"] if "unmeasured" not in g}
    for row in task.get("checks", {}).get("supports", ()):
        if "sharedProjection" in row or ("containment" not in row and "via" not in row and grouped and
                (row["object"], row["surface"], row["startFrame"], row["endFrame"]) in grouped):
            continue
        for link in row.get("links", ()):
            if p := link.get("centerProjection"):
                possible.append(dict(item=link["item"], surface=link["surface"], **p))
    for obj in (interaction.get("propSupport") or {}).get("objects", ()):
        possible.extend(r for r in obj.get("restProjections", ()) if "surface" in r)
    seen = set()
    for item in sorted(possible, key=lambda r: r["minMarginMetres"]):
        key = item["item"], item["surface"]
        if item["minMarginMetres"] < -1.e-7 and key not in seen:
            seen.add(key)
            yield dict(item, note="Geometric center outside this top. Check shared support or move inward. No force test.")


def size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def base(status, view):
    result, receipt = status["result"], status["rlink"]
    part = dict(id=status["id"], state=status["state"], view=view, operation=receipt.get("operation"),
                full={"tool": "kimodo_status", "id": status["id"]}, **select(result, "frames fps"))
    # Only offer an actual master as source. Partial, draft and failed jobs
    # must not acquire an invented output path in a summary.
    main = f"jobs/{status['id']}/motion.npz"
    if status["state"] == "done" and not result.get("keys", {}).get("draft"):
        for item in receipt.get("artifacts", ()):
            if item.get("role") == "master" and item.get("path") == main:
                part["source"] = main
                part["preview"] = dict(tool="kimodo_review", source=main, quick=True, views=["front", "side"], problems=True)
                break
    return part


def suggestions(status, keys):
    """Give complete individual alternatives. A prefix of an edit set is unsafe to apply."""
    result = base(status, "edits")
    if isinstance(status["rlink"].get("request"), str):
        result["baseRequest"] = status["rlink"]["request"]
    result["note"] = ("Read-only alternatives on the original request. Apply one complete recommended set at a time, "
                      "check the old values, submit a new job and recheck the entire take.")
    result["alternatives"] = {}
    for field in FIT:
        if field not in keys:
            continue
        fit = keys[field]
        keep = select(fit, "tested recommended why rounds surfacesPassed mode object hand shelf holdFrame frame startMoved "
                           "liftDelayed beforeTransfer transfer exportTransfer carry handMesh")
        if "mode" in fit:
            keep.update(select(fit, "before after"))
        if fit.get("mode") == "pinch":
            keep.update(select(fit, "maxWristTurnDegrees maxWristShiftMetres maxElbowShiftMetres wristFrame maxPropDriftMetres "
                                    "maxPropTurnDegrees approachMinimumMetres approachFrame search"))
        if fit.get("recommended") is True and fit.get("edits"):
            keep["edits"] = fit["edits"]
            if "candidate" in fit:
                keep["candidate"] = fit["candidate"]
                keep["use"] = "Submit candidate as a new motion_keyframe request. Here edits describes its scope."
                if field == "graspFit":
                    import motion_trial_request
                    if short := motion_trial_request.short(status):
                        keep["shortRequest"] = short
                        keep.update(motion_trial_request.planning(keep["candidate"]))
                        keep["use"] = "Submit shortRequest unchanged with motion_keyframe here, or edit the full candidate. Recheck the new job."
        result["alternatives"][field] = keep
    if not result["alternatives"]:
        result["note"] = "No stored trial edits. Request surfaceFit with surfaceChecks, or graspFit with an explicit held solid, on a full motion_keyframe take."
    return result


def request_failure(request):
    for action in request.get("actions", ()):
        if not action.get("done"):
            yield dict(select(action, "part why fix conflicts frame"), requested=request.get("way"))
    route = request.get("path")
    if route and not route.get("done"):
        yield dict(select(route, "startFrame endFrame why fix conflicts"), requested=request.get("way"))


def contact(row):
    result = select(row, "part surface solid startFrame endFrame toleranceMetres measuredFrames withinToleranceFrames passed unmeasured")
    if row.get("worst"):
        result["worst"] = row["worst"][0]
    trace = row.get("trace", {})
    for area in ("palm", "tip", "path"):
        if area in trace:
            result[area] = select(trace[area], "withHandFrames withinReferenceFrames medianMetres movingFrames reversals patch")
    return result


def body_contact(rows):
    """Separate absent evidence from otherwise near frames vetoed by a crossing.

    The two crossing counters overlap. Only the declared evidence count minus
    accepted frames gives the number lost to either or both intersections.
    """
    counts = {"skin": "skinNearFrames", "palm": "palmNearFrames", "thumbAndFinger": "thumbAndFingerFrames"}
    for row in rows:
        if row.get("passed") is not False:
            continue
        kind = row.get("evidence", "skin")
        near, accepted = row.get(counts.get(kind)), row.get("withinFrames")
        start, end = row.get("startFrame"), row.get("endFrame")
        hand, arm = row.get("handCrossFrames"), row.get("forearmCrossFrames")
        if not all(type(n) is int for n in (near, accepted, start, end, hand, arm)):
            continue
        total = end-start
        if not (0 <= start < end and 0 <= accepted <= near <= total and accepted < total
                and 0 <= min(hand, arm) <= max(hand, arm) <= total-accepted
                and near-accepted <= hand+arm):
            continue
        note = select(row, "joint part startFrame endFrame missingFrame missingEndFrame")
        note.update(evidence=kind, missingEvidenceFrames=total-near, nearButCrossingFrames=near-accepted,
                    withinFrames=accepted)
        if hand or arm:
            note["firstStep"] = "Clear the hand and forearm before adding reach or finger curl. Recheck the entire window."
        side = {"left-hand": "left", "right-hand": "right"}.get(row.get("joint"))
        if side and row.get("part") == side+"-ankle" and kind == "thumbAndFinger":
            note["reference"] = dict(tool="motion_guide", example="ankle-wrap",
                                     use=f"Compare the {side} grip via sequence.side. Keep your own timing and checks.")
        yield note


def focus(status, keys, intro=None):
    result = status["result"]
    interaction = keys.get("interaction") or result.get("interaction") or {}
    task = keys.get("task") or interaction.get("task") or {}
    body = keys or interaction
    answer = {**(intro or {}), **base(status, "focus")}
    if keys:
        answer["geometryPassed"] = keys.get("passed") if not keys.get("draft") else None
        if keys.get("draft"):
            answer["draft"] = True
        for name in ("unmeasured", "next"):
            if keys.get(name):
                answer[name] = keys[name]
    if task:
        answer["task"] = select(task, "geometryPassed declaredPassed checked unmeasured note")
    elif keys:
        answer["task"] = dict(declaredPassed=None, note="No measured task goals in this report.")
    report = motion_findings.build(status)
    info = report["findingsInfo"]
    answer["findingsComplete"] = info["complete"]
    if info.get("missing"):
        answer["unreadFields"] = info["missing"]
    if info.get("more"):
        answer["moreFindings"] = info["more"]
    # One example of each kind before a second example of the same kind.
    # Never pad an incomplete report with a success inference.
    groups = {}
    def add(name, rows):
        rows = list(rows)
        if rows:
            groups[name] = rows

    # The workbench carries part and object under args. Recover them only
    # after fitting all full findings and task hints into the byte budget.
    subjects = {}
    issues = []
    for r in report["findings"]:
        if r.get("code") != "score":
            shown = select(r, FIELDS)
            issues.append(shown)
            if isinstance(r.get("args"), dict):
                subjects[id(shown)] = select(r["args"], "part object")
    add("failed", (r for r in issues if r.get("status") == "failed"))
    if keys and result.get("clips"):
        edit = keys.get("baseEdit", {})
        add("selection", [edit["window"]] if "window" in edit else
            [select(result["clips"][0], "startFrame endFrame sourceFps frames")])
        # These come from the checked export. Binding or a track alone never
        # constitutes measured skin contact, or proof of a successful edit.
        add("inheritedObjects", (select(o, "name fromName clip frames") for o in result.get("objects", ()) if "fromName" in o))
        add("effectors", edit.get("effectors", ()))
        if "outsideArm" in edit:
            add("outsideArm", [edit["outsideArm"]])
        elif "allJoints" in edit:
            add("allJoints", [edit["allJoints"]])
        add("baseNotes", (note for note in keys.get("notes", ()) if "base" in note.lower()))
    add("unmet", (dict(test=name, **test) for name, rows in task.get("checks", {}).items() for test in rows if test.get("passed") is not True))
    pickup = [x["pickup"] for x in (interaction.get("propSupport") or {}).get("objects", ()) if x.get("pickup")]
    add("pickup", (select(x, "object startFrame holdFrame hand gapAtStartMetres firstReachFrame bandMetres reachingHand "
                            "travelBeforeReachMetres firstReviewFrame reviewBandMetres reviewFrame offsetMetres leastGapMetres fix")
                   for x in sorted(pickup, key=lambda r: -r.get("offsetMetres", 0.))))
    cuts = body.get("handCrossings", {})
    if cuts:
        answer["oppositeHands"] = select(cuts, "eventCount sampledHits sampling")
        add("handCrossings", (select(x, "joint other firstSample lastSample sampleFrame frame betweenFrames wholeFrames sampledHits "
                                       "bone otherBone insideBone surfaceBone depthEstimateMetres depthProbes fix")
                              for x in cuts["events"]))
    add("underhand", (underhand(row) for row in body.get("grasp", {}).get("underhand", ())))
    add("supportArea", shared_areas(task, interaction))
    add("supportEdges", support_risks(task, interaction))
    add("way", (row for req in keys.get("wayRequests", ()) for row in request_failure(req)))
    add("unverifiedWays", (select(row, "part frame startFrame endFrame way trialState why")
                           for row in keys.get("ways", ()) if row.get("trialState") == "unverified"))
    add("repairTrials", keys.get("repairTrials", ()))
    add("bodyContact", body_contact(task.get("checks", {}).get("bodyTouches", ())))
    add("palmProjection", (dict(select(row, "joint object startFrame endFrame"), **row["palmProjection"])
                           for row in task.get("checks", {}).get("touches", ()) if row.get("palmProjection")))
    checks = (body.get("surfaceChecks") or {}).get("checks", ())
    add("surface", (contact(row) for row in sorted(checks, key=lambda r: r.get("passed") is True)))
    support = (body.get("surfaceChecks") or {}).get("support") or {}
    add("stance", support.get("windows", ()))
    add("support", (interaction.get("propSupport") or {}).get("findings", ()))
    for key in ("loadClearance", "handPath", "soleMotion"):
        add(key, body.get(key, ()))
    grasp = body.get("grasp", {})
    add("transfer", grasp.get("transfers", ()))
    add("anchors", (select(row, "joint object startFrame endFrame deepFrames separatedFrames withinFrames peak fix unmeasured")
                    for row in sorted(grasp.get("anchors", ()), key=lambda r: "fix" not in r)))
    add("grip", (select(row, "joint object startFrame endFrame deepFrames separatedFrames nearFrames withinFrames peak fix unmeasured")
                 for row in sorted(grasp.get("holds", ()), key=lambda r: "fix" not in r)))
    add("contact", grasp.get("contacts", ()) if isinstance(grasp.get("contacts"), list) else ())
    add("review", task.get("review", ()))
    def trial(key):
        fit = keys[key]
        row = dict(field=key, **select(fit, "tested recommended rounds surfacesPassed why mode object hand frame startMoved liftDelayed"),
                   editCount=len(fit.get("edits", ())))
        if fit.get("mode") and fit.get("transfer"):
            if fit.get("carry"):
                row["carry"] = select(fit["carry"], "peakCentreMm peakFrame endMm peakTurnDegrees")
            for name in ("before", "after"):
                info = select(fit[name], "score warnings centredFrames heldFrames leastMarginMetres")
                info.update(select(fit["beforeTransfer" if name == "before" else "transfer"], "samples insideSamples sampleFrame"))
                row[name] = info
        if fit.get("mode") == "pinch":
            row.update(select(fit, "maxWristShiftMetres maxElbowShiftMetres maxPropDriftMetres wristFrame"))
            for name in ("before", "after"):
                if name in fit:
                    row[name] = select(fit[name], "startFrame endFrame withinFrames minimumMetres minimumFrame thumbPairs")
        if mesh := fit.get("handMesh"):
            row["handMesh"] = select(mesh, "passed samplesPerFrame track solid sampleFrame depthMetres limitMetres")
            if mesh.get("exported"):
                row["handMesh"].update(select(mesh["exported"], "samples boxes otherShapes peakHeldMetres peakOtherMetres"))
        return row
    add("trials", (trial(key) for key in FIT if key in keys))
    if "trials" in groups:
        answer["getEdits"] = dict(tool="kimodo_status", id=status["id"], view="edits")
        if keys.get("graspFit", {}).get("recommended"):
            import motion_trial_request
            if short := motion_trial_request.short(status):
                note = motion_trial_request.planning(keys["graspFit"]["candidate"], brief=True)
                add("resubmit", [dict(tool="motion_keyframe", shortRequest=short, **note)])
    if "phrasing" in keys:
        answer["phrasing"] = select(keys["phrasing"], "applied changedFrames soleErrorMetres why")
        add("guardedHands", keys["phrasing"].get("protectedHands", ()))
    add("sceneNotes", keys.get("sceneNotes", ()))
    if "bracedSteps" in keys:
        add("bracedSteps", [select(keys["bracedSteps"], "kept reason changes")])
    if "panelReach" in keys:
        add("panelReach", [select(keys["panelReach"], "kept reason changes")])
    if "seatFit" in keys:
        fit = keys["seatFit"]
        add("seatFit", [dict(select(fit, "kept why solid fix firstFrame frame endFrame depthMetres afterDepthMetres failedCheck joint betweenFrames "
                                         "approachEndFrame approachPeakMetres backSolid beforeGapMetres trialGapMetres backNear"),
                             editCount=len(fit.get("edits", ())))])
    if "lapFit" in keys:
        fit = keys["lapFit"]
        add("lapFit", [dict(select(fit, "kept why fix frame joint other betweenFrames attempts startFrame endFrame palms betweenMetres seatKept seatWhy linkedEdits finalComChangeMetres"),
                            wristCount=len(fit.get("wrists", ())))])
    if "passageFit" in keys:
        fit = keys["passageFit"]
        add("passageFit", [dict(select(fit, "kept why"), editCount=len(fit.get("edits", ())))])
    add("other", (r for r in issues if r.get("status") != "failed"))
    answer["omitted"] = {name: len(rows) for name, rows in groups.items()}
    # Counts remain visible even if a single very large item has to be skipped.
    # With a new breakdown to show, defer secondary warnings so the first
    # failure and its declared window can still be read together.
    later = {}
    if "bodyContact" in groups and "other" in groups:
        later["other"] = groups.pop("other")
    for batch in (groups, later):
        for index in range(max(map(len, batch.values()), default=0)):
            for name, rows in batch.items():
                if index >= len(rows):
                    continue
                one = rows[index]
                trial = dict(answer, **{name: [*answer.get(name, ()), one]})
                if size(trial) <= LIMIT:
                    answer = trial
                    answer["omitted"][name] -= 1
    answer["omitted"] = {name: n for name, n in answer["omitted"].items() if n}
    if answer["omitted"]:
        answer["findingsComplete"] = False
    # Add context only after packing the measurements. A comparison note
    # must not displace actual failures, warnings or repair instructions.
    if (keys and result.get("clips") and answer.get("operation") == "motion_keyframe"
            and any(type(interaction.get(field)) in (int, float) for field in ("score", "scoreV2"))):
        scoped = dict(answer, scoreScope=dict(basis="baseEdit", note=motion_findings.EDIT_SCOPE))
        if size(scoped) <= LIMIT:
            answer = scoped
    # A binding may pass while skin intersects a load and the load hits a shelf.
    # Preserve the receipt and make that distinction visible beside the verdict.
    checks = task.get("checks", {})
    if "task" in answer:
        for row in grasp.get("holds", ()):
            if row.get("unmeasured") and row.get("joint") in ("left-hand", "right-hand"):
                note = "Binding only. Supply a named non-ghost collision shape attached by object and check taskChecks.touches."
                trial = dict(answer, task=dict(answer["task"], gripNote=note))
                if size(trial) <= LIMIT:
                    answer = trial
                break
            if (not row.get("deepFrames") and not row.get("separatedFrames")) or row.get("joint") not in ("left-hand", "right-hand"):
                continue
            if any(test.get("joint") == row["joint"] and test.get("object") == row.get("object")
                   and test.get("startFrame", 0) <= row.get("startFrame", 0)
                   and test.get("endFrame", 0) >= row.get("endFrame", 0) for test in checks.get("touches", ())):
                continue
            note = "Grip risk. holds checks binding only. Add taskChecks.touches for skin."
            if body.get("loadClearance"):
                note += " Check loadClearance separately."
            trial = dict(answer, task=dict(answer["task"], gripNote=note))
            if size(trial) <= LIMIT:
                answer = trial
            break
    if keys.get("rules", 0) >= 40:
        risk = next((r for r in task.get("review", ()) if r.get("kind") == "seatDepth"), None)
        if risk:
            info = ("Check pelvic skin with taskChecks.seats. Excess is skin depth beyond allowance, not an IK offset. "
                    "Recheck feet, hands and approach after editing pelvis keys.")
            hint = dict(frame=risk["frame"], solid=risk["solid"], note=info)
            pins = [r["frame"] for r in checks.get("places", ()) if r.get("joint") == "pelvis"
                    and risk["startFrame"] <= r["frame"] < risk["endFrame"]]
            if pins:
                hint.update(pelvisPlaceFrames=pins,
                            note="Preserve taskChecks.places at these frames. Check seat depth with taskChecks.seats. "
                                 "A vertical pelvis edit may violate the requested position.")
            trial = dict(answer, seatHint=hint)
            if size(trial) <= LIMIT:
                answer = trial
    for row in checks.get("supports", ()):
        if (row.get("passed") is None and row.get("why") == "missingShape"
                and "pelvis" in (row.get("object"), row.get("surface"), *(row.get("via") or ()))):
            hint = dict(select(row, "startFrame endFrame frame"),
                        note="taskChecks.supports measures rigid shapes. For a seated person, use poses[].support "
                             "with pelvis@seat (replace seat with the solid name). This declares intent only. "
                             "Inspect pelvis and seat in side views through touchdown.")
            if keys.get("rules", 0) >= 40:
                hint["note"] = ("taskChecks.supports needs rigid shapes. Use poses[].support pelvis@seat for intent "
                                "and taskChecks.seats with solid,startFrame,endFrame for pelvic skin.")
            trial = dict(answer, supportHint=hint)
            if size(trial) <= LIMIT:
                answer = trial
            break
    for group in ("failed", "other"):
        for item in answer.get(group, ()):
            extra = subjects.get(id(item), {})
            for key, value in extra.items():
                if key not in item and isinstance(value, str) and value:
                    item[key] = value
                    if size(answer) > LIMIT:
                        del item[key]
    return answer


def show(status, view, intro=None):
    if status.get("state") not in ("done", "partial") or not isinstance(status.get("result"), dict) or not isinstance(status.get("rlink"), dict):
        return status
    try:
        keys = status["result"].get("keys", {})
        if view == "edits":
            return suggestions(status, keys)
        if view == "focus":
            return focus(status, keys, intro)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError, ArithmeticError):
        return dict(id=status["id"], state=status["state"], view=view, findingsComplete=False,
                    error="This report could not be summarized. Read the full status.", full=dict(tool="kimodo_status", id=status["id"]))
    raise ValueError("Use view focus or edits, or omit view for the full receipt.")
