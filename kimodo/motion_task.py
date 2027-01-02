"""Check a caller's measurable promises independently of IK feasibility and the interaction score.

The caller (or a benchmark) names what must be present. A declared hand binding is not proof that
the fingers are touching. Use touches or surfaceChecks for skin contact. Never infer intent from an asset name.
"""
import math

from motion_timeline import MAX_FRAMES

NAME = dict(type="string", minLength=1, maxLength=40)
FRAME = dict(type="integer", minimum=0, maximum=MAX_FRAMES-1)
WINDOW = dict(startFrame=FRAME, endFrame=dict(type="integer", minimum=1, maximum=MAX_FRAMES))
POINT = dict(type="array", minItems=3, maxItems=3, items=dict(type="number"))
FIELDS = ("solids", "holds", "touches", "supports", "steps", "places", "facing", "bodyTouches", "passages", "seats", "relative")
RELATIVE_PARTS = ["pelvis", "chest", "head", *(side+"-"+part for side in ("left", "right") for part in ("hand", "elbow", "knee", "ankle"))]
BODY_PARTS = [side+"-"+part for part in ("leg", "knee", "ankle") for side in ("left", "right")]
BODY_EVIDENCE = ["skin", "palm", "thumbAndFinger"]


def _list(description, required, **fields):
    return dict(type="array", minItems=1, maxItems=16, description=description, items=dict(
        type="object", additionalProperties=False, required=required, properties=fields))


SCHEMA = dict(type="object", minProperties=1, additionalProperties=False,
              description="Check specific task goals on the delivered take without changing a pose. Use [startFrame,endFrame). "
                          "See result.keys.task. Geometry, declarations and items for human review are separate.",
              properties=dict(
    solids=dict(type="array", minItems=1, maxItems=32, uniqueItems=True, items=NAME,
                description="Required obstacle names, or object names with at least one attached non-ghost obstacle. No implicit drawing proxies."),
    holds=_list("Require binding to this joint. Add touches to measure the hand against the object's collision parts.",
                ["object", "joint", *WINDOW], object=NAME, joint=dict(type="string", enum=["left-hand", "right-hand", "chest", "pelvis"]), **WINDOW),
    supports=_list("Check the bottom of a rigid object against a named solid top or ground on every frame. "
                   "via lists intervening solids from the object down. Level boxes or upright cylinders. Default gap tolerance 0.005 m.",
                   ["object", "surface", *WINDOW], object=NAME, surface=NAME,
                   via=dict(type="array", items=NAME, minItems=1, maxItems=4, uniqueItems=True),
                   togetherWith=dict(type="array", items=NAME, minItems=1, maxItems=3, uniqueItems=True,
                                     description="With center only, no via. Require contact with every named coplanar box top "
                                                 "and the box center above the convex hull of those contacts together."),
                   containment=dict(type="string", enum=["full", "center"],
                                    description="Default checks overlap. full requires all bottom footprints inside. center requires "
                                    "the geometric center of a single box or upright cylinder above each top. No mass or stability test."),
                   toleranceMetres=dict(type="number", minimum=.001, maximum=.03), **WINDOW),
    seats=dict(_list("Pelvic skin on a box top or cylinder cap, every frame. At least three vertices within 5 mm of the top "
                     "or in the soft layer. Fail below soft + 5 mm or past the underside. No force or balance inference.",
                     ["solid", *WINDOW], solid=NAME, **WINDOW), maxItems=8),
    bodyTouches=dict(_list("Hand against the performer's own leg including the foot. Every frame needs skin within 5 mm "
                          "and no hand or forearm crossing the leg. Knee and ankle restrict contact to within 0.14 and 0.10 m "
                          "of the joint times characterScale. No grip strength inferred.",
                          ["joint", "part", *WINDOW], joint=dict(type="string", enum=["left-hand", "right-hand"]),
                          part=dict(type="string", enum=BODY_PARTS),
                          evidence=dict(type="string", enum=BODY_EVIDENCE,
                                        description="Default skin. palm requires three palm vertices. thumbAndFinger requires "
                                        "two distal thumb vertices and two on other fingers."), **WINDOW), maxItems=4),
    touches=_list("Hand skin against any non-ghost part of the named object on every frame, even when another hand carries it. "
                  "Bounds both gaps and penetration. Default 0.005 m. Use one check per hand for a transfer.",
                  ["object", "joint", *WINDOW], object=NAME, joint=dict(type="string", enum=["left-hand", "right-hand"]),
                  onSolid=dict(NAME, description="Name one exposed collision part on this object. The whole object still counts for penetration."),
                  evidence=dict(type="string", enum=["opposed120", "opposed150", "palmBelow", "handle"],
                                description="Also require thumb and another finger on opposite sides of one convex part, "
                                "an upward palm under the object, or proximity to a handle. Patch band is at most 5 mm. No forces inferred."),
                  toleranceMetres=dict(type="number", minimum=.001, maximum=.1), **WINDOW),
    passages=dict(_list("Pass fully between two aligned static upright box jambs. Optional avoid names other solids such as a panel. "
                        "Check skin vertex chords relative to each part. Zero clearance still excludes contact. "
                        "Require a minimum shoulder line angle to the wall while crossing. 90 deg is side-on.",
                        ["jambs", *WINDOW], jambs=dict(type="array", items=NAME, minItems=2, maxItems=2, uniqueItems=True),
                        avoid=dict(type="array", items=NAME, minItems=1, maxItems=8, uniqueItems=True),
                        clearanceMetres=dict(type="number", minimum=0, maximum=.25),
                        minSideDegrees=dict(type="number", minimum=0, maximum=90), **WINDOW), maxItems=4),
    steps=_list("Count landings. Set evidence=travel for level steps with weight transfer, excluding pivots, turns in place and sliding.",
                ["count", *WINDOW], count=dict(type="integer", minimum=0, maximum=MAX_FRAMES),
                evidence=dict(type="string", enum=["travel"]), **WINDOW),
    places=_list("Where the object origin, palm centre, sole under the ankle or pelvis must be, in world metres. Give either object or joint. Default tolerance 0.02 m.",
                 ["frame", "position"], frame=FRAME, object=NAME, joint=dict(type="string", enum=["left-hand", "right-hand", "left-foot", "right-foot", "pelvis"]),
                 position=POINT, toleranceMetres=dict(type="number", minimum=.001, maximum=1)),
    relative=_list("Check one joint (hand = palm centre) or one object origin on every frame. "
                   "space=start uses the initial pelvis origin and yaw. Other spaces follow that joint's current origin and yaw. Y stays up. "
                   "Bound the signed component along direction, or the full 3D distance. minMetres defaults to zero. "
                   "For a reach behind the back use the hand with space=pelvis, direction=behind during pickup. Contact is separate.",
                   ["space", "direction", *WINDOW], joint=dict(type="string", enum=RELATIVE_PARTS), object=NAME,
                   space=dict(type="string", enum=["start", "pelvis", "chest", "head"]),
                   direction=dict(type="string", enum=["front", "behind", "left", "right", "above", "below", "distance"]),
                   minMetres=dict(type="number", minimum=0, maximum=1000), maxMetres=dict(type="number", minimum=0, maximum=1000), **WINDOW),
    facing=_list("Where the pelvis should face. Yaw from +Z towards +X in degrees. Default tolerance 10 degrees.",
                 ["frame", "yawDegrees"], frame=FRAME, yawDegrees=dict(type="number", minimum=-3600, maximum=3600),
                 toleranceDegrees=dict(type="number", minimum=0, maximum=180))))


def validate(args, frames=None):
    """Missing scene parts must give an actionable failed check, not a refusal to render."""
    if "taskChecks" not in args:
        return
    task = args["taskChecks"]
    if not isinstance(task, dict) or not task or task.keys()-set(FIELDS):
        raise ValueError("taskChecks needs at least one of "+", ".join(FIELDS)+".")
    faults = []
    for field, rows in task.items():
        schema = SCHEMA["properties"][field]
        if not isinstance(rows, list) or not 1 <= len(rows) <= schema["maxItems"]:
            faults.append(f"taskChecks.{field} needs 1 to {schema['maxItems']} checks.")
            continue
        if field == "solids":
            if any(not isinstance(k, str) or not k.strip() for k in rows) or len(rows) != len(set(rows)):
                faults.append("taskChecks.solids needs distinct names.")
            continue

        def check(i, row):
            where, item = f"taskChecks.{field}[{i}]", schema["items"]
            if not isinstance(row, dict) or set(item["required"])-row.keys() or row.keys()-item["properties"].keys():
                raise ValueError(f"{where} needs "+", ".join(item["required"])+".")
            if field in ("places", "relative") and ("object" in row) == ("joint" in row):
                raise ValueError(f"{where} needs either object or joint.")
            if field == "relative":
                from motion_rules import rule
                if rule() < 45:
                    raise ValueError(f"{where} needs rules 45 or later.")
                for key in ("space", "joint", "direction"):
                    if key in row and row[key] not in item["properties"][key]["enum"]:
                        raise ValueError(f"{where}.{key} needs one of "+", ".join(item["properties"][key]["enum"])+".")
                if "object" in row and (not isinstance(row["object"], str) or not 1 <= len(row["object"].strip()) <= 40):
                    raise ValueError(f"{where}.object needs a name.")
                if row.get("joint") == row["space"]:
                    raise ValueError(f"{where} cannot compare a joint to itself.")
                if any(type(row[k]) not in (int, float) or not 0 <= row[k] <= 1000 for k in ("minMetres", "maxMetres") if k in row):
                    raise ValueError(f"{where} needs distances in metres from 0 to 1000.")
                if (row.get("minMetres", 0.) > row.get("maxMetres", 1000.) or
                        row["direction"] == "distance" and "maxMetres" not in row and not row.get("minMetres")):
                    raise ValueError(f"{where} needs a meaningful range with minMetres <= maxMetres.")
            if field == "supports":
                from motion_rules import rule
                if rule() < 18:
                    raise ValueError(f"{where} needs rules 18 or later.")
                via = row.get("via", [])
                tol = row.get("toleranceMetres", .005)
                if (not isinstance(via, list) or len(via) > 4 or "via" in row and not via
                        or any(not isinstance(k, str) or not 1 <= len(k.strip()) <= 40 for k in [row["object"], *via, row["surface"]])
                        or len(set(via)) != len(via) or row["surface"] in via or "ground" in via):
                    raise ValueError(f"{where} needs an object, a support surface and optional distinct via solids in descending order.")
                if type(tol) not in (int, float) or not .001 <= tol <= .03:
                    raise ValueError(f"{where} needs toleranceMetres between .001 and .03.")
                if "containment" in row:
                    if rule() < 22 or (row["containment"] != "full" and (rule() < 49 or row["containment"] != "center")):
                        raise ValueError(f"{where}.containment needs full (rules 22+) or center (rules 49+).")
                    if row["surface"] == "ground" and not via:
                        raise ValueError(f"{where}.containment needs a bounded surface or a via solid.")
                if "togetherWith" in row:
                    extra = row["togetherWith"]
                    if (rule() < 51 or via or row.get("containment") != "center" or
                            not isinstance(extra, list) or not 1 <= len(extra) <= 3 or
                            any(not isinstance(k, str) or not k.strip() or len(k) > 40 or k == "ground"
                                for k in [row["surface"], *extra]) or len({row["surface"], *extra}) <= len(extra)):
                        raise ValueError(f"{where}.togetherWith needs center, one to three additional distinct box tops, "
                                         "no ground or via and rules 51 or later.")
            if field == "seats":
                from motion_rules import rule
                if rule() < 40:
                    raise ValueError(f"{where} needs rules 40 or later.")
                if not isinstance(row["solid"], str) or not row["solid"].strip() or len(row["solid"]) > 40:
                    raise ValueError(f"{where}.solid needs one named seat solid.")
            if field == "bodyTouches":
                from motion_rules import rule
                if rule() < 24:
                    raise ValueError(f"{where} needs rules 24 or later.")
                if row["joint"] not in ("left-hand", "right-hand") or row["part"] not in BODY_PARTS:
                    raise ValueError(f"{where} needs a hand and a left or right leg, knee or ankle.")
                if row.get("evidence", "skin") not in BODY_EVIDENCE:
                    raise ValueError(f"{where}.evidence needs skin, palm or thumbAndFinger.")
            if field == "touches":
                from motion_rules import rule
                tolerance = row.get("toleranceMetres", .005)
                if rule() < 15:
                    raise ValueError(f"{where} needs rules 15 or later.")
                if "onSolid" in row or "evidence" in row:
                    if rule() < 22:
                        raise ValueError(f"{where} finger or part evidence needs rules 22 or later.")
                    if "onSolid" in row and (not isinstance(row["onSolid"], str) or not 1 <= len(row["onSolid"].strip()) <= 40):
                        raise ValueError(f"{where}.onSolid needs one named collision part.")
                    if "evidence" in row and row["evidence"] not in ("opposed120", "opposed150", "palmBelow", "handle"):
                        raise ValueError(f"{where}.evidence needs opposed120, opposed150, palmBelow or handle.")
                if (row["joint"] not in ("left-hand", "right-hand") or not isinstance(row["object"], str) or
                        not 1 <= len(row["object"].strip()) <= 40 or type(tolerance) not in (int, float) or
                        not .001 <= tolerance <= .1):
                    raise ValueError(f"{where} needs a named object, left-hand or right-hand and toleranceMetres between .001 and .1.")
            if field == "passages":
                from motion_rules import rule
                if rule() < 25:
                    raise ValueError(f"{where} needs rules 25 or later.")
                jambs, avoid = row["jambs"], row.get("avoid", [])
                if (not isinstance(jambs, list) or len(jambs) != 2 or not isinstance(avoid, list) or len(avoid) > 8
                        or "avoid" in row and not avoid or any(not isinstance(k, str) or not 1 <= len(k.strip()) <= 40 for k in jambs+avoid)
                        or len(set(jambs+avoid)) != 2+len(avoid)):
                    raise ValueError(f"{where} needs two named jambs and up to eight other distinct solids in avoid.")
                for key, maximum in (("clearanceMetres", .25), ("minSideDegrees", 90)):
                    if type(row.get(key, 0.)) not in (int, float) or not 0. <= row.get(key, 0.) <= maximum:
                        raise ValueError(f"{where}.{key} needs a number from 0 to {maximum}.")
            if field == "steps":
                if type(row["count"]) is not int or not 0 <= row["count"] <= MAX_FRAMES:
                    raise ValueError(f"{where}.count needs a whole number from 0 to {MAX_FRAMES}.")
                if "evidence" in row:
                    from motion_rules import rule
                    if row["evidence"] != "travel" or rule() < 14:
                        raise ValueError(f"{where}.evidence needs travel and rules 14 or later.")
            if "startFrame" in row:
                a, b = row["startFrame"], row["endFrame"]
                if type(a) is not int or type(b) is not int or not 0 <= a < b <= (frames or MAX_FRAMES):
                    raise ValueError(f"{where} needs 0 <= startFrame < endFrame <= the clip length.")
            elif type(row["frame"]) is not int or not 0 <= row["frame"] < (frames or MAX_FRAMES):
                raise ValueError(f"{where}.frame must lie within the clip.")

        for i, row in enumerate(rows):
            try:
                check(i, row)
            except ValueError as exc:
                faults.append(str(exc))
    if faults:
        raise ValueError("\n".join(faults))


def _solid(stage, name):
    shapes = [x for x in stage.obstacles if x.get("object") == name or x["name"] == name and not any(
        obj["name"] == name for obj in stage.objects)]
    if any(not x.get("ghost", False) for x in shapes):
        return dict(name=name, passed=True)
    why = "ghost" if shapes else "noShape"
    return dict(name=name, passed=False, why=why,
                fix=f"Add a solid obstacle for {name!r} and set its object if it moves. Leave ghost out for a colliding part.")


def _hold(stage, row):
    a, b, joint, name = (row[k] for k in ("startFrame", "endFrame", "joint", "object"))
    until = a
    for obj, part, start, end, hold in stage.holds():
        if obj == name and part == joint and start <= until < end:
            until = end
    if until >= b:
        return dict(row, passed=True)
    return dict(row, passed=False, frame=until,
                fix=f"At frame {until}, {name!r} has no held interval on {joint}. endFrame excludes that frame.")


def _steps(stage, row, source):
    from motion_intent import step_events
    a, b = row["startFrame"], row["endFrame"]
    if b-a < 4:
        return dict(row, passed=None, why="Too short to identify two samples off and two on the ground.")
    samples = {name: value[a:b] for name, value in source.items()}
    events = step_events(samples, stage.sk, offset=a, source=source)
    count = events["steps"]
    if count is None:
        return dict(row, passed=None, why="No reliable foot supports at this boundary.", **events)
    answer = dict(row, passed=count == row["count"], **events)
    if not answer["passed"]:
        answer["fix"] = (f"Found {count} ground landings. Count only the intended travel window. "
                         "For a walk, set move and steps on its first pose, pelvis at both ends and no explicit feet.")
    return answer


def _place(stage, row):
    import numpy as np
    f = row["frame"]
    if "object" in row:
        if row["object"] not in stage.moving:
            return dict(row, passed=False, why="No track for the requested object origin.")
        at = stage.moving[row["object"]][1][f]
    elif row["joint"] == "pelvis":
        at = stage.root[f]
    elif row["joint"].endswith("-foot"):
        from motion_keys_solve import points
        sample = dict(posed_joints=stage.xyz[f:f+1]/stage.size, global_rot_mats=stage.turned[f:f+1])
        at = points(sample, stage.sk, row["joint"])[0]*stage.size
    else:
        at = stage.palms[row["joint"].split("-")[0]][0][f]
    delta = np.asarray(row["position"])-at
    error = float(np.linalg.norm(delta))
    result = dict(row, passed=error <= row.get("toleranceMetres", .02), errorMetres=round(error, 6), at=at.round(6).tolist())
    if not result["passed"]:
        result["moveMetres"] = delta.round(6).tolist()
    return result


def _facing(stage, row):
    x, _, z = stage.turned[row["frame"], 0, :, 2]
    if math.hypot(x, z) < .1:
        return dict(row, passed=None, why="The pelvis faces nearly vertically.")
    angle = math.degrees(math.atan2(x, z))
    delta = (row["yawDegrees"]-angle+180) % 360-180
    return dict(row, passed=abs(delta) <= row.get("toleranceDegrees", 10)+1e-6,
                actualYawDegrees=round(angle, 4), turnDegrees=round(delta, 4))


def physical(stage, keys, goals, window=None, category=None):
    """Link physical evidence to a take before evaluating user-supplied goals."""
    from motion_rules import rule
    if rule() < 15:
        return
    if rule() >= 55 and category in (None, "grip", "selfClipping"):
        from motion_hand_review import report as crossings
        if risk := crossings(stage, window):
            keys["handCrossings"] = risk
    locked = rule() >= 33 and any(c.get("object") and c.get("joint") in ("left-hand", "right-hand")
                                  for c in getattr(stage, "contacts", ()))
    if "touches" in goals or category in (None, "grip") and (locked or any(o.get("held") for o in stage.objects)):
        from motion_grasp import Study
        touches = goals.get("touches", ())
        observed = []
        if rule() >= 48 and category in (None, "grip"):
            from motion_underhand import requests
            observed = requests(stage, window, touches)
        samples = [*touches, *observed]
        study = Study(stage, samples, window, collect=bool(samples))
        if category in (None, "grip") and (summary := study.report()):
            if observed:
                summary["underhand"] = [study.test(test) for test in observed]
            keys["grasp"] = summary
        return study


def soles(stage, keys, window=None, category=None):
    """Look for visible sole displacement on a specific support, independent of the old slide score."""
    from motion_rules import rule
    if rule() < 15 or category not in (None, "support"):
        return ...
    import motion_landings
    measured = motion_landings.measure(stage)
    if slips := motion_landings.drags(stage, window=window, measured=measured):
        keys["soleMotion"] = slips
    return measured


def report(stage, keys, goals, props, study=None, measured=..., *, scan_seats=False):
    """Summarise measured goals. A high score or an empty checklist never counts as success."""
    rows, review = {}, []
    for hit in keys.get("handCrossings", {}).get("events", ())[:2]:
        review.append(dict(kind="oppositeLimbCut", **{k: hit[k] for k in ("joint", "other", "frame", "betweenFrames",
                                                                        "sampleFrame", "depthEstimateMetres") if k in hit}))
    if "seats" in goals or scan_seats and any(r.get("kind") == "seat" for r in stage.obstacles):
        from motion_seat_depth import inspect_seats
        seats, risks = inspect_seats(stage, goals.get("seats", ()), scan=scan_seats)
        if seats:
            rows["seats"] = seats
        review.extend(risks)
    for field, measure in (("solids", _solid), ("holds", _hold), ("places", _place), ("facing", _facing)):
        if field in goals:
            rows[field] = [measure(stage, row) for row in goals[field]]
    if "relative" in goals:
        from motion_relative import measure as relative
        rows["relative"] = [relative(stage, row) for row in goals["relative"]]
    if "touches" in goals:
        if study is None:
            from motion_grasp import Study
            study = Study(stage, goals["touches"], collect=bool(goals["touches"]))
        rows["touches"] = [study.test(row) for row in goals["touches"]]
    if "bodyTouches" in goals:
        from motion_body_touch import checks
        rows["bodyTouches"] = checks(stage, goals["bodyTouches"])
    if "supports" in goals:
        from motion_support_path import Study as Supports
        support = Supports(stage)
        rows["supports"] = [support.check(row) for row in goals["supports"]]
    if "passages" in goals:
        import motion_passage
        rows["passages"] = [motion_passage.check(stage, row) for row in goals["passages"]]
    if "steps" in goals:
        steps = goals["steps"]
        if any("evidence" in row for row in steps):
            import motion_landings
            if measured is ...:
                measured = motion_landings.measure(stage)
        if any("evidence" not in row for row in steps):
            from motion_quality import contact_mask
            from motion_around import FPS
            xyz = stage.xyz/stage.size
            source = dict(posed_joints=xyz, root_positions=xyz[:, 0],
                          foot_contacts=contact_mask(xyz, stage.sk, FPS, stage.ground/stage.size))
        rows["steps"] = [motion_landings.check(measured, row) if "evidence" in row else _steps(stage, row, source)
                         for row in steps]
    decisions = [entry["passed"] for checks in rows.values() for entry in checks]
    if "surfaceChecks" in keys:
        decisions += [None if row.get("unmeasured") else row["passed"] for row in keys["surfaceChecks"]["checks"]]
    missing = [row["object"] for row in props.get("objects", ()) if not row.get("collision")]
    for hit in keys.get("loadClearance", ())[:4]:
        review.append(dict(kind="loadOverlap", object=hit["object"], obstacle=hit["obstacle"], frame=hit["peakFrame"]))
    grip = keys.get("grasp", {})
    for item in (*grip.get("holds", ()), *grip.get("anchors", ())):
        if "fix" in item:
            review.append(dict(kind="handGap" if item["peak"]["signedMetres"] > 0 else "handDepth",
                               object=item["object"], joint=item["joint"], frame=item["peak"]["frame"],
                               signedMetres=item["peak"]["signedMetres"]))
    if missing:
        review.append(dict(kind="noCollidingShape", objects=missing))
    for item in keys.get("soleMotion", ()):
        review.append(dict(kind="soleMotion", joint=item["joint"], surface=item["surface"], frame=item["peakFrame"],
                           driftMetres=item["driftMetres"]))
    for item in props.get("findings", ()):
        if item.get("severity") == "warning" or item.get("kind") == "prop_handle_gap":
            review.append({name: item[name] for name in ("kind", "object", "frame", "frames") if name in item})
    verdict = False if False in decisions else True if decisions and None not in decisions else None
    answer = dict(geometryPassed=keys.get("passed"), declaredPassed=verdict, checked=len(decisions)-decisions.count(None),
                  unmeasured=decisions.count(None), checks=rows)
    if len(rows.get("supports", ())) > 1:
        from motion_rules import rule
        if rule() >= 51:
            from motion_support_area import observations
            if shared := observations(support, rows["supports"]):
                answer["sharedSupport"] = shared
    if review:
        answer["review"] = review[:12]
    if not decisions:
        answer["note"] = "No task goals measured. Set taskChecks for required objects, holds, steps or poses and surfaceChecks for sustained contact."
    return answer


def independently(stage, wish, result, start, end, study=None, measured=...):
    """Measure the evaluator's goals without consulting the author's checks or accepted status."""
    import motion_surface_check
    validate(wish, stage.n)
    goals = wish.get("taskChecks", {})
    windows = list(wish.get("surfaceChecks", ()))
    for field in FIELDS:
        if field != "solids":
            windows.extend(goals.get(field, ()))
    for row in windows:
        if not start <= row.get("startFrame", row.get("frame")) < row.get("endFrame", row.get("frame", 0)+1) <= end:
            raise ValueError(f"Use absolute check frames within the analysis window [{start},{end}).")
    if "surfaceChecks" in wish:
        motion_surface_check.validate(dict(surfaceChecks=wish["surfaceChecks"], obstacles=stage.obstacles), stage.n)
        result["surfaceChecks"] = motion_surface_check.report(stage, wish["surfaceChecks"])
    result["task"] = report(stage, result, goals, result.get("propSupport", {}), study, measured)
