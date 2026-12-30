"""Locate the measured contact point on the actual mesh. Keep approximate markers distinct."""
import numpy as np

import motion_skin
import motion_surface_check as surface


def _points(stage, solid, frame):
    vertices = np.asarray(solid.mesh()[0], float)
    pose = stage.placed.way(solid, stage.n)
    return vertices if pose is None else vertices @ pose[0][frame].T+pose[1][frame]


def contact_point(stage, check, peak):
    frame = peak["frame"]
    index = surface._obstacle(check, stage.obstacles)
    solid = stage.placed.solids[index] if index is not None else None
    if check.get("solid"):
        points = _points(stage, solid, frame)
        y = points[:, 1]
        return points[y <= y.min()+1.e-6].mean(0)
    side, limb = peak["part"].split("-")
    zone = side+"-leg" if limb == "knee" else peak["part"]
    ids = motion_skin.body()["part"] == motion_skin.PARTS.index(zone)
    points = stage.skin(frame)[ids]
    if limb == "knee":
        center = stage.joint(side.capitalize()+"Shin")[frame]
        points = points[np.linalg.norm(points-center, axis=1) < surface.KNEE*stage.size]
    if not len(points):
        return None
    if solid is None:
        return points[points[:, 1].argmin()]
    pose = stage.placed.way(solid, stage.n)
    local = points if pose is None else (points-pose[1][frame]) @ pose[0][frame]
    distance, _ = surface._nearest(solid, local[:, None], "face" in check, None)
    return points[distance.argmin()]


def contacts(stage):
    requests = (stage.args or {}).get("surfaceChecks")
    if not requests:
        return []
    rows = []
    for check in surface.report(stage, requests)["checks"]:
        if not check.get("worst"):
            continue
        peak = check["worst"][0]
        focus = contact_point(stage, check, peak)
        if focus is None:
            continue
        mm, part = 1000*peak["valueMetres"], peak.get("part", check.get("solid"))
        first, last = peak["startFrame"], peak["endFrame"]-1
        detail = (f"{part} / {check['surface']}   {peak['kind']} {mm:.1f} mm at F{peak['frame']} "
                  f"(F{first}-{last}). Within {1000*check['toleranceMetres']:.1f} mm for "
                  f"{check['withinToleranceFrames']}/{check['measuredFrames']} frames.")
        rows.append(dict(frame=peak["frame"], at=focus, part=part, text=detail,
                         wide=max(.39, min(2.2, mm*.004)), move=peak.get("moveMetres"),
                         floorDetail=check["surface"] == "ground", label=f"{peak['kind']} {mm:.1f} mm"))
    return rows


def opposite_hands(stage):
    """Show an actual mesh witness, or both neighbours with an explicitly inter-frame marker."""
    import motion_hand_review
    result, seen = [], set()
    for hit in motion_hand_review.report(stage).get("events", ()):
        key = hit["joint"], hit["other"]
        if key in seen:
            continue
        seen.add(key)
        names = hit.get("insideBone", hit["bone"]), hit.get("surfaceBone", hit["otherBone"])
        names = [n.replace("LeftHand", "L.").replace("RightHand", "R.") if not n.endswith("Hand")
                 else n[0]+".palm" for n in names]
        t = f"{hit['sampleFrame']:.3f}".rstrip("0").rstrip(".")
        detail = f"{names[0]} / {names[1]} mesh cut at F{t}."
        at = np.asarray(hit["point"])
        if "frame" in hit:
            depth = hit.get("depthEstimateMetres")
            label = f"est. {1000*depth:.1f} mm" if depth is not None else "mesh cut"
            count = hit["wholeFrames"]
            result.append(dict(frame=hit["frame"], at=at, wide=.265, part=hit["joint"], label=label,
                               across=np.array([0., 1., 0.]), text=f"{detail} {count} affected frame{'s' if count != 1 else ''}."))
        else:
            a, b = hit["betweenFrames"]
            for f in (a, b):
                result.append(dict(frame=f, at=at, middle=at, cameraFrame=a, wide=.44, part=hit["joint"],
                                   label=f"between F{a}-{b}", text=detail+" Ring marks the cut between frames."))
    return result


def page(rows, limit):
    """Keep matched views adjacent and give the unpaired views a single contiguous block."""
    blocks, seen = [], {}
    for row in rows:
        if "cameraFrame" in row:
            key = (row["part"], row["cameraFrame"])
            if key not in seen:
                seen[key] = []
                blocks.append(seen[key])
            seen[key].append(row)
        else:
            blocks.append([row])
    matched, singles = [], []
    for group in blocks:
        if len(group) <= limit:
            (matched if "cameraFrame" in group[0] else singles).extend(group)
            limit -= len(group)
    return matched+singles


def seats(stage):
    """Peak seat depth for the close-up sheet. Preserve the caller's view and gait samples."""
    import motion_rules
    if motion_rules.rule() < 40:
        return []
    asked = (stage.args or {}).get("taskChecks", {}).get("seats", ())
    if not asked and not any(s.kind == "seat" and not s.ghost for s in stage.placed):
        return []
    from motion_seat_depth import inspect_seats, locate
    tests, risks = inspect_seats(stage, asked, scan=True)
    peaks = [dict(r["peak"], solid=r["solid"]) for r in tests if "peak" in r]
    rows, seen = [], set()
    for item in peaks+risks:
        name, f = item["solid"], item["frame"]
        if name in seen:
            continue
        solid = next(s for s in stage.placed if s.name == name)
        points = locate(stage, solid, f)
        if points is None:
            continue
        at, top = points
        mm, board = -item["signedMetres"]*1000, item["thicknessMetres"]*1000
        note = f"{mm-board:.1f} mm past underside." if mm > board else f"Soft layer {solid.soft*1000:.1f} mm."
        rows.append(dict(frame=f, at=at, wide=.57, part="pelvis", middle=(at+top)/2, move=top-at,
                         seatTop=top, seatSolid=name, label=f"{mm:.1f} mm deep",
                         text=f"Pelvic skin {mm:.1f} mm below {name} top at F{f}. {note} Seat translucent."))
        seen.add(name)
        if len(rows) == 2:
            break
    return rows


def palm_projections(stage):
    """Top view for measured palm margins, side view for missing palm contact."""
    import motion_rules
    if motion_rules.rule() < 41:
        return []
    tests = (stage.args or {}).get("taskChecks", {}).get("touches", ())
    checks = [row for row in tests if row.get("evidence") == "palmBelow"]
    if motion_rules.rule() >= 48:
        from motion_underhand import requests
        checks += requests(stage, declared=checks)
    if not checks:
        return []
    from motion_grasp import Study, _series
    from motion_grasp_contact import Projection
    candidates, gaps, seen = [], [], set()
    study = Study(stage, checks, collect=True)
    for row in checks:
        test = study.test(row)
        p = test.get("palmProjection", {})
        info = test.get("palmSection", {})
        site = (row["object"], row["joint"], info.get("solid"), info.get("frame"),
                p.get("solid"), p.get("frame"), p.get("leastMarginMetres"))
        if site in seen:
            continue
        seen.add(site)
        if "thirdGapMetres" in info and abs(info["thirdGapMetres"]) > info["bandMetres"]:
            point, face = (np.asarray(info[k], float) for k in ("point", "onBottom"))
            gap = info["thirdGapMetres"]
            f = info["frame"]
            label = f"palm {gap*1000:+.1f} mm"
            gaps.append(dict(frame=f, at=point, part=row["joint"], wide=max(.18, 3*abs(gap)), label=label,
                             palmFace=face, palmSolid=info["solid"], move=face-point, middle=(point+face)*.5,
                             text=f"{info['solid']} F{f}. Third palm point to box bottom {gap*1000:+.1f} mm. "
                                  "Positive is a gap. Other solids hidden."))
        if p.get("leastMarginMetres", 0.) < 0.:
            candidates.append(test)
    rows = gaps[:1]
    for test in sorted(candidates, key=lambda x: x["palmProjection"]["leastMarginMetres"])[:2-len(rows)]:
        p = test["palmProjection"]
        obj, part, f = test["object"], test["joint"], p["frame"]
        solids = study.measure(obj, part)["parts"]
        on, band = test.get("onSolid"), test["evidenceBandMetres"]
        cap = Projection(solids, on, f, f+1, capture=True)
        _series(stage, obj, part, f, f+1, solids, collect=True, on=on, band_limit=band,
                projections={(on, band): cap})
        if f not in cap.points or not np.isclose(cap.margin[0], p["leastMarginMetres"], atol=1.e-7):
            continue
        rot, shift = stage.placed.way(cap.box, stage.n)
        centre = rot[f] @ cap.box.middle+shift[f]
        points = np.tile(centre, (len(cap.points[f]), 1))
        points[:, ::2] += cap.points[f]
        wide = max(.24, 3.6*float(abs(points-centre).max()), 2.5*float(np.linalg.norm(cap.box.half)))
        mm = -1000*p["leastMarginMetres"]
        rows.append(dict(frame=f, at=centre, part=part, palmHull=points, palmSolid=p["solid"], wide=wide,
                         text=f"{p['solid']} centre outside palm at F{f}. Edge margin -{mm:.1f} mm. "
                              "Top view, other solids hidden. No force test."))
    return rows


def pickup_frames(stage, report):
    """Pair the start and arrival at one camera, retaining the surroundings."""
    events = [x["pickup"] for x in report.get("objects", ()) if x.get("pickup", {}).get("samples")]
    if not events:
        return []
    event = max(events, key=lambda r: r["offsetMetres"])
    solid = next((s for s in stage.placed.solids if s.carrier == event["object"] and s.name == event["solid"]), None)
    if solid is None:
        return []
    samples = event["samples"]
    extent = np.concatenate([_points(stage, solid, s["frame"]) for s in samples]+[np.asarray([s["at"] for s in samples])])
    mid = .5*(extent.min(axis=0)+extent.max(axis=0))
    wide = max(.38, 1.65*np.ptp(extent, axis=0).max())
    start, end = event["startFrame"], event["reviewFrame"]
    rows = []
    for sample in samples:
        f, gap = sample["frame"], 1000*sample["gapMetres"]
        text = (f"{event['object']} F{start}-{end}. Center moved {event['offsetMetres']*1000:.1f} mm. "
                "Both hands over 10 mm away at samples." if f == start else
                f"Nearest hand at F{f}. Signed gap {gap:+.1f} mm. Check for a push or another driver.")
        rows.append(dict(frame=f, at=np.array(sample["at"]), part=event["object"], middle=mid, wide=wide,
                         cameraFrame=start, label=f"hand {gap:+.1f} mm", text=text))
    return rows


def props(stage, report):
    rows = []
    for item in report.get("findings", ()):
        name, f = item["object"], item["frame"]
        if name not in stage.moving or not 0 <= f < stage.n:
            continue
        point = stage.moving[name][1][f]
        solids = [s for s in stage.placed.solids if s.carrier == name and (not item.get("part") or s.name == item["part"])]
        wide = .68
        if solids:
            xyz = np.concatenate([_points(stage, s, f) for s in solids])
            wide = max(wide, 2.*np.linalg.norm(np.ptp(xyz, axis=0)))
            point = (xyz.max(0)+xyz.min(0))/2
            if item["kind"] == "prop_unsupported":
                point[1] = xyz[:, 1].min()
        rows.append(dict(frame=f, at=point, part=name, text=item["text"], wide=wide))
    return pickup_frames(stage, report)+rows


def loads(stage, hits):
    """Show the actual frame near a sweep. Never present interpolated evidence as a rendered pose."""
    solids = {s.name: s for s in stage.placed.solids}
    rows = []
    for hit in hits:
        frame = hit["peakFrame"]
        a, b = solids[hit["solid"]], solids[hit["obstacle"]]
        points = _points(stage, a, frame)
        center = (points.max(0)+points.min(0))/2
        other = _points(stage, b, frame)
        lo, hi = np.maximum(points.min(0), other.min(0)), np.minimum(points.max(0), other.max(0))
        focus = (lo+hi)/2 if np.all(lo <= hi) else center
        when = f"between F{frame} and F{frame+1}" if "betweenFrames" in hit else f"at F{frame}"
        rows.append(dict(frame=frame, at=focus, part=a.name, wide=max(.5, 2.*np.linalg.norm(np.ptp(points, axis=0))),
                         text=f"{a.name} on {hit['object']} crosses {b.name} {when}. Frame shown is F{frame}."))
    return rows


def grasps(stage):
    """Show measured skin samples inside the prop, or a visible gap to the grip."""
    import motion_rules
    if motion_rules.rule() < 15 or not (any(obj.get("held") for obj in stage.objects)
                                        or motion_rules.rule() >= 33 and getattr(stage, "contacts", ())):
        return []
    from motion_grasp import Study
    report = Study(stage).report() or {}
    rows = []
    for hold in (*report.get("holds", ()), *report.get("anchors", ())):
        if "fix" not in hold:
            continue
        spot = hold["peak"]
        distance = spot["signedMetres"]
        where = "away from" if distance > 0 else "inside"
        reveal = hold["object"] if distance < 0 else None
        rows.append(dict(frame=spot["frame"], at=np.asarray(spot["at"]), wide=.44, part=hold["joint"], reveal=reveal,
                         text=f"{spot['bone']} is {abs(distance)*1000:.1f} mm {where} the {spot['solid']} shape."
                              + (" Prop shown translucent." if reveal else "")))
    for row in report.get("transfers", ()):
        if "fix" in row:
            rows.append(dict(frame=row["frame"], at=stage.moving[row["object"]][1][row["frame"]], wide=.6,
                             part=row["receiving"], text=row["fix"]))
    return rows


def soles(stage, *, measured=...):
    """Localize the fastest displacement of near-surface sole samples."""
    import motion_rules
    if motion_rules.rule() < 15:
        return []
    import motion_landings
    rows = []
    for item in motion_landings.drags(stage, measured=measured):
        frame = item["peakFrame"]
        point = stage.joint(item["foot"].capitalize()+"Foot")[frame]
        rows.append(dict(frame=frame, at=point, wide=.8, part=item["joint"],
                         text=f"{item['joint']} moves at least {item['driftMetres']*100:.1f} cm along {item['surface']}. Check the drag."))
    return rows


def include_peaks(frames, found, swings=()):
    """Keep endpoints and the worst issues first. Show up to two real travelling steps, never just a pivot."""
    chosen = sorted(set(frames))
    if len(chosen) < 3:
        return chosen
    fixed = {chosen[0], chosen[-1]}
    for item in found:
        f = item["frame"]
        if not chosen[0] < f < chosen[-1] or f in fixed:
            continue
        if f not in chosen:
            k = min((i for i, t in enumerate(chosen) if t not in fixed), key=lambda i: abs(chosen[i]-f))
            chosen[k] = f
            chosen.sort()
        fixed.add(f)
        if len(fixed)-2 >= len(chosen)//3:
            break
    if swings and len(chosen) >= 5:
        # Review a complete swing, with the landing inside the requested window.
        # Prefer the last pair when other actions (turning, opening a door) lead into a walk.
        visible = [(a, peak, b) for a, peak, b in swings if chosen[0] <= a <= peak < b <= chosen[-1]]
        targets = []
        for a, peak, b in visible[-2:]:
            # Retain an existing near-apex sample, including a problem on that foot.
            near = [t for t in chosen if a <= t < b and abs(t-peak) <= 1]
            if near:
                fixed.add(min(near, key=lambda t: abs(t-peak)))
            else:
                targets.append(peak)
        for peak in targets:
            if peak in chosen or len(fixed) == len(chosen):
                continue
            # Replacing a nearby frame twice can erase a whole earlier phase.
            # Choose the smallest increase in the sum of squared time gaps instead.
            def cost(t):
                trial = sorted((set(chosen)-{t}) | {peak})
                return sum((y-x)**2 for x, y in zip(trial, trial[1:])), abs(t-peak), t
            chosen.remove(min((t for t in chosen if t not in fixed), key=cost))
            chosen.append(peak)
            chosen.sort()
            fixed.add(peak)
    return chosen


def _sit(stage, first, last, fps):
    """First sustained descent to a stationary seat inside this window, then its prior half-drop."""
    from motion_seat_support import measure
    if not any(s.kind == "seat" and not s.carrier and not s.ghost for s in stage.placed):
        return ()
    evidence = measure(stage, static_seats=True)
    if evidence is None:
        return ()
    y = stage.joint("Hips")[:, 1]
    seated = evidence.seated[first:last+1]
    for a, b in np.flatnonzero(np.diff(np.r_[False, seated, False])).reshape(-1, 2):
        if a < 4 or b-a < max(2, round(.2*fps)) or seated[a-4:a].any():
            continue
        touch = first+int(a)
        start = max(first, touch-max(1, round(fps)))
        top = start+int(np.argmax(y[start:touch]))
        if touch-top >= 3 and y[top]-y[touch] >= .08*stage.size:
            half = .5*(y[top]+y[touch])
            return touch, top+1+int(np.argmin(abs(y[top+1:touch]-half)))
    return ()


def include_seat(stage, args, frames, found, swings=()):
    """Only spend a swing sample on measured seat contact, never on the optional lead-in."""
    if args.get("frames") or len(frames) < 5:
        return frames
    pair = _sit(stage, frames[0], frames[-1], args.get("sourceFps", 30))
    if not pair:
        return frames
    fixed = {frames[0], frames[-1], *(r["frame"] for r in found)}
    goals = (stage.args or {}).get("taskChecks", {})
    windows = [r for r in stage.contacts if r["joint"].endswith("-hand")]
    windows += [r for _, _, _, _, r in stage.holds()]
    windows += [r for k in ("holds", "touches", "bodyTouches") for r in goals.get(k, ())]
    fixed.update(f for f in frames if any(w["startFrame"] <= f < w["endFrame"] for w in windows))
    fixed.update(r["frame"] for r in goals.get("places", ()))
    fixed.update(r["frame"] for obj in stage.objects for r in obj.get("keys", ()))
    for row in stage.poses:
        hands = [row.get(k) for k in ("leftHand", "rightHand")]
        if any("-hand" in part for part in row.get("support", ())) or any(
                isinstance(h, dict) and ("anchor" in h or h.get("space") in stage.moving or h.get("fingers") == "grip") for h in hands):
            fixed.add(row["frame"])
    chosen = set(frames)
    peaks = {f for f in frames if any(a <= f < b and abs(f-peak) <= 1 for a, peak, b in swings)}
    for goal in pair:
        if goal not in chosen:
            free = chosen-fixed
            if not free:
                break
            def cost(f):
                trial = sorted((chosen-{f}) | {goal})
                return f in peaks, sum((b-a)**2 for a, b in zip(trial, trial[1:])), abs(goal-f), f
            chosen.remove(min(free, key=cost))
            chosen.add(goal)
        fixed.update(peaks | {goal})
    return sorted(chosen)


def hand_turns(stage):
    """Review leads only. A fast turn on a nearly stationary arm can be intentional."""
    if stage.n < 2 or stage.local is None or len(stage.names) != 77:
        return []
    rows = []
    for side in ("left", "right"):
        arm = side.title()+"ForeArm"
        if arm not in stage.names:
            continue
        rot = stage.local[:, stage.names.index(arm)]
        degrees = np.degrees(np.arccos(np.clip(((rot[:-1]*rot[1:]).sum(axis=(1, 2))-1.)*.5, -1., 1.)))
        wrist = stage.joint(side.title()+"Hand")
        palm = stage.palms[side][0]
        def step(track):
            return np.linalg.norm(np.diff(track, axis=0), axis=1)
        low = np.maximum(step(wrist), step(stage.joint(arm))) < .04*stage.size
        travel = step(palm-wrist)
        moments = np.flatnonzero(low & (degrees >= 50.) & (travel > .029*stage.size))
        if not len(moments):
            continue
        # One pair per arm, with the same target, view and scale on both frames.
        a = int(moments[degrees[moments].argmax()])
        mid = .5*(palm[a]+palm[a+1])
        label = f"{side} hand   F{a}-{a+1}"
        for f in (a, a+1):
            caption = (f"Inspect {side} forearm turn {degrees[a]:.0f} deg from F{a} to F{a+1}. "
                       f"Wrist moved {step(wrist)[a]*1000:.1f} mm." if f == a else
                       f"{side.title()} palm relative to wrist moved {travel[a]*1000:.1f} mm. Check intent and touch.")
            rows.append(dict(frame=f, at=palm[f], part=side+"-hand", middle=mid, wide=.48*min(1., stage.size),
                             cameraFrame=a, label=label, text=caption))
    return rows
