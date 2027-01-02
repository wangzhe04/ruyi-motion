"""Short agent readback. Workers measure geometry. Status only formats existing evidence.

The checks of a take look at the body. Whether it is the movement that was asked for, only the reader can say, so the lines tell
what happened in words that can be held against the request, and first of all what the engine chose where nobody wrote anything.
"""
import math
import json
import time

WORDS = 170                     # of all lines together
BENT = 30                       # degrees of the back that are worth a line


def contacts(keys, fps):
    task = keys.get("task", {}).get("checks", {})
    grasp = keys.get("grasp", {})
    seen = set()
    groups = (("withinFrames", task.get("bodyTouches", ())),
              ("withinFrames", task.get("touches", ())),
              ("withinToleranceFrames", keys.get("surfaceChecks", {}).get("checks", ())),
              ("withinFrames", task.get("seats", ())),
              ("nearFrames", grasp.get("holds", ())),
              ("nearFrames", grasp.get("anchors", ())),
              ("anchor", keys.get("contacts", ())))
    for count, rows in groups:
        for row in rows:
            part = row.get("joint") or row.get("part") or "pelvis"
            target = row.get("object") or row.get("surface") or row.get("solid") or row.get("part")
            if not target or target == "world" or row.get("unmeasured") or row.get("ghost") or row.get("solid") and row.get("surface"):
                continue
            a, b = row.get("startFrame"), row.get("endFrame")
            if a is None or b is None:
                continue
            if (part, target, a, b) in seen:
                continue
            seen.add((part, target, a, b))
            if count == "anchor":
                if not row.get("passed"):
                    continue
                frames, verb = b-a, "tracked"
            else:
                frames, verb = row.get(count), "touched"
            if frames:
                seconds = f"{frames/fps:.2f}".rstrip("0").rstrip(".")
                yield f"The {part.replace('-', ' ')} {verb} the {target.replace('-', ' ')} for {seconds} s, frames {a} to {b-1}."


def checked(task):
    """Which of the author's own checks held, by the names the author gave."""
    held, missed = [], []
    for field, rows in task.get("checks", {}).items():
        for row in rows:
            if not isinstance(row, dict) or "passed" not in row:
                continue
            who = " on ".join(str(row[k]) for k in ("joint", "part", "name", "object", "solid", "surface") if row.get(k))
            when = f" at frame {row['frame']}" if field in ("places", "facing") and "frame" in row else ""
            (held if row["passed"] else missed).append(" ".join(f"{field} {who}{when}".split()))
    if held or missed:
        several = lambda rows: ", ".join(rows[:6])+(f" and {len(rows)-6} more" if len(rows) > 6 else "")  # noqa: E731
        yield f"Of your taskChecks {len(held)} of {len(held)+len(missed)} held"+(f". Missed: {several(missed)}." if missed else f": {several(held)}.")


def back(stage, written):
    """The longest look at the back: how far it is bent from upright, when, and whether the author said so."""
    import numpy as np
    line = stage.joint("Neck1")-stage.root
    line = line/np.linalg.norm(line, axis=1, keepdims=True)
    bent = np.degrees(np.arccos(np.clip(line[:, 1], -1, 1)))
    peak = int(bent.argmax())
    if bent[peak] < BENT:
        return
    near = bent >= bent[peak]-8
    a, b = peak, peak
    while a and near[a-1]:
        a -= 1
    while b+1 < stage.n and near[b+1]:
        b += 1
    front, left = stage.turn("Hips")[peak, :, 2], stage.turn("Hips")[peak, :, 0]
    flat = lambda v: np.array([v[0], v[2]])/max(1e-6, float(np.hypot(v[0], v[2])))  # noqa: E731
    # With the pelvis tipped over, its own front points down. The side stays level.
    ahead = np.array([-flat(left)[1], flat(left)[0]])
    ahead = ahead if ahead @ flat(front) >= 0 or abs(front[1]) > .8 else -ahead
    way = {"forward": flat(line[peak]) @ ahead, "backward": -(flat(line[peak]) @ ahead), "to the left": flat(line[peak]) @ flat(left), "to the right": -(flat(line[peak]) @ flat(left))}
    text = f"bent {bent[peak]:.0f} degrees {max(way, key=way.get)}"
    poses = [pose for pose in written if a <= pose["frame"] <= b] or [
        pose for pose in (next((p for p in reversed(written) if p["frame"] <= peak), None), next((p for p in written if p["frame"] > peak), None)) if pose]
    said = any("pose" in pose or "leanDegrees" in pose.get("spine", {}) or "pitchDegrees" in pose.get("pelvis", {}) for pose in poses)
    hip, knee, foot = (stage.joint("Left"+name)[peak] for name in ("Leg", "Shin", "Foot"))
    fold = 180-float(np.degrees(np.arccos(np.clip((hip-knee) @ (foot-knee)/np.linalg.norm(hip-knee)/np.linalg.norm(foot-knee), -1, 1))))
    knees = f" and the knees {fold:.0f}" if fold >= 40 else ""
    frames = f"from frame {a} to {b}" if b > a else f"at frame {a}"
    yield (f"The back is {text}{knees} {frames}." if said or "base" in (stage.args or {}) else
           f"You left the trunk to me: the back is {text}{knees} {frames}.")


def seats(stage, keys=None):
    """How high somebody sits and how deep the skin is in the seat."""
    import numpy as np
    import motion_skin
    known = {}
    for pose, after in zip(stage.poses, [*stage.poses[1:], None]):
        for text in pose.get("support", ()):
            part, _, place = text.partition("@")
            if part == "pelvis" and place:
                known.setdefault(place, []).append((pose["frame"], min(stage.n, after["frame"] if after else stage.n)))
    for place, spans in known.items():
        if keys and keys.get("rules", 0) >= 64 and keys.get("body") and not any(
                "sits on "+place in line["body"] for line in keys["body"]):
            continue
        data = motion_skin.body()
        under = np.isin(data["owner"], [data["names"].index(name) for name in ("Hips", "LeftLeg", "RightLeg")])
        deep, top = 0., None
        for solid in stage.placed:
            if solid.ghost or place not in (solid.name, solid.carrier):
                continue
            way = stage.placed.way(solid, stage.n)
            for frame in sorted({f for a, b in spans for f in (a, (a+b-1)//2, b-1) if f < stage.n}):
                skin = stage.skin(frame)[under]
                local = skin if way is None else (skin-way[1][frame]) @ way[0][frame]
                deep = max(deep, -float(solid.distance(local).min()))
                top = float(solid.bounds[1][1]) if way is None else None
        if top is not None:
            yield f"They sit on the {place}, {top-stage.ground:.2f} m high, and sink {100*deep:.1f} cm into it."


def returned(stage, written):
    """Is the last pose the first one again? A take that is joined to itself or to a stand shows it."""
    import numpy as np
    away = np.linalg.norm(stage.xyz[-1]-stage.xyz[0], axis=1)
    hips, joint = float(away[0]), int(away.argmax())
    if hips > .5 or stage.n < 3:
        return                                                  # The path says where they went.
    gap, name = float(away[joint]), _plain(stage.names[joint])
    what = lambda pose: {k: v for k, v in pose.items() if k not in ("frame", "name", "role", "purpose", "ease", "holdFrames", "support")}  # noqa: E731
    alike = len(written) > 1 and what(written[0]) == what(written[-1])
    if gap < .005:
        yield "The last pose is the first again."
    elif alike or gap < .1:
        yield (f"The last pose is {100*gap:.1f} cm away from the first ({name}), hips {100*hips:.1f} cm"
               + (", although both are written alike." if alike else "."))
    else:
        yield f"The last pose is another than the first: the {name} is {100*gap:.0f} cm away from where it began."


def _plain(name):
    """leftHandThumb3 of the skeleton as people say it."""
    side = next((side for side in ("Left", "Right") if name.startswith(side)), "")
    part = name[len(side):]
    words = dict(Hips="hips", Leg="hip", Shin="knee", Arm="shoulder", ForeArm="elbow", Head="head", HeadEnd="head", Jaw="head", Eye="head")
    word = "hand" if part.startswith("Hand") else "foot" if part.startswith(("Foot", "Toe")) else words.get(part, "trunk")
    return f"{side.lower()} {word}".strip() if word not in ("head", "trunk") else word


def free(stage, keys):
    """Hands that hold and touch nothing in the whole take."""
    busy = {hold[1] for hold in stage.holds()}
    busy |= {row["joint"] for row in keys.get("contacts", ()) if row.get("object") not in (None, "world")}
    task = keys.get("task", {}).get("checks", {})
    for rows in (task.get("touches", ()), task.get("bodyTouches", ()), keys.get("surfaceChecks", {}).get("checks", ())):
        busy |= {row.get("joint") or row.get("part") for row in rows}
    hands = [side for side in ("left", "right") if side+"-hand" not in busy]
    if len(hands) == 1:
        yield f"The {hands[0]} hand holds and touches nothing."


def describe(keys, fps, start, end, yaw, feet, endings, first=(), then=()):
    """Lines for the reader, the ones that decide first. Beyond WORDS the later ones are left out."""
    lines = list(first)
    if start is not None:
        dx, dz = end[0]-start[0], end[2]-start[2]
        distance = math.hypot(dx, dz)
        if distance >= .15:
            angle = (math.degrees(math.atan2(dx, dz))-yaw+180) % 360-180
            side = "left" if angle > 0 else "right"
            direction = ("straight ahead" if abs(angle) < 8 else "straight back" if abs(angle) > 172 else
                         f"{abs(angle):.0f} degrees to the {side} of their starting direction")
            lines.append(f"They moved {distance:.1f} m {direction}.")
        if abs(yaw) >= 1:
            lines.append(f"They began facing {abs(yaw):.0f} degrees to the {'left' if yaw > 0 else 'right'} of scene forward.")
    if feet:
        sequence = ", ".join(feet) if len(feet) <= 12 else f"{feet.count('left')} left and {feet.count('right')} right, {feet[0]} first"
        lines.append(f"Footfalls ({len(feet)}) were {sequence}.")
    steps = lines.pop() if feet else None
    touches = list(contacts(keys, fps))
    lines += touches[:1]+endings+touches[1:]+[*then]+([steps] if steps else [])+list(checked(keys.get("task", {})))
    words, result = 0, []
    for line in lines:
        count = len(line.split())
        if words+count <= WORDS:
            result.append(line)
            words += count
    return result


def thigh_gaps(solid, turn, shift, thighs):
    """Signed skin distances in the object's local coordinates, at the final frame."""
    gaps = []
    for skin in thighs:
        local = (skin-shift) @ turn
        distances = solid.distance(local)
        gap = float(distances.min())
        if -.005 <= gap <= .005:
            # A surface above the skin gets closer when the skin moves up.
            # Reject contact on the side, even when the prop is tilted.
            close = distances <= .005
            above = solid.distance(local[close]+.001*turn[1])
            if not (above < distances[close]-.0005).any():
                gap = math.inf
        gaps.append(gap)
    return gaps


def ending(name, position, surfaces, gaps, tilt=0.):
    on = ""
    if gaps and any(-.005 <= gap <= .005 for gap in gaps):
        if all(-.005 <= gap <= .005 for gap in gaps):
            on = " on both thighs"
        else:
            side = 0 if -.005 <= gaps[0] <= .005 else 1
            names = ("left", "right")
            on = f" on the {names[side]} thigh"
            if .005 < gaps[1-side] < math.inf:
                on += f", {100*gaps[1-side]:.0f} cm from the {names[1-side]} thigh"
    elif surfaces:
        on = " on "+" and ".join(surfaces)
    xyz = ", ".join(f"{v:.2f}" for v in position)
    return f"The {name} ends{on} at ({xyz}) m"+(f", tilted {tilt:.0f} degrees." if tilt >= 3 else ".")


def objects(stage):
    import numpy as np
    import motion_skin
    from motion_support_path import section, _margin
    parts = [s for s in stage.placed if not s.ghost and s.shape in ("box", "cylinder")]
    sections = {s: section(stage, s) for s in parts} if stage.moving else {}
    thighs = None
    for name, (turns, positions) in stage.moving.items():
        surfaces, gaps = [], []
        for solid, item in sections.items():
            if solid.carrier != name:
                continue
            if item.level[-1]:
                if abs(item.bottom[-1]-stage.ground) <= .005:
                    surfaces.append("the ground")
                for other, base in sections.items():
                    if (other.carrier != name and base.level[-1] and abs(item.bottom[-1]-base.top[-1]) <= .005
                            and _margin(item, base)[-1] > .001):
                        surfaces.append(other.name)
            if thighs is None:
                skin, data = stage.skin(stage.n-1), motion_skin.body()
                thighs = [skin[data["owner"] == data["names"].index(side+"Leg")] for side in ("Left", "Right")]
            turn, shift = stage.placed.way(solid, stage.n)
            current = thigh_gaps(solid, turn[-1], shift[-1], thighs)
            gaps = np.minimum(gaps, current).tolist() if gaps else current
        yield ending(name, positions[-1], list(dict.fromkeys(surfaces)), gaps, math.degrees(math.acos(max(-1., min(1., float(turns[-1][1, 1]))))))


def measure(stage, keys, measured, written=None):
    """written are the poses as the author sent them. Those of the stage have what the engine filled in."""
    from motion_around import FPS
    written = stage.poses if written is None else written
    front, left = stage.turned[0, 0, :, 2], stage.turned[0, 0, :, 0]
    yaw = math.atan2(front[0], front[2]) if abs(front[1]) <= .8 else math.atan2(-left[2], left[0])
    feet = [e["foot"] for e in measured.events if e["focus"] in ("travel", "level", "turn", "adjust")] if measured else []
    return describe(keys, FPS, stage.root[0], stage.root[-1], math.degrees(yaw), feet, list(objects(stage)),
                    [*back(stage, written), *seats(stage, keys), *returned(stage, written)], [*free(stage, keys)])


def sound(status):
    keys = (status.get("result") or {}).get("keys") or {}
    task = keys.get("task") or {}
    declared = task.get("declaredPassed")
    return (status.get("state") == "done" and not keys.get("draft") and keys.get("passed") is True
            and task.get("geometryPassed") is not False and not task.get("unmeasured")
            and (declared is True or declared is None and not task.get("checked"))
            and keys.get("surfaceChecks", {}).get("passed") is not False
            and not any(c.get("status") == "failed" for c in status.get("rlink", {}).get("checks", ())))


def changes(old, new):
    """Use only common measured frames in scene metres. No interpolation of key poses."""
    before, after = old.get("where", {}), new.get("where", {})
    differences = []
    for key, name in (("leftHand", "left hand"), ("rightHand", "right hand"), ("pelvis", "hips"),
                      ("leftFoot", "left foot"), ("rightFoot", "right foot")):
        previous = dict(zip(before.get("frame", ()), before.get(key, ())))
        peak = (0., "")
        for frame, point in zip(after.get("frame", ()), after.get(key, ())):
            if frame not in previous:
                continue
            for d, (negative, positive) in zip((x-y for x, y in zip(point, previous[frame])),
                                               (("towards -X", "towards +X"), ("lower", "higher"), ("towards -Z", "towards +Z"))):
                if abs(d) >= .005 and abs(d) > peak[0]:
                    peak = abs(d), f"{name} {round(abs(d)*100, 1):g} cm {positive if d > 0 else negative} at frame {frame}"
        if peak[0]:
            differences.append(peak)
    counts = [(keys.get("interaction") or {}).get("counts") for keys in (old, new)]
    verdict = ""
    if all(counts) and counts[0].keys() == counts[1].keys():
        delta = sum(counts[1].values())-sum(counts[0].values())
        verdict = (f"{abs(delta)} finding{'s' if abs(delta) != 1 else ''} {'fewer' if delta < 0 else 'more'}"
                   if delta else "same finding count")
    return ", ".join([text for _, text in sorted(differences, reverse=True)[:3]]+([verdict] if verdict else []))


def _details(value, path=()):
    """Every written value with its place. Rows go by their frame or name, so that one more pose moves none of the others."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from _details(inner, (*path, key))
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            yield from _details(inner, (*path, str(inner.get("frame", inner.get("name", i))) if isinstance(inner, dict) else i))
    else:
        yield path, str(value)


def details(folder):
    """What the request of a job says of its movement."""
    path = folder/"request.json"
    if path.stat().st_size > 4*1024**2:
        return set()
    args = json.loads(path.read_text("utf8"))["args"]
    return set(_details({k: v for k, v in args.items() if k not in ("layers", "face", "draft", "glb", "blender", "unreal", "expectedSources")}))


KIN, BACK = .3, 40      # share of its details that an earlier request has to have in common, and how many jobs are looked at


def comparison(status, jobs):
    """Only an earlier, still verified take of the same movement can be called FINAL. Others may work in this folder, too, or the author has gone on to another piece.

    Of 205 pairs that followed each other in one piece of work three quarters have .3 of their details in common, of 595 pairs out of two pieces 9."""
    from motion_hyperlink import checked_status
    operation = status.get("rlink", {}).get("operation")
    if not operation or status["id"] not in jobs.ids:
        return
    candidates = []
    current = jobs.folder/status["id"]/"status.json"
    try:
        cutoff = current.stat().st_mtime_ns
    except OSError:
        return
    for ident in jobs.ids-{status["id"]}:
        path = jobs.folder/ident/"status.json"
        try:
            info = path.stat()
            if info.st_mtime_ns < cutoff and info.st_size <= 4*1024**2 and path.resolve() == path.absolute():
                candidates.append((info.st_mtime_ns, ident, path))
        except OSError:
            continue
    try:
        mine = details(current.parent)
    except (OSError, AttributeError, ValueError, KeyError, TypeError):
        return
    for stamp, ident, path in sorted(candidates, reverse=True)[:BACK]:
        try:
            other = details(path.parent)
            if len(mine & other) < KIN*max(1, min(len(mine), len(other))):
                continue
            previous = json.loads(path.read_text("utf8"))
            if previous.get("id") != ident or previous.get("rlink", {}).get("operation") != operation or not sound(previous):
                continue
            if checked_status(path.parent, previous).get("state") != "done":
                continue
            minutes = max(0, int((time.time()-stamp/1e9)/60))
            age = f"{minutes} minute{'s' if minutes != 1 else ''} ago" if minutes else "under a minute ago"
            delta = changes(previous["result"]["keys"], status["result"]["keys"])
            if not sound(status):
                delta = (delta+", " if delta else "")+"this take has open checks"
            if delta:
                return f"Against the last sound take (FINAL {ident}, {age}): {delta}."
            return
        except (OSError, AttributeError, ValueError, KeyError, TypeError, OverflowError):
            continue


def omitted(folder):
    """The fields that nobody could read, and that look like a wish for the movement."""
    try:
        return [line.partition(": ")[2].rstrip(".") for line in json.loads((folder/"omitted.json").read_text("utf8"))]
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def answer(status, jobs, view=None):
    ident = status["id"]
    result = status.get("result") or {}
    keys = result.get("keys") or {}
    intro = {}
    if status.get("state") == "done" and keys and not keys.get("draft"):
        if delta := comparison(status, jobs):
            intro["comparison"] = delta
        if sound(status):
            # Balance is judged beside the checks. It is only named where nothing was found.
            steady = (keys.get("interaction") or {}).get("scores", {}).get("support") == 100
            clearance = keys.get("allowedTouch", "nothing gone through")
            intro["verdict"] = (f"The body is sound: reach, feet, {'balance, ' if steady else ''}{clearance} (FINAL {ident}). Not checked: whether this is what was asked. "
                                "Compare the lines below with the request, then hand it in or change it.")
            interaction = keys.get("interaction") or {}
            scores = {k: v for k, v in interaction.get("scoresV2", {}).items() if v is not None}
            if keys.get("rules", 0) >= 64 and scores and interaction.get("scoreV2", 100) < 60:
                low = min(scores, key=scores.get)
                intro["verdict"] = (f"Geometry passed (FINAL {ident}). Interaction scored {interaction['scoreV2']}/100. "
                                    f"The lowest mark was {low} at {scores[low]}/100.")
            if left := omitted(jobs.folder/ident):
                intro["verdict"] = (f"A part of the request was not understood and is missing in it: {', '.join(left)}. Write that with fields of the contract, or leave it out for good. "
                                    + intro["verdict"])
        measured = result.get("measured") or describe(keys, result.get("fps", 30), None, None, 0, [], [])
        if measured:
            intro["measured"] = measured
        if "verdict" in intro:
            more = [" ".join(str(row[k]) for k in ("text", "fix") if row.get(k)) for row in (keys.get("interaction") or {}).get("worst", ())[:2]]
            if more:
                intro["advice"] = "Not needed if the lines fit: "+" ".join(more)
            elif not left and not result.get("idleHands") and not keys.get("warnings") and not any(
                    (keys.get("interaction") or {}).get("counts", {}).values()):
                intro["advice"] = "Nothing is left to mend."
    if ident in jobs.ids:
        intro["shortId"] = jobs.short(ident)
    if view:
        import motion_focus
        status = motion_focus.show(status, view, intro)
    return {**intro, **status}
