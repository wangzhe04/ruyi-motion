"""Short agent readback. Workers measure geometry. Status only formats existing evidence."""
import math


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
                yield f"The {part.replace('-', ' ')} {verb} the {target.replace('-', ' ')} for {seconds} s."


def describe(keys, fps, start, end, yaw, feet, endings):
    lines = []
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
    touches = list(contacts(keys, fps))
    lines += touches[:1]+endings+touches[1:]
    words, result = 0, []
    for line in lines:
        count = len(line.split())
        if words+count <= 80:
            result.append(line)
            words += count
    return " ".join(result)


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


def ending(name, position, surfaces, gaps):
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
    return f"The {name} ends{on} at ({xyz}) m."


def objects(stage):
    import numpy as np
    import motion_skin
    from motion_support_path import section, _margin
    parts = [s for s in stage.placed if not s.ghost and s.shape in ("box", "cylinder")]
    sections = {s: section(stage, s) for s in parts} if stage.moving else {}
    thighs = None
    for name, (_, positions) in stage.moving.items():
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
        yield ending(name, positions[-1], list(dict.fromkeys(surfaces)), gaps)


def measure(stage, keys, measured):
    from motion_around import FPS
    front, left = stage.turned[0, 0, :, 2], stage.turned[0, 0, :, 0]
    yaw = math.atan2(front[0], front[2]) if abs(front[1]) <= .8 else math.atan2(-left[2], left[0])
    feet = [e["foot"] for e in measured.events if e["focus"] in ("travel", "level", "turn", "adjust")] if measured else []
    return describe(keys, FPS, stage.root[0], stage.root[-1], math.degrees(yaw), feet, list(objects(stage)))


def answer(status, jobs, view=None):
    ident = status["id"]
    result = status.get("result") or {}
    keys = result.get("keys") or {}
    task = keys.get("task") or {}
    intro = {}
    if status.get("state") == "done" and keys and not keys.get("draft"):
        declared = task.get("declaredPassed")
        passed = (keys.get("passed") is True and task.get("geometryPassed") is not False
                  and not task.get("unmeasured") and (declared is True or declared is None and not task.get("checked"))
                  and keys.get("surfaceChecks", {}).get("passed") is not False
                  and not any(c.get("status") == "failed" for c in status.get("rlink", {}).get("checks", ())))
        if passed:
            intro["verdict"] = f"Passed. Hand in FINAL {ident}"
        measured = result.get("measured") or describe(keys, result.get("fps", 30), None, None, 0, [], [])
        if measured:
            intro["measured"] = measured
        if "verdict" in intro:
            intro["advice"] = "Further edits are optional."
    if ident in jobs.ids:
        intro["shortId"] = jobs.short(ident)
    if view:
        import motion_focus
        status = motion_focus.show(status, view, intro)
    return {**intro, **status}
