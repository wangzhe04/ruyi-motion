"""Static pickup geometry for motion_plan. No IK or dependency on a graphics or physics runtime."""
import math


def _vector(v):
    return (isinstance(v, (tuple, list)) and len(v) == 3 and
            all(type(x) in (float, int) and -10000 <= x <= 10000 for x in v))


def _axis(row):
    a, b, r = row.get("from"), row.get("to"), row.get("radius")
    if (row.get("shape") not in ("capsule", "cylinder") or not _vector(a) or not _vector(b)
            or type(r) not in (float, int) or not 0 < r <= 100):
        return None
    length = math.dist(a, b)
    if length < 1.e-6:
        return None
    return [(x+y)*.5 for x, y in zip(a, b)], [(y-x)/length for x, y in zip(a, b)], length, r


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _along(point, mid, axis):
    return _dot([x-y for x, y in zip(point, mid)], axis)


def _rounded(v):
    return [round(x, 6) for x in v]


def _hint(obj, hold, bar, parts, poses):
    shape = _axis(bar)
    if not shape:
        return None
    mid, axis, length, radius = shape
    frame = hold["startFrame"]
    hand = hold["joint"].split("-")[0]+"Hand"
    result = dict(object=obj["name"], frame=frame, joint=hold["joint"], solid=bar["name"],
                  center=_rounded(mid), axis=_rounded(axis), diameterMetres=round(2*radius, 6),
                  axisLengthMetres=round(length, 6))
    row = next((p.get(hand) for p in poses if p.get("frame") == frame), None)
    point = row.get("position") if isinstance(row, dict) and row.get("space", "world") == "world" else row
    if _vector(point):
        along = _along(point, mid, axis)
        if abs(along) <= .5*length:
            dist = math.dist(point, [x+y*along for x, y in zip(mid, axis)])
            result["palmAxisDistanceMetres"] = round(dist, 6)
            if dist < radius:
                result["warning"] = f"Frame {frame} places the {hand} target inside {bar['name']}. Leave room for palm thickness."
    # Measure the smallest radial gap only for an overlapping parallel round body.
    nearest = None
    for other in parts:
        body = _axis(other)
        if not body or other.get("kind") == "handle":
            continue
        c, d, h, r = body
        if abs(_dot(axis, d)) < 1.-1.e-10 or abs(_along(c, mid, axis)) >= (length+h)*.5:
            continue
        axial = _along(c, mid, axis)
        outward = [x+axial*z-y for x, y, z in zip(mid, c, axis)]
        span = math.hypot(*outward)
        gap = span-radius-r
        if span > 1.e-6 and (nearest is None or gap < nearest[0]):
            nearest = gap, other["name"], [x/span for x in outward]
    if nearest is not None:
        gap, name, outward = nearest
        result.update(adjacent=name, radialGapMetres=round(gap, 6), awayFromBody=_rounded(outward))
    result["touch"] = dict(joint=hold["joint"], object=obj["name"], onSolid=bar["name"], startFrame=frame,
                           endFrame=hold["endFrame"], evidence="opposed120")
    return result


def advice(args, poses):
    """Only the first unsnapped pickup of a stationary object is known without solving."""
    objects, shapes = args.get("objects"), args.get("obstacles")
    if not (isinstance(objects, list) and isinstance(shapes, list) and objects and shapes):
        return {}
    rows = []
    def named(x):
        return isinstance(x, dict) and isinstance(x.get("name"), str) and 0 < len(x["name"].strip()) <= 40
    for obj in objects:
        if not named(obj) or obj.keys() & {"keys", "flights", "drive", "mechanism"}:
            continue
        holds = obj.get("held")
        if not isinstance(holds, list) or not holds or not isinstance(holds[0], dict):
            continue
        h = holds[0]
        if (h.get("snap") or h.get("joint") not in ("right-hand", "left-hand")
                or any(type(h.get(k)) is not int for k in ("startFrame", "endFrame"))
                or not 0 <= h["startFrame"] < h["endFrame"] <= 1500):
            continue
        parts = [s for s in shapes if named(s) and s.get("object") == obj["name"] and not s.get("ghost")]
        for part in parts:
            if part.get("kind") == "handle" and (tip := _hint(obj, h, part, parts, poses)):
                rows.append(tip)
                if len(rows) == 4:
                    break
        if len(rows) == 4:
            break
    return dict(gripAdvice=rows, gripNote="Initial geometry only, in world metres. Other parts can block the radial gap. "
                "For opposing fingers, copy touch into taskChecks.touches and check the exported skin. See grip-lift.") if rows else {}
