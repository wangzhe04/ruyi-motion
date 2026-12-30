"""Conservative drawing notes for disconnected seat surfaces. No inferred loads or changes to collision tests."""
from math import cos, radians, sin


def _bounds(row):
    """Enclose all points. An intersection of the bounds does not establish support."""
    shape = row.get("shape", "box")
    if shape == "box":
        a, b = row["boxMin"], row["boxMax"]
        if "turn" not in row:
            return a, b
        pitch, yaw, roll = map(radians, row["turn"])
        cp, sp, cy, sy, cr, sr = cos(pitch), sin(pitch), cos(yaw), sin(yaw), cos(roll), sin(roll)
        # YXZ with negative roll, as in motion_solids.turned. Standard library for motion_plan.
        rot = ((cy*cr-sy*sp*sr, cy*sr+sy*sp*cr, sy*cp),
               (-cp*sr, cp*cr, -sp),
               (-sy*cr-cy*sp*sr, -sy*sr+cy*sp*cr, cy*cp))
        mid = [(x+y)/2 for x, y in zip(a, b)]
        radius = [sum(abs(c*(y-x))/2 for c, x, y in zip(axis, a, b)) for axis in rot]
        return [x-r for x, r in zip(mid, radius)], [x+r for x, r in zip(mid, radius)]
    if shape == "convex":
        return list(map(min, zip(*row["points"]))), list(map(max, zip(*row["points"])))
    if shape in ("cylinder", "capsule"):
        a, b, r = row["from"], row["to"], row["radius"]
        return [min(x, y)-r for x, y in zip(a, b)], [max(x, y)+r for x, y in zip(a, b)]
    if shape == "ring":
        r = row["radius"]+row["thickness"]
        return [x-r for x in row["center"]], [x+r for x in row["center"]]
    raise ValueError("Unknown shape")


def _apart(first, second, tolerance):
    a, b = first
    c, d = second
    return any(x > v+tolerance or u > y+tolerance for x, y, u, v in zip(a, b, c, d))


def furnished(kit, others):
    """An existing base or post may already carry this chair. Leave such drawings alone."""
    try:
        seat = kit.solid(next(row for row in kit.solids if row["name"] == "seat"))
        a, b = _bounds(seat)
        a, b = list(a), list(b)
        a[1] = kit.at[1]+.001
        return any(not row.get("ghost") and not _apart((a, b), _bounds(row), 0.) for row in others)
    except (ValueError, TypeError, AttributeError, IndexError, KeyError, OverflowError, StopIteration):
        return True


def advice(args):
    """Only a seat explicitly used for sitting, with no implicit kit, carrier or vehicle."""
    rows = args.get("obstacles")
    if (not isinstance(rows, list) or len(rows) > 256 or args.get("kits") or args.get("rides")
            or args.get("base") or args.get("partners")):
        return []
    try:
        visible = [r for r in rows if not r.get("ghost")]
        if any(r.get("object") or r.get("kind") in ("wheel", "glass") for r in visible):
            return []
        bounds = [_bounds(r) for r in visible]
        if any(len(v) != 3 or any(type(x) not in (int, float) or not -1.e5 < x < 1.e5 for x in v)
               for pair in bounds for v in pair):
            return []
        seats = {r["name"]: i for i, r in enumerate(visible) if r.get("kind") == "seat"}
        if not seats:
            return []
        ground, tol = args.get("groundMetres", 0.), .012*args.get("characterScale", 1.)
        todo = [i for i, (a, b) in enumerate(bounds) if a[1] <= ground+tol and b[1] >= ground-tol]
        free = set(range(len(visible)))-set(todo)
        while todo and free:
            here = bounds[todo.pop()]
            near = {i for i in free if not _apart(here, bounds[i], tol)}
            free -= near
            todo.extend(near)
        tips = {}
        for p in args.get("poses", ()):
            for support in p.get("support", ()):
                part, _, name = support.partition("@")
                if part == "pelvis" and seats.get(name) in free and name not in tips:
                    tips[name] = dict(seat=name, frame=p["frame"], toleranceMetres=round(tol, 6),
                                      note="No visible connection to ground in the supplied shapes. For a freestanding seat, "
                                           "include its legs or base. Skip this for a suspended seat or collision proxy.")
        return list(tips.values())[:4]
    except (ValueError, TypeError, AttributeError, IndexError, KeyError, OverflowError):
        # Planning accepts incomplete blocks. The full validation belongs to keyframe.
        return []
