"""Planar support from several level surfaces touching the same rigid part.

Use the actual bottom/top intersections, not the outlines of the furniture.
This is purely a geometric centre check. A load may be nonuniform, moving,
externally constrained or also touching a hand. No forces are reconstructed.
"""
import numpy as np

from motion_support_path import EPS

# Coplanarity is independent of a caller's (possibly much wider) gap tolerance.
SAME_HEIGHT = .0005
CORNERS = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


def _clip(points, normal, limit):
    """Clip a convex XZ polygon by one closed half-plane."""
    distance = points @ normal-limit
    keep = distance <= 1.e-12
    if keep.all() or not keep.any():
        return points[keep]
    clipped = []
    for i, present in enumerate(keep):
        if present != keep[i-1]:
            u = distance[i-1]/(distance[i-1]-distance[i])
            clipped.append((1.-u)*points[i-1]+u*points[i])
        if present:
            clipped.append(points[i])
    return np.array(clipped)


def polygon(part, tops, f):
    """Coordinates relative to the object's geometric centre so translations cancel."""
    from scipy.spatial import ConvexHull, QhullError
    origin = part.centre[f]
    foot = (CORNERS*part.half[f]) @ part.axes[f]
    patches = []
    for surface in tops:
        area = foot
        offset = surface.centre[f]-origin
        for axis, size in zip(surface.axes[f], surface.half[f]):
            area = _clip(area, axis, axis @ offset+size)
            area = _clip(area, -axis, -axis @ offset+size)
            if len(area) < 3:
                return None
        patches.append(area)
    vertices = np.vstack(patches)
    try:
        hull = ConvexHull(vertices)
    except QhullError:
        return None
    if hull.volume <= 1.e-12:
        return None
    outline = vertices[hull.vertices]
    inside = hull.equations[:, 2].max() <= 1.e-12
    edges = np.roll(outline, -1, axis=0)-outline
    t = np.clip(-(outline*edges).sum(1)/np.maximum((edges**2).sum(1), 1.e-24), 0., 1.)
    nearest = outline+edges*t[:, None]
    distance = np.linalg.norm(nearest, axis=1)
    k = int(distance.argmin())
    return dict(foot=foot, patches=patches, hull=outline, margin=(1. if inside else -1.)*float(distance[k]), toRim=nearest[k])


def _pieces(study, name, surfaces):
    carriers = [part for part in study.parts if part.carrier == name]
    if len(carriers) != 1 or name not in study.stage.moving:
        return None
    parts = carriers.copy()
    for target in surfaces:
        matching = [s for s in study.parts if s.name == target]
        if len(matching) != 1 or matching[0].carrier == name:
            return None
        parts.extend(matching)
    if any(p.shape != "box" or p.carrier and p.carrier not in study.stage.moving for p in parts):
        return None
    return [study._section(p) for p in parts]


def _read(parts, start, end, tolerance):
    item, *tops = parts
    mask = np.logical_and.reduce([s.level[start:end] for s in parts])
    y = np.stack([s.top[start:end] for s in tops], axis=1)
    mask &= np.ptp(y, axis=1) <= SAME_HEIGHT+EPS
    mask &= np.max(abs(item.bottom[start:end, None]-y), axis=1) <= tolerance+EPS
    # A static hold usually has just one distinct relative geometry.
    last = value = None
    for i in np.flatnonzero(mask):
        f = int(i)+start
        key = tuple((s.axes[f].tobytes(), s.half[f].tobytes(), (s.centre[f]-item.centre[f]).tobytes()) for s in parts)
        if last != key:
            value, last = polygon(item, tops, f), key
        if value is not None:
            yield f, value


def describe(study, name, surfaces, start, end, tolerance):
    summary = dict(object=name, surfaces=list(surfaces), startFrame=start, endFrame=end,
                   measuredFrames=0, insideFrames=0)
    parts = _pieces(study, name, surfaces)
    if not parts:
        return dict(summary, firstUnknown=start, unmeasured="Use one box and distinct level box tops with real collision parts.")
    worst = None
    next_frame = start
    for f, sample in _read(parts, start, end, tolerance):
        if f > next_frame:
            summary.setdefault("firstUnknown", next_frame)
        next_frame = f+1
        summary["measuredFrames"] += 1
        if sample["margin"] >= -EPS:
            summary["insideFrames"] += 1
        elif "firstOutside" not in summary:
            summary["firstOutside"] = f
        if worst is None or sample["margin"] < worst["margin"]:
            worst = sample
            summary["frame"] = f
    if worst is not None:
        summary.update(minMarginMetres=round(worst["margin"], 7))
        if worst["margin"] < -EPS:
            summary["toRimXZMetres"] = worst["toRim"].round(7).tolist()
    if summary["measuredFrames"] < end-start:
        summary.setdefault("firstUnknown", next_frame)
        summary["unmeasured"] = "Some contact patches are absent, tilted or more than 0.5 mm apart in height."
    return summary


def combined(study, row):
    """Every named top must overlap. A gap in one link cannot pass by spanning the others."""
    name = row["object"]
    names = [row["surface"], *row["togetherWith"]]
    checks = [study.check({k:v for k, v in dict(row, surface=s).items() if k not in ("togetherWith", "containment")}, shared=True)
              for s in names]
    span = row["startFrame"], row["endFrame"]
    tol = checks[0]["toleranceMetres"]
    area = describe(study, name, names, *span, tol)
    result = dict(row, links=[x for test in checks for x in test["links"]], sharedProjection=area, toleranceMetres=tol)
    if "firstOutside" in area:
        checks.append(dict(passed=False, frame=area["firstOutside"], why="centerOutside",
                           fix="Move the geometric center inside the combined contact hull or check additional support."))
    if "unmeasured" in area:
        checks.append(dict(passed=None, frame=area["firstUnknown"], why="areaUnknown", fix=area["unmeasured"]))
    for status in (False, None):
        bad = [c for c in checks if c["passed"] is status]
        if bad:
            first = min(bad, key=lambda x: x["frame"])
            return dict(result, passed=status, **{k:first[k] for k in ("why", "fix", "frame")})
    return dict(result, passed=True)


def observations(study, results):
    """Summarize simultaneous declared overlaps without changing either goal."""
    groups = {}
    for row in results:
        if (row["passed"] is True and row["surface"] != "ground" and
                not any(k in row for k in ("via", "containment", "togetherWith"))):
            key = (row["object"], row["startFrame"], row["endFrame"], row["toleranceMetres"])
            groups.setdefault(key, {})[row["surface"]] = None
    return [describe(study, name, group, a, b, tol) for (name, a, b, tol), group in groups.items() if 2 <= len(group) <= 4]
