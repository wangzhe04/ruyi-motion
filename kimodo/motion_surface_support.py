"""Optional ground support geometry for declared windows, from rule 20. No force or balance verdict."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from motion_grasp import _points
from motion_surface_check import KNEE
from motion_surface_trace import BAND
from motion_timeline import FPS

FEET = ("left-foot", "right-foot")
METHOD = ("Each frame starts with both feet and adds declared knees and hands. Include skin vertices within ±5 mm "
          "of ground only if the part minimum is in that band. Excursion follows the joint or palm centre in XZ "
          "from its first eligible frame. Margin is the least inward distance to the lines of the convex hull. "
          "Project the body centre of mass vertically and, separately, shift by -height × horizontal acceleration / "
          "(gravity + vertical acceleration), a nine-frame quadratic estimate. Skip incomplete data, degenerate hulls "
          "and estimates below half gravity. Ignores angular momentum, loads, friction and other supports. No force or stability test.")


def _windows(rows):
    """Constant sets of explicit declarations. Unions of overlapping or adjacent claims do not inflate the counts."""
    edges = sorted({row[k] for row in rows for k in ("startFrame", "endFrame")})
    groups = []
    for a, b in zip(edges, edges[1:]):
        parts = {r["part"] for r in rows if r["startFrame"] <= a < r["endFrame"]}
        if parts:
            if groups and groups[-1][1:] == [a, parts]:
                groups[-1][1] = b
            else:
                groups.append([a, b, parts])
    return groups


def _projection(com, ground):
    """Centred quadratic fit. Subtract the middle sample before differentiating for translation invariance."""
    t = np.arange(-4, 5)
    basis = t**2-(t**2).mean()
    weights = 2.*FPS**2*basis/(basis @ basis)
    shifted = np.full((len(com), 2), np.nan)
    if len(com) >= len(t):
        middle = com[4:-4]
        acc = sum(w*(com[4+k:4+k+len(middle)]-middle) for k, w in zip(t, weights))
        total = 9.81+acc[:, 1]
        ok = (total >= 9.81/2) & (middle[:, 1] > ground)
        shifted[4:-4][ok] = middle[ok, ::2]-(middle[ok, 1:2]-ground)*acc[ok, ::2]/total[ok, None]
    return np.stack((com[:, ::2], shifted), axis=1)


def _samples(stage, part, frames):
    side, limb = part.split("-")
    knee = limb == "knee"
    points = _points(stage, side+"-leg" if knee else part, frames)
    centre = (stage.palms[side][0] if limb == "hand" else stage.joint(side.capitalize()+("Shin" if knee else "Foot")))[frames]
    gap = (points[:, :, 1]-stage.ground).round(12)
    valid = np.isfinite(centre).all(axis=1) & np.isfinite(points).all(axis=(1, 2))
    if knee:
        near = np.linalg.norm(points-centre[:, None], axis=2) < KNEE*stage.size
        valid &= np.any(near, axis=1)
        gap[~near] = np.inf
    active = valid & (np.abs(gap.min(axis=1)) <= BAND)
    within = (np.abs(gap) <= BAND) & active[:, None]
    return valid, active, centre[:, ::2], [p[mask, ::2] for p, mask in zip(points, within)]


def _margin(points, projections):
    points = np.concatenate(points)
    if len(points) < 3:
        return np.nan
    try:
        lines = ConvexHull(points).equations
    except QhullError:
        return np.nan
    return -(projections @ lines[:, :2].T+lines[:, 2]).max(axis=1)


def _stats(values, start):
    values = values.round(8)
    known = np.isfinite(values)
    result = dict(measuredFrames=int(known.sum()), unmeasuredFrames=int((~known).sum()))
    if known.any():
        k = int(np.nanargmin(values))
        result.update(insideFrames=int((known & (values >= 0.)).sum()), minimumMarginMetres=float(values[k]), worstFrame=start+k)
    return result


def _window(stage, projections, a, b, declared):
    layers = {"feet": FEET}
    for name, suffix in (("feetWithKnees", "-knee"), ("withHands", "-hand")):
        extra = tuple(sorted(p for p in declared if p.endswith(suffix)))
        if extra:
            layers[name] = next(reversed(layers.values()))+extra
    parts = next(reversed(layers.values()))
    valid = {p: np.zeros(b-a, bool) for p in parts}
    active = {p: np.zeros(b-a, bool) for p in parts}
    centres = {p: np.empty((b-a, 2)) for p in parts}
    margins = {name: np.full((b-a, 2), np.nan) for name in layers}
    for f in range(a, b, 48):
        end = min(b, f+48)
        rows, out = slice(f, end), slice(f-a, end-a)
        points = {}
        for part in parts:
            valid[part][out], active[part][out], centres[part][out], points[part] = _samples(stage, part, rows)
        for i in range(f, end):
            for name, group in layers.items():
                if all(valid[p][i-a] for p in group):
                    margins[name][i-a] = _margin([points[p][i-f] for p in group], projections[i])
    details = []
    for part in parts:
        item = dict(part=part, declared=part in declared, measuredFrames=int(valid[part].sum()), eligibleFrames=int(active[part].sum()))
        path = centres[part][active[part]]
        if len(path):
            item["excursionMetres"] = round(float(np.linalg.norm(path-path[0], axis=1).max()), 8)
        details.append(item)
    return dict(startFrame=a, endFrame=b, parts=details,
                **{name: dict(vertical=_stats(v[:, 0], a), dynamicEstimate=_stats(v[:, 1], a)) for name, v in margins.items()})


def describe(stage, checks, every):
    import motion_craft
    import motion_skin
    if (stage.local is None or not motion_skin.can(stage.sk, stage.tracks)
            or stage.names != motion_skin.body()["names"] or getattr(stage, "fps", FPS) != FPS
            or not np.isfinite(stage.size) or stage.size <= 0.):
        return dict(unmeasured=f"Support needs complete reference human tracks at {FPS} fps and a positive scale.")
    tracks = dict(stage.tracks, posed_joints=stage.xyz/stage.size, root_positions=stage.root/stage.size)
    craft = motion_craft.prepare(tracks, stage.sk, FPS, ground=stage.ground/stage.size)
    if craft is None:
        return dict(unmeasured="No body centre of mass available.")
    projections = _projection(craft.com*stage.size, stage.ground)
    groups = _windows(checks)
    windows = [_window(stage, projections, *row) for row in (groups if every else groups[:8])]
    return dict(method=METHOD, referenceMetres=BAND, windows=windows, omitted=len(groups)-len(windows))
