"""Finite seat tops, measured independently of the event detector in motion_seat_support.

Distances follow the outward normal of the upward face. A point below a seat
alone says nothing about sitting. Limit automatic review to tagged seats with
pelvis above, close skin on the same face or skin past its opposite face.
No pressure, deformation, centre of mass or continuous-time inference.
"""
from dataclasses import dataclass

import numpy as np

import motion_rules
from motion_seat_support import patch
from motion_surface_trace import BAND


@dataclass
class Trace:
    # A zero thickness denotes a frame without a measurable upward cap.
    thickness: np.ndarray
    first: np.ndarray
    third: np.ndarray
    near: np.ndarray

    @classmethod
    def empty(cls, n):
        return cls(np.zeros(n), np.full(n, np.inf), np.full(n, np.inf), np.zeros(n, bool))


def _face(solid, points, hips, up):
    """Signed normal distances inside the finite top and the depth to the opposite face."""
    axis = solid.turned if solid.shape == "box" else ((solid.b-solid.a)/np.linalg.norm(solid.b-solid.a))[:, None]
    vertical = up @ axis
    index = np.argmax(abs(vertical), axis=1)
    alignment = vertical[np.arange(len(index)), index]
    normal = np.sign(alignment[:, None])*axis.T[index]
    delta = points-solid.middle
    if solid.shape == "box":
        half = solid.half[index]
        # Ignore the extent along the normal when testing the footprint.
        across = np.arange(3) != index[:, None]
        inside = ((abs(delta @ axis) <= solid.half+1e-9) | ~across[:, None]).all(axis=2)
    else:
        half = np.full(len(index), np.linalg.norm(solid.b-solid.a)*.5)
        radial = delta-(delta @ axis)*axis.T
        inside = (radial*radial).sum(axis=2) <= (solid.radius+1e-9)**2
    depth = np.where(abs(alignment) > .71, 2*half, 0.)
    above = ((hips-solid.middle)*normal).sum(axis=1) > half
    height = np.einsum("ijk,ik->ij", delta, normal)-half[:, None]
    return np.where(inside & above[:, None] & (depth > 0.)[:, None], height, np.inf), depth, normal


def _samples(stage, solid, at, way):
    size = stage.size
    world = patch().points_at(stage.turned[at], stage.xyz[at]/size)*size
    h = stage.joint("Hips")[at]
    lower = world[:, :, 1] < h[:, 1, None]-.06*size
    p, up = world, np.broadcast_to([0., 1., 0.], h.shape)
    if way is not None:
        turn, shift = way[0][at], way[1][at]
        p = (world-shift[:, None]) @ turn
        h = np.einsum("ni,nij->nj", h-shift, turn)
        up = turn[:, 1]
    gap, depth, normal = _face(solid, p, h, up)
    gap[~lower] = np.inf
    if way is not None:
        normal = np.einsum("nij,nj->ni", turn, normal)
    return gap.round(9), depth.round(9), world, normal


def locate(stage, solid, frame):
    """The deepest eligible vertex and its normal projection onto the top, both in scene metres."""
    gap, _, world, normal = _samples(stage, solid, np.array([frame]), stage.placed.way(solid, stage.n))
    k = int(np.argmin(gap[0]))
    if np.isfinite(gap[0, k]):
        return world[0, k], world[0, k]-gap[0, k]*normal[0]
    return None


def _trace(stage, solid, active):
    size = stage.size
    way = stage.placed.way(solid, stage.n)
    data = Trace.empty(stage.n)
    indices = np.flatnonzero(active)
    for first in range(0, len(indices), 64):
        at = indices[first:first+64]
        gap, thickness, _, _ = _samples(stage, solid, at, way)
        data.thickness[at] = thickness
        bottom = np.partition(gap, 2, axis=1)[:, :3]
        data.first[at], data.third[at] = bottom.min(axis=1), bottom[:, 2]
        # Same proximity band as the event detector. It is not an acceptance test.
        data.near[at] = ((gap >= -.020*size-solid.soft) & (gap <= .018*size)).sum(axis=1) >= 3
    return data


def _outcomes(solid, data):
    through = (data.first+data.thickness).round(9) < 0.
    deep = through | ((data.first+solid.soft+BAND).round(9) < 0.)
    return through, deep, ~deep & (data.third <= BAND)


def _peak(solid, data, mask):
    """Choose the greatest excess. A thin board can end well inside its soft allowance."""
    limit = np.minimum(data.thickness, solid.soft+BAND)
    excess = -data.first-limit
    f = int(np.argmax(np.where(mask, excess, -np.inf)))
    return dict(frame=f, signedMetres=round(float(data.first[f]), 6),
                thicknessMetres=round(float(data.thickness[f]), 6), softMetres=solid.soft,
                excessMetres=round(float(excess[f]), 6))


def _check(row, solid, data, masks):
    through, deep, clean = masks
    a, b = row["startFrame"], row["endFrame"]
    span = slice(a, b)
    known = data.thickness[span] > 0.
    absent = known & ~deep[span] & ~clean[span]
    test = dict(row, toleranceMetres=BAND, measuredFrames=int(known.sum()),
                withinFrames=int(clean[span].sum()), deepFrames=int(deep[span].sum()),
                throughFrames=int(through[span].sum()), missedFrames=int(absent.sum()))
    if deep[span].any():
        window = np.zeros(len(deep), bool)
        window[span] = deep[span]
        peak = _peak(solid, data, window)
        return dict(test, passed=False, frame=peak["frame"], peak=peak,
                    why="Pelvic skin extends below the seat." if test["throughFrames"] else "Pelvic skin exceeds the soft allowance and tolerance.",
                    fix="Adjust pelvis keys near this frame. Recheck planted feet, hands, touchdown and the full seat window.")
    if absent.any():
        f = a+int(np.argmax(absent))
        if np.isfinite(data.third[f]):
            test["thirdMetres"] = round(float(data.third[f]), 6)
        return dict(test, passed=False, frame=f, why="Fewer than three pelvic skin points meet the top.",
                    fix="Check the finite seat footprint and lower the pelvis only if it is above the seat.")
    if not known.all():
        return dict(test, passed=None, frame=a+int(np.argmin(known)), why="No upward box face or cylinder cap in part of the window.")
    return dict(test, passed=True)


def _review(solid, data, masks):
    through, deep, _ = masks
    # Passing all the way through a thin board can leave the contact band
    # empty. The footprint and hips checks have already been applied.
    risk = (deep & data.near) | through if motion_rules.rule() >= 42 else deep & data.near
    if not risk.any():
        return None
    peak = _peak(solid, data, risk)
    f = peak["frame"]
    # Give the contiguous event containing the peak, even for a second sit.
    start = f
    while start and risk[start-1]:
        start -= 1
    end = f+1
    while end < len(risk) and risk[end]:
        end += 1
    return dict(kind="seatDepth", solid=solid.name, startFrame=start, endFrame=end,
                throughFrames=int(through[start:end].sum()), **peak)


def inspect_seats(stage, rows, *, scan=False):
    """One trace per requested seat, retaining duplicates in author order."""
    import motion_skin
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["solid"], []).append(i)
    by_name = {}
    for solid in stage.placed:
        if solid.name:
            by_name.setdefault(solid.name, []).append(solid)
            if scan and solid.kind == "seat" and not solid.ghost:
                groups.setdefault(solid.name, [])
    tests, review = [None]*len(rows), []
    skin = motion_skin.can(stage.sk, stage.tracks) if groups else False
    for name, wanted in groups.items():
        parts = by_name.get(name, [])
        solid = parts[0] if len(parts) == 1 else None
        why = None
        if solid is None or solid.ghost:
            why = "Name a single non-ghost seat solid."
        elif solid.shape not in ("box", "cylinder"):
            why = "Use a box top or an upright cylinder cap."
        elif solid.carrier and solid.carrier not in stage.moving:
            why = "Seat motion unavailable."
        elif not skin:
            why = "Pelvic skin unavailable."
        if why:
            for i in wanted:
                tests[i] = dict(rows[i], passed=None, measuredFrames=0, why=why)
            continue
        active = np.zeros(stage.n, bool)
        auto = scan and solid.kind == "seat"
        if auto:
            local = stage.placed.local(solid, stage.joint("Hips")[:, None])
            active = solid.distance(local[:, 0]) <= .37*stage.size
        for i in wanted:
            active[rows[i]["startFrame"]:rows[i]["endFrame"]] = True
        if not active.any():
            continue
        data = _trace(stage, solid, active)
        masks = _outcomes(solid, data)
        for i in wanted:
            tests[i] = _check(rows[i], solid, data, masks)
        if auto and (risk := _review(solid, data, masks)):
            review.append(risk)
    review.sort(key=lambda r: (-r["throughFrames"], -r["excessMetres"], r["frame"]))
    return tests, review[:3]
