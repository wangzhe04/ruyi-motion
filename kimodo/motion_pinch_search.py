"""Bounded skin previews for a thumb opposed to a finger on a held box.

These ranks do not modify the solve or certify a grip. A full take must pass
the native contact, geometry and task checks before an edit can be offered.
"""

from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np

import motion_grasp as grasp
import motion_grasp_contact as contact
import motion_grasp_fit as fit
import motion_keys_solve as solver
import motion_skin


def _skin(ctx, shapes):
    """Pose only the finger joints at the pickup, FK and skin them together."""
    stage, frame = ctx.scene, ctx.a
    n = len(shapes)
    r = np.repeat(stage.local[frame : frame + 1], n, axis=0)
    r[:, ctx.ids] = [solver.finger_joints(ctx.side, q) for q in shapes]
    raw = dict(local_rot_mats=r, root_positions=np.repeat(stage.root[frame : frame + 1], n, axis=0) / stage.size)
    data = solver.replay(raw, stage.sk)
    posed = SimpleNamespace(turned=data["global_rot_mats"], xyz=data["posed_joints"] * stage.size, size=stage.size)
    points = grasp._points(posed, ctx.hand, slice(None))
    return (points - ctx.shift) @ ctx.turn, posed.turned


def _metrics(ctx, points, rotated):
    """Use native patch aggregation including occlusion by neighbouring parts."""
    n = len(points)
    gap = np.full(points.shape[:2], np.inf)
    owner = np.zeros_like(gap, dtype=np.int32)
    for i, part in enumerate(ctx.parts):
        d = grasp._distances(points, part)
        owner[d < gap] = i
        np.minimum(gap, d, out=gap)
    turn = np.broadcast_to(ctx.turn, (n, 3, 3))
    info = contact.collect(
        SimpleNamespace(turned=rotated),
        ctx.hand,
        slice(None),
        ctx.parts,
        turn,
        points,
        gap,
        owner,
        np.ones(n, bool),
        on=ctx.box.name,
    )
    global_points = points @ ctx.turn.T + ctx.shift
    external = global_points[:, :, 1].min(axis=1) - ctx.scene.ground
    for piece in ctx.outside:
        way = ctx.scene.placed.way(piece, ctx.scene.n)
        x = (global_points - way[1][ctx.a]) @ way[0][ctx.a] if way else global_points
        external = np.minimum(external, grasp._distances(x, piece).min(axis=1))
    ctx.stats["previews"] += n
    distances = np.column_stack([gap[:, ids].min(axis=1) * 1000.0 for ids in fit._groups(ctx.hand)])
    return np.column_stack((gap.min(axis=1) * 1000.0, external * 1000.0, info[:, 3], distances))


def _loss(values):
    low, external, pairs = values[:, :3].T
    return (
        30.0 * np.maximum(0.6 - low, 0.0)
        + 35.0 * np.maximum(0.8 - external, 0.0)
        + 2.0 * np.maximum(low - 1.4, 0.0)
        - 10.0 * (pairs > 0)
        - 0.8 * pairs
    )


def _variants(shape, name, amount):
    """Perturb a single penetrating digit in anatomically correlated directions."""
    curl = np.broadcast_to(shape[name], (3,))
    yield shape
    directions = np.vstack([np.eye(3), [1.0, 1.0, 1.0], [0.5, 0.85, 0.25], [0.2, 0.7, 1.0]])
    for direction in directions:
        for sign in (-1.0, 1.0):
            for factor in (1.0, 0.5, 0.25):
                value = np.clip(curl + sign * direction * factor * amount, -0.3, 1.0)
                yield dict(shape, **{name: np.round(value, 4).tolist()})


def _local(ctx):
    """Preserve an existing wrap and every finger clear of the skin target."""
    shape = ctx.shape
    if not isinstance(shape, dict):
        return
    accepted = None
    for amount in (0.15, 0.045, 0.018):
        values = _metrics(ctx, *_skin(ctx, [shape]))[0]
        for k in np.argsort(values[3:8]):
            name = fit.FINGERS[k]
            if values[3 + k] > 0.6 or name not in shape:
                continue
            options = list(_variants(shape, name, amount))
            rows = _metrics(ctx, *_skin(ctx, options))
            bends = np.array([np.broadcast_to(q[name], (3,)) for q in options])
            loss = _loss(rows) + 6.0 * np.linalg.norm(bends - ctx.shape[name], axis=1)
            best = int(loss.argmin())
            shape, values = options[best], rows[best]
        if shape != ctx.shape and values[2] >= 1 and values[0] >= 0.15 and values[1] >= 0.0:
            if accepted is None or values[0] > accepted[0]:
                accepted = values[0], shape
            if values[0] >= 0.55:
                break
    if accepted:
        yield accepted[1], None, None


def _spans():
    """Wide precision-grip seeds. A hyperextended pinky opposes the thumb
    at one end. The other fingers bend in a decreasing arc along the object."""
    for spread in (0.20, 0.225, 0.25, 0.275, 0.30):
        for thumb in ([-0.02, 0.08, 0.50], [0.0, 0.24, 0.10], [0.04, 0.16, 0.30]):
            yield dict(
                shape="open",
                spread=spread,
                thumb=thumb,
                index=[1.0, 0.0, 0.0],
                middle=[0.75, 0.0, 0.0],
                ring=[0.6, 0.0, 0.0],
                pinky=[-0.1, 0.0, 0.2],
            )


def _offsets(ctx, points, turned):
    """Screen a two-axis grip plane. A patch needs three facing distal
    vertices within the band. Reject vertices too far to meet at any offset."""
    box = ctx.box
    half = box.half * 1000.0
    skin = (points - box.middle) @ box.turned * 1000.0
    normals = contact._unit(motion_skin._every(ctx.hand).normals_at(turned[None]))[0] @ ctx.turn @ box.turned
    regions = contact._regions(ctx.hand)
    frame = ctx.a
    palm = ((ctx.scene.palms[ctx.side][0][frame] - ctx.shift) @ ctx.turn - box.middle) @ box.turned
    approach = int(abs(palm / box.half).argmax())
    span = abs(skin[regions == 1].mean(axis=0) - skin[regions == 5].mean(axis=0))
    span[approach] = 0.0
    side = int(span.argmax())
    if side == approach:
        return
    # Reserve a little reach for the original IK residual and angle limits.
    limit = min(18.5, 18.5 * ctx.scene.size)
    step = limit / 18.5
    grid = np.arange(-18, 19) * step
    rows = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
    rows = rows[np.linalg.norm(rows, axis=1) <= limit]
    delta = rows @ np.eye(3)[[approach, side]]
    ctx.stats["translations"] += len(delta)
    # For this posture only the tip opposite the thumb is screened. The
    # approved evidence below can come from any correctly exposed finger.
    for digit in (1, 5):
        mask = (regions == digit) & (np.max(np.abs(skin) - half, axis=1) < limit + 5.0)
        if np.count_nonzero(mask) < 3:
            return
        d = skin[mask]
        n = normals[mask]
        active = []
        for i in range(0, len(delta), 96):
            batch = delta[i : i + 96]
            x = d[None] + batch[:, None]
            ray = x - np.clip(x, -half, half)
            r2 = (ray * ray).sum(axis=2)
            possible = ((ray * n).sum(axis=2) < -0.3 * np.sqrt(r2)) & (r2 <= 25.0)
            active.extend(batch[(possible.sum(axis=1) >= 3) & (r2.min(axis=1) > 0.09)])
        if not active:
            return
        delta = np.array(active)
    ctx.stats["patchCandidates"] += len(delta)
    # Limit costly FK, skin and nearest-surface work on unusually broad parts.
    if len(delta) > 96:
        delta = delta[np.linspace(0, len(delta) - 1, 96, dtype=int)]
    # Only an exposed, nonpenetrating pair on the same real box can advance.
    finalists = []
    for i in range(0, len(delta), 16):
        moves = (delta[i : i + 16] @ box.turned.T) * 0.001
        trial = points[None] + moves[:, None]
        values = _metrics(ctx, trial, np.broadcast_to(turned, (len(trial), *turned.shape)))
        ok = (values[:, 2] > 0) & (values[:, 0] >= 0.35) & (values[:, 1] >= 0.25)
        for j in np.flatnonzero(ok):
            finalists.append((abs(values[j, 0] - 1.3), delta[i + j]))
            yield moves[j], values[j]
    # The active rim is narrow near corners. Refine around a successful
    # coarse contact rather than increasing the resolution of the whole grid.
    if finalists:
        _, centre = min(finalists, key=lambda r: r[0])
        around = np.array(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))).reshape(2, -1).T
        refined = centre + step * 0.25 * around[around.any(axis=1)] @ np.eye(3)[[approach, side]]
        refined = refined[np.linalg.norm(refined, axis=1) <= limit]
        moves = (refined @ box.turned.T) * 0.001
        values = _metrics(ctx, points[None] + moves[:, None], np.broadcast_to(turned, (len(moves), *turned.shape)))
        ok = (values[:, 2] > 0) & (values[:, 0] >= 0.35) & (values[:, 1] >= 0.25)
        for j in np.flatnonzero(ok):
            yield moves[j], values[j]


def _wide(ctx):
    """Place a wide span over a visible box. Initial and final contact are
    assessed separately, including the hand pose immediately before closure."""
    shapes = list(_spans())
    points, turns = _skin(ctx, shapes)
    ranked = []
    for shape, x, r in zip(shapes, points, turns):
        for delta, values in _offsets(ctx, x, r):
            distance = 1000.0 * np.linalg.norm(delta)
            low, external, pairs, thumb = values[:4]
            loss = 0.04 * distance + 0.7 * abs(low - 1.3) + 0.35 * abs(thumb - 1.5) + 0.7 * max(0.8 - external, 0.0) - 0.15 * pairs
            ranked.append((loss, shape, delta))
    ctx.stats["spans"] = len(ranked)
    if not ranked:
        return
    # Screen the actual approach before spending full solves. Cache skin
    # for equal finger tracks. Only the world offset changes with translation.
    candidates = []
    previous = {}
    for loss, shape, delta in sorted(ranked, key=lambda item: item[0])[:24]:
        leads = [None]
        if ctx.pre is not None:
            leads.extend(dict(shape, spread=0.68, pinky=p) for p in ([0.0, 0.25, 0.4], [0.12, 0.38, 0.35]))
        for lead in leads:
            key = repr((shape, lead))
            if key not in previous:
                previous[key] = _approach(ctx, shape, lead)
            local, shift = previous[key]
            gap = min(grasp._distances(local + (shift @ delta)[:, None], p).min() for p in ctx.parts) * 1000.0
            if gap >= -0.15:
                cost = loss + abs(min(gap, 0.8) - 0.8) * 2.0 + 0.08 * (lead is not None)
                candidates.append((cost, shape, lead, delta))
    ctx.stats["arrivals"] = len(candidates)
    used = set()
    for _, shape, lead, delta in sorted(candidates, key=lambda item: item[0]):
        key = tuple(np.round(delta, 6))
        if key not in used:
            used.add(key)
            aligned = _rest(ctx, shape, delta)
            if lead:
                lead = dict(lead, **{k: aligned[k] for k in fit.FINGERS[1:4]})
            yield aligned, lead, list(map(float, np.round(delta, 9)))


def _rest(ctx, shape, delta):
    """Bring the three free digits down along the object, avoiding both the
    held pose and the last free frame. Estimate pre-contact in the wrist frame.
    The actual approach and all other intervals are checked in the replay."""
    from motion_grasp_pinch import ramp

    stage, f = ctx.scene, ctx.a
    previous = max(0, f - 1) if min(ctx.frames) < f else f
    w = solver.SIDES[ctx.side]["arm"][-1]
    turn, shift = stage.placed.way(ctx.box, stage.n)
    prior = stage.xyz[previous, w] + (ctx.turn @ delta) * ramp(f, previous)
    reach = np.array(
        [[round(0.05 * k, 3), bend, max(0.0, 0.6 * bend)] for k, bend in product(range(8, 21), (-0.08, 0.0, 0.06, 0.12, 0.24))]
    )
    groups = fit._groups(ctx.hand)
    regions = contact._regions(ctx.hand)
    digits = fit.FINGERS[1:4]
    losses = []
    for i in range(0, len(reach), 24):
        curls = reach[i : i + 24]
        values = [dict(shape, **dict.fromkeys(digits, c)) for c in curls]
        x, _ = _skin(ctx, values)
        local = (x @ ctx.turn.T + ctx.shift - stage.xyz[f, w]) @ stage.turned[f, w]
        pre = (local @ stage.turned[previous, w].T + prior - shift[previous]) @ turn[previous]
        distance = np.minimum.reduce([grasp._distances(x + delta, p) for p in ctx.parts]) * 1000.0
        before = np.minimum.reduce([grasp._distances(pre, p) for p in ctx.parts]) * 1000.0
        costs = []
        for k, digit in enumerate(digits, 1):
            distal = regions == k + 1
            end = stage.names.index(ctx.side.capitalize() + "Hand" + digit.capitalize() + "4")
            tip = motion_skin.owners(ctx.hand) == end
            near = distance[:, distal].min(axis=1)
            far = distance[:, tip].min(axis=1)
            margin = np.minimum(distance[:, groups[k]].min(axis=1), before[:, groups[k]].min(axis=1))
            loss = (
                near * 0.2
                + far * 0.4
                + 40.0 * np.maximum(np.minimum(0.45 - margin, 0.45), 0.0)
                + 100.0 * np.maximum(-margin, 0.0)
                + np.linalg.norm(curls - [0.6, 0.2, 0.13], axis=1)
            )
            costs.append(loss)
        losses.extend(np.column_stack(costs))
    ctx.stats["freeFingerPoses"] = ctx.stats.get("freeFingerPoses", 0) + len(reach)
    chosen = dict(shape, **{digit: reach[k].tolist() for digit, k in zip(digits, np.argmin(losses, axis=0))})
    if previous == f:
        return chosen
    # Keep the opposed pair, but allow a small change to the outer finger's
    # bend if it is close to crossing a rim during the last free frame.
    variants = list(_variants(chosen, "pinky", 0.08))
    x, r = _skin(ctx, variants)
    local = (x @ ctx.turn.T + ctx.shift - stage.xyz[f, w]) @ stage.turned[f, w]
    pre = (local @ stage.turned[previous, w].T + prior - shift[previous]) @ turn[previous]
    gap = np.minimum.reduce([grasp._distances(pre[:, groups[4]], p) for p in ctx.parts]).min(axis=1) * 1000.0
    if gap[0] >= 0.5:
        return chosen
    hold = _metrics(ctx, x + delta, r)
    loss = (
        np.maximum(0.6 - gap, 0.0) * 7.0
        + np.abs(hold[:, 0] - 1.2)
        + np.linalg.norm(np.array([q["pinky"] for q in variants]) - chosen["pinky"], axis=1)
    )
    keep = (hold[:, 2] > 0) & (hold[:, 0] > 0.35) & (hold[:, 1] >= 0.25)
    if not keep.any():
        return chosen
    return variants[int(np.where(keep, loss, np.inf).argmin())]


def _approach(ctx, shape, lead):
    """Preview re-interpolated digit rotations over the pickup ramp."""
    stage = ctx.scene
    args = deepcopy(ctx.args)
    for pose in args["poses"]:
        if pose["frame"] in ctx.frames:
            pose[ctx.field]["fingers"] = shape
        if lead is not None and pose["frame"] == ctx.pre:
            pose[ctx.field]["fingers"] = lead
    posed = solver.Solver(args, None, stage.n, {})
    posed.pelvis()
    posed.joints()
    f = np.arange(max(0, ctx.a - 10), ctx.a + 1)
    r = stage.local[f].copy()
    r[:, ctx.ids] = posed.r[f][:, ctx.ids]
    data = solver.replay(dict(local_rot_mats=r, root_positions=stage.root[f] / stage.size), stage.sk)
    body = SimpleNamespace(turned=data["global_rot_mats"], xyz=data["posed_joints"] * stage.size, size=stage.size)
    turn, shift = stage.placed.way(ctx.box, stage.n)
    local = (grasp._points(body, ctx.hand, slice(None)) - shift[f, None]) @ turn[f]
    from motion_grasp_pinch import ramp

    advance = ramp(ctx.a, f)
    return local, (turn[f].swapaxes(1, 2) @ ctx.turn) * advance[:, None, None]


def options(ctx):
    yield from _local(ctx)
    if ctx.wide:
        yield from _wide(ctx)
