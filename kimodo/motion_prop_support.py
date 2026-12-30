"""Evidence about a hand prop outside its holds, in world metres and [first, end) frames.

A positive lower bound proves separation. Overlapping bounds only leave contact possible.
Never infer a missing prop from names, or a bad pickup just because the prop moved first.
These observations are independent of interaction scores and key pose acceptance.
"""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

import motion_skin
from motion_interaction import norm, runs
from motion_rules import FINDINGS
from motion_surface import Patch


def _metres(x):
    return round(float(x), 6)


class _Box(NamedTuple):
    """An enclosing world box at each frame. Also keep the true axes and half sizes of boxes."""
    center: np.ndarray
    half: np.ndarray
    axes: np.ndarray = None
    radii: np.ndarray = None


def _bounds(stage, solid):
    way = stage.placed.way(solid, stage.n)
    if way is None:
        way = np.broadcast_to(np.eye(3), (stage.n, 3, 3)), np.zeros((stage.n, 3))
    turn, shift = way
    center = turn @ solid.middle+shift
    if solid.shape == "box":
        axes = turn @ solid.turned
        return _Box(center, np.abs(axes) @ solid.half, axes, solid.half)
    if solid.shape == "convex":
        points = (solid.points-solid.middle) @ turn.transpose(0, 2, 1)
        half = np.abs(points).max(axis=1)
    elif solid.shape == "capsule":
        half = np.abs(turn @ ((solid.b-solid.a)/2))+solid.radius
    else:
        # A sampled circle can miss a tangent. Use its exact reach on the three axes.
        if solid.shape == "ring":
            axis = turn @ solid.axis
            half = solid.rim+solid.radius*np.sqrt(np.maximum(0., 1.-axis**2))
        else:
            extent = (solid.b-solid.a)/2
            axis = turn @ (extent/norm(extent))
            half = np.abs(turn @ extent)+solid.radius*np.sqrt(np.maximum(0., 1.-axis**2))
    return _Box(center, half)


def _gap(a, b):
    """Lower bound in world axes and in each box's axes. Also works for edge-on contact."""
    gap = norm(np.maximum(0., np.abs(a.center-b.center)-a.half-b.half))
    for own, other in ((a, b), (b, a)):
        if own.axes is None:
            continue
        inverse = own.axes.transpose(0, 2, 1)
        half = (np.abs(inverse @ other.axes) @ other.radii if other.axes is not None else
                np.einsum("nij,nj->ni", np.abs(inverse), other.half))
        delta = np.einsum("nij,nj->ni", inverse, other.center-own.center)
        gap = np.maximum(gap, norm(np.maximum(0., np.abs(delta)-own.radii-half)))
    return gap


@lru_cache(maxsize=1)
def _patches():
    """Disjoint batches of faces. Include all influences of all three vertices, even at seams."""
    skin, batches = motion_skin.body(), []
    faces = skin["faces"]
    # Keep dense regions (particularly the face) spatially local too.
    centers = skin["points"][faces].mean(axis=1)
    group = skin["owner"][faces[:, 0]]
    pending = [np.flatnonzero(group == owner) for owner in np.unique(group)]
    while pending:
        subset = pending.pop()
        if len(subset) > 512:
            axis = np.ptp(centers[subset], axis=0).argmax()
            pending.extend(np.array_split(subset[np.argsort(centers[subset, axis])], 2))
            continue
        ids, triangles = np.unique(faces[subset], return_inverse=True)
        patch = Patch(ids, *(skin[key] for key in ("points", "normals", "joints", "weights", "bind")))
        lo = np.full((len(skin["names"]), 3), np.inf)
        hi = -lo
        active = patch.share > 0
        np.minimum.at(lo, patch.joints[active], patch.points[active])
        np.maximum.at(hi, patch.joints[active], patch.points[active])
        joints = np.unique(patch.joints[active])
        lo, hi = lo[joints], hi[joints]
        batches.append((patch, triangles.reshape(-1, 3), joints, (lo+hi)/2, (hi-lo)/2))
    return batches


def _skin_gap(stage, frames, boxes, refine):
    """Cull whole patches by the joint boxes enclosing their weighted points. Only skin
    nearby faces, in small batches. Enclose each triangle, never just its vertices."""
    # A held pose often repeats. Reuse only exact matches of body and prop transforms.
    changed = np.zeros(len(frames), bool)
    for track in (stage.xyz, stage.turned, *(v for b in boxes for v in (b.center, b.half, b.axes) if v is not None)):
        changed[1:] |= (track[frames[1:]] != track[frames[:-1]]).any(axis=tuple(range(1, track.ndim)))
    indices = np.cumsum(changed)
    frames = frames[np.r_[True, changed[1:]]]
    result = np.full(len(frames), np.inf)
    low = np.minimum.reduce([b.center[frames]-b.half[frames] for b in boxes])
    high = np.maximum.reduce([b.center[frames]+b.half[frames] for b in boxes])
    for patch, faces, joints, center, half_extents in _patches():
        if not result.any():
            break
        turn = stage.turned[frames[:, None], joints]
        at = stage.xyz[frames[:, None], joints]+np.einsum("nfij,fj->nfi", turn, center*stage.size)
        reach = np.einsum("nfij,fj->nfi", np.abs(turn), half_extents*stage.size)
        lower = norm(np.maximum(0., np.maximum(low-(at+reach).max(axis=1), (at-reach).min(axis=1)-high)))
        near = np.flatnonzero((lower <= refine) & (lower < result))
        lower[near] = np.inf
        for k in range(0, len(near), 16):
            i = near[k:k+16]
            f = frames[i]
            points = patch.points_at(stage.turned[f], stage.xyz[f]/stage.size)*stage.size
            for box in boxes:
                local = points-box.center[f, None]
                half = box.half[f, None]
                if box.axes is not None:
                    local = local @ box.axes[f]
                    half = box.radii
                a, b, c = (local[:, ids] for ids in faces.T)
                lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
                gap = norm(np.maximum(0., np.maximum(lo, -hi)-half)).min(axis=1)
                lower[i] = np.minimum(lower[i], gap)
        result = np.minimum(result, lower)
    return result[indices]


def _finding(kind, name, a, b, f, text, fix, **evidence):
    return dict(kind=kind, category="grip", severity="warning" if kind == "prop_unsupported" else "note",
                object=name, frames=[int(a), int(b)], frame=int(f), text=text, fix=fix, **evidence)


def _geometry(thing, parts, first, a, b, findings):
    name = thing["name"]
    geometry = ("solid" if any(not s.ghost for s in parts) else "ghost" if parts else
                "points" if "points" in thing else "missing")
    row = dict(object=name, geometry=geometry, collision=geometry == "solid", firstHeldFrame=first)
    if not row["collision"]:
        reason = {"points": "only a grip-to-tip proxy", "missing": "only a position", "ghost": "only ghost shapes"}[geometry]
        fix = (f"Remove ghost from the relevant shapes of {name} to check them." if parts else
               f"Add a shape in obstacles with object set to {name} to check its extent.")
        findings.append(_finding("prop_geometry", name, a, b, a,
                                 f"{name} has {reason}. Its collisions and physical support are unchecked.", fix))
    return row


def _handle_gaps(name, parts, boxes, a, b, limit, findings):
    """A handle can have an unmodelled stem or strap. Only note the measured gap."""
    if len(parts) < 2:
        return
    for handle in parts:
        if handle.kind != "handle" or handle.ghost:
            continue
        distance, other = min((_gap(boxes[handle], boxes[s])[a], s.name) for s in parts if s is not handle)
        if distance > limit:
            findings.append(_finding("prop_handle_gap", name, a, b, a,
                                     f"{handle.name} is at least {distance*1000:.1f} mm from every other part of {name}.",
                                     f"Check its placement or include the link to {other} if the link matters.",
                                     part=handle.name, value=_metres(distance), expected=[0, limit], unit="m"))


def _scene(stage, own, others, bounds, limit):
    floor = np.minimum.reduce([b.center[:, 1]-b.half[:, 1] for b in own])-stage.ground
    gap = np.maximum(0., floor)
    surface = np.full(stage.n, "ground", dtype=object)
    moving = np.zeros(stage.n, bool)
    for solid in others:
        distance = np.minimum.reduce([_gap(b, bounds[solid]) for b in own])
        surface[distance < gap] = solid.name
        gap = np.minimum(gap, distance)
        if solid.carrier in stage.moving:
            moving |= distance <= limit
    return floor, gap, surface, moving


def _before(stage, at, boxes, until, window, row, findings, moving, far):
    """A slide after a clear rest and before any plausible push merits a look. Coasting
    after a touch, moving supports and motion already underway remain facts only."""
    lo, hi = window
    steps = norm(np.diff(at[:until], axis=0))
    spans = runs(steps > 1e-6*stage.size)
    if not spans:
        return
    start, end = spans[0][0], spans[-1][1]+1
    a, b = max(start, lo), min(end, hi)
    if b-a < 2:
        return
    row["motionBeforeHold"] = dict(frames=[a, b], travelMetres=_metres(steps[a:b-1].sum()))
    end = spans[0][1]+1
    if start < 2 or end-start < 3 or moving[start-1:end].any() or lo >= end:
        return
    distance = norm(at[start:end, [0, 2]]-at[start, [0, 2]])
    if distance.max() <= far or np.ptp(at[start:end, 1]) > far:
        return
    # A push can end a frame before the object moves. Include the two preceding frames.
    prefix = np.arange(start-2, min(start+3, end))
    if _skin_gap(stage, prefix, boxes, far).min() <= far:
        return
    gap = _skin_gap(stage, np.arange(start, end), boxes, far)
    stop = start+int(np.flatnonzero(np.r_[gap <= far, True])[0])
    a, b = max(start, lo), min(stop, hi)
    if b-a < 3:
        return
    distance = norm(at[a:b, [0, 2]]-at[a, [0, 2]])
    f = a+int(distance.argmax())
    travel = distance.max()
    if travel > far:
        minimum = gap[a-start:f-start+1].min()
        findings.append(_finding("prop_moves_early", row["object"], a, f+1, f,
                                 f"{row['object']} slides {travel*1000:.1f} mm from frame {a} through {f} while the body is at least {minimum*1000:.1f} mm away.",
                                 "Check the first moving key against hand arrival or include the moving support.",
                                 value=_metres(travel), expected=[0, far], unit="m", bodyGapLowerBound=_metres(minimum)))


def _gaps(stage, boxes, start, end, window, row, findings, scene, tolerance, far):
    """Check three or more stationary frames before a pickup or following a release."""
    floor, gap, surface, moving = scene
    name = row["object"]
    spin, at = stage.moving[name]
    before = start == 0
    lo, hi = window
    if before:
        _before(stage, at, boxes, end, window, row, findings, moving, far)
    still = norm(np.diff(at[start:end], axis=0)) <= 1e-6*stage.size
    still &= (np.abs(np.diff(spin[start:end], axis=0)) <= 1e-6).all(axis=(1, 2))
    candidate = np.zeros(stage.n, bool)
    rests = runs(still, least=2)
    for a, b in rests:
        candidate[start+a:start+b+1] = True
    candidate &= gap > tolerance
    if before:
        # Initial suspension is ambiguous. Look for a transition out of possible support.
        candidate &= np.maximum.accumulate(gap <= tolerance)
        if lo == 0 and gap[0] > tolerance:
            row["initialSceneGapLowerBound"] = _metres(gap[0])
    elif lo <= start:
        release = dict(frame=start, surface=surface[start], sceneGapLowerBound=_metres(gap[start]))
        if rests and 0 < rests[-1][0] < hi-start:
            f = start+rests[-1][0]
            release["rest"] = dict(frame=f, surface=surface[f], sceneGapLowerBound=_metres(gap[f]))
        row.setdefault("releases", []).append(release)
    for a, b in runs(candidate, least=3):
        left, right = max(a, lo-2), min(b, hi+2)
        if right-left < 3:
            continue
        body = _skin_gap(stage, np.arange(left, right), boxes, far)
        for i, j in runs(body > tolerance, least=3):
            first, last = max(lo, left+i), min(hi, left+j)
            if first >= last:
                continue
            clearance = np.minimum(body[first-left:last-left], gap[first:last])
            f = first+int(clearance.argmax())
            witnesses = sorted({first, f, last-1})
            samples = [dict(frame=k, surface=surface[k], sceneGapLowerBound=_metres(gap[k]),
                            bodyGapLowerBound=_metres(body[k-left]), groundGap=_metres(floor[k])) for k in witnesses]
            fix = (f"Keep {name} on its support until a hand touches it or bring the hand in by frame {first}." if before else
                   f"Set {name} down before frame {start}, extend the hold or start a flight at release.")
            text = (f"{name} stays still in frames {first} to {last-1}. At frame {f} it is at least {1000*body[f-left]:.1f} mm from the body "
                    f"and {1000*gap[f]:.1f} mm from any checked support including {surface[f]}.")
            findings.append(_finding("prop_unsupported", name, first, last, f, text, fix,
                                     phase="beforeHold" if before else "afterRelease", samples=samples,
                                     value=_metres(clearance.max()), expected=[0, tolerance], unit="m"))


def report(stage, *, window=None):
    """Diagnostic companion to motion_interaction.report. Consumes an existing Stage."""
    lo, hi = window or (0, stage.n)
    rows, findings, bounds = [], [], {}
    footprints = None
    # Omit Stage._bars(), the drawing proxies automatically made for shapeless objects.
    solids = stage.placed.solids[:len(stage.obstacles)]
    tolerance = FINDINGS["released_in_air"].warning*stage.size
    far = FINDINGS["held_hand_off"].warning*stage.size
    for thing in stage.objects:
        name, holds = thing["name"], thing.get("held", ())
        hands = [h for h in holds if h["joint"] in ("left-hand", "right-hand") and h["startFrame"] < stage.n]
        if not hands or name not in stage.moving or thing.get("foreign"):
            continue
        first = hands[0]["startFrame"]
        a, b = max(first, lo), min(hands[0]["endFrame"], hi)
        if a >= b:
            a, b = lo, hi
        parts = [s for s in solids if s.carrier == name]
        row = _geometry(thing, parts, first, a, b, findings)
        rows.append(row)
        if not row["collision"]:
            continue
        if not bounds:
            bounds = {s: _bounds(stage, s) for s in solids}
        _handle_gaps(name, parts, bounds, a, b, far, findings)
        if stage.partners or (stage.args or {}).get("partners") or "track" in thing or thing.get("drive") or thing.get("mechanism"):
            row["support"] = "external"
            continue
        from motion_rules import rule
        if rule() >= 49:
            if footprints is None:
                from motion_support_path import Study
                footprints = Study(stage)
            if rests := footprints.rests(thing, (lo, hi)):
                row["restProjections"] = rests
        if not motion_skin.can(stage.sk, stage.tracks):
            row["support"] = "skinUnavailable"
            continue
        own = [bounds[s] for s in parts if not s.ghost]
        if "points" in thing or any(h.get("hangs") for h in holds):
            # Even an unmodelled hook can carry a bag at its grip.
            spin, at = stage.moving[name]
            half = spin @ (np.asarray(thing.get("points", [0., 0., 0.]))/2)
            own.append(_Box(at+half, np.abs(half)))
        scene = None
        intervals = []
        if holds[0] is hands[0] and first > 0:
            intervals.append((0, first))
        for k, h in enumerate(holds):
            if h in hands and not h.get("passed"):
                intervals.append((h["endFrame"], holds[k+1]["startFrame"] if k+1 < len(holds) else stage.n))
        for start, end in intervals:
            end = min([end, stage.n, *(f["startFrame"] for f in thing.get("flights", ()) if f["startFrame"] >= start)])
            if max(lo, start) < min(hi, end):
                if scene is None:
                    scene = _scene(stage, own, [s for s in solids if s.carrier != name and not s.ghost], bounds, tolerance)
                if rule() >= 53 and start == 0 and end == first:
                    from motion_pickup import observe
                    real = [solid for solid in parts if not solid.ghost]
                    if pickup := observe(stage, thing, real, own[0].center, first, (lo, hi), scene[3]):
                        row["pickup"] = pickup
                _gaps(stage, own, start, end, (lo, hi), row, findings, scene, tolerance, far)
    if not rows:
        return {}
    result = dict(objects=rows, findings=findings)
    ignored = [s.name for s in solids if s.ghost]
    if ignored:
        result["ignoredObstacles"] = ignored
    return result
