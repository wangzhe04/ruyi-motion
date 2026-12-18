"""Bounded, offline review of a calibrated rigid-foot clip on a flat floor.

There is no file, scene, device, provider, or authorization access in this module.
Positions use metres, Y up, rotations are XYZW quaternions. Both legs must be
direct chains, in left/right order. See EDITORS.md for the calibration contract.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation


FPS = 30
MAX_FRAMES = 360
MAX_LIFT = .060
MAX_ROTATION = 15.
SIDES = ("Left", "Right")
BONES = ("UpperLeg", "LowerLeg", "Foot", "Toes")
# These bounds cover serialization and re-sampling, never extra solver freedom.
# The native zero-edit round trip must independently pass the same bounds.
READ_METRES = .000005
READ_DEGREES = .0003
READ_SPEED = .0003
READ_ANGULAR_SPEED = .01


class Rejected(ValueError):
    """No permissible result. Keep the original resource."""


def require(ok, reason):
    if not ok:
        raise Rejected(reason)


def _values(raw, shape, name, limit=50.):
    raw = np.asarray(raw)
    require(raw.shape == shape and raw.dtype.kind in "iuf" and np.isfinite(raw).all()
            and np.all(np.abs(raw) <= limit), "invalid " + name)
    return raw.astype(float, copy=True)


def _matrix(q):
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def _rotations(raw, shape, name):
    q = _values(raw, (*shape, 4), name, 1.001)
    require(np.max(np.abs(np.linalg.norm(q, axis=-1) - 1)) < 1.e-5, "unnormalized " + name)
    return _matrix(q)


def quaternions(m):
    return Rotation.from_matrix(m.reshape(-1, 3, 3)).as_quat().reshape(*m.shape[:-2], 4)


def _t(a):
    return np.swapaxes(a, -1, -2)


def _vector(m, v):
    return (m @ v[..., None])[..., 0]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-10)


def _align(u, v):
    a, b = _unit(u), _unit(v)
    dot = (a*b).sum(axis=-1, keepdims=True)
    require(np.all(dot > -.99999), "ambiguous antiparallel correction")
    return _matrix(np.concatenate([np.cross(a, b), 1+dot], axis=-1))


def _angular(a, b):
    relative = _t(a) @ b
    vectors = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
    return np.degrees(vectors.reshape(*relative.shape[:-2], 3))


def angles(a, b):
    return np.linalg.norm(_angular(a, b), axis=-1)


def _flexion(p):
    a = _unit(p[..., 1, :] - p[..., 0, :])
    b = _unit(p[..., 2, :] - p[..., 1, :])
    return np.degrees(np.arccos(np.clip((a*b).sum(axis=-1), -1., 1.)))


@dataclass(frozen=True)
class Pose:
    joints: np.ndarray
    local: np.ndarray
    world: np.ndarray
    floor: np.ndarray
    vertex_velocity: np.ndarray
    top: np.ndarray


@dataclass(frozen=True)
class Calibration:
    pose: Pose
    parent: np.ndarray
    vertices: tuple
    labels: np.ndarray
    eighths: np.ndarray | None


@dataclass(frozen=True)
class Plan:
    start: int
    end: int
    lift: np.ndarray
    solved: Pose
    measurements: dict


def _surface(points, world, vertices):
    """Track the same vertex over each interval, even when its successor is not lowest."""
    ankle = points[..., 2, :]
    foot = world[..., 2, :, :]
    floor, velocity = [], []
    for s in range(2):
        local = vertices[s][(foot[:, s, 1, :] @ vertices[s].T).argmin(axis=-1)]
        start = ankle[:, s] + _vector(foot[:, s], local)
        end = ankle[1:, s] + _vector(foot[1:, s], local[:-1])
        floor.append(start[:, 1])
        velocity.append((end-start[:-1])*FPS)
    return np.stack(floor, axis=1), np.stack(velocity, axis=1)


def _check_chain(points, world):
    # A skinned joint may not slide, change length or have an unmodelled helper
    # between the hip, knee, ankle and toe.
    delta = np.diff(points, axis=2)
    lengths = np.linalg.norm(delta, axis=-1)
    require(np.min(lengths) > .025 and np.max(lengths) < 1.2, "unsupported leg dimensions")
    fixed = _vector(_t(world), delta)
    require(np.max(np.linalg.norm(fixed-fixed[:1], axis=-1)) <= 2*READ_METRES,
            "inconsistent leg binding")
    require(np.all(points[:, :, 0, 1] > points[:, :, 2, 1] + .12), "unsupported inverted leg")


def calibrate(*, fps, parent_rotations, leg_rotations, joints, foot_vertices,
              source_contacts, lowest_y, point_speed, top_y, eighths=None):
    """Validate independent FK, actual rigid vertices and measured playback samples."""
    require(fps == FPS, "expected 30 fps")
    n = len(joints)
    require(4 <= n <= MAX_FRAMES, "unsupported frame count")
    points = _values(joints, (n, 2, 4, 3), "world joints")
    local = _rotations(leg_rotations, (n, 2, 3), "local rotations")
    parent = _rotations(parent_rotations, (n, 2), "upper leg parent rotations")
    floor = _values(lowest_y, (n, 2), "native sole samples")
    speed = _values(point_speed, (n-1, 2), "native sole speeds", 80.)
    top = _values(top_y, (n,), "mesh top")
    require(np.all(top > points[:, :, 0, 1].max(axis=1)), "invalid mesh top")
    labels = np.asarray(source_contacts)
    require(labels.shape == (n, 2) and labels.dtype.kind in "biu" and
            np.isin(labels, [0, 1]).all(), "expected explicit left/right support labels")
    require(len(foot_vertices) == 2, "missing foot mesh")
    vertices = []
    for raw in foot_vertices:
        require(4 <= len(raw) <= 4096, "unsupported foot mesh size")
        data = _values(raw, (len(raw), 3), "bind-space foot vertices", .6)
        require(np.min(np.ptp(data, axis=0)) > .005, "degenerate foot mesh")
        vertices.append(data)
    world = local.copy()
    for j in range(3):
        world[:, :, j] = (world[:, :, j-1] if j else parent) @ local[:, :, j]
    _check_chain(points, world)
    expected, velocity = _surface(points, world, vertices)
    require(np.max(np.abs(expected-floor)) <= READ_METRES and
            np.max(np.abs(np.linalg.norm(velocity, axis=-1)-speed)) <= READ_SPEED,
            "foot mesh does not reproduce playback")
    pose = Pose(points, local, world, floor, velocity, top)
    if eighths is not None:
        eighths = _values(eighths, (8*(n-1)+1, 2), "eighth-frame samples")
        require(np.max(np.abs(eighths[::8]-floor)) <= READ_METRES, "fractional seek mismatch")
    return Calibration(pose, parent, tuple(vertices), labels.astype(bool), eighths)


def _contact(floor, speed):
    return (np.abs(floor[:-1]) <= .03) & (np.abs(floor[1:]) <= .03) & (speed < .15)


def _rates(pose):
    return {
        "local": FPS*_angular(pose.local[:-1], pose.local[1:]),
        "world": FPS*_angular(pose.world[:-1], pose.world[1:]),
        "joint": FPS*np.diff(pose.joints[:, :, 1:], axis=0),
        "sole": np.linalg.norm(pose.vertex_velocity, axis=-1),
    }


def _peaks(pose, start, end):
    peaks = {}
    for name, values in _rates(pose).items():
        for key, level in (("Speed", 0), ("Gap", 1)):
            # Include the two boundary joins and their adjacent velocity changes.
            data = np.diff(values, n=level, axis=0)[max(0, start-level-1):end]
            magnitude = np.abs(data) if name == "sole" else np.linalg.norm(data, axis=-1)
            peaks[name+key] = magnitude.max(axis=0)
    flex = _flexion(pose.joints)[start:end]
    peaks["kneeMax"] = flex.max(axis=0)
    peaks["kneeMin"] = flex.min(axis=0)
    height = pose.top - pose.floor.min(axis=1)
    for label, order in (("heightStep", 1), ("heightGap", 2)):
        peaks[label] = np.max(np.abs(np.diff(height, n=order))[max(0, start-order):end])
    return peaks


def _tolerance(name):
    if name.startswith(("world", "local")):
        return READ_ANGULAR_SPEED
    if name.startswith("knee"):
        return READ_DEGREES
    if name.startswith("height"):
        return 4*READ_METRES
    return READ_SPEED


def _window(start, end, n):
    require(type(start) is int and type(end) is int and 0 <= start < end <= n, "invalid window")


def _drift(positions, support, horizontal):
    """Maximum distance to the start of each original support run, per side."""
    maxima = []
    for s in range(2):
        changes = np.diff(np.r_[False, support[:, s], False].astype(int))
        distances = []
        for a, b in zip(np.flatnonzero(changes > 0), np.flatnonzero(changes < 0)):
            delta = positions[a:b+1, s, 2:] - positions[a, s, 2:]
            if horizontal:
                delta = delta[..., [0, 2]]
            distances.append(float(np.linalg.norm(delta, axis=-1).max()))
        maxima.append(max(distances, default=None))
    return maxima


def _measure(before, after, labels, start, end, *, native=False, unchanged=False):
    tol = READ_METRES if native else 1.e-8
    angle_tol = READ_DEGREES if native else 1.e-6
    sl = slice(start, end)
    a, b = before.joints, after.joints
    height_a, height_b = before.floor[sl], after.floor[sl]
    if unchanged:
        require(np.abs(after.floor-before.floor).max() <= tol and
                np.abs(b-a).max() <= tol and angles(before.local, after.local).max() <= angle_tol,
                "zero-edit round trip outside precision")
    else:
        require(height_b.min() >= 0. and height_b.min() > height_a.min(), "penetration remains")
    require(np.abs(after.top-before.top).max() <= tol, "mesh crown moved")
    require(np.abs(b[:, :, 0]-a[:, :, 0]).max() <= tol, "hip moved")
    delta = b-a
    horizontal = float(np.linalg.norm(delta[:, :, 2:, [0, 2]], axis=-1).max())
    lengths = np.linalg.norm(np.diff(b, axis=2), axis=-1)-np.linalg.norm(np.diff(a, axis=2), axis=-1)
    rotation = angles(before.world[:, :, 2], after.world[:, :, 2])
    require(horizontal <= tol and np.abs(lengths).max() <= tol and rotation.max() <= angle_tol,
            "foot path, length or orientation changed")
    require(np.max(np.linalg.norm(delta[:, :, 1:], axis=-1)) <= MAX_LIFT + tol
            and np.min(delta[:, :, 2, 1]) >= -tol, "excessive leg adjustment")
    require(angles(before.local, after.local).max() <= MAX_ROTATION + angle_tol, "rotation limit")
    speed_a, speed_b = (np.linalg.norm(p.vertex_velocity, axis=-1) for p in (before, after))
    low_a, low_b = _contact(before.floor, speed_a), _contact(after.floor, speed_b)
    require(not np.any(low_a & ~low_b), "lost low-speed support")
    require(not np.any(labels & (np.abs(after.floor) > np.abs(before.floor)+.0001+tol)),
            "lifted source support")
    drift = {name: [_drift(x, low_a, horizontal) for x in (a, b)]
             for name, horizontal in (("horizontal", True), ("spatial", False))}
    for prior, edited in zip(*drift["horizontal"]):
        require(prior is None or edited <= prior+2*tol, "horizontal support drift grew")
    stats = {}
    for name, first, stop in (("window", start, end), ("whole", 0, len(a))):
        old = _peaks(before, first, stop)
        new = _peaks(after, first, stop)
        for key, prior in old.items():
            increase = (prior-new[key]) if key == "kneeMin" else (new[key]-prior)
            require(np.max(increase) <= (_tolerance(key) if native else 1.e-6),
                    f"{name} {key} limit")
        stats[name] = {key: {"before": old[key].tolist(), "after": new[key].tolist()} for key in old}
    return dict(peaks=stats, supportDriftMetres=drift, minYBeforeMetres=float(height_a.min()),
                minYAfterMetres=float(height_b.min()),
                minYFullClipAfterMetres=float(after.floor.min()), lowSpeedBefore=low_a.sum(0).tolist(),
                lowSpeedAfter=low_b.sum(0).tolist(), addedSupport=(low_b & ~low_a).sum(0).tolist(),
                maxFootXZMetres=horizontal, maxFootAngleDegrees=float(rotation.max()),
                maxBoneLengthChangeMetres=float(np.abs(lengths).max()),
                maxLocalChangeDegrees=float(angles(before.local, after.local).max()),
                maxKneeChangeDegrees=float(np.abs(_flexion(a)-_flexion(b)).max()),
                maxKneeTravelMetres=float(np.linalg.norm(delta[:, :, 1], axis=-1).max()),
                maxLiftMetres=float(np.max(delta[:, :, 2, 1])))


def readback(calibration, actual, start, end, *, unchanged=False):
    """Independently test a loaded result, including the zero-edit control."""
    _window(start, end, len(calibration.pose.floor))
    require(actual.pose.joints.shape == calibration.pose.joints.shape and
            np.array_equal(actual.labels, calibration.labels) and
            all(np.array_equal(a, b) for a, b in zip(actual.vertices, calibration.vertices)),
            "different calibration on readback")
    result = _measure(calibration.pose, actual.pose, calibration.labels, start, end,
                      native=True, unchanged=unchanged)
    if unchanged:
        baseline = _rates(calibration.pose)
        replay = _rates(actual.pose)
        observed = {}
        for key, samples in baseline.items():
            for label, order in (("Speed", 0), ("Gap", 1)):
                a, b = (np.diff(x, n=order, axis=0) for x in (samples, replay[key]))
                if key != "sole":
                    a, b = (np.linalg.norm(x, axis=-1) for x in (a, b))
                observed[key+label] = float(np.abs(a-b).max())
        result["roundTripSampleDifferences"] = observed
    if calibration.eighths is not None:
        require(actual.eighths is not None, "missing eighth-frame scan")
        old, new = calibration.eighths, actual.eighths
        if unchanged:
            require(np.abs(old-new).max() <= READ_METRES, "zero-edit fractional drift")
        else:
            require(np.array_equal(old[:8*start], new[:8*start]) and
                    np.array_equal(old[8*end:], new[8*end:]), "fractional motion outside window")
        require(np.max(np.minimum(old, 0.)-np.minimum(new, 0.)) <= READ_METRES,
                "increased fractional penetration")
        # Use the same half-open time range as the caller, through the last key.
        def report(samples):
            values = samples[8*start:8*end]
            index, side = np.unravel_index(values.argmin(), values.shape)
            return dict(minYMetres=float(values.min()), frame=start+float(index)/8, side=SIDES[side],
                        belowBySide=(values < 0.).sum(axis=0).tolist(), sampleTimes=len(values),
                        wholeMinYMetres=float(samples.min()))
        result["eighths"] = dict(before=report(old), after=report(new))
    return result


def _required(cal, reserve):
    y = cal.pose.floor
    needed = np.where(y < 0., .0001-y, 0.)
    if not reserve:
        return needed
    require(cal.eighths is not None, "missing measured interpolation")
    # Deviations from the straight line between neighbouring sole heights
    # are measured on the original clip. 25% headroom is a search heuristic,
    # not a bound on the new interpolation. Re-evaluate the saved candidate.
    f = np.arange(8)[None, :, None]/8.
    measured = cal.eighths[:-1].reshape(len(y)-1, 8, 2)
    sag = np.maximum(0., (1-f)*y[:-1, None]+f*y[1:, None]-measured).max(axis=1)
    padding = 1.25*np.maximum(np.pad(sag, ((0, 1), (0, 0))), np.pad(sag, ((1, 0), (0, 0))))
    target = np.clip(.0001 + padding - y, 0., MAX_LIFT)
    target[cal.labels] = np.minimum(target, np.abs(y)-y+.0001)[cal.labels]
    still = np.max(np.abs(np.diff(cal.pose.joints, axis=0)), axis=(2, 3)) < 1.e-7
    fixed = np.pad(still, ((0, 1), (0, 0))) | np.pad(still, ((1, 0), (0, 0)))
    target[fixed] = needed[fixed]
    return np.maximum(target, needed)


def _choices(cal, side, first, end, goals):
    """A small, bounded state lattice. No motion outside the requested window."""
    required = goals[:, side].copy()
    required[:first] = 0.
    required[end:] = 0.
    require(np.max(required) <= MAX_LIFT, "required clearance exceeds lift limit")
    top = maximum_filter1d(required, 11, mode="nearest")
    choices = required[:, None] + (top-required)[:, None]*np.linspace(0., 1., 6)
    ramps = []
    for before, after in ((3, 7), (4, 4), (1, 3), (3, 1), (2, 5)):
        ramp = required.copy()
        for width, preceding in ((before, True), (after, False)):
            for step in range(1, width):
                fraction = step/width
                weight = 1-fraction**3*(10-15*fraction+6*fraction**2)
                a, b = slice(step, None), slice(None, -step)
                src, dst = (a, b) if preceding else (b, a)
                ramp[dst] = np.maximum(ramp[dst], required[src]*weight)
        ramps.append(np.minimum(top, ramp))
    choices = np.column_stack([choices, *ramps])
    # A marked contact can clear the plane but cannot be raised to smooth a neighbour.
    marked = cal.labels[:, side]
    choices[marked] = required[marked, None]
    choices[:first] = 0.
    choices[end:] = 0.
    if first:
        # Otherwise the interpolation leading into this key would move
        # fractional samples BEFORE the requested inclusive starting time.
        choices[first] = 0.
    return choices


def _bend(cal, side, height):
    """Two-link IK in the old knee plane. No root change, no foot rotation."""
    pose = cal.pose
    p = np.broadcast_to(pose.joints[:, side, None], (*height.shape, 4, 3)).copy()
    world = np.broadcast_to(pose.world[:, side, None], (*height.shape, 3, 3, 3)).copy()
    local = np.broadcast_to(pose.local[:, side, None], world.shape).copy()
    hip, knee, ankle = [p[:, :, i].copy() for i in range(3)]
    p[:, :, 2:, 1] += height[..., None]
    target = p[:, :, 2]
    axis = _unit(target-hip)
    a, b, r = (np.linalg.norm(v, axis=-1) for v in (knee-hip, ankle-knee, target-hip))
    depth = (a*a-b*b+r*r)/(2*r)
    plane = knee-hip-((knee-hip)*axis).sum(axis=-1, keepdims=True)*axis
    bend = _unit(plane)*np.sqrt(np.maximum(0., a*a-depth*depth))[..., None]
    next_knee = hip + axis*depth[..., None] + bend
    eligible = ((r > np.abs(a-b)) & (r <= a+b+1.e-10) &
                (np.linalg.norm(plane, axis=-1) > 1.e-6))
    active = (height > 0.) & eligible
    p[:, :, 1][active] = next_knee[active]
    world[:, :, 0] = _align(knee-hip, p[:, :, 1]-hip) @ world[:, :, 0]
    world[:, :, 1] = _align(ankle-knee, target-p[:, :, 1]) @ world[:, :, 1]
    local[:, :, 0] = _t(cal.parent[:, side, None]) @ world[:, :, 0]
    local[:, :, 1:] = _t(world[:, :, :-1]) @ world[:, :, 1:]
    # Avoid manufacturing an alternate representation for untouched keys.
    inactive = height == 0.
    world[inactive] = np.broadcast_to(pose.world[:, side, None], world.shape)[inactive]
    local[inactive] = np.broadcast_to(pose.local[:, side, None], local.shape)[inactive]
    return p, world, local, eligible | inactive


def _path(cal, side, first, end, goals):
    pose = cal.pose
    height = _choices(cal, side, first, end, goals)
    if not height.any():
        return np.zeros(len(height))
    points, world, local, eligible = _bend(cal, side, height)
    flex = _flexion(points)
    baseline = _peaks(pose, 0, len(height))
    knee_shift = np.linalg.norm(points[:, :, 1]-pose.joints[:, side, None, 1], axis=-1)
    delta = angles(local, pose.local[:, side, None])
    eligible &= (flex >= baseline["kneeMin"][side]-1.e-7) & (flex <= baseline["kneeMax"][side]+1.e-7)
    eligible &= (delta.max(axis=2) <= MAX_ROTATION) & (knee_shift <= MAX_LIFT)
    require(np.all(eligible.any(axis=1)), SIDES[side]+" reach or knee limit")
    cost = 1.e6*(height**2 + .2*knee_shift**2) + 1.5*(delta**2).sum(axis=-1)
    # Each pair gives exact velocity. A state retains the previous two choices
    # so changes of world, local and endpoint velocities can also be bounded.
    rates = {
        "local": FPS*_angular(local[:-1, :, None], local[1:, None, :]),
        "world": FPS*_angular(world[:-1, :, None], world[1:, None, :]),
        "joint": FPS*(points[1:, None, :, 1:]-points[:-1, :, None, 1:]),
    }
    step = height[1:, None, :] - height[:-1, :, None]
    velocity = pose.vertex_velocity[:, side]
    speed = np.linalg.norm(velocity[:, None, None] + step[..., None]*[0., FPS, 0.], axis=-1)
    floor = pose.floor[:, side, None]+height
    contact = ((np.abs(floor[:-1, :, None]) <= .03) & (np.abs(floor[1:, None, :]) <= .03)
               & (speed < .15))
    prior = _contact(pose.floor[:, side], np.linalg.norm(velocity, axis=-1))
    allowed = eligible[:-1, :, None] & eligible[1:, None, :]
    for key, v in rates.items():
        allowed &= (np.linalg.norm(v, axis=-1) <= baseline[key+"Speed"][side]+1.e-7).all(axis=-1)
    allowed &= (speed <= baseline["soleSpeed"][side]+1.e-7) & (~prior[:, None, None] | contact)
    still = np.max(np.abs(np.diff(pose.joints[:, side], axis=0)), axis=(1, 2)) < 1.e-7
    allowed &= ~still[:, None, None] | (np.abs(step) < 1.e-7)
    pair = cost[1:, None, :] + 3.e6*step**2 + 100*((~prior[:, None, None]) & contact)
    pair[~allowed] = np.inf
    total = pair[0] + cost[0, :, None]
    history = []
    for i in range(1, len(pair)):
        # A -> B -> C. Minimize added deformation and derivative changes.
        valid = np.isfinite(total)[:, :, None] & np.isfinite(pair[i])[None, :, :]
        gap = speed[i, None, :, :] - speed[i-1, :, :, None]
        valid &= np.abs(gap) <= baseline["soleGap"][side]+1.e-7
        for key, v in rates.items():
            difference = v[i, None, :, :]-v[i-1, :, :, None]
            limit = baseline[key+"Gap"][side] + 1.e-7
            valid &= ((difference*difference).sum(axis=-1) <= limit**2).all(axis=-1)
        change = step[i, None, :, :] - step[i-1, :, :, None]
        trial = total[:, :, None] + pair[i, None, :, :] + 5.e6*change**2
        trial[~valid] = np.inf
        history.append(trial.argmin(axis=0))
        total = trial.min(axis=0)
        require(np.isfinite(total).any(), f"{SIDES[side]} no admissible transition at F{i+1}")
    earlier, last = np.unravel_index(total.argmin(), total.shape)
    states = [last, earlier]
    for parents in reversed(history):
        states.append(parents[states[-1], states[-2]])
    return height[np.arange(len(height)), states[::-1]]


def solve(calibration, start, end, *, reserve_eighths=False):
    """Return a new review candidate or raise Rejected. Never modify the input."""
    cal = calibration
    pose = cal.pose
    n = len(pose.joints)
    _window(start, end, n)
    require(not start or np.all(pose.floor[start] >= 0.), "locked entry key below ground")
    require(pose.floor[start:end].min() < 0., "already clear")
    require(type(reserve_eighths) is bool, "invalid interpolation mode")
    goals = _required(cal, reserve_eighths)
    lift = np.column_stack([_path(cal, side, start, end, goals) for side in range(2)])
    trials = [_bend(cal, side, lift[:, side, None]) for side in range(2)]
    points, world, local = (np.concatenate([trial[i] for trial in trials], axis=1) for i in range(3))
    floor, velocity = _surface(points, world, cal.vertices)
    # With unchanged orientation, every foot vertex is translated by exactly the lift.
    require(np.max(np.abs(floor-pose.floor-lift)) <= READ_METRES, "surface prediction mismatch")
    solved = Pose(points, local, world, pose.floor+lift, velocity, pose.top.copy())
    _check_chain(points, world)
    measurements = _measure(pose, solved, cal.labels, start, end)
    return Plan(start, end, lift, solved, measurements)
