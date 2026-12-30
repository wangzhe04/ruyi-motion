"""Bounded skeletal edits in the local frame of the selected joints."""
import numpy as np


def placement(roots, size=1., facing=0.):
    """Where the body stands at frame 0. Unreal and Godot character assets drop this offset, the others keep it."""
    x, z = (round(float(v)*size, 4) for v in (roots[0][0], roots[0][2]))
    if abs(x) < .01 and abs(z) < .01 and abs(facing) < .5:
        return None
    return dict(xMetres=x, zMetres=z, **({"yawDegrees": round(-facing, 2)} if abs(facing) >= .5 else {}), note="Y up, same origin as the objects. Unreal and Godot character imports start "
                "at the actor: put the actor here. Blender and plain Godot imports already contain this offset: "
                "leave the actor at the origin.")


def edited_indices(sk, part):
    """A part is a complete subtree. Its parent transform stays in the source motion."""
    names = sk.bone_order_names
    if part == "fullbody":
        return np.arange(len(names))
    if part == "upper-body":
        anchors = [{"somaskel77":"Spine1", "somaskel30":"Spine1", "smplx22":"spine1",
                    "g1skel34":"waist_yaw_skel"}[sk.name]]
    elif part == "lower-body":
        anchors = sk.hip_joint_names
    elif part == "head":
        if sk.name == "g1skel34":
            raise ValueError("G1 has no independent head joints")
        anchors = ["neck" if sk.name == "smplx22" else "Neck1"]
    elif part in ("left-leg", "right-leg"):
        anchors = [sk.hip_joint_names[0 if part.startswith("right") else 1]]
    elif part in ("left-arm", "right-arm", "left-hand", "right-hand"):
        side, limb = part.split("-")
        if sk.name == "g1skel34":
            anchors = [side + ("_shoulder_pitch_skel" if limb == "arm" else "_wrist_roll_skel")]
        elif sk.name == "smplx22":
            anchors = [side + ("_collar" if limb == "arm" else "_wrist")]
        else:
            anchors = [side.title() + ("Shoulder" if limb == "arm" else "Hand")]
    else:
        raise ValueError("Unsupported bodyPart")
    chosen = {names.index(name) for name in anchors}
    for j, parent in enumerate(sk.joint_parents.tolist()):
        if parent in chosen:
            chosen.add(j)
    if 0 in chosen or not chosen:
        raise ValueError("Invalid skeleton subtree")
    return np.array(sorted(chosen), dtype=int)


def channel_mask(sk, part, key, shape):
    """Select changed entries along a channel's second axis. Return None to freeze it."""
    if key in ("root_positions", "smooth_root_pos", "global_root_heading"):
        return None
    if key == "foot_contacts":
        if len(shape) != 2 or shape[1] not in (4, 6):
            raise ValueError("Invalid contact channels")
        halves = np.arange(shape[1]).reshape(2, -1)
        return {"left-leg": halves[0], "right-leg": halves[1],
                "lower-body": halves.ravel()}.get(part)
    if key in ("local_rot_mats", "global_rot_mats", "posed_joints", "posed_joints_norootpos"):
        if shape[1] != len(sk.bone_order_names):
            # Some SOMA 77 generations retain the compact FK channel.
            from compose import skeleton
            if sk.name != "somaskel77" or shape[1] != 30:
                raise ValueError("Unsupported joint mapping")
            sk = skeleton(30)
        return edited_indices(sk, part)
    raise ValueError("Cannot determine bodyPart protection for " + key)


def verify_mask(source, output, spec):
    from compose import skeleton
    part = spec.get("bodyPart", "fullbody")
    if part == "fullbody":
        return
    sk = skeleton(source["local_rot_mats"].shape[1])
    for key, original in source.items():
        ids = channel_mask(sk, part, key, original.shape)
        if ids is None:
            if original.tobytes() != output[key].tobytes():
                raise ValueError("Protected channel changed: " + key)
        else:
            protected = np.ones(original.shape[1], dtype=bool)
            protected[ids] = False
            interval = slice(spec["startFrame"], spec["endFrame"])
            if original[interval, protected].tobytes() != output[key][interval, protected].tobytes():
                raise ValueError("Protected joints changed: " + key)


def transition(r, p, v, q, x, y, search, ground):
    """Choose a smoothstep fade inside an existing overlap. Source intervals stay fixed."""
    n = len(r)
    frames = np.arange(n)
    def confidence(feet):
        speed = np.linalg.norm(np.gradient(feet, axis=0), axis=-1) * 30.
        return np.clip(1-speed/.25, 0., 1.) * np.clip((ground+.16-feet[..., 1])/.08, 0., 1.)
    mismatch = np.abs(confidence(x) - confidence(y)).mean(axis=1)
    # Compare poses and velocities after heading alignment. The largest orientation error
    # keeps a single hand or leg from disappearing in the 77-joint average.
    trace = np.sum(r * v, axis=(-1, -2))
    angle = np.arccos(np.clip((trace-1.)/2., -1., 1.))
    velocity = np.linalg.norm(np.gradient(p-q, axis=0), axis=1) * 30.
    cost = (2.*mismatch + .5*angle.max(axis=1) + .5*angle.mean(axis=1) +
            np.minimum(2., velocity) + np.linalg.norm(x-y, axis=-1).mean(axis=1))
    # A phase mismatch matters most at high blend speed. Penalize abrupt transitions.
    def candidate(start, end):
        t = np.clip((frames-start)/(end-1-start), 0., 1.)
        w = t*t*(3-2*t)
        score = float(np.dot(np.diff(w), .5*(cost[1:]+cost[:-1])) + .12*(n/(end-start)-1.))
        return score, w, start, end
    baseline = best = candidate(0, n)
    minimum = max(3, (n+1)//2)
    for left in range(min(search, n-minimum)+1):
        for right in range(min(search, n-minimum-left)+1):
            option = candidate(left, n-right)
            if option[0] < best[0] - 1e-8:
                best = option
    return best[1][:,None], dict(offset=best[2], frames=best[3]-best[2],
                                 scoreBefore=baseline[0], scoreAfter=best[0],
                                 meanSupportMismatch=float(mismatch.mean()))


def cycle_window(r, p, sk, fps, search, expected=None, ground=None, minimum=6):
    """Search only the explicitly permitted start/end margins and honor an exact duration."""
    from motion_quality import pose_tracks
    from scipy.spatial.transform import Rotation
    n = len(r)
    if n < minimum:
        raise ValueError("Loop too short for two disjoint boundary fades")
    if not search:
        return 0, n, None
    data = pose_tracks(r, p, sk, fps, ground)
    starts, ends = np.meshgrid(np.arange(min(search+1, n-minimum+1)),
                               n-1-np.arange(min(search+1, n-minimum+1)), indexing="ij")
    valid = ends-starts+1 >= minimum
    if expected is not None:
        valid &= ends-starts+1 == expected
    if not valid.any():
        raise ValueError("No permitted loop window matches expectedFrames")
    first, last = starts[valid], ends[valid]
    # Search in chunks rather than constructing one rotation matrix per window and bone.
    dr = r[:-1].swapaxes(-1, -2) @ r[1:]
    spin = Rotation.from_matrix(dr.reshape(-1, 3, 3)).as_rotvec().reshape(len(dr), r.shape[1], 3)
    vel = np.diff(p, axis=0)*fps
    contacts = data["foot_contacts"]
    mismatch = (contacts[first] != contacts[last]).mean(axis=1)
    score = mismatch + 3.*np.abs(p[first, 1]-p[last, 1]) + .25*np.linalg.norm(vel[first]-vel[last-1], axis=1)
    score += .15*(first + n-1-last)/search
    for index in range(0, len(score), 128):
        s = slice(index, index+128)
        a, b = first[s], last[s]
        angle = np.arccos(np.clip((np.sum(r[a]*r[b], axis=(-1,-2))-1.)/2., -1., 1.))
        spin_delta = np.linalg.norm(spin[a]-spin[b-1], axis=-1)
        score[s] += angle.max(axis=1) + .5*angle.mean(axis=1) + .5*spin_delta.max(axis=1)
    i = int(score.argmin())
    a, b = int(first[i]), int(last[i]+1)
    return a, b, dict(startTrim=a, endTrim=n-b, checked=len(score), score=float(score[i]),
                      supportMismatch=float(mismatch[i]))


def close_cycle(r, p, mode, blend):
    """Keep one terminal closure key and match discrete angular and root velocities."""
    from compose import mix, rotation_delta
    from scipy.spatial.transform import Rotation
    if mode not in ("travel", "inPlace") or not 3 <= blend <= len(r)//2:
        raise ValueError("Loop needs two non-overlapping fades of at least 3 frames")
    rots, root = r.copy(), p.copy()
    travel = p[-1]-p[0]
    travel[1] = 0.
    ramp = np.linspace(0., 1., len(root))[:, None] * travel
    root -= ramp
    center = .5*(root[0]+root[-1])
    speed = .5*((root[1]-root[0])+(root[-1]-root[-2]))
    seam = mix(r[0], r[-1], .5)
    angular = .5*(Rotation.from_matrix(r[0].swapaxes(-1,-2) @ r[1]).as_rotvec() +
                  Rotation.from_matrix(r[-2].swapaxes(-1,-2) @ r[-1]).as_rotvec())
    steps = np.arange(blend)
    x = np.clip((steps-1)/(blend-2), 0., 1.)
    influence = 1.-x*x*(3.-2.*x)
    # The slope correction is exact on the first neighbor and saturates farther from the seam.
    offset = np.where(steps == 0, 0., 2.-np.exp(-.7*(steps-1)))
    for direction in (1, -1):
        idx = steps if direction > 0 else len(root)-1-steps
        segment = root[idx]
        correction = center - segment[0] + offset[:,None] * (direction*speed - (segment[1]-segment[0]))
        root[idx] = segment + influence[:,None]*correction
        # Interpolate the residual, leaving an already closed, curved cycle untouched.
        near = seam @ Rotation.from_rotvec(direction*angular).as_matrix()
        e0, e1 = rotation_delta(r[idx[:2]], np.stack((seam, near)), continuous=True)
        error = (e0 + offset[:, None, None]*(e1-e0)) * influence[:, None, None]
        rots[idx] = r[idx] @ Rotation.from_rotvec(error.reshape(-1, 3)).as_matrix().reshape(r[idx].shape)
    if mode == "travel":
        root += ramp
    rots[0] = rots[-1] = seam
    root[-1] = root[0] + (travel if mode == "travel" else 0.)
    return rots, root


def _norm(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def _unit(v, fallback):
    n = _norm(v)
    return np.where(n > 1e-9, v/np.maximum(n, 1e-12), fallback)


def _orthogonal(axis):
    helper = np.eye(3)[np.argmin(np.abs(axis), axis=-1)]
    side = np.cross(axis, helper)
    return side / _norm(side)


def _swing(a, b):
    """Shortest swing, with a deterministic half-turn axis at antipodal directions."""
    from scipy.spatial.transform import Rotation
    x = _unit(a, np.array([0., 1., 0.]))
    y = _unit(b, x)
    q = np.concatenate((np.cross(x, y), 1.+np.sum(x*y, axis=-1, keepdims=True)), axis=1)
    reverse = _norm(q)[:, 0] < 1e-8
    if reverse.any():
        q[reverse, :3] = _orthogonal(x[reverse])
        q[reverse, 3] = 0.
    return Rotation.from_quat(q).as_matrix()


def roll(rotations, axis):
    """Radians that each rotation turns about this axis. What is left of it is a swing."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(rotations).as_quat()
    half = 2.*np.arctan2(q[:, :3] @ axis, q[:, 3])
    return half-2*np.pi*np.round(half/(2*np.pi))


def wound(rotations, axis):
    """The roll of one joint over time, without a jump where it passes half a turn and comes back.

    A joint has no second turn. After a spin over a planted foot the roll is small again, not 360 degrees more.
    """
    angle = roll(rotations, axis)
    result = angle.copy()
    far = np.flatnonzero(np.diff(np.r_[False, np.abs(angle) > np.pi/2, False]))
    for a, b in far.reshape(-1, 2):
        result[a:b] = np.unwrap(angle[a:b])
        beyond = np.abs(result[a:b]-angle[a:b]) > 1.
        if beyond[-1]:
            # It goes on to the other side, so from the last passage on it counts from there.
            last = a+int(np.flatnonzero(np.diff(np.r_[False, beyond]))[-1])
            result[last:b] = angle[last:b]
    return result


def pronate(lower, hand, axis, angle):
    """The same arm with that much of its wrist's roll in the forearm. Both bones lie on one axis, so nothing changes its place."""
    from scipy.spatial.transform import Rotation
    turn = Rotation.from_rotvec(axis*np.asarray(angle)[:, None]).as_matrix()
    return lower @ turn, turn.swapaxes(-1, -2) @ hand


def solve_limb(output, data, sk, joint, delta, *, bend_plane=None):
    """Analytic human two-bone IK with preserved world effector orientation.

    All chains have distinct shoulders or hips. Use the original FK pose for each
    and only write the three local rotations of the affected limb at active frames.
    A bend_plane callback can guide the pole before transport to the new axis.
    """
    from motion_quality import effector_index
    if sk.name not in ("smplx22", "somaskel30", "somaskel77"):
        raise ValueError("Human limb IK is unavailable for G1")
    end = effector_index(sk, joint)
    parents = sk.joint_parents.tolist()
    mid = parents[end]
    top = parents[mid]
    parent = parents[top]
    ids = np.flatnonzero(_norm(delta)[:, 0] > 1e-9)
    clamped = np.zeros(len(output), dtype=bool)
    if not len(ids):
        return clamped
    xyz, world = data["posed_joints"], data["global_rot_mats"]
    a, b, c = xyz[ids, top], xyz[ids, mid], xyz[ids, end]
    upper, lower = b-a, c-b
    l1, l2 = _norm(upper), _norm(lower)
    if np.minimum(l1, l2).min() < 1e-6:
        raise ValueError("Invalid limb length")
    old_axis = _unit(c-a, upper/l1)
    target = c-a+delta[ids]
    axis = _unit(target, old_axis)
    length = _norm(target)
    reach = np.clip(length, np.maximum(1e-7, np.abs(l1-l2)), l1+l2)
    clamped[ids] = np.abs(reach-length)[:, 0] > 1e-7

    # Transport the bend plane with the limb. Fully extended knees/elbows need
    # a stable preferred direction in their parent's frame.
    old_bend = upper - old_axis*np.sum(upper*old_axis, axis=1, keepdims=True)
    x = (l1*l1 - l2*l2 + reach*reach)/(2*reach)
    height = np.sqrt(np.maximum(0., l1*l1-x*x))
    if bend_plane is None:
        preferred = world[ids, parent, :, 2] * (1. if joint.endswith("foot") else -1.)
        pole = preferred - old_axis*np.sum(old_axis*preferred, axis=1, keepdims=True)
        old_bend = np.where(_norm(old_bend) > 1e-4, old_bend, pole)
    else:
        old_bend = bend_plane(old_axis, old_bend, height, world[:, top], ids)
    bend = (_swing(old_axis, axis) @ _unit(old_bend, _orthogonal(old_axis))[..., None])[..., 0]
    next_upper = axis*x + bend*height
    next_lower = axis*reach - next_upper
    new_a = _swing(upper, next_upper) @ world[ids, top]
    new_b = _swing(lower, next_lower) @ world[ids, mid]
    output[ids, top] = world[ids, parent].swapaxes(-1, -2) @ new_a
    output[ids, mid] = new_a.swapaxes(-1, -2) @ new_b
    turned = new_b.swapaxes(-1, -2) @ world[ids, end]
    if joint.endswith("hand"):
        # Keeping the hand must not wring the wrist. What the new arm adds about the forearm belongs to the forearm.
        rest = sk.neutral_joints.numpy().astype(float)
        along = (rest[end]-rest[mid])/np.linalg.norm(rest[end]-rest[mid])
        added = roll(turned, along)-roll(world[ids, mid].swapaxes(-1, -2) @ world[ids, end], along)
        output[ids, mid], turned = pronate(output[ids, mid], turned, along, added)
    output[ids, end] = turned
    return clamped


def fit_targets(data, sk, targets):
    """Blend overlapping corrections smoothly and honor each exact requested key."""
    from motion_quality import target_points, target_evidence
    before = target_evidence(data, sk, targets)
    output = data["local_rot_mats"].copy()
    frames = np.arange(len(output))
    for joint in dict.fromkeys(t["joint"] for t in targets):
        points = target_points(data, sk, joint)
        ids = [i for i, t in enumerate(targets) if t["joint"] == joint]
        weights, offsets = [], []
        for i in ids:
            t = targets[i]
            u = np.minimum(1., np.abs(frames - t["frame"])/t.get("falloffFrames", 6))
            weights.append(1. - u*u*(3.-2.*u))
            offsets.append(np.asarray(t["position"]) - points[t["frame"]])
        w = np.stack(weights, axis=1)
        # Smooth, bounded union of compact supports with interpolation at each target frame.
        influence = 1.-np.prod(1.-w, axis=1, keepdims=True)
        odds = w / np.maximum(1e-10, 1.-w)
        delta = influence * ((odds @ offsets)/np.maximum(1e-12, odds.sum(axis=1, keepdims=True)))
        for i, correction in zip(ids, offsets):
            delta[targets[i]["frame"]] = correction
        clamped = solve_limb(output, data, sk, joint, delta)
        for i in ids:
            before[i]["reachClamped"] = bool(clamped[targets[i]["frame"]])
    return output, before


def _foot_targets(n, joint, targets):
    marked = np.zeros(n, dtype=bool)
    for target in targets:
        if target["joint"] == joint:
            frame, radius = target["frame"], target.get("falloffFrames", 6)
            marked[max(0, frame-radius):frame+radius+1] = True
    return marked


def _lock_feet(data, sk, gently=None, *, targets=()):
    """Anchor ankles and toe-only stances without changing ankle world rotation. gently: metres that a foot is moved at most, with a soft limit, instead of up to 8 cm."""
    from motion_quality import contact_tracks, support_runs
    feet, labels = contact_tracks(data, sk)
    result = data["local_rot_mats"].copy()
    n = len(result)
    runs = adjusted = clamped = 0
    largest = 0.
    limited_holds = []
    for side, start in (("left-foot", 0), ("right-foot", 2)):
        # A plantar roll may transfer support from heel to toe. Combine the two
        # independent anchors smoothly and never join across an airborne interval.
        changes = np.zeros((n, 3))
        weights = np.zeros((n, 1))
        peak = np.zeros((n, 1))
        for channel, a, b in support_runs(labels[:, start:start+2]):
            if b-a < 3:
                continue
            runs += 1
            track = feet[a:b, start+channel]
            if gently is not None:
                from motion_feet import WOBBLE
                # A pivot can keep one landmark still while the other turns around it.
                ahead = feet[a:b, start+1]-feet[a:b, start]
                yaw = np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 2]))
                if np.degrees(np.ptp(yaw)) > WOBBLE or np.linalg.norm((track-track[0])[:, [0, 2]], axis=1).max() < .01:
                    continue
            anchor = np.median(track[:, [0, 2]], axis=0)
            landing = np.zeros_like(track)
            landing[:, [0, 2]] = anchor - track[:, [0, 2]]
            # Ease into and out of the stance over a three-frame margin.
            lo, hi = max(0, a-3), min(n, b+3)
            window = np.arange(lo, hi)
            frame = np.clip(window, a, b-1)
            t = 1. - np.abs(frame-window)/4.
            w = (t*t*(3.-2.*t))[:, None]
            # A different support interval owns its own planted frames.
            w[(frame != window) & labels[window, start+channel]] = 0.
            changes[lo:hi] += landing[frame-a]*w
            weights[lo:hi] += w
            peak[lo:hi] = np.maximum(peak[lo:hi], w)
        delta = changes * peak / np.maximum(weights, 1e-9)
        if targets:
            delta[_foot_targets(n, side, targets)] = 0.
        distance = _norm(delta)
        delta *= np.minimum(1., .08 / np.maximum(distance, 1e-9)) if gently is None else gently*np.tanh(distance/gently)/np.maximum(distance, 1e-9)
        limited = solve_limb(result, data, sk, side, delta)
        if gently is not None and np.any(distance > 1e-9):
            from motion_asset_mend import safe_hold
            fraction = safe_hold(result, data, sk, side, delta)
            if fraction < 1.:
                limited_holds.append(side)
                delta *= fraction
        clamped += int((limited | (distance[:, 0] > .08)).sum())
        adjusted += int((distance[:, 0] > 1e-6).sum())
        largest = max(largest, float(_norm(delta).max()))
    return result, dict(supportRuns=runs, affectedFootFrames=adjusted, clampedFootFrames=clamped,
                        maxCorrectionMetres=largest, **(dict(limited=limited_holds) if limited_holds else {}))


def _skims(data, sk, ground):
    """Use the analyzer's unfiltered evidence so repair can catch slides just under 4 cm."""
    import motion_join as join
    from motion_quality import foot_indices
    feet = data["posed_joints"][:, foot_indices(sk)].reshape(-1, 2, 2, 3)
    _, rests = join.slide_rests(feet, ground=ground)
    floor = join.lowest(feet)
    found = []
    for side, rest in enumerate(rests):
        if rest is None:
            continue
        rows, _ = join.supported_drags(feet[:, side], rest, floor, [], evidence=True)
        found.extend((side, a, b, way) for a, b, way, *_ in rows if way > .03)
    return feet, rests, found


def _step_feet(data, sk, ground, targets, blend):
    """Try each slide independently, easing up to the nearest fixed frame."""
    import motion_join as join
    from motion_quality import pose_tracks
    feet, rests, found = _skims(data, sk, ground)
    n = len(feet)
    runs, carries, protected, left = [], [], [], []
    lift = np.zeros((n, 2))
    for side, joint in enumerate(("left-foot", "right-foot")):
        other = feet[:, 1-side]
        rest = rests[1-side]
        # Toe offsets differ between feet. Bound an unobserved stance by the clip floor.
        level = rest[1] if rest is not None else min(other[:, 1, 1].min(), join.lowest(feet)+.07)
        # Joined clips have floors of their own, so a foot that does not move at all may be a little higher.
        pace = join._speed(other).min(axis=1)
        stands = (pace < .35) & (other[:, 1, 1] < level+np.where(pace < .05, .06, .03))
        if ground is not None:
            stands &= other[:, :, 1].min(axis=1) < ground+.10  # Heel support with raised toes.
        # Two slow simultaneous slides can both pass the speed test. Never lift both.
        for s, a, b, _ in found:
            if s != side:
                stands[a:b+1] = False
        marked = _foot_targets(n, joint, targets)
        if blend:
            marked[[0, 1, -2, -1]] = True
        fixed = marked | (join._speed(feet[:, side]).min(axis=1) < 1e-5) | (lift[:, 1-side] > 0)
        for s, a, b, way in found:
            if s != side:
                continue
            row = [joint, a, b, round(way, 4)]
            if stands[a:b+1].mean() < .75:
                carries.append(row)
                continue
            span = slice(a, b+1)
            if marked[span].any():
                protected.append(row)
                continue
            lo, hi = max(0, a-3), min(n-1, b+3)     # The first and the last pose of a clip stay as they are.
            for k in range(3):
                if a >= k and (fixed[a-k] or not stands[a-k]):
                    lo = max(lo, a-k)
                if b+k < n and (fixed[b+k] or not stands[b+k]):
                    hi = min(hi, b+k)
            span = slice(lo, hi+1)
            frames = np.arange(span.start, span.stop)
            # Ease more gradually when starting from a planted, almost straight leg.
            edge = 4. if lo == a and hi == b and b-a >= 8 else 3.
            t = np.clip(np.minimum(frames-lo, hi-frames)/edge, 0., 1.)
            shape = t*t*(3.-2.*t)
            shape[fixed[span]] = 0.
            need = (rests[side]-feet[span, side, :, 1]).max(axis=1)
            full = np.clip(.02+.3*way, .03, .065)
            for height in dict.fromkeys((full, max(.03, .6*full))):
                delta = np.zeros((n, 3))
                delta[span, 1] = np.maximum(0., np.clip(need+height, 0., height)*shape-lift[span, side])
                trial = data["local_rot_mats"].copy()
                if solve_limb(trial, data, sk, joint, delta).any():
                    reason = "reach_limit"
                    continue
                changed = pose_tracks(trial, data["root_positions"], sk, 30, ground)
                reason = _reject_step(data, changed, sk, ground)
                if not reason:
                    data = changed
                    lift[:, side] += delta[:, 1]
                    runs.append(row)
                    break
            else:
                left.append(row+[reason])
    return data["local_rot_mats"], dict(runs=runs, carries=carries, protected=protected, left=left,
                        affectedFootFrames=int((lift > 1e-9).sum()), maxCorrectionMetres=float(lift.max()))


def _leg_excess(data, sk):
    """Per-frame excess over the same leg limits as motion_interaction.angles, on all human rigs."""
    from motion_biomechanics import _direction
    from motion_keys_solve import bent_up
    from motion_quality import foot_indices
    from motion_rules import JOINTS
    xyz, world, local = (data[k] for k in ("posed_joints", "global_rot_mats", "local_rot_mats"))
    rest = sk.neutral_joints.numpy().astype(float)
    parents = sk.joint_parents.tolist()
    for sign, foot in zip((1., -1.), foot_indices(sk)[::2]):
        knee = parents[foot]
        hip = parents[knee]
        upper, lower = xyz[:, knee]-xyz[:, hip], xyz[:, foot]-xyz[:, knee]
        thigh = np.einsum("nji,nj->ni", world[:, parents[hip]], upper)/_norm(upper)
        bend = np.degrees(np.arctan2(thigh[:, 2], -thigh[:, 1]))
        axis = rest[foot]-rest[knee]
        angles = dict(knee=_direction(upper, lower), hipBend=np.where(bend < -100, bend+360, bend),
                      hipSide=np.degrees(np.arcsin(np.clip(sign*thigh[:, 0], -1., 1.))),
                      ankle=bent_up(np.einsum("nji,nj->ni", world[:, foot], lower)))
        for key, index, direction in (("foot", foot, 1.), ("kneeTurn", knee, sign)):
            turn = np.degrees(wound(local[:, index], axis/np.linalg.norm(axis)))
            angles[key] = direction*(turn-360*np.round(np.median(turn)/360))
        for key, track in angles.items():
            yield track-np.clip(track, *JOINTS[key]["limit"])


def _reject_step(before, after, sk, ground):
    from scipy.spatial.transform import Rotation
    from motion_quality import foot_indices
    old, new = (data["posed_joints"] for data in (before, after))
    feet = foot_indices(sk)
    floor = old[:, feet, 1]
    if ground is not None:
        floor = np.minimum(floor, ground)
    if (new[:, feet, 1] < floor-1e-6).any():
        return "regressed_minFootHeightMetres"
    for was, now in zip(_leg_excess(before, sk), _leg_excess(after, sk)):
        if (np.abs(now) > np.abs(was)+1e-4).any():
            return "angular_limit"
    # Allow the knee to follow its ankle, but guard knee rotation independently.
    jumps = [np.linalg.norm(np.diff(x, axis=0), axis=-1).max(axis=0) for x in (old, new)]
    for ankle in feet[::2]:
        knee = int(sk.joint_parents[ankle])
        jumps[0][knee] = max(jumps[0][knee], jumps[0][ankle])
        rotations = (data["local_rot_mats"][:, knee] for data in (before, after))
        peaks = [Rotation.from_matrix(r[:-1].swapaxes(1, 2) @ r[1:]).magnitude().max()
                 for r in rotations]
        if np.degrees(peaks[1]-peaks[0]) > 7.:
            return "knee_pop"
    if (jumps[1] > jumps[0]+.035).any():
        return "displacement_limit"
    ways = [sum(row[3] for row in _skims(data, sk, ground)[2]) for data in (before, after)]
    if ways[1] >= ways[0]-1e-4:
        return "no_measured_improvement"
    return None


def _root_spikes(p):
    """Remove a single-sample reversal, leaving endpoints and sustained travel intact."""
    result = p.copy()
    a, b = np.diff(p, axis=0)[:-1], np.diff(p, axis=0)[1:]
    change = .5*(b-a)
    amplitude = _norm(change)
    # A sharp reversal must reverse most of the preceding movement. Restrict
    # to 15–80 mm so a ballistic arc or a large action is not quietly removed.
    active = ((np.sum(a*b, axis=1, keepdims=True) < -.88*_norm(a)*_norm(b))
              & (amplitude >= .015) & (amplitude <= .08)
              & (_norm(a+b) < .65*amplitude))[:, 0]
    isolated = active & ~np.r_[False, active[:-1]] & ~np.r_[active[1:], False]
    ids = np.flatnonzero(isolated)
    result[ids+1] += change[ids]
    return result, dict(affectedFrames=len(ids), maxCorrectionMetres=float(amplitude[ids].max(initial=0.)))


def _ground_lift(p, data, sk, ground):
    """Bounded smooth vertical envelope over measured foot penetration."""
    from motion_quality import contact_tracks
    feet, _ = contact_tracks(data, sk)
    needed = np.clip(ground-feet[..., 1].min(axis=1), 0., .08)
    width = 5
    lift = needed.copy()
    for i in range(1, width):
        t = 1. - i/width
        w = t*t*(3.-2.*t)
        lift[i:] = np.maximum(lift[i:], w*needed[:-i])
        lift[:-i] = np.maximum(lift[:-i], w*needed[i:])
    result = p.copy()
    result[:, 1] += lift
    return result, dict(affectedFrames=int((lift > 1e-6).sum()), maxCorrectionMetres=float(lift.max()))


def repair_metrics(data, sk, support, ground):
    """Score a candidate on the original contact intervals, even if a foot is lifted."""
    from motion_quality import evidence
    measured = evidence(dict(data, foot_contacts=support), sk, ground=ground)
    return {key: measured[key] for key in (
        "maxRootStepMetres", "maxRootAcceleration", "peakRotationDegrees", "minFootHeightMetres",
        "maxContactStepMetres", "maxContactDriftMetres", "maxContactPathMetres", "maxPenetrationMetres")}


def _reject_change(stage, before, proposed):
    if stage == "foot_step":
        return None  # Each accepted run already passed _reject_step.
    # Permit a small increase in angular velocity when solving a formerly straight
    # leg, but reject a new large knee pop. All units here are at the fixed output rate.
    guard = {"peakRotationDegrees": 7., "maxRootStepMetres": .012,
             "maxRootAcceleration": 10., "maxContactStepMetres": .003,
             "maxContactDriftMetres": .001, "maxContactPathMetres": .004,
             "maxPenetrationMetres": .001}
    for key, allowance in guard.items():
        if before[key] is not None and proposed[key] > before[key] + allowance:
            return "regressed_" + key
    if (before["maxPenetrationMetres"] is None and
            proposed["minFootHeightMetres"] < before["minFootHeightMetres"] - .001):
        return "regressed_minFootHeightMetres"
    if stage == "seam_root":
        # A larger, intentional acceleration elsewhere must not mask a local improvement.
        return None
    key = {"ground_lift": "maxPenetrationMetres", "root_spike": "maxRootAcceleration",
           "foot_lock": "maxContactDriftMetres"}[stage]
    if before[key] is None:
        return "missing_evidence"
    if proposed[key] >= before[key] - (1e-4 if stage != "root_spike" else 1e-2):
        return "no_measured_improvement"
    return None


def repair_motion(r, p, sk, *, ground, automatic, lock_feet, blend=None, seams=(), targets=(), scene=(), gently=None):
    """Try bounded changes one at a time and discard any that fail the guard.

    For a loop, the input is already closed in the travel frame. Match the
    closure again on every proposal *before* counting an improvement.
    """
    from motion_quality import contact_evidence, pose_tracks
    if lock_feet and sk.name == "g1skel34":
        raise ValueError("Human foot locking is unavailable for G1")
    data = pose_tracks(r, p, sk, 30, ground)
    fixed = data["foot_contacts"]
    metrics = repair_metrics(data, sk, fixed, ground)
    report = dict(evaluationSpace="travel", fixedSupport=True, contactSource="fk_velocity_height",
                  contactEvidence=contact_evidence(fixed, "fk_velocity_height"),
                  before=metrics, stages=[], lockFeet=lock_feet, repairSeams=bool(seams))
    stages = ["root_spike", "ground_lift"] if automatic else []
    if lock_feet:
        stages.append("foot_lock")
        import motion_rules
        if gently is None and motion_rules.rule() >= 7:
            stages.append("foot_step")
    if seams:
        stages.append("seam_root")
    for stage in stages:
        row = dict(stage=stage, status="skipped")
        report["stages"].append(row)
        v, q = r, p
        if stage == "root_spike":
            q, details = _root_spikes(p)
        elif stage == "ground_lift":
            if ground is None:
                row["reason"] = "missing_ground"
                continue
            q, details = _ground_lift(p, data, sk, ground)
        elif stage == "seam_root":
            q, details = _seam_acceleration(p, fixed | data["foot_contacts"], seams, targets, scene)
        elif stage == "foot_step":
            v, details = _step_feet(data, sk, ground, targets, blend)
        else:
            if report["contactEvidence"]["status"] != "estimated":
                row["reason"] = ("sparse_evidence" if report["contactEvidence"]["status"] == "sparse"
                                 else "missing_evidence")
                continue
            support = dict(data, foot_contacts=fixed)
            if targets and "foot_step" in stages:
                v, details = _lock_feet(support, sk, targets=targets)
            else:
                v, details = _lock_feet(support, sk) if gently is None else _lock_feet(support, sk, gently)
        row.update(details)
        if details["maxCorrectionMetres"] < 1e-5:
            if details.get("left"):
                row["status"] = "rejected"
            row["reason"] = "no_measured_improvement" if details.get("left") else "no_correction"
            continue
        if blend and stage not in ("seam_root", "foot_step"):
            v, q = close_cycle(v, q, "travel", blend)
        changed = pose_tracks(v, q, sk, 30, ground)
        score = repair_metrics(changed, sk, fixed, ground)
        row["proposed"] = score
        rejected = _reject_change(stage, metrics, score)
        if rejected:
            row.update(status="rejected", reason=rejected)
            continue
        row.update(status="accepted")
        r, p, data, metrics = v, q, changed, score
    report.update(after=metrics, status="applied" if any(s["status"] == "accepted"
                                                       for s in report["stages"]) else "unchanged")
    return r, p, report, fixed


def _seam_acceleration(p, labels, seams, targets=(), scene=()):
    """Damp excess horizontal acceleration only inside synthesized transitions.

    Fit a regularized discrete path under exact boundary and support constraints.
    All other keys and the entire vertical trajectory remain as authored.
    """
    output = p.copy()
    diagnostics = []
    target_frames = np.zeros(len(p), dtype=bool)
    for target in targets:
        target_frames |= np.abs(np.arange(len(p))-target["frame"]) < target.get("falloffFrames", 6)
    # The root smoother permits larger changes than the scene solver. Preserve
    # contact windows when both repairs were explicitly requested.
    for constraint in scene:
        if constraint["mode"] == "contact":
            target_frames[constraint.get("startFrame", 0):constraint.get("endFrame", len(p))] = True
    for seam in seams:
        a = seam["startFrame"]
        b = a+seam["frames"]
        track = p[a-1:b+1]
        n = len(track)
        horizontal = track[:, [0, 2]]
        d2 = np.diff(np.eye(n), n=2, axis=0)
        def peak(x):
            return float(np.linalg.norm(d2 @ x, axis=1).max()*30**2)
        original = peak(track)
        source_peak = seam["sourceHorizontalAcceleration"]
        row = dict(startFrame=a, endExclusive=b, before=original, after=original,
                   sourceHorizontalAcceleration=source_peak, correctionMetres=0.)
        diagnostics.append(row)
        if peak(horizontal) <= max(20., 1.1*source_peak):
            row["reason"] = "no_excess_horizontal_acceleration"
            continue
        fixed = labels[a-1:b+1].any(axis=1)
        # Keep the next key too, so the measured contact velocity is unchanged.
        fixed[1:] |= fixed[:-1].copy()
        fixed |= target_frames[a-1:b+1]
        fixed[:2] = fixed[-2:] = True
        if fixed.all():
            row["reason"] = "protected_support_or_target"
            continue
        # The exact least-squares solve is small (overlaps have at most 120 keys).
        h = d2[:, ~fixed]
        gram = h.T @ h
        gradient = h.T @ (d2 @ horizontal)
        max_step = np.linalg.norm(np.diff(track, axis=0), axis=1).max()
        best, cost = None, original
        for weight in (5., 20., 100., 1000.):
            delta = np.linalg.solve(np.eye(len(gradient))+weight*gram, -weight*gradient)
            size = float(np.linalg.norm(delta, axis=1).max())
            bound = min(.20, max_step)
            if size > bound:
                delta *= bound/size
                size = float(bound)
            candidate = track.copy()
            candidate[~fixed, 0] += delta[:, 0]
            candidate[~fixed, 2] += delta[:, 1]
            if np.linalg.norm(np.diff(candidate, axis=0), axis=1).max() > max_step+1e-6:
                continue
            value = peak(candidate)
            if value < original*.9 and value+20.*size < cost:
                best, cost = candidate, value+20.*size
                row.update(after=value, correctionMetres=size)
        if best is not None:
            output[a:b] = best[1:-1]
            row["peakFrame"] = a-1 + int(_norm(best-track).argmax())
        else:
            row["reason"] = "no_stable_improvement"
    distance = _norm(output-p)[:, 0]
    changed = distance > 1e-6
    ranges = np.flatnonzero(np.diff(np.r_[False, changed, False])).reshape(-1, 2).tolist()
    return output, dict(seams=diagnostics, affectedFrames=int(changed.sum()), changedRanges=ranges,
                        maxCorrectionMetres=float(distance.max()),
                        peakFrame=int(distance.argmax()) if changed.any() else None)
