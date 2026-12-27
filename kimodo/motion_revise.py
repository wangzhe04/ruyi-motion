"""Bounded local regeneration. No I/O, prompts, model loads or implicit retries here."""
import numpy as np

ARM_BLEND_PROFILE = "bounded-arm-v1"


def arm_blend(spec, robot):
    return not robot and spec.get("bodyPart") in ("left-arm", "right-arm")


class QualityRejected(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("Motion did not meet the numerical thresholds within the requested budget.")


def frame_count(seconds, fps):
    # Avoid truncating exact frame times such as 4.1 * 30 = 122.99999999999999.
    return int(seconds * fps + 1e-8)


def frames_of(segments, fps, wanted=None):
    """Frames of each segment. wanted: how many they have to be together. 40 frames are 1.3333 s, which is a hair less, so seconds that do not fit cut off are
    taken rounded if they fit like that."""
    cut, near = [frame_count(row["seconds"], fps) for row in segments], [round(row["seconds"]*fps) for row in segments]
    return near if wanted is not None and sum(cut) != wanted == sum(near) else cut


def validate(data):
    r, p = data["local_rot_mats"], data["root_positions"]
    if (r.ndim != 4 or len(r) < 2 or r.shape[1] not in (22, 30, 34, 77)
            or r.shape[2:] != (3, 3) or p.shape != (len(r), 3)
            or any(not np.isfinite(a).all() for a in data.values())):
        raise ValueError("Invalid generated motion channels")
    if np.max(np.abs(r.swapaxes(-1,-2) @ r - np.eye(3))) > .002 or np.min(np.linalg.det(r)) < .998:
        raise ValueError("Invalid generated rotation matrix")


def window(spec, count, frames):
    start, end = spec["startFrame"], spec["endFrame"]
    blend = spec.get("blendFrames", 6)
    if not (0 <= start < end <= count and 2 <= blend <= (end-start)//2 and max(30,end-start) == frames):
        long = max(30, end-start)
        raise ValueError("Patch duration must match the generated frames with room for both fades"+(
            f": {long} frames are {round(long/30, 4):g} seconds, and the segments have {frames} frames." if long != frames else ""))
    return start, end, blend


def _arm_fades(blend):
    """Monotone weights inside the requested fade. Full strength starts at index blend."""
    k = np.arange(1, blend, dtype=float)
    t = k[:-1] / (blend-1)
    curves = [np.r_[0., 0., t*t*(3-2*t)]]
    # Integrate bounded, tapered increments. Vary the peak width and a small
    # asymmetry because a moving donor rarely matches both edges equally well.
    for width in (.32, .36, .42, .5):
        ramp = np.minimum(np.minimum(k, blend-k), width*blend)
        for bias in (-.16, 0., .16):
            step = ramp * (1. + bias*(2*k/blend-1.))
            curves.append(np.r_[0., 0., np.cumsum(step)[:-1]/step.sum()])
    return np.unique(curves, axis=0)


def _arm_peaks(rotations, root, sk, selected, wrist, offset, blend):
    """Peak speed and velocity difference per fade including its two adjacent intervals."""
    import torch
    from compose import rotation_delta, FPS

    shape = rotations.shape
    positions = np.tile(root, (shape[0], 1))
    world, points, _ = sk.fk(torch.Tensor(rotations.reshape(-1, *shape[2:])), torch.Tensor(positions))
    world = world.numpy().reshape(shape)
    points = points.numpy().reshape(*shape[:3], 3)
    scores = []
    for values in (rotations[:, :, selected], world[:, :, selected], points[:, :, selected], points[:, :, [wrist]]):
        values = values.astype(float)
        if values.ndim == 5:
            velocity = np.degrees(rotation_delta(values[:, :-1], values[:, 1:])) * FPS
        else:
            velocity = np.diff(values, axis=1) * FPS
        # An unrelated fast interval immediately outside the fade must not hide
        # a new speed peak. Its velocity still contributes to the seam difference.
        for data in (velocity[:, offset:offset+blend], np.diff(velocity, axis=1)):
            scores.append(np.linalg.norm(data, axis=-1).max(axis=(1, 2)))
    return np.stack(scores, axis=1)


def _guard_arm(rot, old, root, donor, sl, selected, sk, part, blend, strength):
    """Try to keep each adjacent original key without pushing a higher peak inside the fade."""
    from scipy.spatial.transform import Rotation
    from compose import rotation_delta

    n = len(donor)
    if blend < 3 or n < 2*blend+2:
        # Two untouched full-strength samples separate the acceleration checks.
        return []
    hand = part.split("-")[0]
    wrist = sk.bone_order_names.index(hand+"_wrist" if sk.name == "smplx22" else hand.title()+"Hand")
    original = old[sl][:, selected].astype(float)
    target = donor[:, selected]
    continuous = rotation_delta(original, target, continuous=True) if strength < 1. else None
    fades = _arm_fades(blend)*strength
    kept = []
    for first, direction in ((0, 1), (n-1, -1)):
        keys = first + direction*np.arange(blend)
        adjacent = int(keys[1])
        if np.array_equal(rot[sl][adjacent], old[sl][adjacent]):
            continue
        start = sl.start+first
        offset = int(0 <= start-direction < len(rot))
        window = start + direction*np.arange(-offset, blend+2)
        trials = np.repeat(rot[None, window], 1+len(fades), axis=0)
        # Use the same unwrapped branch as the original mix, including across pi.
        delta = continuous[keys] if continuous is not None else rotation_delta(
            original[keys], target[keys], continuous=True)
        vec = fades[:, 2:, None, None]*delta[None, 2:]
        change = Rotation.from_rotvec(vec.reshape(-1, 3)).as_matrix().reshape(*vec.shape[:-1], 3, 3)
        trials[1:, offset+1, selected] = original[adjacent]
        trials[1:, offset+2:offset+blend, selected] = original[None, keys[2:]] @ change
        peaks = _arm_peaks(trials, root[window], sk, selected, wrist, offset, blend)
        if not np.isfinite(peaks[0]).all():
            continue
        valid = np.flatnonzero(np.isfinite(peaks[1:]).all(axis=1) & (peaks[1:] <= peaks[0]).all(axis=1)) + 1
        if len(valid):
            score = (peaks[valid]/np.maximum(peaks[0], 1e-9)).mean(axis=1)
            best = valid[score.argmin()]
            rot[sl.start+keys] = trials[best, offset:offset+blend]
            kept.append(adjacent)
    return kept


def patch(old, new, spec):
    """Align the regenerated root path at both ends. Only recompute the edited window and a halo."""
    import torch
    from compose import mix, skeleton, FPS
    from motion_edit import channel_mask, edited_indices
    from kimodo.exports.motion_io import complete_motion_dict
    validate(old)
    validate(new)
    p, r = old["root_positions"], old["local_rot_mats"]
    n, joints = r.shape[:2]
    q, v = new["root_positions"].astype(float), new["local_rot_mats"].astype(float)
    start, end, blend = window(spec, n, len(q))
    # Diffusion has a one second floor. Center-trim its context for shorter edits.
    trim = (len(q)-(end-start))//2
    q, v = q[trim:trim+end-start], v[trim:trim+end-start]
    if joints == 30 and v.shape[1] == 77:
        # SOMA returns a 77-joint output even when the input master stores
        # the native compact joint subset. Keep the source channel layout.
        full = skeleton(77).bone_order_names
        v = v[:, [full.index(name) for name in skeleton(30).bone_order_names]]
    if r.shape != (n, joints, 3, 3) or v.shape != (end-start, joints, 3, 3) or p.shape != (n, 3):
        raise ValueError("Patch requires the same skeleton")
    if any(a.dtype.kind not in "fiub" or not a.ndim or len(a) != n or not np.isfinite(a).all() for a in old.values()):
        raise ValueError("Unsupported or non-finite source channels")
    sk = skeleton(joints)
    part = spec.get("bodyPart", "fullbody")
    selected = edited_indices(sk, part)
    strength = spec.get("strength", 1.)
    if not .01 <= strength <= 1.:
        raise ValueError("Invalid patch strength")
    # Keep start/end positions and headings continuous. Preserve all original bytes outside the slice.
    offset = np.linspace(p[start] - q[0], p[end-1] - q[-1], len(q))
    k = np.arange(len(q))
    t = np.minimum(1., np.minimum(k, len(q)-1-k) / (blend-1))
    w = t*t*(3-2*t) * strength
    a, b = max(0, start-3), min(n, end+3)
    sl = slice(start-a, end-a)
    if b-a < 5:
        raise ValueError("Source must have at least five frames")
    root = p[a:b].copy()
    rot = r[a:b].copy()
    if part == "fullbody":
        root[sl] += (q+offset-root[sl]) * w[:, None]
    # Unwrap each fade from its untouched boundary. A rotation crossing pi
    # cannot switch quaternion branch half-way through that fade.
    out_rot = rot[sl]
    # Partial strength needs one continuous branch through the entire edited span.
    # At full strength each boundary can choose its own shortest fade.
    if strength < 1.:
        out_rot[:, selected] = mix(out_rot[:, selected].astype(float), v[:, selected], w[:,None,None],
                                   continuous=True)
    else:
        indices = np.arange(blend)
        for idx in (indices, len(v)-1-indices):
            block = np.ix_(idx, selected)
            out_rot[block] = mix(out_rot[block].astype(float), v[block], w[idx,None,None], continuous=True)
        middle = slice(blend, len(v)-blend)
        out_rot[middle, selected] = v[middle, selected]
    # Preserve boundary samples exactly, including non-canonical float encodings.
    out_rot[0], out_rot[-1] = r[start], r[end-1]
    preserved = []
    if arm_blend(spec, joints == 34):
        kept = _guard_arm(rot, r[a:b], root, v, sl, selected, sk, part, blend, strength)
        preserved = [start, end-1, *(start+i for i in kept)]
    rotations, positions = torch.Tensor(rot), torch.Tensor(root)
    data = complete_motion_dict(rotations, positions, sk, FPS)
    if "smooth_root_pos" in old:
        # Keep the original filter context at the edges. Apply only the change
        # measured between equally windowed trajectories, tapering that delta.
        from kimodo.exports.motion_io import get_smooth_root_pos
        prior = get_smooth_root_pos(torch.Tensor(p[a:b]).unsqueeze(0)).squeeze(0)
        delta = (data["smooth_root_pos"] - prior)[sl]
        data["smooth_root_pos"][sl] = torch.Tensor(old["smooth_root_pos"][start:end]) + delta * torch.Tensor(w[:,None])
    if "posed_joints_norootpos" in old:
        count = old["posed_joints_norootpos"].shape[1]
        sub = skeleton(count)
        indices = [sk.bone_order_names.index(name) for name in sub.bone_order_names]
        data["posed_joints_norootpos"] = sub.fk(rotations[:, indices], positions)[2]
    out = {}
    for key, original in old.items():
        if key not in data:
            raise ValueError("Unrecognized channel cannot be safely patched")
        segment = data[key][sl].detach().cpu().numpy()
        if key == "foot_contacts" and original.shape[-1] == 6 and segment.shape[-1] == 4:
            segment = segment[:, [0, 1, 1, 2, 3, 3]]
        if segment.shape != original[start:end].shape or not np.isfinite(segment).all():
            raise ValueError("Incompatible patch channel: " + key)
        out[key] = original.copy()
        if part == "fullbody":
            out[key][start:end] = segment
        else:
            mask = channel_mask(sk, part, key, original.shape)
            if mask is not None:
                out[key][start:end, mask] = segment[:, mask]
                if preserved:
                    # Compact auxiliary FK can round differently on recomputation.
                    out[key][preserved] = original[preserved]
    return out


def measure(data, edit=None, *, ground=None):
    """Numerical evidence only. Contact channels are predictions, not ground truth."""
    from motion_quality import evidence
    validate(data)
    sk = None
    if "posed_joints" in data:
        from compose import skeleton
        sk = skeleton(data["local_rot_mats"].shape[1])
    start = max(0, edit["startFrame"]-1) if edit else 0
    end = edit["endFrame"]+1 if edit else None
    return evidence(data, sk, start, end, ground=ground,
                    contact_source="mixed_patch" if edit else "model_output")


def search(render, policy, seed, edit=None, *, samples=1, requested=None, fps=30):
    """Strict batches preserve 1.x semantics. Opt-in per-candidate mode fills only the deficit."""
    from time import monotonic
    from motion_quality import candidate_checks, insufficient_contact, quality_policy
    if policy is None and not requested:
        return render(seed), seed, None
    settings = quality_policy(policy or {}, samples, external=bool(requested))
    refill = settings["mode"] == "per_candidate"
    report = dict(**settings, attempts=[], accepted=[], acceptedCount=0, totalSamples=0, passed=False)
    accepted = []
    start = monotonic()
    for i in range(settings["maxAttempts"]):
        size = samples
        if i and refill:
            size = min(samples, settings["maxTotalSamples"] - report["totalSamples"],
                       settings["targetAccepted"] - len(accepted))
            if size <= 0:
                report["stopReason"] = "sample_budget"
                break
            if settings["maxSeconds"] is not None and monotonic() - start >= settings["maxSeconds"]:
                report["stopReason"] = "time_budget"
                break
        current = (seed + i) % 2**32
        batch = render(current, size) if refill else render(current)
        if len(batch) != size:
            raise ValueError("Unexpected number of motion candidates")
        metrics = [measure(data, edit, ground=settings["groundMetres"]) for data in batch]
        failures = [[key for key, bound in settings["limits"].items()
                     if row[key] is None or row[key] > bound or insufficient_contact(row, key)] for row in metrics]
        attempt = dict(seed=current, metrics=metrics, failedLimits=failures)
        if requested:
            attempt["decisions"] = []
            for sample, rejected in zip(batch, failures):
                decision, gates = candidate_checks(sample, requested, fps, edit=edit, ground=settings["groundMetres"])
                attempt["decisions"].append(decision)
                rejected.extend(gates)
            del sample
        passed = not any(failures)
        attempt["passed"] = passed
        report["attempts"].append(attempt)
        report["totalSamples"] += size
        if passed or refill:
            for index, sample in enumerate(batch):
                if failures[index]:
                    continue
                # A single sliced view otherwise keeps every rejected tensor in its batch alive.
                accepted.append(sample if passed else {k: v.copy() for k, v in sample.items()})
                report["accepted"].append(dict(seed=current, batch=i+1, sample=index+1, batchSize=size))
            del sample
            report["acceptedCount"] = len(accepted)
            if len(accepted) >= settings["targetAccepted"]:
                report.update(passed=True, stopReason="target_met")
                break
        del batch
    report.setdefault("stopReason", "attempt_budget")
    report["elapsedMs"] = int((monotonic() - start)*1000)
    if not accepted:
        raise QualityRejected(report)
    return accepted, report["accepted"][0]["seed"], report
