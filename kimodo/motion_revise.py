"""Bounded local regeneration. No I/O, prompts, model loads or implicit retries here."""
import numpy as np


class QualityRejected(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("Motion did not meet the numerical thresholds within the requested budget.")


def frame_count(seconds, fps):
    # Avoid truncating exact frame times such as 4.1 * 30 = 122.99999999999999.
    return int(seconds * fps + 1e-8)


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
        raise ValueError("Patch duration must match the generated frames with room for both fades")
    return start, end, blend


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
