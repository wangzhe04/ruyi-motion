"""Screen-space left/right consistency for short, single-person reference clips.

A projected shoulder/hip line can switch sign either because the detector
exchanges labels or because the subject turns. Absolute anatomical identity
is not observable from a monocular projection. Return evidence for review.
"""
import numpy as np

SWAP = np.array([0, 1, 2, 6, 7, 8, 3, 4, 5, 12, 13, 14, 9, 10, 11])


def _projection(poses, confidence):
    # X is screen right, Z screen up, Y the detector's relative depth.
    projected = poses[:, :, [0, 2]]
    up = projected[:, 1] - projected[:, 0]
    torso = np.linalg.norm(up, axis=1)
    finite = np.isfinite(poses).all(axis=(1, 2)) & np.isfinite(confidence).all(axis=1)
    tracked = finite & (torso > 1e-6) & (confidence[:, 0] >= .35)
    size = np.where(tracked, torso, 1.)
    right = up[:, ::-1] * [1, -1] / size[:, None]

    def span(a, b):
        return np.sum((projected[:, a] - projected[:, b]) * right, axis=1) / size

    shoulder, hip = span(3, 6), span(9, 12)
    observed = tracked & (confidence[:, [3, 6, 9, 12]].min(axis=1) >= .35)
    wide = observed & (np.abs(shoulder) > .17) & (np.abs(hip) > .065) & (shoulder * hip > 0)
    weight = np.where(wide, np.minimum(1., np.minimum(abs(shoulder) / .35, abs(hip) / .18)), 0.)
    side = np.where(tracked, np.sign(shoulder + hip), 0.)

    # Only discount contradictory anchors. In an ordinary bent leg the knee
    # projects forward of its hip-ankle chord. This is a weak depth cue, not a
    # condition on walking, a pose limit, or a reason to override consensus.
    knees = ((poses[:, [9, 12], 1] + poses[:, [11, 14], 1]) * .5 - poses[:, [10, 13], 1])
    visible = confidence[:, 9:].min(axis=1) >= .35
    bend = np.where(tracked & visible, np.clip(knees.mean(axis=1) / (.38 * size), -1, 1), 0.)
    vote = weight * (side + bend) * .5
    return tracked, observed, shoulder, hip, weight, side, vote


def _regions(observed, shoulder, hip, weight, fps):
    # A real turn passes through a narrowed projection. Do not permit an
    # isolated label jump on a broad torso to start a new orientation.
    narrow = observed & (abs(shoulder) < .23) & (abs(hip) < .14)
    candidates = []
    minimum = max(1.5, min(len(observed) * .18, fps * .1))
    # Use an odd local majority on each side. The last readable landmark
    # before a profile is especially vulnerable to a detector label flip.
    window = max(3, round(.15 * fps))
    if window % 2 == 0:
        window += 1
    for first, end in np.flatnonzero(np.diff(np.r_[False, narrow | ~observed, False])).reshape(-1, 2):
        if first == 0 or end == len(observed):
            continue
        left, right = np.flatnonzero(weight[:first]), np.flatnonzero(weight[end:])
        if not left.size or not right.size:
            continue
        before = np.sign(shoulder[left[-window:]]).sum()
        after = np.sign(shoulder[end + right[:window]]).sum()
        if before * after >= 0:
            continue
        if end - first < max(2, round(.08 * fps)) or not narrow[first:end].any():
            # A fast turn can have just one profile sample, even a missing
            # one. Require both approach and recovery, not a single spike.
            if first < 2 or end + 1 >= len(observed):
                continue
            approach = [first - 2, first - 1, end, end + 1]
            a, b, c, d = np.abs(shoulder[approach])
            if not (observed[approach].all() and b < .8 * a and c < .8 * d and max(b, c) < .55):
                continue
        candidates.append((end - first, (first + end) // 2))
    # Repeated sign flicker while nearly side-on is not a series of turns.
    # Prefer sustained narrowing, with broad evidence on each side.
    cuts = [0, len(observed)]
    for _, mid in sorted(candidates, reverse=True):
        i = np.searchsorted(cuts, mid)
        if min(weight[cuts[i - 1]:mid].sum(), weight[mid:cuts[i]].sum()) >= minimum:
            cuts.insert(i, mid)
    return list(zip(cuts, cuts[1:]))


def _continuity(points, previous):
    direct = np.linalg.norm(points - previous, axis=1)
    flipped = np.linalg.norm(points[SWAP] - previous, axis=1)
    return np.median(flipped[3:]) < np.median(direct[3:]) * .45 and (flipped < direct).sum() >= 8


def stabilize_video(poses, confidence, facing="auto", *, fps=30, evidence=None):
    """Relabel bilateral pairs and their confidences in-place, without mirroring coordinates."""
    if facing not in ("auto", "front", "back"):
        raise ValueError("invalid_facing")
    tracked, observed, shoulder, hip, weight, side, vote = _projection(poses, confidence)
    reliable = weight > 0
    regions = _regions(observed, shoulder, hip, weight, fps)
    anchors = np.flatnonzero(reliable)
    target = np.zeros(len(poses))
    ambiguous = False
    previous = 0
    for a, b in regions:
        part = slice(a, b)
        total = weight[part].sum()
        broad = (weight[part] * side[part]).sum()
        support = vote[part].sum()
        # When depth is missing, unreliable, or inconsistent with itself,
        # broad shoulder/hip consensus still determines the projection.
        undecided = abs(support) <= .05 * total
        signed = broad if abs(broad) >= .7 * total or undecided else support
        direction = int(np.sign(signed))
        mixed = abs(broad) < .5 * total
        weak = total < min(3., .25 * (b - a)) or mixed or abs(support) < .25 * total
        ambiguous |= weak
        if total < 1.5 or direction == 0 or (previous and mixed and undecided):
            direction = previous or (int(side[anchors[0]]) if anchors.size else 0)
        target[part] = direction
        previous = direction

    available = anchors.size >= min(2, len(poses)) and reliable.mean() >= .15
    if not available:
        target[:] = 0
    # A hint about the beginning does not identify someone who only comes
    # into a readable projection after an extended profile or occlusion.
    late = available and anchors[0] > round(.25 * fps)
    guided = available and not late and facing in ("front", "back")
    conflict = guided and (target[anchors[0]] > 0) != (facing == "front")
    if conflict:
        target *= -1
    # At a true profile the projected shoulders cross. A nearest-point
    # comparison alone can exchange labels precisely there. If the broad
    # frames on both sides of a turn agree on label parity, carry it through.
    parity = np.full(len(poses), -1, dtype=np.int8)
    if available:
        parity[anchors] = target[anchors] != side[anchors]
        for left, right in zip(anchors, anchors[1:]):
            if target[left] != target[right] and parity[left] == parity[right]:
                parity[left + 1:right] = parity[left]
    last = prior = None
    corrections = 0
    for i in np.flatnonzero(tracked):
        relative = (poses[i] - poses[i, 0])[:, [0, 2]]
        if parity[i] >= 0:
            exchange = parity[i]
        else:
            exchange = last is not None and i - last <= max(1, round(.1 * fps)) and _continuity(relative, prior)
        if exchange:
            poses[i] = poses[i, SWAP]
            confidence[i] = confidence[i, SWAP]
            relative = relative[SWAP]
            corrections += 1
        prior, last = relative, i

    if evidence is not None:
        status = ("side_view" if not available else "guided" if guided else
                  "ambiguous" if ambiguous or late else "estimated")
        initial = "unknown" if not available or late else "front" if target[anchors[0]] > 0 else "back"
        crossings = int(np.count_nonzero(np.diff(target)))
        evidence.update(requested=facing, status=status, initialFacing=initial,
                        reviewRequired=bool(not available or late or ambiguous or conflict
                                            or crossings or reliable.mean() < .8),
                        correctionFrames=corrections, unreliableFrames=int((~reliable).sum()),
                        projectionCrossings=crossings)
    return corrections


def smooth_tracks(xyz, confidence, fps):
    """Robust, centered local linear fits after gap checks, with no phase delay.

    A local median suppresses tracker spikes. Confidence reduces the influence
    of filled samples. Endpoints use one-sided fits to preserve linear travel.
    """
    if len(xyz) < 5:
        return
    torso = np.median(np.linalg.norm((xyz[:, 1] - xyz[:, 0])[:, [0, 2]], axis=1))
    if torso < 1e-6:
        return
    radius = max(2, round(.1 * fps))
    original = xyz.copy()
    for i in range(len(xyz)):
        a, b = max(0, i - radius), min(len(xyz), i + radius + 1)
        points = original[a:b]
        t = np.arange(a - i, b - i)[:, None]
        weight = np.exp(-.5 * (t / (.045 * fps)) ** 2) * np.clip(confidence[a:b], .1, 1.)
        delta = points - np.median(points, axis=0)
        residual = np.linalg.norm(delta[:, :, [0, 2]], axis=2)
        weight /= 1. + (residual / (.17 * torso)) ** 2
        # Intercept of the weighted least-squares fit at time i.
        w0, w1, w2 = (np.sum(weight * t**k, axis=0) for k in (0, 1, 2))
        coeff = weight * (w2 - t * w1) / (w0 * w2 - w1**2)
        xyz[i] = np.sum(points * coeff[:, :, None], axis=0)
