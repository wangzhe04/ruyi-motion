"""Which key poses to pin when a model fills in what lies between them. Standard library only, so that the planner may use it.

Six hand-keyed examples, generated again with pins at different distances, four takes each: a pin every 30 to 45 frames left the take 20 cm away from the
poses, every 15 to 30 frames 8 to 12 cm, every 5 to 8 frames 4 cm, but with twice the jitter of the hand-keyed clip. Fast actions lost their shape first.
"""
FPS = 30
ORDINARY, FAST = (15, 30), (5, 8)             # frames from one pin to the next
# Metres per second of a hand or foot against the hips, and degrees per second of the hips, from which an action is fast. A walk swings its feet with 3.
PACE, SPIN = 3.5, 200.
SAY = f"One pin every {ORDINARY[0]} to {ORDINARY[1]} frames, every {FAST[0]} to {FAST[1]} where it is fast."


def spread(frames, fast=(), keep=()):
    """Of these key frames the ones to pin: as far apart as the pace allows. fast are [first, end) windows of quick action, keep are frames to prefer,
    because something is touched, taken or let go there. They may lie closer together, but not as close as in a fast action."""
    frames, keep = sorted(set(frames)), set(keep)
    if len(frames) < 3:
        return frames
    pace = lambda a, b: FAST if any(first < b and a < end for first, end in fast) else ORDINARY  # noqa: E731
    chosen = [frames[0]]
    while chosen[-1] != frames[-1]:
        last = chosen[-1]
        ahead = [f for f in frames if f > last]
        near = [f for f in ahead if f-last <= pace(last, f)[1]] or ahead[:1]
        chosen.append(max([f for f in near if f in keep and f-last >= FAST[1]] or near))
    # The end is always pinned. A pin right before it is one too many.
    if len(chosen) > 2 and chosen[-1]-chosen[-2] < pace(*chosen[-2:])[0] and chosen[-1]-chosen[-3] <= pace(chosen[-3], chosen[-1])[1]:
        del chosen[-2]
    return chosen


def fast_parts(tracks, names, size=1.):
    """[first, end) of the frames in which a hand or foot is quick against the hips, or the whole body turns over. tracks of a solved take."""
    import numpy as np
    xyz, spin = np.asarray(tracks["posed_joints"], float)*size, np.asarray(tracks["global_rot_mats"], float)
    hips = names.index("Hips")
    ends = [names.index(side+part) for side in ("Left", "Right") for part in ("Hand", "Foot")]
    seen = np.einsum("nji,nkj->nki", spin[:, hips], xyz[:, ends]-xyz[:, [hips]])
    turning = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", spin[:-1, hips], spin[1:, hips])-1)/2, -1., 1.)))*FPS
    quick = np.r_[False, (np.linalg.norm(np.diff(seen, axis=0), axis=-1)*FPS > PACE*size).any(axis=1) | (turning > SPIN)]
    edges = np.flatnonzero(np.diff(np.r_[False, quick, False])).reshape(-1, 2)
    return [(max(0, int(a)-2), int(b)+2) for a, b in edges if b-a >= 2]
