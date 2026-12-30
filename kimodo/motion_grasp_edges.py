"""Off-grip evidence for a proposed edit. The review band describes proximity, not force."""
import numpy as np

import motion_grasp as grasp

LIMIT = 12
ROUND_OFF = .0005                       # half a millimetre for changes to existing intrusions
STATES = ("deep", "near", "away")


def _intervals(holds, n):
    """Pair each free frame with its nearest pickup or release, never count a frame twice."""
    previous = None
    for a, b in sorted(holds):
        split = 0 if previous is None else (previous+a+1)//2
        if previous is not None and previous < split:
            yield previous, split, "release", previous
        if split < a:
            yield split, a, "approach", a
        previous = b
    if previous is not None and previous < n:
        yield previous, n, "release", previous


def _state(d):
    return np.where(d < -grasp.REVIEW, 0, np.where(d > grasp.REVIEW, 2, 1))


def _windows(name, hand, start, phase, hold_frame, old, new):
    """Contiguous runs. Keep unchanged proximity as evidence, especially lingering after release."""
    left, right = _state(old), _state(new)
    blocked = (right == 0) & ((left != 0) | (new < old-ROUND_OFF))
    changed = (left[1:] != left[:-1]) | (right[1:] != right[:-1]) | (blocked[1:] != blocked[:-1])
    bounds = np.r_[0, np.flatnonzero(changed)+1, len(new)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if left[a] == right[a] == 2:
            continue
        peak = a+new[a:b].argmin()
        row = dict(object=name, joint=hand, startFrame=int(start+a), endFrame=int(start+b),
                   phase=phase, holdFrame=hold_frame, beforeState=STATES[left[a]], state=STATES[right[a]],
                   frame=int(start+peak), beforeMetres=round(float(old[peak]), 6), signedMetres=round(float(new[peak]), 6),
                   beforeInsideFrames=int((old[a:b] < 0).sum()), insideFrames=int((new[a:b] < 0).sum()))
        # A veto must never be omitted. Then show deep, changed and long release intervals first.
        rank = (not blocked[a], right[a] != 0, left[a] == right[a], phase != "release", int(a-b), start+a)
        yield rank, row


def _report(windows):
    ranked = sorted(windows, key=lambda pair: pair[0])
    return dict(reviewMetres=grasp.REVIEW, changes=[row for _, row in ranked[:LIMIT]], omitted=max(0, len(ranked)-LIMIT))


def check(result, first, trial, parts):
    """Protect the rest of the take, including inter-key motion and the other hand at an exchange."""
    import motion_grasp_offset as offset
    pairs = {}
    for name, hand, a, b in first.study.holds:
        if hand in parts:
            pairs.setdefault((name, hand), []).append((a, b))
    windows = []
    for (name, hand), holds in pairs.items():
        series = [take.study.measure(name, hand) for take in (first, trial)]
        if any(s is None for s in series):
            return "Cannot measure the free hand against the held object's collision parts."
        for a, b, phase, hold_frame in _intervals(holds, first.stage.n):
            samples = [grasp._series(take.stage, name, hand, a, b, s["parts"])
                       for take, s in zip((first, trial), series)]
            if any(s is None for s in samples):
                return "The pickup or release could not be measured."
            windows.extend(_windows(name, hand, a, phase, hold_frame, *(s["gap"] for s in samples)))
    result["outsideHolds"] = report = _report(windows)
    if any(not rank[0] for rank, _ in windows):
        hit = report["changes"][0]
        return (f"At frame {hit['frame']} the {hit['joint']} would penetrate {hit['object']} by "
                f"{-hit['signedMetres']*1000:.1f} mm outside the hold. Adjust its {hit['phase']} around frame {hit['holdFrame']}.")
    if not offset._clear(first.stage, trial.stage, parts, external=True):
        return "The changed hand or arm would go deeper into the body or scenery."
