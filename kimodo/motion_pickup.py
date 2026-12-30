"""Measure the very first movement of a hand prop after a visible rest.

A gap is between hand skin samples and collision parts. It does not rule out
other sources of motion, coasting after a push or contact between samples.
Reports never create a task verdict or change the solved motion.
"""
import numpy as np

from motion_grasp import BAND, REVIEW

HANDS = ("left-hand", "right-hand")
LOOK_BACK = 4
MAX_APPROACH = 120


def interval(centre, hold, window, moving, scale):
    """Only discuss a complete pickup, including the last step into the binding."""
    lo, hi = window
    if hold < 3 or hold >= hi:
        return None
    travel = np.linalg.norm(np.diff(centre[:hold+1], axis=0), axis=1)
    starts = np.flatnonzero(travel > 1.e-6*scale)
    if not len(starts):
        return None
    start = int(starts[0])
    pre = max(0, start-LOOK_BACK)
    if (start < 2 or hold-start > MAX_APPROACH or pre < lo or moving[pre:hold+1].any()
            or travel.sum() < BAND):
        return None
    return pre, start, hold


def assess(centre, span, gaps, size):
    """Summarise only fully observed edges before either hand comes into range."""
    pre, start, hold = span
    origin = start-pre
    nearest = np.minimum(*gaps)
    def reach(limit):
        found = np.flatnonzero(nearest <= limit+1.e-7)
        return pre+int(found[0]) if len(found) else hold+1
    def path_until(frame):
        return np.linalg.norm(np.diff(centre[start:frame], axis=0), axis=1).sum()
    near, loose = reach(BAND), reach(REVIEW)
    at = int(np.argmin(gaps[:, origin]))
    row = dict(startFrame=start, holdFrame=hold, endFrame=hold+1, sampledFrom=pre, hand=HANDS[at],
               gapAtStartMetres=round(float(nearest[origin]), 7), bandMetres=BAND, reviewBandMetres=REVIEW,
               travelMetres=round(float(path_until(hold+1)), 7),
               travelBeforeReachMetres=round(float(path_until(near)), 7),
               travelBeforeReviewMetres=round(float(path_until(loose)), 7))
    if near <= hold:
        row["firstReachFrame"] = near
        row["reachingHand"] = HANDS[int(np.argmin(gaps[:, near-pre]))]
    if loose <= hold:
        row["firstReviewFrame"] = loose
    # A single frame of temporal imprecision is weak evidence. Require a
    # displacement away from the initial rest, not accumulated round-off.
    if loose-start >= 3:
        offset = np.linalg.norm(centre[start:loose]-centre[start], axis=1)
        f = start+int(offset.argmax())
        if f-start >= 2 and offset.max() >= .02*size:
            row.update(reviewFrame=f, offsetMetres=round(float(offset.max()), 7),
                       leastGapMetres=round(float(nearest[origin:f-pre+1].min()), 7))
            row["fix"] = (f"At F{start} the object starts moving before either hand is within 10 mm. "
                          f"Reach it by F{start} or delay its keys. Check for a push, momentum or another driver.")
    return row


def observe(stage, thing, parts, centre, hold, window, moving):
    """One directly keyed rigid part. Compound centres and external motion are ambiguous."""
    if not thing.get("keys") or any(f["startFrame"] < hold for f in thing.get("flights", ())):
        return None
    if len(parts) != 1 or parts[0].shape not in ("box", "cylinder", "capsule"):
        return None
    span = interval(centre, hold, window, moving, stage.size)
    if span is None:
        return None
    from motion_grasp import _series
    import motion_skin
    if stage.names != motion_skin.body()["names"]:
        return None
    pre, start, hold = span
    raw = [_series(stage, thing["name"], side, pre, hold+1, parts) for side in HANDS]
    if any(v is None for v in raw):
        return None
    row = assess(centre, span, np.stack([v["gap"] for v in raw]), stage.size)
    row.update(solid=parts[0].name, object=thing["name"])
    if "reviewFrame" in row:
        step = next((f for f in (row.get("firstReachFrame"), row.get("firstReviewFrame"))
                     if f is not None), hold)
        row["samples"] = []
        for f in (start, step):
            i = f-pre
            v = min(raw, key=lambda x: x["gap"][i])
            row["samples"].append(dict(frame=f, at=v["point"][i].round(7).tolist(),
                                       gapMetres=round(float(v["gap"][i]), 7)))
    return row
