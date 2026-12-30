"""Independent mesh evidence for a hand crossing the other hand or arm.

A cut is witnessed by two triangles. A depth at one of the sampled instants is
an estimate at nearby vertices, never a bound on penetration. The display frame
must itself have a cut. A purely inter-frame event names its two neighbours.
"""
from math import ceil, floor

import numpy as np

import motion_geometry_cache
import motion_hand_cross as mesh
import motion_hand_sweep as sweep

_LIMIT = 8
_PROBES = 64


def _witness(sampler, event, budget):
    first, last = event["firstFrame"], event["lastFrame"]
    # Prefer real frames for the review sheet. A fractional sample is not
    # rounded to a frame that may be clear.
    if event["wholeFrames"]:
        a, b = ceil(first), floor(last)
        times = np.rint(np.linspace(a, b, min(b-a+1, budget)))
    else:
        times = [first]
    pair = event["joint"], event["other"]
    parts = [mesh._patch(name.split("-")[0], name.endswith("-hand"))[0] for name in pair]
    seen = sampler.sample(times, pair)
    best, at = None, first
    for i, t in enumerate(times):
        info = mesh.crossing(seen[pair[0]][i], parts[0], seen[pair[1]][i], parts[1], depth=True, scale=sampler.stage.size)
        if info and (best is None or info.get("depthEstimateMetres", 0.) > best.get("depthEstimateMetres", 0.)):
            best, at = info, float(t)
    if best is None:
        best = {k: event[k] for k in ("point", "bone", "otherBone")}
    row = dict(joint=pair[0], other=pair[1], startFrame=floor(first), endFrame=ceil(last)+1,
               firstSample=first, lastSample=last, sampledHits=event["sampledHits"], wholeFrames=event["wholeFrames"],
               sampleFrame=at, depthProbes=len(times), **best)
    if at.is_integer():
        row["frame"] = int(at)
    else:
        row["betweenFrames"] = [floor(at), ceil(at)]
    row["fix"] = ("Separate the finger paths or stagger the two wrists. Preserve intended contacts and check the approach."
                  if pair[1].endswith("hand") else
                  "Route the hand clear of the opposite arm before closing the grip. Recheck both limbs.")
    return row


@motion_geometry_cache.remember("oppositeHands")
def _report(stage, first, end):
    events, limited = [], []
    for a, b in sweep.candidates(stage, first, end):
        data = mesh.inspect(stage, a, b, depth=False)
        events.extend(data["events"])
        limited.extend(data["cappedHalfIntervals"])
    if not events and not limited:
        return {}
    result = dict(startFrame=first, endFrame=end, eventCount=len(events), events=[],
                  sampledHits=sum(x["sampledHits"] for x in events))
    if events:
        sampler = mesh.Sampler(stage)
        main = sorted(events, key=lambda x: (-x["wholeFrames"], -x["sampledHits"], x["firstFrame"]))[:_LIMIT]
        rows = [_witness(sampler, event, _PROBES//len(main)) for event in main]
        result["events"] = sorted(rows, key=lambda x: (-x.get("depthEstimateMetres", 0.), -x["sampledHits"]))
    if limited:
        result["sampling"] = dict(cappedHalfIntervals=len(limited), firstSample=limited[0],
                                  fix="Hands move fast between frames. Subdivision reached its limit. Check a slower or denser take.")
    return result


def report(stage, window=None):
    """Omit empty diagnostics. Absence of a warning is not a clearance certificate."""
    if (getattr(getattr(stage, "sk", None), "name", None) != "somaskel77" or getattr(stage, "local", None) is None
            or stage.local.shape[1] != 77):
        return {}
    first, end = window or (0, stage.n)
    if not 0 <= first < end <= stage.n:
        raise ValueError("Use a nonempty hand review window within the take.")
    return _report(stage, first, end)


def preserved(before, after):
    """A repair cannot introduce a cut, deepen a measured one or hide it in an undersampled interval."""
    old, new = (k.get("handCrossings", {}) for k in (before, after))
    if not new or new == old:
        return True
    if ("sampling" in new or new["eventCount"] > len(new["events"]) or
            new["eventCount"] > old.get("eventCount", 0) or new["sampledHits"] > old.get("sampledHits", 0)):
        return False
    for hit in new["events"]:
        if not any(prior["joint"] == hit["joint"] and prior["other"] == hit["other"]
                   and prior["firstSample"] <= hit["firstSample"] <= hit["lastSample"] <= prior["lastSample"]
                   and prior["wholeFrames"] >= hit["wholeFrames"]
                   and ("depthEstimateMetres" in prior) == ("depthEstimateMetres" in hit)
                   and prior.get("depthEstimateMetres", 0.) >= hit.get("depthEstimateMetres", 0.)-1.e-6
                   for prior in old.get("events", ())):
            return False
    return True
