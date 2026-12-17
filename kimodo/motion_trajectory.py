"""Measure the exported root against world-space XZ keys in a CPU audition."""
POINT = dict(type="object", additionalProperties=False, required=["frame", "x", "z"],
             properties=dict(frame=dict(type="integer", minimum=0, maximum=9599),
                             x=dict(type="number", minimum=-10000, maximum=10000),
                             z=dict(type="number", minimum=-10000, maximum=10000)))
SCHEMA = dict(
    type="object", additionalProperties=False, required=["points", "mode", "toleranceMetres"],
    description="Hard bound on actual NPZ root_positions XZ, in world metres with Y up. Source frames "
                "are zero-based and strictly increasing. keys checks only the specified frames. linear "
                "checks each source frame from the first through the last key against a piecewise-linear "
                "target. No recentering, heading change, smoothing or extrapolation.",
    properties=dict(points=dict(type="array", minItems=1, maxItems=64, items=POINT),
                    mode=dict(type="string", enum=["keys", "linear"]),
                    toleranceMetres=dict(type="number", minimum=0., maximum=1000.)))


def validate(bound):
    if (not isinstance(bound, dict) or set(bound) != set(SCHEMA["required"])
            or bound["mode"] not in ("keys", "linear")
            or type(bound["toleranceMetres"]) not in (int, float) or not 0 <= bound["toleranceMetres"] <= 1000
            or not isinstance(bound["points"], list) or not 1 <= len(bound["points"]) <= 64):
        raise ValueError("Invalid trajectoryXZ mode, tolerance or point count")
    previous = -1
    for point in bound["points"]:
        if (not isinstance(point, dict) or set(point) != set(POINT["required"])
                or type(point["frame"]) is not int or not previous < point["frame"] <= 9599
                or any(type(point[k]) not in (int, float) or not -10000 <= point[k] <= 10000 for k in ("x", "z"))):
            raise ValueError("trajectoryXZ needs increasing source frame numbers and finite XZ coordinates in metres")
        previous = point["frame"]


def measure(data, bound):
    """Use the original root translations supplied to FK. Never fit to the target or a cached smooth track."""
    import numpy as np
    validate(bound)
    unknown = dict(trajectoryErrorMetres=None, trajectoryPeakFrame=None, trajectoryMeasuredFrames=0)
    roots = np.asarray(data.get("root_positions"))
    points = bound["points"]
    if (roots.ndim != 2 or roots.shape[1] != 3 or roots.dtype.kind not in "fiu"
            or len(roots) <= points[-1]["frame"]):
        # Never judge just a prefix of a longer request.
        return unknown
    keys = np.array([p["frame"] for p in points])
    frames = keys if bound["mode"] == "keys" else np.arange(keys[0], keys[-1]+1)
    actual = roots[frames][:, [0, 2]].astype(float)
    if not np.isfinite(actual).all():
        return unknown
    target = np.column_stack([np.interp(frames, keys, [p[k] for p in points]) for k in ("x", "z")])
    error = np.hypot(*(actual-target).T)
    peak = int(error.argmax())  # first worst frame, even when tied or the error is zero
    return dict(trajectoryErrorMetres=float(error[peak]), trajectoryPeakFrame=int(frames[peak]),
                trajectoryMeasuredFrames=len(frames))
