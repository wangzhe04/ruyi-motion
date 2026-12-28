"""Translation-only carried prop checks for CPU audition. Axes stay fixed in world space."""
from motion_space import XYZ, _EPS, _segment_distance


ANCHORS = ("both-hands", "left-hand", "right-hand")
SCHEMA = dict(
    type="object", additionalProperties=False, required=["anchor", "sizeMetres", "obstacles"],
    description="Y-up box translated by a palm or the midpoint of both palms. Full box dimensions and "
                "world-space offset in metres. Check static AABBs over [startFrame,endFrame), including "
                "linear motion between keys. Grip distance is a separate test. No rotation or finger model.",
    properties=dict(
        anchor=dict(type="string", enum=list(ANCHORS)),
        sizeMetres=dict(type="array", minItems=3, maxItems=3,
                        items=dict(type="number", exclusiveMinimum=0, maximum=10)),
        offsetMetres=dict(type="array", minItems=3, maxItems=3,
                          items=dict(type="number", minimum=-10, maximum=10)),
        toleranceMetres=dict(type="number", minimum=0, maximum=.25),
        startFrame=dict(type="integer", minimum=0, maximum=9599),
        endFrame=dict(type="integer", minimum=1, maximum=9600),
        obstacles=dict(type="array", minItems=1, maxItems=24,
                       items=dict(type="object", additionalProperties=False, required=["boxMin", "boxMax"],
                                  properties=dict(boxMin=XYZ, boxMax=XYZ)))))


def _xyz(vector, limit, *, size=False):
    return (isinstance(vector, (list, tuple)) and len(vector) == 3 and
            all(type(n) in (float, int) and -limit <= n <= limit and (not size or n > 0) for n in vector))


def validate(bound):
    if (not isinstance(bound, dict) or set(bound) - SCHEMA["properties"].keys()
            or bound.get("anchor") not in ANCHORS or not _xyz(bound.get("sizeMetres"), 10, size=True)
            or not _xyz(bound.get("offsetMetres", (0, 0, 0)), 10)):
        raise ValueError("Invalid carriedBox anchor, dimensions or world offset")
    start, end, tolerance = bound.get("startFrame", 0), bound.get("endFrame", 9600), bound.get("toleranceMetres", 0.)
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= 9600
            or type(tolerance) not in (float, int) or not 0 <= tolerance <= .25):
        raise ValueError("Invalid carriedBox window or tolerance")
    boxes = bound.get("obstacles")
    if not isinstance(boxes, list) or not 1 <= len(boxes) <= 24:
        raise ValueError("Expected 1 to 24 carriedBox obstacles")
    for box in boxes:
        if (not isinstance(box, dict) or set(box) != {"boxMin", "boxMax"}
                or not all(_xyz(box[key], 10000) for key in box)
                or any(a >= b for a, b in zip(box["boxMin"], box["boxMax"]))):
            raise ValueError("Invalid carriedBox obstacle bounds")


def trajectory(data, sk, bound):
    """Return the requested source-frame centers, or no evidence for an incomplete window."""
    import numpy as np
    from motion_quality import effector_index, target_points
    validate(bound)
    frames = len(data["root_positions"])
    start, end = bound.get("startFrame", 0), bound.get("endFrame", frames)
    if not (0 <= start < end <= frames <= 9600):
        return None
    xyz = data.get("posed_joints")
    if xyz is None:
        return None
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 3 or xyz.shape[0] != frames or xyz.shape[2] != 3:
        return None
    hands = ANCHORS[1:] if bound["anchor"] == "both-hands" else [bound["anchor"]]
    try:
        ids = [effector_index(sk, joint) for joint in hands]
        samples = np.stack([target_points(data, sk, joint, slice(start, end)) for joint in hands], axis=1)
    except (KeyError, AttributeError, IndexError, TypeError, ValueError):
        return None
    if len(set(ids)) != len(ids) or any(i < 0 or i >= xyz.shape[1] for i in ids):
        return None
    if not np.isfinite(samples).all():
        return None
    return samples.mean(axis=1) + bound.get("offsetMetres", (0, 0, 0))


def measure(data, sk, bound):
    """Measure maximum minimum separating translation, including crossings between frames.

    For two axis-aligned boxes the moving center penetrates the fixed box expanded
    by the carried half-extents exactly when they overlap. Signed segment distance
    gives both maximum depth and a witness, including thin walls and point samples.
    """
    import numpy as np
    centers = trajectory(data, sk, bound)
    metrics = dict(carriedBoxPenetrationMetres=None, carriedBoxPeakFrame=None, carriedBoxPeakFraction=None,
                   carriedBoxObstacle=None, carriedBoxMeasuredFrames=0)
    if centers is None:
        return metrics
    half = np.asarray(bound["sizeMetres"], dtype=float) * .5
    start = bound.get("startFrame", 0)
    threshold = bound.get("toleranceMetres", 0.)
    metrics.update(carriedBoxPenetrationMetres=0., carriedBoxMeasuredFrames=len(centers))
    a, b = (centers[:-1], centers[1:]) if len(centers) > 1 else (centers, centers)
    low, high = np.minimum(a, b), np.maximum(a, b)
    for number, obstacle in enumerate(bound["obstacles"], 1):
        lo, hi = obstacle["boxMin"] - half, obstacle["boxMax"] + half
        possible = np.flatnonzero(((low < hi) & (high > lo)).all(axis=1))
        if not len(possible):
            continue
        dist, fractions = _segment_distance(a[possible], b[possible], lo, hi)
        i = int(dist.argmin())
        penetration = float(-dist[i])
        if penetration <= threshold + _EPS:
            penetration = min(penetration, threshold)
        if penetration <= metrics["carriedBoxPenetrationMetres"]:
            continue
        at = int(possible[i])
        fraction = 0. if np.array_equal(a[at], b[at]) else float(fractions[i])
        if fraction >= 1.:
            at, fraction = at+1, 0.
        metrics.update(carriedBoxPenetrationMetres=penetration, carriedBoxPeakFrame=start+at,
                       carriedBoxPeakFraction=fraction, carriedBoxObstacle=number)
    return metrics
