"""Independent pose and splice measurements against a pinned, source-rate SOMA master."""
from copy import deepcopy
from pathlib import PurePosixPath

from motion_library import npz
from motion_quality import ANALYSIS_MAX_FRAMES

FPS = 30
RIG = "somaskel77"
TYPES = ("fullbody", "left-hand", "right-hand", "left-foot", "right-foot")
ORDERS = ("source_then_target", "target_then_source")
FRAME = {"type": "integer", "minimum": 0, "maximum": ANALYSIS_MAX_FRAMES-1}
VELOCITY = "maxVelocityGapMetresPerSecond"
ANGULAR = "maxAngularGapDegreesPerSecond"
ROTATION = "maxRotationDegrees"
JOIN = {
    "type": "object", "additionalProperties": False, "required": ["order", VELOCITY],
    "properties": {"order": {"type": "string", "enum": list(ORDERS)},
                   VELOCITY: {"type": "number", "minimum": 0, "maximum": 1000},
                   ANGULAR: {"type": "number", "minimum": 0, "maximum": 21600}},
    "description": "Compare one incoming frame interval with one outgoing interval in the requested order. "
                   "Full-body joins also require a bound on the parent-frame angular velocity difference.",
}
KEY = {
    "type": "object", "additionalProperties": False,
    "required": ["type", "sourceFrame", "targetFrame", "maxDistanceMetres"],
    "properties": {"type": {"type": "string", "enum": list(TYPES)}, "sourceFrame": FRAME, "targetFrame": FRAME,
                   "maxDistanceMetres": {"type": "number", "minimum": 0, "maximum": 10},
                   ROTATION: {"type": "number", "minimum": 0, "maximum": 180}, "join": JOIN},
    "if": {"properties": {"type": {"const": "fullbody"}}},
    "then": {"required": [ROTATION], "properties": {"join": {"required": [ANGULAR]}}},
    "else": {"not": {"required": [ROTATION]}, "properties": {"join": {"not": {"required": [ANGULAR]}}}},
}
PIN_TARGETS = {
    "type": "object", "additionalProperties": False, "required": ["source", "keys"],
    "properties": {"source": {"type": "string", "minLength": 1},
                   "keys": {"type": "array", "minItems": 1, "maxItems": 16, "items": KEY}},
    "description": "Check 1–16 absolute frame pairs on 30 fps SOMA 77 masters. Full body compares all "
                   "world-space joints and all local rotations. Hand and foot checks use palm or ankle positions.",
}


def _bound(value, high):
    return type(value) in (float, int) and 0 <= value <= high


def validate(spec):
    """Reject ambiguous keys before starting a worker. The plugin resolves the authorized path."""
    if not isinstance(spec, dict) or set(spec) != {"source", "keys"}:
        raise ValueError("Expected one pin source and its keys")
    source, entries = spec["source"], spec["keys"]
    if (not npz(source) or PurePosixPath(source).name.lower() == ".npz"
            or any(s in source for s in ("\\", ":", "\x00")) or any(k in ("", ".", "..") for k in source.split("/"))):
        raise ValueError("Pin source must be a relative NPZ path")
    if not isinstance(entries, list) or not 1 <= len(entries) <= 16:
        raise ValueError("Use 1–16 pin target keys")
    frames = {}
    for key in entries:
        if (not isinstance(key, dict) or set(key)-set(KEY["properties"]) or key.get("type") not in TYPES
                or any(type(key.get(k)) is not int or not 0 <= key[k] <= FRAME["maximum"]
                       for k in ("sourceFrame", "targetFrame"))
                or not _bound(key.get("maxDistanceMetres"), 10)):
            raise ValueError("Invalid pose pin type, frames or maximum distance")
        whole = key["type"] == "fullbody"
        if (ROTATION in key) != whole or whole and not _bound(key[ROTATION], 180):
            raise ValueError("Only full-body pins require a maximum local angle")
        used = frames.setdefault(key["targetFrame"], set())
        if key["type"] in used or "fullbody" in used or whole and used:
            raise ValueError("Duplicate or overlapping pose pins at the same target frame")
        used.add(key["type"])
        if "join" in key:
            join = key["join"]
            if (not isinstance(join, dict) or set(join)-set(JOIN["properties"]) or join.get("order") not in ORDERS
                    or not _bound(join.get(VELOCITY), 1000) or (ANGULAR in join) != whole
                    or whole and not _bound(join[ANGULAR], 21600)):
                raise ValueError("Invalid pin join direction or velocity limits")


def _signature(sk):
    """Bind channel names and parent ordering, not just matching array widths."""
    if getattr(sk, "name", None) != RIG:
        return None
    try:
        names = tuple(sk.bone_order_names)
        parents = tuple(sk.joint_parents.tolist())
        if len(names) == len(parents) == len(set(names)) == 77:
            return names, parents
    except (AttributeError, TypeError, ValueError):
        pass
    return None


def _neighbour(key, source):
    """Offset relative to the anchor. The earlier clip owns the incoming interval."""
    if "join" not in key:
        return 0
    first = key["join"]["order"] == "source_then_target"
    return -1 if source == first else 1


def _increments(old, new):
    # Express both angular velocities in their corresponding parent axes.
    # Subtracting absolute rotation vectors fails across the +/-pi branch.
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(new @ old.swapaxes(-1, -2)).as_rotvec()


def _arrays(data):
    import numpy as np
    if not isinstance(data, dict):
        return None
    p, r, xyz = (data.get(k) for k in ("root_positions", "local_rot_mats", "posed_joints"))
    if any(not isinstance(a, np.ndarray) or a.dtype.kind != "f" for a in (p, r, xyz)):
        return None
    if (p.ndim != 2 or p.shape[1:] != (3,) or not len(p)
            or r.shape != (len(p), 77, 3, 3) or xyz.shape != (len(p), 77, 3)):
        return None
    return p, r, xyz, data.get("global_rot_mats")


def _feature(arrays, frame, neighbour, group, sk):
    """Copy only the requested contact or body and one optional adjacent interval."""
    import numpy as np
    from motion_quality import effector_index, uses_palm, PALM
    ids = [frame, frame+neighbour] if neighbour else [frame]
    p, rotations, xyz = (a[ids].astype(float, copy=False) for a in arrays[:3])
    if (not all(np.isfinite(a).all() for a in (p, rotations, xyz))
            or np.abs(p).max() > 1e4 or np.abs(xyz).max() > 1e5 or np.abs(rotations).max() > 1.01
            or np.abs(rotations.swapaxes(-1, -2) @ rotations - np.eye(3)).max() > .002
            or np.linalg.det(rotations).min() < .998):
        return None
    offset = None
    if group != "fullbody":
        joint = effector_index(sk, group)
        xyz = xyz[:, joint:joint+1]
    if uses_palm(sk, group):
        world = arrays[3]
        if not isinstance(world, np.ndarray) or world.shape != arrays[1].shape or world.dtype.kind != "f":
            return None
        offset = world[ids, joint:joint+1] @ PALM[group.split("-")[0]]
        if not np.isfinite(offset).all():
            return None
    velocity = angular = None
    if neighbour:
        a, b = (1, 0) if neighbour < 0 else (0, 1)
        # Difference rotation offsets separately so a constant hand orientation adds exactly zero speed.
        velocity = ((xyz[b]-xyz[a])+(offset[b]-offset[a] if offset is not None else 0.))*FPS
        if group == "fullbody":
            angular = _increments(rotations[a], rotations[b])*FPS
    return xyz[0] if offset is None else xyz[0]+offset[0], rotations[0] if group == "fullbody" else None, velocity, angular


def prepare(spec):
    """Load a verified relative NPZ and compute source FK once for at most 32 samples."""
    from compose import load_clip, skeleton
    from motion_hyperlink import sha256
    from motion_quality import estimated_source, pose_tracks
    from plugin import source
    validate(spec)
    path = spec["source"]
    if estimated_source(path):
        raise ValueError("Pin source must have observed SOMA 77 rotations")
    digest = sha256(source(path, {".npz"}))
    r, p, meta = load_clip(dict(source=path, sourceFps=FPS), analysis=True)
    sk = skeleton(r.shape[1])
    rig = _signature(sk)
    if rig is None or meta["sourceFps"] != FPS:
        raise ValueError("Pin source must be a 30 fps SOMA 77 master")
    keys = deepcopy(spec["keys"])
    required = set()
    for key in keys:
        frame = key["sourceFrame"]
        adjacent = frame+_neighbour(key, True)
        if frame >= len(p) or not 0 <= adjacent < len(p):
            raise ValueError("Source pin or its join neighbour lies outside the clip")
        required.update((frame, adjacent))
    indices = sorted(required)
    local = {frame: i for i, frame in enumerate(indices)}
    arrays = _arrays(pose_tracks(r[indices], p[indices], sk, FPS))
    if arrays is None:
        raise ValueError("Invalid source FK for pose pins")
    features = []
    for key in keys:
        # Neighbours are adjacent in the sorted unique subset as well.
        feature = _feature(arrays, local[key["sourceFrame"]], _neighbour(key, True), key["type"], sk)
        if feature is None:
            raise ValueError("Invalid source pose for pin target")
        features.append((key, feature))
    summary = dict(sourceSha256=digest, frames=len(p), fps=FPS, skeleton=RIG, keys=deepcopy(keys))
    return (rig, tuple(features)), summary


def _missing(reason):
    return dict(status="inconclusive", distanceMetres=None, rotationDegrees=None,
                velocityGapMetresPerSecond=None, angularGapDegreesPerSecond=None, reason=reason)


def _difference(key, first, second):
    import numpy as np
    def peak(vectors):
        return float(np.linalg.norm(vectors, axis=-1).max())
    distance = peak(second[0]-first[0])
    angle = linear = angular = None
    passed = distance <= key["maxDistanceMetres"]
    if first[1] is not None:
        angle = min(180., float(np.degrees(peak(_increments(first[1], second[1])))))
        passed &= angle <= key[ROTATION]
    if "join" in key:
        linear = peak(second[2]-first[2])
        passed &= linear <= key["join"][VELOCITY]
        if first[3] is not None:
            angular = float(np.degrees(peak(second[3]-first[3])))
            passed &= angular <= key["join"][ANGULAR]
    return dict(status="passed" if passed else "failed", distanceMetres=distance, rotationDegrees=angle,
                velocityGapMetresPerSecond=linear, angularGapDegreesPerSecond=angular, reason=None)


def compare(prepared, data, sk, *, estimated, rate=FPS):
    """Check one source-rate FK candidate. Missing evidence never passes a numerical gate."""
    signature, features = prepared
    if estimated:
        return [_missing("estimated_source") for _ in features]
    if rate != FPS:
        # Absolute frame pairs and per-second gaps are defined at 30 fps only.
        return [_missing("unsupported_rate") for _ in features]
    if _signature(sk) != signature:
        return [_missing("unsupported_rig") for _ in features]
    arrays = _arrays(data)
    if arrays is None:
        return [_missing("missing_evidence") for _ in features]
    rows = []
    for key, feature in features:
        frame = key["targetFrame"]
        neighbour = _neighbour(key, False)
        if frame >= len(arrays[0]):
            rows.append(_missing("outside_clip"))
        elif not 0 <= frame+neighbour < len(arrays[0]):
            rows.append(_missing("missing_neighbour"))
        else:
            value = _feature(arrays, frame, neighbour, key["type"], sk)
            rows.append(_missing("missing_evidence") if value is None else _difference(key, feature, value))
    return rows


METRIC = "pinTargets"
STATUSES = ("passed", "failed", "inconclusive")
REASONS = ("outside_clip", "missing_neighbour", "missing_evidence", "estimated_source", "unsupported_rig",
           "unsupported_rate")
_QUANTITIES = (("distanceMetres", "maxDistanceMetres"), ("rotationDegrees", ROTATION),
               ("velocityGapMetresPerSecond", VELOCITY), ("angularGapDegreesPerSecond", ANGULAR))


def _limits(key):
    join = key.get("join", {})
    return {name: (key if bound in key else join).get(bound) for name, bound in _QUANTITIES}


def _frames(key):
    """Candidate frames a reviewer should inspect, including the compared join interval."""
    frame = key["targetFrame"]
    neighbour = _neighbour(key, False)
    return [min(frame, frame+neighbour), max(frame, frame+neighbour)+1]


def gates(rows, keys):
    """One audition issue per key that did not pass. Values stay in the units of the bound."""
    for index, (row, key) in enumerate(zip(rows, keys)):
        if row["status"] == "inconclusive":
            # Like other missing evidence, no frame range: it may lie outside the candidate.
            yield dict(metric=METRIC, pin=index, action="missing_evidence", value=None, limit=None, frames=None)
        elif row["status"] == "failed":
            limits = _limits(key)
            quantity = next(name for name, _ in _QUANTITIES
                            if row[name] is not None and limits[name] is not None and row[name] > limits[name])
            yield dict(metric=METRIC, pin=index, quantity=quantity, action="review_pose_pin", value=row[quantity],
                       limit=limits[quantity], frames=_frames(key))


def _expected_row(row, key, frames):
    """Recompute a row's status from its own numbers, the requested bounds and the candidate length."""
    import math
    if not isinstance(row, dict) or set(row) != {"status", "reason", *(n for n, _ in _QUANTITIES)}:
        return None
    target, neighbour = key["targetFrame"], key["targetFrame"]+_neighbour(key, False)
    inside, adjacent = target < frames, 0 <= neighbour < frames
    if row["status"] == "inconclusive":
        reason = row["reason"]
        ok = (reason in REASONS and all(row[name] is None for name, _ in _QUANTITIES)
              and (reason != "outside_clip" or not inside)
              and (reason != "missing_neighbour" or inside and not adjacent))
        return "inconclusive" if ok else None
    if row["reason"] is not None or not inside or not adjacent:
        return None
    limits = _limits(key)
    for name, _ in _QUANTITIES:
        value = row[name]
        required = limits[name] is not None
        if (value is None) == required:
            return None
        if value is not None and (type(value) is not float or not math.isfinite(value) or math.copysign(1., value) < 0
                                  or name == "rotationDegrees" and value > 180):
            return None
    over = any(row[name] is not None and row[name] > limits[name] for name, _ in _QUANTITIES)
    return "failed" if over else "passed"


_ISSUE = ("metric", "action", "value", "limit", "pin", "quantity", "frames")


def verify(args, result, hashes):
    """Validate the pose-pin part of an audition receipt before it is published."""
    spec = args["criteria"][METRIC]
    validate(spec)
    summary = result.get(METRIC)
    if (not isinstance(summary, dict) or set(summary) != {"sourceSha256", "frames", "fps", "skeleton", "keys"}
            or summary["sourceSha256"] != hashes.get(spec["source"]) or summary["keys"] != spec["keys"]
            or summary["fps"] != FPS or summary["skeleton"] != RIG or type(summary["frames"]) is not int
            or any(not k["sourceFrame"] < summary["frames"]
                   or not 0 <= k["sourceFrame"]+_neighbour(k, True) < summary["frames"] for k in spec["keys"])):
        raise ValueError("Pose pins disagree with the bound pin source")
    for row in result["candidates"]:
        values = row["metrics"].get(METRIC)
        if (values is None and not row["metrics"] and set(row["checks"]) <= {"phases"} and row["eligible"] is False
                and row["status"] in ("failed", "inconclusive") and row["issues"]
                and row["issues"][0].get("action") == "missing_evidence" and row["issues"][0].get("metric") != METRIC
                and all(issue.get("metric") != METRIC for issue in row["issues"])
                and type(row["issueCount"]) is int and row["issueCount"] >= len(row["issues"])
                and ("phases" in row) == ("phases" in args)
                and ("phases" in args or row["status"] == "inconclusive" and len(row["issues"]) == 1
                     and row["issueCount"] == 1)):
            # A target, route or phase observation was outside this candidate (TargetWindowError):
            # the worker has no report, so no pin was evaluated or passed. Phase rows attached
            # afterwards may add their own issues, checks and a failed status.
            continue
        if not isinstance(values, list) or len(values) != len(spec["keys"]) or type(row.get("frames")) is not int:
            raise ValueError("Missing pose pin evidence")
        statuses = [_expected_row(value, key, row["frames"]) for value, key in zip(values, spec["keys"])]
        if None in statuses or statuses != [value["status"] for value in values]:
            raise ValueError("Pose pin evidence disagrees with its bounds")
        criteria = row["checks"].get("criteria")
        if ("failed" in statuses and (criteria != "failed" or row["status"] != "failed" or row["eligible"])
                or "inconclusive" in statuses and (criteria == "passed" or row["status"] not in ("failed", "inconclusive")
                                                    or row["eligible"])):
            raise ValueError("Pose pin gate disagrees with the audition result")
        # Issues are truncated to three after scene and analysis issues. Every pin issue that
        # remains must be one the bounds produce, and none may be missing when nothing was cut.
        expected = [{k: v for k, v in issue.items() if k in _ISSUE} for issue in gates(values, spec["keys"])]
        present = [{k: v for k, v in issue.items() if k in _ISSUE}
                   for issue in row["issues"] if issue.get("metric") == METRIC]
        if (type(row["issueCount"]) is not int or row["issueCount"] < len(row["issues"])
                or row["issueCount"] < len(expected) or any(issue not in expected for issue in present)
                or len(present) != len({repr(issue) for issue in present})
                or row["issueCount"] == len(row["issues"]) and len(present) != len(expected)):
            raise ValueError("Pose pin issues disagree with the evidence")
