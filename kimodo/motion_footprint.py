"""Optional six-point FK clearance, independent of the four support channels."""
import math
import operator

METRIC = "maxSixPointPenetrationMetres"
LANDMARKS = tuple(side+"-"+part for side in ("left", "right") for part in ("ankle", "toe-base", "toe-end"))


def _unavailable(ground):
    return dict(status="unavailable", points=4, minimumMetres=None, firstPeakFrame=None,
                side=None, joint=None, groundMetres=ground, maxPenetrationMetres=None)


def _indices(sk):
    """Require actual, distinct anatomical endpoints on both sides. Never extrapolate a foot."""
    import numpy as np
    if getattr(sk, "name", None) != "somaskel77":
        return None
    try:
        names = list(sk.bone_order_names)
        rest = sk.neutral_joints.numpy().astype(float)
        if len(names) != 77 or rest.shape != (77, 3):
            return None
        result = []
        for side, group in (("Left", sk.left_foot_joint_idx), ("Right", sk.right_foot_joint_idx)):
            labels = [side+k for k in ("Foot", "ToeBase", "ToeEnd")]
            if any(names.count(label) != 1 for label in labels):
                return None
            chain = [names.index(label) for label in labels]
            if list(group) != chain:
                return None
            for a, b in zip(chain, chain[1:]):
                distance = np.linalg.norm(rest[b]-rest[a])
                if (operator.index(sk.joint_parents[b]) != a or not np.isfinite(distance) or distance <= 1e-6):
                    return None
            result.extend(chain)
        return result if len(set(result)) == 6 else None
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def measure(data, sk, *, ground, offset=0, estimated=False):
    """Measure sampled heights, including both endpoints of every adjacent frame interval.

    Linear interpolation of each landmark cannot go below both endpoints.
    An editor may interpolate rotations differently or use a longer shoe.
    """
    import numpy as np
    if ground is not None and (type(ground) not in (float, int) or not -10000 <= ground <= 10000):
        raise ValueError("Invalid foot clearance ground plane")
    ids = None if estimated else _indices(sk)
    xyz = data.get("posed_joints")
    if ids is None or xyz is None:
        return _unavailable(ground)
    if (xyz.ndim != 3 or xyz.shape[1:] != (77, 3) or not len(xyz)
            or len(xyz) != len(data["root_positions"])):
        raise ValueError("Invalid foot clearance interval")
    height = xyz[:, ids, 1].astype(float)
    if not np.isfinite(height).all() or np.abs(height).max() > 1e5:
        raise ValueError("Invalid foot clearance positions")
    frame, channel = np.unravel_index(height.argmin(), height.shape)
    minimum = float(height[frame, channel])
    joint = LANDMARKS[channel]
    return dict(status="measured", points=6, minimumMetres=minimum, firstPeakFrame=offset+int(frame),
                side=joint.split("-")[0], joint=joint, groundMetres=ground,
                maxPenetrationMetres=None if ground is None else max(0., ground-minimum))


def verify_metrics(metrics, *, ground, start, end, joints):
    """Bind a hard gate to its measured minimum, actual ground and source-frame location."""
    proof = metrics.get("footClearance")
    empty = _unavailable(ground)
    if (not isinstance(proof, dict) or set(proof) != set(empty) or METRIC not in metrics
            or type(ground) not in (float, int) or not -10000 <= ground <= 10000
            or type(proof["groundMetres"]) not in (float, int) or proof["groundMetres"] != ground):
        raise ValueError("Incomplete six-point evidence")
    if proof == empty and metrics[METRIC] is None:
        return
    minimum, peak, joint = proof["minimumMetres"], proof["firstPeakFrame"], proof["joint"]
    if (proof["status"] != "measured" or proof["points"] != 6 or joints != 77
            or type(peak) is not int or not start <= peak < end
            or joint not in LANDMARKS or proof["side"] != joint.split("-")[0]
            or type(minimum) not in (int, float) or not -1e5 <= minimum <= 1e5
            or type(metrics[METRIC]) not in (int, float) or type(proof["maxPenetrationMetres"]) not in (int, float)
            or not math.isfinite(metrics[METRIC]) or max(0., ground-minimum) != metrics[METRIC]
            or proof["maxPenetrationMetres"] != metrics[METRIC]):
        raise ValueError("Inconsistent six-point evidence")


def verify_candidates(args, rows):
    """Validate a whole-motion request before publishing the compact audition receipt."""
    for row in rows:
        metrics = row["metrics"]
        status = row["checks"].get("criteria")
        if (not metrics and status is None and not row["eligible"] and row["status"] in ("failed", "inconclusive")
                and row["issues"] and row["issues"][0].get("action") == "missing_evidence"):
            # Another requested observation lies outside the source. The
            # original audition handler has no complete report in this case.
            continue
        verify_metrics(metrics, ground=args.get("groundMetres"), start=0, end=row["frames"], joints=row["joints"])
        value = metrics[METRIC]
        required = ("inconclusive" if value is None else
                    "failed" if value > args["criteria"][METRIC] else "passed")
        if (status not in ("passed", "inconclusive", "failed")
                or len(args["criteria"]) == 1 and status != required
                or required == "failed" and status != "failed"
                or required != "passed" and (status == "passed" or row["eligible"])):
            raise ValueError("Six-point gate disagrees with the audition result")
