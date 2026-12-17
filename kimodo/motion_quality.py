"""Common generation and seam evidence. Frame indices refer to the original clip."""
import numpy as np


def contact_tracks(data, sk, start=0, end=None):
    """Normalize ankle/toe channels. Some SOMA sources also store toe-end contacts."""
    posed = data["posed_joints"]
    n = len(data["root_positions"])
    ids = list(sk.left_foot_joint_idx[:2]) + list(sk.right_foot_joint_idx[:2])
    if (posed.ndim != 3 or posed.shape[0] != n or posed.shape[2] != 3 or len(ids) != 4
            or min(ids) < 0 or max(ids) >= posed.shape[1]):
        raise ValueError("Foot tracks do not match the motion skeleton")
    feet = posed[start:end, ids].astype(float)
    if not np.isfinite(feet).all() or np.max(np.abs(feet)) > 1e5:
        raise ValueError("Invalid foot coordinates")
    labels = data.get("foot_contacts")
    if labels is None:
        return feet, None
    if labels.shape not in ((n, 4), (n, 6)) or not np.isfinite(labels).all():
        raise ValueError("Expected four (or six SOMA) foot contact tracks")
    mask = labels[start:end] > .5
    if mask.shape[1] == 6:
        mask = mask[:, [0, 1, 3, 4]]
    return feet, mask


def evidence(data, sk, start=0, end=None):
    """Continuous frame pairs and per-channel pairs have different denominators."""
    p = data["root_positions"][start:end].astype(float)
    r = data["local_rot_mats"][start:end].astype(float)
    if (len(p) < 2 or len(r) != len(p) or not np.isfinite(p).all() or not np.isfinite(r).all()
            or np.max(np.abs(p)) > 1e5 or np.max(np.abs(r)) > 1.01):
        raise ValueError("Invalid evidence interval")
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    trace = np.sum(r[:-1] * r[1:], axis=(-2, -1))
    angles = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    def pair(i):
        a = start + int(i)
        return [a, a + 1]
    rot_frame, joint = np.unravel_index(angles.argmax(), angles.shape)
    report = dict(maxRootStepMetres=float(step.max()), peakPair=pair(step.argmax()),
                  peakRotationDegrees=float(angles.max()), rotationPeakPair=pair(rot_frame),
                  rotationJoint=int(joint), contactPairs=0, contactChannelPairs=0,
                  maxContactStepMetres=None, contactPeakPair=None, minFootHeightMetres=None)
    if sk is None or "posed_joints" not in data:
        return report
    feet, contact = contact_tracks(data, sk, start, end)
    report["minFootHeightMetres"] = float(feet[..., 1].min())
    if contact is None:
        return report
    both = contact[:-1] & contact[1:]
    report.update(contactPairs=int(both.any(axis=1).sum()), contactChannelPairs=int(both.sum()))
    if both.any():
        distances = np.linalg.norm(np.diff(feet[..., [0, 2]], axis=0), axis=-1)
        i, j = np.unravel_index(np.where(both, distances, -1).argmax(), distances.shape)
        report.update(maxContactStepMetres=float(distances[i, j]), contactPeakPair=pair(i),
                      contactPeakChannel=int(j))
    return report
