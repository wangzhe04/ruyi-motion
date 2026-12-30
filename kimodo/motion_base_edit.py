"""Compare exported edits to their actual source selection, before any score or judgement."""
import numpy as np


def _peak(distances, ids, names):
    selected = distances[:, ids]
    f, i = np.unravel_index(selected.argmax(), selected.shape)
    return dict(frame=int(f), joint=names[ids[i]], value=round(float(selected[f, i]), 7))


def compare(request, after, before, sk, selection):
    """The reference has already been promoted and sampled at the output rate."""
    import motion_keys_solve as solver
    from scipy.spatial.transform import Rotation
    n = len(after["root_positions"])
    scale = request.get("characterScale", 1.)
    count = len(before["root_positions"])
    delta = (after["posed_joints"]-before["posed_joints"][:n])*scale
    shift = np.linalg.norm(delta, axis=-1)
    rel = before["local_rot_mats"][:n].swapaxes(-1, -2) @ after["local_rot_mats"]
    angles = np.degrees(Rotation.from_matrix(rel.reshape(-1, 3, 3)).magnitude()).reshape(shift.shape)
    names = sk.bone_order_names
    def group(ids):
        return dict(peakMetres=_peak(shift, ids, names), peakLocalDegrees=_peak(angles, ids, names))
    window = dict(selection, selectedFrames=count, outputFrames=n, truncatedOutputFrames=count-n,
                  cutHeadSourceFrames=selection["startFrame"], cutTailSourceFrames=selection["sourceFrames"]-selection["endFrame"])
    if selection["startFrame"] or selection["sourceFrames"] != selection["endFrame"] or n != count:
        window["fix"] = "To keep the full source, omit base.startFrame, base.endFrame and top-level frames. Re-index poses to the full output."
    answer = dict(window=window, allJoints=group(list(range(len(names)))), effectors=[])
    arms = []
    for side, spec in solver.SIDES.items():
        for key, limb in (("Hand", "hand"), ("Foot", "foot")):
            if not any(side+key in pose for pose in request["poses"]):
                continue
            joint = side+"-"+limb
            diff = (solver.points(after, sk, joint)-solver.points(before, sk, joint)[:n])*scale
            length = np.linalg.norm(diff, axis=-1)
            peak = int(length.argmax())
            answer["effectors"].append(dict(joint=joint, peakFrame=peak, peakMetres=round(float(length[peak]), 7),
                peakBy=diff[peak].round(7).tolist(), finalBy=diff[-1].round(7).tolist()))
            if limb == "hand":
                arms.append(side)
    if len(arms) == 1:
        spec = solver.SIDES[arms[0]]
        other = sorted(set(range(len(names)))-set(spec["arm"])-set(spec["fingers"]))
        answer["outsideArm"] = dict(excluded=arms[0], **group(other))
    return answer
