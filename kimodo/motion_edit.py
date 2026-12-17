"""Bounded skeletal edits in the local frame of the selected joints."""
import numpy as np


def edited_indices(sk, part):
    """A part is a complete subtree. Its parent transform stays in the source motion."""
    names = sk.bone_order_names
    if part == "fullbody":
        return np.arange(len(names))
    if part == "upper-body":
        anchors = [{"somaskel77":"Spine1", "somaskel30":"Spine1", "smplx22":"spine1",
                    "g1skel34":"waist_yaw_skel"}[sk.name]]
    elif part == "lower-body":
        anchors = sk.hip_joint_names
    elif part == "head":
        if sk.name == "g1skel34":
            raise ValueError("G1 has no independent head joints")
        anchors = ["neck" if sk.name == "smplx22" else "Neck1"]
    elif part in ("left-leg", "right-leg"):
        anchors = [sk.hip_joint_names[0 if part.startswith("right") else 1]]
    elif part in ("left-arm", "right-arm", "left-hand", "right-hand"):
        side, limb = part.split("-")
        if sk.name == "g1skel34":
            anchors = [side + ("_shoulder_pitch_skel" if limb == "arm" else "_wrist_roll_skel")]
        elif sk.name == "smplx22":
            anchors = [side + ("_collar" if limb == "arm" else "_wrist")]
        else:
            anchors = [side.title() + ("Shoulder" if limb == "arm" else "Hand")]
    else:
        raise ValueError("Unsupported bodyPart")
    chosen = {names.index(name) for name in anchors}
    for j, parent in enumerate(sk.joint_parents.tolist()):
        if parent in chosen:
            chosen.add(j)
    if 0 in chosen or not chosen:
        raise ValueError("Invalid skeleton subtree")
    return np.array(sorted(chosen), dtype=int)


def channel_mask(sk, part, key, shape):
    """Select changed entries along a channel's second axis. Return None to freeze it."""
    if key in ("root_positions", "smooth_root_pos", "global_root_heading"):
        return None
    if key == "foot_contacts":
        if len(shape) != 2 or shape[1] not in (4, 6):
            raise ValueError("Invalid contact channels")
        halves = np.arange(shape[1]).reshape(2, -1)
        return {"left-leg": halves[0], "right-leg": halves[1],
                "lower-body": halves.ravel()}.get(part)
    if key in ("local_rot_mats", "global_rot_mats", "posed_joints", "posed_joints_norootpos"):
        if shape[1] != len(sk.bone_order_names):
            # Some SOMA 77 generations retain the compact FK channel.
            from compose import skeleton
            if sk.name != "somaskel77" or shape[1] != 30:
                raise ValueError("Unsupported joint mapping")
            sk = skeleton(30)
        return edited_indices(sk, part)
    raise ValueError("Cannot determine bodyPart protection for " + key)


def verify_mask(source, output, spec):
    from compose import skeleton
    part = spec.get("bodyPart", "fullbody")
    if part == "fullbody":
        return
    sk = skeleton(source["local_rot_mats"].shape[1])
    for key, original in source.items():
        ids = channel_mask(sk, part, key, original.shape)
        if ids is None:
            if original.tobytes() != output[key].tobytes():
                raise ValueError("Protected channel changed: " + key)
        else:
            protected = np.ones(original.shape[1], dtype=bool)
            protected[ids] = False
            interval = slice(spec["startFrame"], spec["endFrame"])
            if original[interval, protected].tobytes() != output[key][interval, protected].tobytes():
                raise ValueError("Protected joints changed: " + key)
