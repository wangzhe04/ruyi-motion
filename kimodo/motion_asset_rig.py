"""Transfer sampled right-handed Z-up world transforms to the Y-up SOMA 77 skeleton."""
from collections import Counter
import re

import numpy as np
from scipy.spatial.transform import Rotation

import motion_asset_mend as mend
import motion_editor_fingers as fingers
import motion_editor_rig as rig


UP = np.array([0., 0., 1.])
FRONTS = {"X": (1., 0., 0.), "-X": (-1., 0., 0.), "Y": (0., 1., 0.), "-Y": (0., -1., 0.)}
SEGMENTS = (("upperarm", "lowerarm"), ("lowerarm", "hand"), ("upperleg", "lowerleg"), ("lowerleg", "foot"))


def _named(names):
    """Keep the original case and namespace in the result. Never pick one of two identical short names."""
    short = [re.split(r"[:|]", n)[-1] for n in names]
    deform = {"def-spine.006", "def-spine"}.issubset(n.lower() for n in short)
    aliases = []
    for name in short:
        if deform and not name.lower().startswith("def-"):
            aliases.append("")
            continue
        word = rig.normalized(re.sub(r"^mixamorig\d+", "", name, flags=re.I))
        # CMU/Poser BVH, UE ball joints and Blender's deform chain.
        word = re.sub(r"^(left|right|l|r)shldr$", r"\1upperarm", word)
        word = re.sub(r"^([lr])collar$", r"\1clavicle", word)
        word = re.sub(r"^ball([lr])$", r"toe\1", word)
        if word == "abdomen":
            word = "spine"
        if deform:
            word = {"spine": "hips", "spine001": "spine", "spine002": "spine2", "spine003": "chest",
                    "spine004": "neck", "spine005": "neck2", "spine006": "head"}.get(word, word)
        aliases.append(word)
    unique = Counter(aliases)
    raw = {a: n for a, n in zip(aliases, names) if a and unique[a] == 1}
    found = rig.autodetect(aliases)
    for side in rig.SIDES:
        if side+"upperarm" in raw:
            found.setdefault(side+"upperarm", side+"upperarm")
    # UE5 Manny/Quinn have two additional spine bones between spine_03 and the clavicles.
    if "spine05" in raw and found.get("chest") == "spine03":
        found.update(spine2="spine03", chest="spine05")
    if "hips" not in found and "root" in raw:
        found["hips"] = "root"
    return {role: raw[key] for role, key in found.items() if key in raw}


def _mannequin(names):
    """Bones of Manny, Quinn and MetaHuman, the skeletons that unreal_import.py writes. What it corrects is undone here."""
    return {"spine_05", "neck_02", "clavicle_l", "clavicle_r", "ball_l", "ball_r"} <= {re.split(r"[:|]", n)[-1].lower() for n in names}


def _own(names):
    """Bones of the engine's own skeleton, as its FBX, GLB and Blender files have them."""
    from compose import skeleton
    return set(skeleton(77).bone_order_names) <= {re.split(r"[:|]", n)[-1] for n in names}


def _trunk(names, parents, mapped):
    """The chest is the bone that carries both arms, whatever the spine bones are called. Returns warnings."""
    def way(role):
        path, i = [], names.index(mapped[role])
        while i >= 0:
            path.append(i)
            i = parents[i]
        return path

    if not {"hips", "leftupperarm", "rightupperarm"} <= mapped.keys():
        return []
    right, upper = way("rightupperarm"), {mapped.get(k) for k in ("neck", "neck2", "head")}
    path = [i for i in way("leftupperarm") if i in right and names[i] not in upper]
    hips = names.index(mapped["hips"])
    if hips not in path[1:]:
        return []
    spine = [names[i] for i in path[:path.index(hips)]][::-1]
    known, inferred = set(mapped.values()), False
    if spine[-1] not in known and mapped.get("chest", spine[-1]) in spine:
        for role in ("spine", "spine2", "chest"):
            mapped.pop(role, None)
        free = [n for n in spine if n not in mapped.values()]
        mapped["chest"], inferred = free[-1], True
        if len(free) > 1:
            mapped["spine"] = free[0]
        if len(free) > 2:
            mapped["spine2"] = free[len(free)//2]
    left = [n for n in spine if n not in mapped.values()]
    warnings = []
    if inferred:
        warnings.append("Spine roles taken from the bones between hips and arms. Check spine, spine2 and chest.")
    if left and (inferred or not {"spine", "spine2", "chest"} <= mapped.keys()):
        warnings.append(f"Unmapped spine bones: {', '.join(left)}. Their bend is spread over the mapped ones. Check the mapping.")
    return warnings


def _basis(xyz, idx, facing):
    # Some BVH rigs attach both thigh pivots to the same point on the hips.
    leg = np.mean([np.linalg.norm(xyz[idx[s+"upperleg"]]-xyz[idx[s+"lowerleg"]]) +
                   np.linalg.norm(xyz[idx[s+"lowerleg"]]-xyz[idx[s+"foot"]]) for s in rig.SIDES])
    if not np.isfinite(leg) or leg < 1e-6 or (xyz[idx["head"]]-xyz[idx["hips"]]) @ UP <= 0:
        raise ValueError("Check the rest pose, leg length and source up axis")
    if facing != "auto":
        if facing not in FRONTS:
            raise ValueError("Use auto, X, -X, Y or -Y for facing")
        z = np.asarray(FRONTS[facing])
    else:
        for part in ("upperleg", "upperarm"):
            z = np.cross(xyz[idx["left"+part]]-xyz[idx["right"+part]], UP)
            if np.linalg.norm(z) > .01*leg:
                z /= np.linalg.norm(z)
                break
        else:
            raise ValueError("Cannot determine rest facing from hips or arms. Set facing explicitly.")
    return np.column_stack((np.cross(UP, z), UP, z)), float(leg)


def _check_bvh(data, idx, args):
    """Only suggest another up axis if the sampled motion stands that way."""
    if not str(args.get("source", "")).lower().endswith(".bvh"):
        return
    if _own(data["names"]):
        raise ValueError("This is a BVH of the engine's own SOMA skeleton. Give it to kimodo_convert, which keeps every joint as it is.")
    poses = np.asarray(data.get("poses", data.get("frames", [])), float)
    if not len(poses) or args.get("restSource"):
        return
    up = args.get("bvhUp", "Y")
    axes = {"X": np.eye(3)[0], "Y": np.eye(3)[1], "Z": np.eye(3)[2]}
    axes.update({"-"+k: -v for k, v in tuple(axes.items())})
    y, z = axes[args.get("bvhForward", "-Z" if up == "Y" else "Y")], axes[up]
    file = np.stack((np.cross(y, z), y, z))
    other = "Z" if up == "Y" else "Y"
    vertical = file @ axes[other]
    frame = mend.standing(poses[..., :3] @ rig.align(vertical, UP).T, idx)
    if frame is not None:
        across = poses[frame, idx["leftupperarm"], :3]-poses[frame, idx["rightupperarm"], :3]
        back = max((k for k in axes if k[-1] != other), key=lambda k: np.cross(vertical, across) @ (file @ axes[k]))
        raise ValueError(f"No sampled frame stands with {up} up. Try bvhUp={other} and bvhForward={back} for inspection and import. 请用这两个轴重新检查和导入。")


def inspect_rig(data, args):
    """Resolve role -> bone. Keep a partial map visible when the caller needs to supply overrides."""
    names, parents = data["names"], data["parents"]
    rest = np.asarray(data["rest"], dtype=float)[:, :3]
    overrides = args.get("mapping", {})
    mapped = _named(names)
    report = dict(mapping=mapped, matched="names", missing=[], warnings=list(data.get("warnings", ())),
                  ready=False, fingerJoints=0, facing=args.get("facing", "auto"),
                  rootMotion=args.get("rootMotion", "travel"), groundOffsetMetres=args.get("groundOffsetMetres", 0.))
    try:
        rig.order(parents)
        if not rig.REQUIRED.issubset(mapped):
            suggested = rig.by_shape(names, parents, rest, UP)
            if suggested and all(mapped.get(k, v) == v for k, v in suggested.items() if k in rig.REQUIRED):
                report["guessed"] = sorted(role for role in suggested if role not in mapped)
                mapped.update(suggested)
                report["matched"] = "shape"
                report["warnings"].append("Anatomy inferred from rest positions. Check left/right and limb mapping.")
        for role, name in overrides.items():
            if role not in rig.ROLES or name is not None and name not in names:
                raise ValueError(f"Unknown role or bone in mapping: {role} = {name}")
            if name is None:
                mapped.pop(role, None)
            else:
                mapped[role] = name
        if overrides:
            report["matched"] += "+manual"
        if not overrides.keys() & {"spine", "spine2", "chest"}:
            known = dict(mapped)
            report["warnings"].extend(_trunk(names, parents, mapped))
            if moved := [role for role in ("spine", "spine2", "chest") if mapped.get(role) != known.get(role)]:
                report["guessed"] = sorted({*report.get("guessed", ()), *moved})
        rig.indices(names, parents, mapped)
        for role, name in fingers.detect(names, parents, rest, mapped).items():
            if role not in overrides and name not in mapped.values():
                mapped[role] = name
        idx = rig.indices(names, parents, mapped)
        report["fingerJoints"] = len(set(fingers.ROLES) & mapped.keys())
        # A hand without separate palm bones has all its fingers.
        if any(role not in mapped and ("thumb" in role or not role.endswith("metacarpal")) for role in fingers.ROLES):
            report["warnings"].append("Unmapped finger joints use SOMA's relaxed hand pose.")
        for side in rig.SIDES:
            # A bone below a foot is most likely its toes under a name that nobody knows. Toes that the caller left out stay out without a word.
            below = [] if side+"toes" in mapped or side+"toes" in overrides else [n for i, n in enumerate(names) if parents[i] == idx[side+"foot"]]
            if below:
                report["warnings"].append(f"No toes were recognised for the {side} foot, though it has a bone below it: {', '.join(below[:4])}. If that is the toes, name it "
                                          f"as {side}toes in mapping.")
            for a, b in SEGMENTS:
                if np.linalg.norm(rest[idx[side+a]]-rest[idx[side+b]]) < 1e-6:
                    raise ValueError(f"Coincident {side+a} and {side+b} in the rest pose")
        rows, resting = mend.resting(data, idx, None if report["facing"] == "auto" else FRONTS.get(report["facing"]), trust=args.get("restPose") == "file")
        report["restPose"], rest = resting, rows[:, :3]
        if resting["from"] == "frame":
            report["warnings"].append(mend.substituted(resting))
        elif "crooked" in resting:
            _check_bvh(data, idx, args)
            raise ValueError(mend.refused(resting))
        axes, leg = _basis(rest, idx, report["facing"])
        scale = args.get("scale", 1. if data.get("meta", {}).get("format") == "ue" else rig.REFERENCE_LEG/leg)
        if not np.isfinite(scale) or scale <= 0 or report["rootMotion"] not in ("travel", "inPlace"):
            raise ValueError("Use a positive scale and travel or inPlace rootMotion")
        if not .3 <= leg*scale <= 2.:                      # A file in centimetres is fitted by its legs, and nothing is wrong with it.
            report["warnings"].append("Unusual leg length. Check units and travel scale.")
        report.update(ready=True, sourceLegMetres=leg, sourceForward=axes[:, 2].tolist(), scale=float(scale))
    except ValueError as exc:
        report["error"] = str(exc)
    report["missing"] = sorted(rig.REQUIRED-mapped.keys())
    report["unmapped"] = sorted(set(rig.ROLES)-mapped.keys())
    return report


def _hand(side, data, src, dst, rest, target, change, corrections):
    """Locate the palm from the roots of the fingers. A closed fist can itself be the FBX bind pose."""
    anchors = {role: side+role for role in ("hand", "lowerarm")}
    for digit, chain in fingers.CHAINS[side].items():
        first = next((role for role in chain[:2] if role in src), None)
        if first:
            anchors[digit] = first
    hands = [(points, {key: indexes[value] for key, value in anchors.items()})
             for points, indexes in ((target, dst), (rest, src))]
    knuckles = [side+digit+"proximal" for digit in ("middle", "index", "pinky")]
    if _mannequin(data["names"]) and all(role in src for role in knuckles):
        def axes(points, indexes):
            middle, index, pinky = (points[indexes[role]] for role in knuckles)
            along = middle-points[indexes[side+"hand"]]
            up = np.cross(along, index-pinky)
            return np.column_stack([v/np.linalg.norm(v) for v in (along, up, np.cross(along, up))])
        palm = change @ axes(rest, src) @ axes(target, dst).T
    else:
        palm = change @ fingers._palm(hands, change.T)
    corrections[side+"hand"] = palm
    # Follow a curved chain including its (optional) terminal tip. If there's no tip, carry the last known bend.
    for chain in fingers.CHAINS[side].values():
        aligned = palm
        roles = [role for role in chain if role in src and role in dst]
        for k, role in enumerate(roles):
            if k+1 < len(roles):
                a_end, b_end = dst[roles[k+1]], src[roles[k+1]]
            elif role.endswith("distal"):
                a_end = dst[role]+1  # On SOMA 77 each distal joint is immediately followed by its end.
                b_end = fingers._tip(data["names"], data["parents"], rest, src[role])
            else:
                b_end = None
            if b_end is not None:
                a = target[a_end]-target[dst[role]]
                b = change @ (rest[b_end]-rest[src[role]])
                if min(np.linalg.norm(a), np.linalg.norm(b)) > 1e-6:
                    aligned = fingers._swing(aligned @ a, b) @ aligned
            corrections[role] = aligned


def _spine(data, change, joints):
    """The three spine joints from which unreal_import.py makes the five of a mannequin again, as near as they can be."""
    names, rest = [re.split(r"[:|]", n)[-1].lower() for n in data["names"]], np.asarray(data["rest"], dtype=float)
    bones = [names.index(n) for n in ("pelvis", *(f"spine_0{i}" for i in range(1, 6)))]
    hips, *turns = (Rotation.from_quat([frame[j][3:] for frame in data["frames"]])*Rotation.from_quat(rest[j, 3:]).inv() for j in bones)
    bend = np.stack([(hips.inv()*turn).as_rotvec() for turn in turns])
    # Bone i of the mannequin turns as the point 3i/5 between the hips, both free joints and the chest.
    share = np.array([[.6, 0.], [.8, .2], [.2, .8], [0., .6]])
    bend[3] -= .4*bend[4]
    # A long bone carries the shoulders further off than a short one.
    long = np.linalg.norm(np.diff(rest[bones[1:], :3], axis=0), axis=1)[:, None]
    free = np.einsum("ij,jtk->itk", np.linalg.pinv(share*long), bend[:4]*long[:, None])
    result = [change @ (hips*Rotation.from_rotvec(v)).as_matrix() @ change.T for v in (*free, bend[4])]
    return dict(zip(joints, result))


def _solve(data, report, sk, tilts=None):
    """D = animated_world @ inverse(bind_world). Bone rolls cancel before changing coordinates. tilts: what makes the sole of a side level, for feet that were tilted at rest."""
    names, parents = data["names"], data["parents"]
    src = rig.indices(names, parents, report["mapping"])
    rest = np.asarray(data["rest"], dtype=float)
    bind, xyz = Rotation.from_quat(rest[:, 3:]).as_matrix(), rest[:, :3]
    target = sk.neutral_joints.numpy().astype(float)
    soma = dict(names=list(sk.bone_order_names), parents=sk.joint_parents.tolist(), rest=target)
    roles = rig.autodetect(soma["names"])
    roles.update(fingers.detect(soma["names"], soma["parents"], target, roles))
    dst = rig.indices(soma["names"], soma["parents"], roles)
    axes, _ = _basis(xyz, src, report["facing"])
    change = axes.T
    if report["facing"] == "auto":
        change = rig.frame(target, dst)[0] @ change
    # Align the master rest to the incoming A/T pose. The palm basis estimates forearm roll from knuckles.
    fix, aim = {}, {}
    for side in rig.SIDES:
        for a, b in SEGMENTS:
            a, b = side+a, side+b
            v = target[dst[b]]-target[dst[a]]
            fix[a] = rig.align(v, change @ (xyz[src[b]]-xyz[src[a]]))
            aim[a] = (b, v)
        _hand(side, data, src, dst, xyz, target, change, fix)
        if _mannequin(names):
            # Its shoulders slope at rest and its toes point outwards. The master stands with both straight.
            bones = [side+part for part in ("shoulder", "upperarm", "foot", "toes")]
            if all(role in src for role in bones):
                a, b, foot, toes = bones
                fix[a] = rig.align(target[dst[b]]-target[dst[a]], change @ (xyz[src[b]]-xyz[src[a]]))
                level = np.array([1., 0., 1.])
                fix[foot] = fix[toes] = rig.align((target[dst[toes]]-target[dst[foot]])*level,
                                                  change @ (xyz[src[toes]]-xyz[src[foot]])*level)
        elif side+"toes" in src and report["restPose"]["from"] == "frame":
            foot, toes = side+"foot", side+"toes"
            # Restore the heading that would otherwise become zero in every substituted pose.
            way = change @ (xyz[src[toes]]-xyz[src[foot]])
            straight = target[dst[toes]]-target[dst[foot]]
            if np.hypot(way[0], way[2]) > 1e-6:
                yaw = np.arctan2(way[0], way[2])-np.arctan2(straight[0], straight[2])
                fix[foot] = fix[toes] = Rotation.from_euler("y", yaw).as_matrix()

    for side, tilt in (tilts or {}).items():
        for part in ("foot", "toes"):
            fix[side+part] = fix.get(side+part, np.eye(3)) @ tilt
    # Copy only mapped tracks. Extra twist, helper and object transforms are already in the sampled world pose.
    frames = data["frames"]
    tracks = {role: np.asarray([frame[j] for frame in frames], dtype=float) for role, j in src.items()}
    world = {}
    for role, j in src.items():
        delta = Rotation.from_quat(tracks[role][:, 3:]).as_matrix() @ bind[j].T
        turn = change @ delta @ change.T @ fix.get(role, np.eye(3))
        if role in aim:
            # A helper or a translated child may deflect the measured segment. Preserve twist while following it.
            after, vector = aim[role]
            way = (tracks[after][:, :3]-tracks[role][:, :3]) @ change.T
            if np.min(np.linalg.norm(way, axis=1)) < 1e-7:
                raise ValueError(f"Collapsed animated segment: {role} to {after}")
            turn = fingers._swing(turn @ vector, way) @ turn
        world[dst[role]] = turn
    chain = [role for role in rig.TRUNK if role in src]
    turned = {role: world[dst[role]] for role in chain}
    report["turnedBones"], apart = mend.spine(turned, chain)
    for row in report["turnedBones"]:
        world[dst[row["role"]]], row["bone"] = turned[row["role"]], report["mapping"][row["role"]]
    report["bonesApart"] = [dict(bones=[report["mapping"][a], report["mapping"][b]], degrees=angle) for a, b, angle in apart]
    if _mannequin(names) and all(role in src for role in ("spine", "spine2", "chest")):
        world.update(_spine(data, change, [dst[role] for role in ("spine", "spine2", "chest")]))
    # All unobserved joints inherit their animated parent at the standard local rest.
    relaxed = Rotation.from_matrix(sk.relaxed_hands_rest_pose.numpy()).as_matrix()
    local = np.tile(relaxed, (len(frames), 1, 1, 1))
    for j, parent in enumerate(soma["parents"]):
        if j in world:
            local[:, j] = world[j] if parent < 0 else world[parent].swapaxes(-1, -2) @ world[j]
        else:
            world[j] = world[parent] @ local[:, j]

    # Account for a pivot above the hip sockets on one rig but between them on the other.
    def offset(pos, index):
        return (pos[index["leftupperleg"]]+pos[index["rightupperleg"]])*.5-pos[index["hips"]]
    movement = tracks["hips"][:, :3]
    root = (movement-movement[0]) @ change.T * report["scale"]
    apart = (change @ offset(xyz, src))*report["scale"]-offset(target, dst)
    root += (world[0]-world[0][0]) @ apart
    return local, root


def ue_trajectory(data, report, count):
    """Keep a separate UE root in the coordinates of a UE mannequin (metres and radians), independent of pelvic sway."""
    tracks = ue_tracks(data, report, count)
    return tracks and tracks["ue_root_xy_yaw"]


def ue_tracks(data, report, count):
    """The UE root, and for a mannequin how far its pelvis is from its rest above that root, in metres of the master."""
    if (data.get("meta", {}).get("format") != "ue" or report["rootMotion"] != "travel"
            or data["parents"][0] != -1
            or data["names"][0] == report["mapping"]["hips"]):
        return
    rows = np.array([frame[0] for frame in data["frames"]], dtype=float)
    # Undo the reader's Y reflection for horizontal translation and Z twist.
    xy = (rows[:, :2]-rows[0, :2]) * [report["scale"], -report["scale"]]
    pelvis = _pelvis_offset(data, report, rows) if _mannequin(data["names"]) else None
    if not data["meta"].get("rootMotion") and np.max(abs(xy)) < .00001:
        # A mannequin that stays over its resting root is in place. One that walks away takes the root along.
        if pelvis is None or np.max(np.linalg.norm(pelvis[:, :2]-pelvis[0, :2], axis=1)) > .3:
            return
    if report["facing"] != "auto":
        report["warnings"].append("A set facing drops the separate UE root of the source. UE travel will be derived from the pelvis.")
        return
    # The body is turned to the front of the mannequin, UE +Y. Its root has to go the same way.
    # Less than a degree is unevenness of the rest pose: Manny itself has .03 and its own axes stay exact.
    x, y = report["sourceForward"][0], -report["sourceForward"][1]
    if abs(np.arctan2(x, y)) > np.radians(1.):
        turn = np.array([[y, x], [-x, y]])/np.hypot(x, y)
        xy = xy @ turn
        if pelvis is not None:
            pelvis[:, :2] = pelvis[:, :2] @ turn
    if np.min(np.hypot(rows[:, 5], rows[:, 6])) < 1e-6 or np.max(abs(xy)) > 1e4:
        raise ValueError("Invalid UE planar root. Check orientation and scale.")
    yaw = np.unwrap(2*np.arctan2(-rows[:, 5], rows[:, 6]))
    t = np.arange(count) * data["fps"]/30
    result = dict(ue_root_xy_yaw=np.column_stack((xy, yaw-yaw[0])))
    if pelvis is not None:
        result.update(ue_pelvis_xyz=pelvis, ue_elbow_roll=_elbow_roll(data, report["mapping"]))
    return {key: np.column_stack([np.interp(t, np.arange(len(rows)), col) for col in value.T]) for key, value in result.items()}


def _pelvis_offset(data, report, root):
    """A set ground offset moves the master off the height of the source, which then no longer counts."""
    from compose import skeleton
    if report["groundOffsetMetres"]:
        return
    pelvis, foot = (data["names"].index(report["mapping"][role]) for role in ("hips", "leftfoot"))
    rest, sk = np.asarray(data["rest"], dtype=float), skeleton(77)
    ref = sk.neutral_joints.numpy()[:, 1]
    size = float(ref[0]-ref[list(sk.bone_order_names).index("LeftFoot")])/(rest[pelvis, 2]-rest[foot, 2])
    away = np.array([frame[pelvis][:3] for frame in data["frames"]], dtype=float)-rest[pelvis, :3]
    away[:, :2] -= root[:, :2]-rest[0, :2]
    return away*[size, -size, size]


def _elbow_roll(data, mapping):
    """How far each forearm of a mannequin rolls against its upper arm, from rest. The hand of the master takes that roll along. All of it is used, never
    a part, so a whole turn too much changes nothing."""
    rest, rolls = np.asarray(data["rest"], dtype=float), []
    for side in rig.SIDES:
        upper, lower, hand = (data["names"].index(mapping[side+part]) for part in ("upperarm", "lowerarm", "hand"))
        bind = Rotation.from_quat(rest[[upper, lower], 3:])
        line = bind[1].inv().apply(rest[hand, :3]-rest[lower, :3])
        turned = [Rotation.from_quat([frame[j][3:] for frame in data["frames"]]) for j in (upper, lower)]
        joint = ((bind[0].inv()*bind[1]).inv()*(turned[0].inv()*turned[1])).as_quat()
        # The reader reflects, so a turn changes its sign.
        rolls.append(np.unwrap(-2*np.arctan2(joint[:, :3] @ line/np.linalg.norm(line), joint[:, 3])))
    return np.column_stack(rolls)


def ue_difference(data, packet):
    """Measured on the source's own skeleton: how far the pose that unreal_import.py makes of this packet is from the source."""
    import unreal_import as ue
    if not _mannequin(data["names"]) or "pelvisOffsetCm" not in packet:
        return
    step = data["fps"]/30
    frames = [i for i in range(len(packet["rotations"])) if abs(i*step-round(i*step)) < 1e-6]
    frames = [frames[i] for i in np.unique(np.linspace(0, len(frames)-1, min(24, len(frames))).astype(int))]
    packet = dict(packet, **{key: [packet[key][i] for i in frames] for key in ("rotations", "pelvisCm", "rootXYCmYaw", "pelvisOffsetCm", "elbowRoll")})
    if len(frames) < 3:
        return

    def native(row):
        # Undo the reflection of motion_asset_unreal.component().
        return tuple(float(v)*k for v, k in zip(row[:3], (100, -100, 100))), ue.unit([float(v)*k for v, k in zip(row[3:], (-1, 1, -1, 1))])
    names = [re.split(r"[:|]", n)[-1] for n in data["names"]]
    bind = {None: (ue.ZERO, ue.IDENTITY), **dict(zip(names, map(native, data["rest"])))}
    local = {}
    for name, parent in zip(names, data["parents"]):
        parent = names[parent] if parent >= 0 else None
        (at, turn), (origin, base) = bind[name], bind[parent]
        local[name] = parent, ue.apply(ue.inv(base), ue.sub(at, origin)), ue.mul(ue.inv(base), turn)
    mapping, twist, _ = ue.correspond(packet, local, bind)
    tracks = ue.solve(packet, local, bind)
    start = native(data["frames"][0][0])[0]
    worst = {}
    for k, i in enumerate(frames):
        pose = {None: (ue.ZERO, ue.IDENTITY)}
        for j, (name, (parent, at, turn)) in enumerate(local.items()):
            if name in tracks:
                at, turn = (track[k] for track in tracks[name])
            origin, base = pose[parent]
            pose[name] = ue.add(origin, ue.apply(base, at)), ue.mul(base, turn)
            kind = "bones" if name in mapping or re.fullmatch(r"spine_0\d", name) else "twistBones" if name in twist else None
            if kind:
                place, wanted = native(data["frames"][round(i*step)][j])
                place = ue.sub(place, (start[0], start[1], 0.))
                away = float(np.linalg.norm(ue.sub(pose[name][0], place)))/100
                angle = float(np.degrees(2*np.arccos(min(1., abs(ue.dot(pose[name][1], wanted))))))
                row = worst.setdefault(kind, dict(maxDegrees=-1., maxMetres=-1.))
                if angle > row["maxDegrees"]:
                    row.update(maxDegrees=angle, degreesAt=name)
                if away > row["maxMetres"]:
                    row.update(maxMetres=away, metresAt=name)
    return dict(framesChecked=len(frames), **{kind: {key: round(v, 4) if isinstance(v, float) else v for key, v in row.items()}
                                             for kind, row in worst.items()})


def _level_soles(data, report):
    """Only estimate tilt when the original bind pose gives reason to doubt the soles."""
    soles = report["restPose"].get("soles")
    if not soles:
        return {}
    poses = np.asarray(data.get("poses", data["frames"]), dtype=float)
    if not len(poses):
        return {}
    index = {role: data["names"].index(name) for role, name in report["mapping"].items()}
    stand = mend.standing(poses, index)
    rest, leg = np.asarray(data["rest"]), report["sourceLegMetres"]
    change = _basis(rest[:, :3], index, report["facing"])[0].T
    found, told = {}, {}
    for side in rig.SIDES:
        foot, toes = index[side+"foot"], index.get(side+"toes")
        bind = Rotation.from_quat(rest[foot, 3:]).as_matrix()
        turned = change @ (Rotation.from_quat(poses[:, foot, 3:]).as_matrix() @ bind.T) @ change.T
        joints = [foot] if toes is None else [foot, toes]
        toe = None if toes is None else change @ (rest[toes, :3]-rest[foot, :3])/leg
        shin = change @ (rest[foot, :3]-rest[index[side+"lowerleg"], :3])
        tilt = mend.level(turned, poses[:, joints, 2]/leg, shin, toe, stand)
        if tilt is not None:
            off = np.degrees(tilt.magnitude())
            told[side+"Degrees"] = round(float(off), 1)
            if off > mend.LEVEL:
                found[side] = tilt.as_matrix()
    soles.update(told, **({"levelled": True} if found else {}))
    if found:
        report["warnings"].append(f"Sole tilt was adjusted by up to {max(told.values()):.0f} degrees. Check the feet or use soles=source. 请检查脚底，或用 soles=source 保留原倾角。")
    elif not told:
        report["warnings"].append(f"The legs of the rest pose are {soles['legsDegrees']:.0f} degrees from upright, and no frame shows whether its feet are tilted with them. Look at the soles.")
    return found


def _turned_bones(report):
    """What the spine showed, in words."""
    rows = report.pop("bonesApart")
    for row in report["turnedBones"]:
        report["warnings"].append(f"The spine bone {row['bone']} is turned {row['degrees']:.0f} degrees against its neighbours in {row['share']:.0%} of the clip. No person can do that, so the "
                                  "bones beside it carry its part.")
    for row in rows:
        report["warnings"].append(f"The bones {row['bones'][0]} and {row['bones'][1]} are turned {row['degrees']} degrees against each other in most of the clip. Look at the trunk.")
    if not report["turnedBones"]:
        del report["turnedBones"]


def retarget(data, args):
    """Return local SOMA rotations and world pelvis positions at 30 fps, plus the actual transfer settings."""
    from compose import mix, skeleton
    report = inspect_rig(data, args)
    if not report["ready"]:
        raise ValueError(report["error"])
    # A sampled animation contains its final key. Include every 30 Hz instant through that key,
    # without extrapolation or adding a held tail. 29 keys at 60 Hz include 15 at 30 Hz.
    count = int(np.floor((len(data["frames"])-1)*30/data["fps"] + 1e-6))+1
    if not 3 <= count <= 3600:
        raise ValueError("Choose a range producing 3..3600 frames at 30 fps")
    sk = skeleton(77)
    front = None if report["facing"] == "auto" else FRONTS[report["facing"]]
    data = dict(data, rest=mend.resting(data, rig.indices(data["names"], data["parents"], report["mapping"]), front, trust=args.get("restPose") == "file")[0])
    local, root = _solve(data, report, sk, {} if args.get("soles") == "source" else _level_soles(data, report))
    _turned_bones(report)
    if data["fps"] != 30:
        t = np.minimum(np.arange(count)*data["fps"]/30, len(root)-1)
        i = t.astype(int)
        j = np.minimum(i+1, len(root)-1)
        w = (t-i)[:, None]
        local = mix(local[i], local[j], w[:, None])
        root = root[i] + (root[j]-root[i])*w
    # The engine's own skeleton and the mannequins of Unreal say themselves how each bone is turned.
    known = _own(data["names"]) or _mannequin(data["names"])
    if not known:
        local, turned = mend.hinges(local, sk)
        if turned:
            report["hinges"] = turned
        for joint, row in turned.items():
            if row.get("handTurnedBackDegrees", 0.) > 20.:
                report["warnings"].append(f"The file turns the {joint.split('-')[0]} hand {row['handTurnedBackDegrees']:.0f} degrees farther about its forearm than a person can. It was turned back by "
                                          "that much. Look at the palm.")
    low, feet = mend.soles(local, root, sk)
    height = -float(low.min())
    if not known:
        estimate = -mend.floor(low, feet, root[:, 1])
        if abs(estimate-height) > 1e-10:
            height = estimate
    original_y = root[:, 1].copy()
    root[:, 1] += height
    if args.get("feet", "source" if known else "held") == "held":
        local, root, report["feet"] = mend.hold(local, root, sk)
    else:
        report["feet"] = dict(way="source", changed=False)
        if "feet" not in args:
            report["feet"]["note"] = ("This is the skeleton of the engine, so nothing made the feet slide." if _own(data["names"]) else
                                      "This clip goes back to its own Unreal skeleton as it was. Import it with feet: held if it stays on another one.")
    if not known and (contact := mend.contact(local, root, sk)):
        report["floorContact"] = contact
        report["warnings"].append("Floor contact was adjusted. Check rig.floorContact. 已调整触地姿势，请核对。")
    report["soles"] = mend.footing(*mend.soles(local, root, sk), root[:, 1])
    if gap := report["soles"].get("checkHeightMetres"):
        report["warnings"].append(f"The upright stance is {gap:.2f} m above the estimated floor. Check the ground height. 站姿高于估计地面，请核对高度。")
    if report["feet"].get("limited"):
        report["warnings"].append("The foot hold was reduced to avoid a leg jump. Check rig.feet. 为避免腿部跳动，已减弱锁脚。")
    if report["feet"].get("driftMetres", 0.) > .03:
        report["warnings"].append(f"A standing foot drifts {report['feet']['driftMetres']:.2f} m after the hold attempt. It drifted {report['feet']['driftBeforeMetres']:.2f} m before. Check the feet. 脚仍在滑动，请检查。")
    if report["soles"]["lowestMetres"] < -.05:
        report["warnings"].append(f"A foot is {-report['soles']['lowestMetres']:.2f} m below the floor at frame {report['soles']['lowestFrame']}. The floor is where this person stands. "
                                  "groundOffsetMetres raises the whole clip.")
    if report["rootMotion"] == "inPlace":
        root[:, [0, 2]] = 0.
    if "liftMetres" in report.get("floorContact", {}):
        root[:, 1] += report["groundOffsetMetres"]
    else:
        # Preserve the order of operations, including a caller's ground offset.
        root[:, 1] = original_y+(height+report["groundOffsetMetres"])
    if not np.isfinite(root).all() or np.max(np.abs(root)) > 1e4:
        raise ValueError("Scaled root outside the Kimodo motion range. Check scale and units.")
    report.update(estimatedHipHeightMetres=height, lowestSoleMetres=report["soles"]["lowestMetres"]+report["groundOffsetMetres"])
    return local, root, report
