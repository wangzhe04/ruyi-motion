"""Transfer sampled right-handed Z-up world transforms to the Y-up SOMA 77 skeleton."""
from collections import Counter
import re

import numpy as np
from scipy.spatial.transform import Rotation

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
            report["warnings"].extend(_trunk(names, parents, mapped))
        rig.indices(names, parents, mapped)
        for role, name in fingers.detect(names, parents, rest, mapped).items():
            if role not in overrides and name not in mapped.values():
                mapped[role] = name
        idx = rig.indices(names, parents, mapped)
        report["fingerJoints"] = len(set(fingers.ROLES) & mapped.keys())
        if report["fingerJoints"] < len(fingers.ROLES):
            report["warnings"].append("Unmapped finger joints use SOMA's relaxed hand pose.")
        for side in rig.SIDES:
            for a, b in SEGMENTS:
                if np.linalg.norm(rest[idx[side+a]]-rest[idx[side+b]]) < 1e-6:
                    raise ValueError(f"Coincident {side+a} and {side+b} in the rest pose")
        axes, leg = _basis(rest, idx, report["facing"])
        scale = args.get("scale", 1. if data.get("meta", {}).get("format") == "ue" else rig.REFERENCE_LEG/leg)
        if not np.isfinite(scale) or scale <= 0 or report["rootMotion"] not in ("travel", "inPlace"):
            raise ValueError("Use a positive scale and travel or inPlace rootMotion")
        if leg < .3 or leg > 2.:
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


def _solve(data, report, sk):
    """D = animated_world @ inverse(bind_world). Bone rolls cancel before changing coordinates."""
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
    if report["rootMotion"] == "inPlace":
        root[:, [0, 2]] = 0.
    return local, root


def ue_trajectory(data, report, count):
    """Keep a separate UE root in the coordinates of a UE mannequin (metres and radians), independent of pelvic sway."""
    if (data.get("meta", {}).get("format") != "ue" or report["rootMotion"] != "travel"
            or data["parents"][0] != -1
            or data["names"][0] == report["mapping"]["hips"]):
        return
    rows = np.array([frame[0] for frame in data["frames"]], dtype=float)
    # Undo the reader's Y reflection for horizontal translation and Z twist.
    xy = (rows[:, :2]-rows[0, :2]) * [report["scale"], -report["scale"]]
    if not data["meta"].get("rootMotion") and np.max(abs(xy)) < .00001:
        return
    if report["facing"] != "auto":
        report["warnings"].append("A set facing drops the separate UE root of the source. UE travel will be derived from the pelvis.")
        return
    # The body is turned to the front of the mannequin, UE +Y. Its root has to go the same way.
    # Less than a degree is unevenness of the rest pose: Manny itself has .03 and its own axes stay exact.
    x, y = report["sourceForward"][0], -report["sourceForward"][1]
    if abs(np.arctan2(x, y)) > np.radians(1.):
        xy = xy @ np.array([[y, x], [-x, y]])/np.hypot(x, y)
    if np.min(np.hypot(rows[:, 5], rows[:, 6])) < 1e-6 or np.max(abs(xy)) > 1e4:
        raise ValueError("Invalid UE planar root. Check orientation and scale.")
    yaw = np.unwrap(2*np.arctan2(-rows[:, 5], rows[:, 6]))
    t = np.arange(count) * data["fps"]/30
    return np.column_stack([np.interp(t, np.arange(len(rows)), col)
                            for col in (xy[:, 0], xy[:, 1], yaw-yaw[0])])


def _height(local, root, sk):
    """Lowest sole point after resampling. One constant offset preserves vertical motion and air time."""
    from motion_keys_solve import SIDES, SOLE, TOE
    target = sk.neutral_joints.numpy().astype(float)
    low = np.inf
    for spec in SIDES.values():
        p, r, prev = root, local[:, 0], 0
        for j in (*spec["leg"], spec["toe"]):
            p = p+r @ (target[j]-target[prev])
            r, prev = r @ local[:, j], j
            if j == spec["leg"][-1]:
                low = min(low, float((p[:, 1:2]+r[:, 1] @ SOLE.T).min()))
        low = min(low, float((p[:, 1]+r[:, 1] @ TOE).min()))
    return -low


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
    local, root = _solve(data, report, sk)
    if data["fps"] != 30:
        t = np.minimum(np.arange(count)*data["fps"]/30, len(root)-1)
        i = t.astype(int)
        j = np.minimum(i+1, len(root)-1)
        w = (t-i)[:, None]
        local = mix(local[i], local[j], w[:, None])
        root = root[i] + (root[j]-root[i])*w
    height = _height(local, root, sk)
    root[:, 1] += height+report["groundOffsetMetres"]
    if not np.isfinite(root).all() or np.max(np.abs(root)) > 1e4:
        raise ValueError("Scaled root outside the Kimodo motion range. Check scale and units.")
    report.update(estimatedHipHeightMetres=height, lowestSoleMetres=report["groundOffsetMetres"])
    return local, root, report
