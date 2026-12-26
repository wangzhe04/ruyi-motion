"""Godot humanoid profiles, source-to-target retargeting and independent FK samples."""
import re

import motion_editor_fingers as fingers
import motion_hyperlink as rlink


# Parent-first source semantics. Multiple spine and neck joints are optional, and so are all finger joints.
TRUNK = ("hips", "spine", "spine2", "chest", "neck", "neck2", "head")
LIMB = ("shoulder", "upperarm", "lowerarm", "hand", "upperleg", "lowerleg", "foot", "toes")
SIDES = ("left", "right")
ROLES = TRUNK + tuple(s + limb for s in SIDES for limb in LIMB) + fingers.ROLES
REFERENCE_LEG = .8557915  # Hip to ankle along the bones of the 77-joint reference, in metres.
REQUIRED = {"hips", "head"} | {s + limb for s in SIDES for limb in LIMB if limb not in ("shoulder", "toes")}


def project_path(marker, name):
    """Only local project resources can be pinned to a grant."""
    if (not isinstance(name, str) or not name.startswith("res://") or "\\" in name or ":" in name[6:]
            or any(part in ("", ".", "..") for part in name[6:].split("/"))):
        raise ValueError("Expected res:// followed by a project-relative resource name")
    path = marker.parent / name[6:]
    if (not path.is_relative_to(marker.parent) or not path.is_file()
            or path.resolve(strict=True) != path):
        raise ValueError("Missing or redirected character resource")
    return path


def normalized(name):
    value = re.sub("[^a-z0-9]", "", name.lower())
    for prefix in ("mixamorig", "bip001", "bip01", "def"):
        value = value.removeprefix(prefix)
    return value


def autodetect(names):
    """Reject ambiguous matches. Never infer LeftLeg as a thigh on a Mixamo rig."""
    index = {}
    for name in names:
        index.setdefault(normalized(name), []).append(name)
    # Godot calls a bone Head_2 when a mesh is already called Head.
    stems = {}
    for name in names:
        if numbered := re.fullmatch("(.*[^_0-9])_[2-9]", name):
            stems.setdefault(normalized(numbered[1]), []).append(name)
    for stem, same in stems.items():
        if stem and stem not in index and len(same) == 1:
            index[stem] = same
    out = {}

    def find(role, *options):
        for option in options:
            matches = index.get(option, [])
            if len(matches) > 1:
                return
            if len(matches) == 1 and matches[0] not in out.values():
                out[role] = matches[0]
                return

    find("hips", "hips", "pelvis", "hip")
    find("spine", "spine", "spine1", "spine01")
    find("chest", "upperchest", "chest", "spine3", "spine03", "spine2")
    find("spine2", "chest", "spine2", "spine02", "spine1")
    find("neck", "neck", "neck1", "neck01")
    find("neck2", "neck2", "neck02")
    find("head", "head", "head1", "head01")
    for side in SIDES:
        def written(*variants):
            return [v for candidate in variants for v in (side + candidate, candidate + side[0], side[0] + candidate)]

        def pair(role, *variants):
            find(side + role, *written(*variants))

        def has(*variants):
            return any(v in index for v in written(*variants))
        # SMPL uses shoulder for the upper arm and collar for the clavicle. A clavicle with a shoulder and no bone for the upper arm means the same.
        # Beside a clavicle, or a shoulder with an upper arm, collar_l is a piece of cloth.
        clavicle = not has("upperarm", "arm") if has("shoulder") else has("collar") and not has("clavicle")
        if side+"collar" in index or clavicle and has("collar", "clavicle"):
            pair("shoulder", "collar", "clavicle")
            pair("upperarm", "shoulder", "upperarm", "arm")
        else:
            pair("shoulder", "shoulder", "clavicle")
            pair("upperarm", "upperarm", "arm")
        pair("lowerarm", "lowerarm", "forearm", "elbow")
        pair("hand", "hand", "wrist")
        pair("upperleg", "upperleg", "upleg", "thigh", "hip", "leg")
        pair("lowerleg", "lowerleg", "shin", "knee", "calf", "leg")
        # Beside an ankle, SMPL calls the toes a foot. Without such a foot the ankle has toes of the usual names below it.
        ends = "toes", "toebase", "toe", "toe0"
        # A game rig may have a helper called ankle_l beside its foot. SMPL names all joints of the leg that way and has no calf, no ball and no other toes.
        joints = has("knee") and not has("calf", "shin", "lowerleg", *ends, "ball")
        if side+"ankle" in index or has("ankle") and (joints or not has("foot")):
            pair("foot", "ankle")
            pair("toes", "foot", *ends)
        else:
            pair("foot", "foot")
            pair("toes", *ends)
    return out


def by_shape(names, parents, xyz, up):
    """Roles from where the bones are, for names that say nothing. Returns {} unless every limb is plain to see.

    The two lowest tips on either side of the trunk end the legs, the two that reach out farthest end the arms, and the
    toes tell the front.
    """
    import numpy as np
    xyz, up = np.asarray(xyz, dtype=float), np.asarray(up, dtype=float)/np.linalg.norm(up)
    plain = [re.sub("([a-z])([A-Z])", r"\1_\2", name).lower() for name in names]
    used = [i for i, name in enumerate(plain) if not re.search("twist|roll|target|pole|control|ctrl|(?<![a-z])(ik|end|tip|nub)(?![a-z])", name)]
    children = {i: [j for j in used if parents[j] == i] for i in used}
    high = xyz @ up
    tall = high[used].max()-high[used].min() if used else 0.

    def way(i):
        path = [i]
        while parents[path[-1]] in children:
            path.append(parents[path[-1]])
        return path[::-1]

    def fork(a, b):
        """The last bone that both have above them, and the bones from there to each."""
        a, b = way(a), way(b)
        n = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return (a[n-1], a[n:], b[n:]) if n else (None, [], [])

    def limb(path):
        """The three joints of the two long bones, next to each other."""
        length = [np.linalg.norm(xyz[b]-xyz[a]) for a, b in zip(path, path[1:])]
        if len(length) < 2:
            return None
        k = max(range(len(length)-1), key=lambda k: min(length[k], length[k+1]))
        return k if min(length[k], length[k+1]) > .1*tall and max(length[k], length[k+1]) < 2*min(length[k], length[k+1]) else None

    def pair(tips, score):
        """The best two tips that mirror each other, and whether other limbs would do as well."""
        best, others = None, set()
        for i, a in enumerate(tips):
            for b in tips[i+1:]:
                base, left, right = fork(a, b)
                if base is None or len(left) != len(right) or limb(left) is None or limb(left) != limb(right):
                    continue
                value = score(a, b, base)
                if value is None:
                    continue
                others.add(left[limb(left)])
                if best is None or value > best[0]:
                    best = value, base, left, right
        return best and (*best, len(others) > 1)
    tips = [i for i in used if not children[i]]
    if tall <= 0 or not 4 <= len(tips) <= 200:
        return {}
    level = lambda a, b: abs(high[a]-high[b]) < .05*tall  # noqa: E731
    legs = pair(tips, lambda a, b, base: -high[a]-high[b] if level(a, b) and high[base]-high[a] > .3*tall else None)
    if not legs:
        return {}
    _, hips, one, two, _ = legs
    side = xyz[one[0]]-xyz[two[0]]
    side = side-(side @ up)*up
    if np.linalg.norm(side) < .02*tall:
        return {}
    side /= np.linalg.norm(side)
    middle, inside = xyz[hips] @ side, {*one, *two}
    arms = pair([i for i in tips if i not in inside], lambda a, b, base: (
        abs((xyz[a]-xyz[b]) @ side) if hips in way(base) and high[base] > high[hips]+.1*tall and level(a, b)
        and abs((xyz[a]+xyz[b]) @ side/2-middle) < .08*tall and abs((xyz[a]-xyz[b]) @ side) > .2*tall else None))
    if not arms or arms[4]:
        # Wings reach out like arms.
        return {}
    _, chest, arm_one, arm_two, _ = arms
    if (xyz[arm_one[-1]]-xyz[arm_two[-1]]) @ side < 0:
        arm_one, arm_two = arm_two, arm_one
    k, joints = limb(one), limb(arm_one)
    # A foot is longer in front of the ankle than behind it.
    toes = sum(xyz[leg[-1]]-xyz[leg[k+2]] for leg in (one, two))
    front = toes-(toes @ up)*up
    words = [re.findall("left|right|(?<![a-z])[lr](?![a-z])", plain[leg[k]]) for leg in (one, two)]
    said = [{w[0] for w in row} for row in words]
    if said == [{"l"}, {"r"}] or said == [{"r"}, {"l"}]:
        swapped = said[0] == {"r"}
    elif np.linalg.norm(front) > .02*tall:
        swapped = np.cross(up, front) @ side < 0
    else:
        return {}
    if swapped:
        one, two, arm_one, arm_two = two, one, arm_two, arm_one
    above = [i for i in tips if chest in way(i) and not {*arm_one, *arm_two} & set(way(i)) and abs(xyz[i] @ side-middle) < .05*tall]
    if not above:
        return {}
    top = way(max(above, key=lambda i: high[i]))
    top, trunk = top[top.index(chest)+1:], way(chest)
    trunk = trunk[trunk.index(hips)+1:]
    if not top or not trunk:
        return {}
    # From the neck to the head it is a short way. From the head to the crown it is a long one.
    crown = len(top) > 1 and (xyz[top[-1]]-xyz[top[-2]]) @ up > .085*tall
    skull = next((i for i in top if "head" in plain[i]), top[-2 if crown else -1])
    out = dict(hips=hips, chest=chest, head=skull)
    if len(trunk) > 1:
        out["spine"] = trunk[0]
    if len(trunk) > 2:
        out["spine2"] = trunk[len(trunk)//2]
    if top[0] != skull:
        out["neck"] = top[0]
        if top.index(skull) > 1:
            out["neck2"] = top[top.index(skull)-1]
    for name, leg, arm in (("left", one, arm_one), ("right", two, arm_two)):
        out.update({name+part: leg[k+i] for i, part in enumerate(LIMB[4:]) if k+i < len(leg)})
        out.update({name+part: arm[joints+i] for i, part in enumerate(LIMB[1:4])})
        if joints:
            out[name+"shoulder"] = arm[joints-1]
    return {role: names[i] for role, i in out.items()}


def order(parents):
    children = [[] for _ in parents]
    sequence = []
    for i, p in enumerate(parents):
        if type(p) is not int or not -1 <= p < len(parents):
            raise ValueError("Invalid target skeleton parent")
        if p == -1:
            sequence.append(i)
        else:
            children[p].append(i)
    for parent in sequence:
        sequence.extend(children[parent])
    if len(sequence) != len(parents):
        raise ValueError("Cyclic skeleton")
    return sequence


def below(names, parents, these):
    """The joints with these names and all that hangs on them."""
    found = set()
    for i in order(parents) if these else ():
        if names[i] in these or parents[i] in found:
            found.add(i)
    return found


def indices(names, parents, mapping):
    if len(set(names)) != len(names) or len(names) != len(parents):
        raise ValueError("Ambiguous skeleton")
    if not REQUIRED.issubset(mapping):
        raise ValueError("Missing humanoid bones: " + ", ".join(sorted(REQUIRED - mapping.keys())))
    if (set(mapping) - set(ROLES) or len(set(mapping.values())) != len(mapping)
            or not all(n in names for n in mapping.values())):
        raise ValueError("Invalid mapping. Use distinct existing target bones.")
    by_role = {role: names.index(name) for role, name in mapping.items()}
    order(parents)
    for chain in (TRUNK, *(("hips", *(s + part for part in limb))
                            for s in SIDES for limb in (LIMB[:4], LIMB[4:])),
                  *((s + "hand", *roles) for s in SIDES for roles in fingers.CHAINS[s].values())):
        selected = [by_role[role] for role in chain if role in by_role]
        for a, b in zip(selected, selected[1:]):
            ancestor = parents[b]
            while ancestor >= 0 and ancestor != a:
                ancestor = parents[ancestor]
            if ancestor != a:
                raise ValueError(f"Humanoid mapping conflicts with bone hierarchy: {names[b]} is not below {names[a]}. "
                                 "A control rig has to be exported as deforming bones first")
    return by_role


def profile(marker, character, probe, overrides, root_motion, *, foot_lock=False, cycle_closure=False):
    """Capture an immutable local profile. Re-probe only when the owner grants it again."""
    if root_motion not in ("travel", "inPlace") or not isinstance(overrides, dict):
        raise ValueError("Choose travel or inPlace and a role-to-bone JSON object")
    names = probe["names"]
    if not 14 <= len(names) <= 1024 or not all(isinstance(n, str) and n for n in names):
        raise ValueError("Use a humanoid skeleton with named bones")
    if type(probe.get("skinnedMeshes")) is not int or probe["skinnedMeshes"] < 1:
        raise ValueError("No weighted skinned mesh resolves to the selected Skeleton3D. "
                         "In Godot, verify the MeshInstance3D Skeleton path, Skin and bone weights, "
                         "including when opening an older scene, then grant the character again.")
    mapped, shape = autodetect(names), False
    if not overrides and not REQUIRED.issubset(mapped):
        unmapped = dict(probe, names=names)
        found = by_shape(names, probe["parents"], rest_pose(unmapped)[0], probe.get("up", [0., 1., 0.]))
        mapped, shape = (found, True) if found else (mapped, False)
    for role, name in overrides.items():
        if role not in ROLES or name is not None and not isinstance(name, str):
            raise ValueError("Use supported roles, exact bone names and null for omitted optional roles")
        if name is None:
            mapped.pop(role, None)
        else:
            mapped[role] = name
    if missing := sorted(REQUIRED-mapped.keys()):
        raise ValueError(f"Missing humanoid bones: {', '.join(missing)}. Name them in a JSON object of role and bone and grant again "
                         f"with --mapping. The bones are: {', '.join(names[:120])}")
    idx = indices(names, probe["parents"], mapped)
    carrying = set()
    for i in idx.values():
        while i >= 0:
            carrying.add(names[i])
            i = probe["parents"][i]
    if bad := sorted(carrying & set(probe.get("uneven", []))):
        raise ValueError(f"Mirrored, sheared or unevenly scaled bones carry the body: {', '.join(bad)}. Apply their scale and export again.")
    uneven = sorted(set(names) & set(probe.get("uneven", [])))
    # Fingers belong to the hands that were chosen. What the owner says about a finger goes first, unclear ones stay out.
    hanging = below(names, probe["parents"], uneven)
    for role, name in fingers.detect(names, probe["parents"], rest_pose(probe)[0], mapped).items():
        if role not in overrides and name not in mapped.values() and names.index(name) not in hanging:
            try:
                indices(names, probe["parents"], {**mapped, role: name})
                mapped[role] = name
            except ValueError:
                continue
    files = {}
    for file in (character, *probe["dependencies"]):
        path = project_path(marker, file)
        files[file] = rlink.sha256(path)
        if path.with_name(path.name + ".import").exists():
            files[file + ".import"] = rlink.sha256(project_path(marker, file + ".import"))
    values = {key: probe[key] for key in ("names", "parents", "positions", "rotations", "scales",
                                         "skeleton", "skinnedMeshes")}
    values.update(mapping=mapped, character=character, resources=files, rootMotion=root_motion,
                  up=probe.get("up", [0., 1., 0.]), metresPerUnit=probe.get("metresPerUnit", 1.), **({"turn": probe["turn"]} if "turn" in probe else {}))
    if uneven:
        values["uneven"] = uneven
    if shape:
        # Nobody named these bones. Whoever grants the character should look at the mapping once.
        values["matched"] = "shape"
    if foot_lock:
        if foot_lock is not True or root_motion != "travel":
            raise ValueError("Foot lock is only available on traveling characters")
        values["footLock"] = True
    if cycle_closure:
        if cycle_closure is not True or foot_lock or root_motion != "travel":
            raise ValueError("Use a separate travel profile for cycle closure")
        values["cycleClosure"] = True
    rest = rest_pose(values)[0]
    if skin := skin_of(probe, idx, rest, frame(rest, idx, values["up"])[1]):
        values["skin"] = skin
    return dict(values, profile=rlink.delivery_digest(values))


PARTS = {**dict.fromkeys(("hips", "spine", "spine2", "chest", *(s+"shoulder" for s in SIDES)), "trunk"),
         **dict.fromkeys(("neck", *(s+limb for s in SIDES for limb in ("upperarm", "upperleg"))), "beside"),
         **dict.fromkeys(("neck2", "head", *(s+"lowerleg" for s in SIDES))),
         **{s+limb: f"{s} {part}" for s in SIDES for limb, part in (("lowerarm", "forearm"), ("hand", "hand"))}}


def skin_of(probe, idx, rest, leg):
    """The few points that say how thick the trunk, the hands and the forearms are, or None if the meshes do not tell."""
    from unreal_import import samples
    parts = {idx[role]: part for role, part in PARTS.items() if role in idx}
    parents = {i: p if p >= 0 else None for i, p in enumerate(probe["parents"])}
    vertices = ((tuple(at), tuple(way), [(bone, share) for bone, share in shares]) for at, way, shares in probe.get("skin", ()))
    return samples(vertices, parents, parts, leg/REFERENCE_LEG/100, dict(enumerate(map(tuple, rest.tolist()))))


def validate(marker, rig):
    if "cycleClosure" in rig and (rig["cycleClosure"] is not True or "footLock" in rig
                                  or rig["rootMotion"] != "travel"):
        raise ValueError("Invalid cycle closure profile")
    if "footLock" in rig and (rig["footLock"] is not True or rig["rootMotion"] != "travel"):
        raise ValueError("Invalid foot lock profile")
    if (rig.get("profile") != rlink.delivery_digest({k: v for k, v in rig.items() if k != "profile"})
            or rig["character"] not in rig["resources"] or
            any(rlink.sha256(project_path(marker, name)) != digest for name, digest in rig["resources"].items())):
        raise ValueError("Character or rig profile changed. Inspect the character and regrant locally.")


def rest_pose(rig):
    import numpy as np
    from scipy.spatial.transform import Rotation
    n = len(rig["names"])
    xyz = np.asarray(rig["positions"], dtype=float)
    quat = np.asarray(rig["rotations"], dtype=float)
    scale = np.asarray(rig["scales"], dtype=float)
    if (xyz.shape != (n, 3) or quat.shape != (n, 4) or scale.shape != (n,)
            or not all(np.isfinite(v).all() for v in (xyz, quat, scale)) or not (scale > 0).all()):
        raise ValueError("Invalid Godot rest transforms")
    local = Rotation.from_quat(quat).as_matrix()
    pos, rotation, size = xyz.copy(), local.copy(), scale.copy()
    for i in order(rig["parents"]):
        parent = rig["parents"][i]
        if parent >= 0:
            pos[i] = pos[parent] + rotation[parent] @ (xyz[i] * size[parent])
            rotation[i] = rotation[parent] @ local[i]
            size[i] *= size[parent]
    if not np.isfinite(pos).all() or not np.isfinite(size).all() or not (size > 0).all():
        raise ValueError("Invalid target bone scale")
    return pos, rotation, size, local


def frame(rest, idx, vertical=(0., 1., 0.)):
    """World up is fixed by gravity. A forward-leaning spine must never tilt root travel."""
    import numpy as np
    def unit(v):
        length = np.linalg.norm(v)
        if not np.isfinite(length) or length < 1e-6:
            raise ValueError("Degenerate reference pose")
        return v / length
    y = unit(np.asarray(vertical, dtype=float))
    if y.shape != (3,) or np.dot(rest[idx["head"]] - rest[idx["hips"]], y) <= 0:
        raise ValueError("Check the target skeleton's vertical axis")
    z = unit(np.cross(rest[idx["leftupperleg"]] - rest[idx["rightupperleg"]], y))
    x = np.cross(y, z)
    leg = np.mean([np.linalg.norm(rest[idx[s + "upperleg"]] - rest[idx[s + "lowerleg"]]) +
                   np.linalg.norm(rest[idx[s + "lowerleg"]] - rest[idx[s + "foot"]]) for s in SIDES])
    if not np.isfinite(leg) or leg < 1e-6:
        raise ValueError("Degenerate leg length")
    return np.column_stack((x, y, z)), float(leg)


def align(u, v):
    """Minimum swing from a target bind direction to the aligned source rest direction."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-6:
        raise ValueError("Coincident limb joints")
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    axis, dot = np.cross(u, v), np.dot(u, v)
    n = np.linalg.norm(axis)
    if n < 1e-7:
        if dot < 0:
            raise ValueError("Opposing limb directions. Check the left/right bone mapping.")
        return np.eye(3)
    return Rotation.from_rotvec(axis * (np.arctan2(n, dot) / n)).as_matrix()


def support_height(labels, dst, parents, rest, bind, poses, delta, up, metres):
    """One constant height correction from target ankle/toe support, never a frame-wise foot pin."""
    import numpy as np
    n = len(delta)
    if labels is None:
        return 0., dict(supportFrames=0, heightOffsetMetres=0.)
    contacts = np.asarray(labels)
    if contacts.shape not in ((n, 4), (n, 6)) or not np.isfinite(contacts).all():
        raise ValueError("Invalid ankle/toe contact channels")
    # Sum displacements of the moving segments, skipping static helper bones.
    hip = dst["hips"]
    def clearance(j):
        value = delta @ up
        while j != hip:
            parent = parents[j]
            while parent >= 0 and parent not in poses:
                parent = parents[parent]
            if parent < 0:
                raise ValueError("Foot is outside the hip chain")
            segment = rest[j] - rest[parent]
            value += (poses[parent] @ (bind[parent].T @ segment) - segment) @ up
            j = parent
        return value

    lowest = np.full(n, np.inf)
    for side, channels in zip(SIDES, np.split(contacts, 2, axis=1)):
        active = np.any(channels[:, :2] > .5, axis=1)
        for role in ("foot", "toes"):
            if side + role in dst:
                h = clearance(dst[side + role])
                lowest[active] = np.minimum(lowest[active], h[active])
    samples = lowest[np.isfinite(lowest)]
    offset = -float(np.median(samples)) if len(samples) else 0.
    evidence = dict(supportFrames=len(samples), heightOffsetMetres=offset * metres)
    if len(samples):
        evidence["supportHeightP95Metres"] = float(np.percentile(np.abs(samples + offset), 95)) * metres
    return offset, evidence


def above(parents, joint):
    """The joints between this one and the root."""
    while parents[joint] >= 0:
        joint = parents[joint]
        yield joint


def hold_hands(world, movement, sk, src, p, bind, dst, parents, poses, at, change, ratio, report, stays, rig, correction):
    """Bring the hands that touch something to their places, with the same arms as the Unreal import.

    Changes poses of the arms, and of the back for a far reach. Returns the arms and the planned bones, or None.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    import unreal_import as body
    from compose import hand_goals
    xyz, rest = np.empty(world.shape[:3]), np.asarray(sk["rest"], dtype=float)
    for j in order(sk["parents"]):
        parent = sk["parents"][j]
        xyz[:, j] = movement if parent < 0 else xyz[:, parent]+world[:, parent] @ (rest[j]-rest[parent])
    names = list(sk["names"])                 # Those of SMPL-X are other ones.
    for role, name in (("hips", "Hips"), ("chest", "Chest"), *((side+limb, side.capitalize()+name) for side in SIDES for limb, name in (
            ("upperarm", "Arm"), ("lowerarm", "ForeArm"), ("hand", "Hand"), ("upperleg", "Leg")))):
        names[src[role]] = name
    rows = hand_goals(dict(global_rot_mats=world, posed_joints=xyz), names, rest, report)
    if stays:
        path = (movement-movement[0])*[100., 0., 100.]
        rows = [dict(row, goalCm=(np.asarray(row["goalCm"])-path).tolist()) if "goalCm" in row else row for row in rows]
    quat = lambda m: tuple(Rotation.from_matrix(m).as_quat().tolist())  # noqa: E731
    both = [tuple(s+limb for s in SIDES) for limb in ("upperleg", "upperarm")]
    known, spine = {i: role for role, i in dst.items() if role in src}, []
    for row in list(rows):
        # Only a hand and two arm bones on a spine that ends at the hips can be solved like this, with a shoulder or without.
        way, joint = [], dst[row["side"]+"hand"]
        while joint >= 0 and "hips" not in way:
            way.extend([known[joint]] if joint in known else [])
            joint = parents[joint]
        arm = [row["side"]+limb for limb in LIMB[:4] if limb != "shoulder" or row["side"]+limb in dst][::-1]
        back = way[len(arm):-1][::-1]
        if way[:len(arm)] != arm or way[-1] != "hips" or not back or spine and back != spine:
            rows.remove(row)
        else:
            spine = back
    if not rows:
        return None
    used = ["hips", *spine, *both[0], *(s+limb for s in SIDES for limb in LIMB[:4] if s+limb in dst and s+limb in src)]
    stand = {role: (tuple(p[dst[role]].tolist()), quat(bind[dst[role]])) for role in used}
    # An arm without a shoulder bone hangs on the chest. Its shoulder is there, has no length and turns nothing.
    bare = {row["side"]+"shoulder" for row in rows}-set(dst)
    stand.update({role: (stand[role[:-8]+"upperarm"][0], stand[spine[-1]][1]) for role in bare})
    skin, others = None, []
    if rig.get("skin") and any("clearCm" in row.get("body", ()) for row in rows):
        # All that the skin hangs on, by the role of a bone or by its number: fingers turn as far as they are retargeted.
        name = lambda i: known[i] if known.get(i) in used else i  # noqa: E731
        others = [i for i in poses if name(i) == i and any(dst[s+"hand"] in above(parents, i) for s in SIDES)]
        everyone = {name(i): (tuple(p[i].tolist()), quat(bind[i])) for i in range(len(parents))}
        skin = body.Skin(dict(rig["skin"], rows=[[part, at, way, [[name(i), share] for i, share in shares]]
                                                 for part, at, way, shares in rig["skin"]["rows"]]), everyone,
                         {name(i): name(p) if p >= 0 else None for i, p in enumerate(parents)},
                         [name(i) for i in order(parents) if name(i) != i or i in others])
    turn, arms = quat(change), []
    for row in rows:
        side = row["side"]
        arms.append(body.arm_goals(row, stand, ("hips", spine, [side+limb for limb in LIMB[:3]], side+"hand", *both), turn,
                                   quat(correction[side+"hand"] @ bind[dst[side+"hand"]]), ratio/100, ratio/100, tuple((-change[:, 2]).tolist())))
        if skin and "clearCm" in row.get("body", ()):
            arms[-1].update(skin=skin, part=side)
    moved = [*spine, *(bone for arm in arms for bone in arm["bones"])]
    place = dict(dst, **dict.fromkeys(bare, dst[spine[-1]]))
    turns = {role: Rotation.from_matrix(poses[place[role]]).as_quat() for role in {"hips", *moved, *(arm["hand"] for arm in arms),
                                                                                 *(used if skin else ())}}
    turns.update({i: Rotation.from_matrix(poses[i]).as_quat() for i in others})
    first = bind[dst["hips"]].T @ (p[dst[spine[0]]]-p[dst["hips"]])
    starts, again = at+(poses[dst["hips"]] @ first), True
    while again:
        plan = []
        for frame in range(len(at)):
            rot = {role: tuple(q[frame].tolist()) for role, q in turns.items()}
            hips, start = (tuple(at[frame].tolist()), rot["hips"]), tuple(starts[frame].tolist())
            body.hold(rot, arms, frame, hips, start)
            plan.append(dict({role: (None, q) for role, q in rot.items()}, hips=hips))
            plan[-1][spine[-1]] = body.climb(rot, arms[0], start)[0], rot[spine[-1]]
        # What the skin asks for in one frame must not make the next one jump, so it goes over them once more.
        again = not any("steady" in arm.get("body", ()) for arm in arms) and body.steady(arms)
    if skin:
        for frame, row in enumerate(plan):
            rot = {role: q for role, (_, q) in row.items()}
            row.update({role: (place[0], rot[role]) for role, place in skin.place(rot, row["hips"][0]).items() if role != spine[-1]})
    busy = np.max([row[k] if k == "weight" else row["body"]["weight"] for row in rows for k in ("weight", "body") if k in row], axis=0) > 0
    for role in (role for role in moved if role not in bare):
        poses[dst[role]] = np.where(busy[:, None, None], Rotation.from_quat([row[role][1] for row in plan]).as_matrix(), poses[dst[role]])
    return arms, plan


def retarget(data, sk, rig, samples, *, source=None):
    """Transfer global rotations, then solve target local tracks and independent sample poses."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    src = indices(sk["names"], sk["parents"], autodetect(sk["names"]))
    dst = indices(rig["names"], rig["parents"], rig["mapping"])
    common = [role for role in ROLES if role in src and role in dst]
    rest = np.asarray(sk["rest"], dtype=float)
    p, bind, scales, local = rest_pose(rig)
    src_axes, src_length = frame(rest, src)
    dst_axes, dst_length = frame(p, dst, rig.get("up", (0., 1., 0.)))
    change, ratio = dst_axes @ src_axes.T, dst_length / src_length
    movement = np.asarray(data["root_positions"], dtype=float)
    world = np.array(data["local_rot_mats"], dtype=float)
    if (world.shape != (len(movement), len(sk["names"]), 3, 3) or movement.shape != (len(world), 3)
            or not np.isfinite(movement).all() or not np.isfinite(world).all()):
        raise ValueError("Invalid master motion")
    for i in order(sk["parents"]):
        parent = sk["parents"][i]
        if parent >= 0:
            world[:, i] = world[:, parent] @ world[:, i]

    # Compensate A/T-pose differences in the arms and legs without stretching the target.
    correction = {}
    for side in SIDES:
        for a, b in (("upperarm", "lowerarm"), ("lowerarm", "hand"),
                     ("upperleg", "lowerleg"), ("lowerleg", "foot")):
            a, b = side + a, side + b
            correction[a] = align(p[dst[b]] - p[dst[a]], change @ (rest[src[b]] - rest[src[a]]))
    palms = fingers.palms(sk, src, dst, p, change)
    correction.update((side+"hand", change @ palm.T) for side, (palm, _, _) in palms.items())

    parents = rig["parents"]
    hip = dst["hips"]
    # Anchor horizontal translation at the target; preserve vertical deltas and turns.
    delta = (movement - movement[0]) @ change.T * ratio
    up = dst_axes[:, 1]
    if rig["rootMotion"] == "inPlace":
        delta = (delta @ up)[:, None] * up

    if all(side+"upperleg" in role for role in (src, dst) for side in SIDES):
        # The hips joint lies elsewhere between the legs than the one of the master. A body that turns, leans or rolls does
        # so about its hips, so it is they that have to be in place.
        between = lambda x, at: (x[at["leftupperleg"]]+x[at["rightupperleg"]])/2-x[at["hips"]]  # noqa: E731
        apart = change @ between(rest, src)*ratio-between(p, dst)
        shift = (change @ world[:, src["hips"]] @ change.T-np.eye(3)) @ apart
        delta += shift
    targets = {dst[role]: role for role in common}
    poses, tracks = {}, {}
    for i, role in targets.items():
        poses[i] = change @ world[:, src[role]] @ change.T @ correction.get(role, np.eye(3)) @ bind[i]
    offset, height = support_height(data.get("foot_contacts"), dst, parents, p, bind, poses, delta,
                                    up, rig.get("metresPerUnit", 1.))
    delta += offset * up
    report = (source or {}).get("result") or {}
    # The hands keep their turns, so the fingers can be bent first: how far a fist is from the skin depends on them.
    poses.update(fingers.follow(sk, palms, world, src, rig, dst, p, bind, poses))
    held = hold_hands(world, movement, sk, src, p, bind, dst, parents, poses, p[hip]+delta, change, ratio, report,
                      rig["rootMotion"] == "inPlace", rig, correction) if report.get("hands") else None
    targets.update((dst[role], role) for role in fingers.ROLES if role in dst)
    for i in order(parents):
        if i not in targets:
            continue
        # Follow the nearest animated parent through any unanimated twist/helper bones.
        parent = ancestor = parents[i]
        while ancestor >= 0 and ancestor not in tracks:
            ancestor = parents[ancestor]
        parent_basis = np.eye(3) if parent < 0 else bind[parent]
        if ancestor >= 0:
            parent_basis = poses[ancestor] @ (bind[ancestor].T @ parent_basis)
        relative = np.swapaxes(parent_basis, -1, -2) @ poses[i]
        quats = Rotation.from_matrix(relative).as_quat()
        sign = (quats[1:] * quats[:-1]).sum(axis=1)
        quats[1:] *= np.cumprod(np.where(sign < 0, -1., 1.))[:, None]
        tracks[i] = quats

    parent = parents[hip]
    if parent >= 0:
        delta = (delta @ bind[parent]) / scales[parent]
    origin = np.asarray(rig["positions"][hip]) + delta
    lock, closure = None, None
    if rig.get("footLock"):
        from motion_editor_foot_lock import stabilize
        tracks, lock = stabilize(data, sk, rig, source, dst, p, bind, poses, origin, tracks)
    elif rig.get("cycleClosure"):
        from motion_editor_cycle import edges, plan
        original = tracks
        tracks, closure = plan(original, targets, parents, data, source)

    # This FK is computed in Python against the probed rig. Godot re-evaluates the
    # native tracks on the real scene and compares positions and rotations after reload.
    expected = []
    for f in samples:
        positions = np.asarray(rig["positions"], dtype=float).copy()
        positions[hip] = origin[f]
        rotations = local.copy()
        for i in order(parents):
            if i in targets:
                rotations[i] = Rotation.from_quat(tracks[i][f]).as_matrix()
            parent = parents[i]
            if parent >= 0:
                positions[i] = positions[parent] + rotations[parent] @ (positions[i] * scales[parent])
                rotations[i] = rotations[parent] @ rotations[i]
        expected.append({"positions": positions.tolist(),
                         "rotations": Rotation.from_matrix(rotations).as_quat().tolist()})
    # A character may stand turned in its own scene. The motion follows its front, not the scene's.
    # Profiles granted before the probe reported `turn` only know the vertical: swing it onto scene Y the short way.
    # For a Z-up skeleton (up +Z), scene forward +Z then lies along skeleton -Y.
    scene = Rotation.from_quat(rig["turn"]).as_matrix() if "turn" in rig else align(dst_axes[:, 1], (0., 1., 0.))
    front = scene @ dst_axes[:, 2]
    facing = float(np.degrees(np.arctan2(front[0], front[2])))
    report = dict(profile=rig["profile"], mapped=len(tracks), scale=ratio, facingDegrees=round(facing, 3),
                  rootMotion=rig["rootMotion"],
                  skinnedMeshes=rig["skinnedMeshes"], **height)
    result = dict(character=rig["character"], skeleton=rig["skeleton"], names=rig["names"], parents=parents,
                  tracks=[dict(index=i, rotations=q.tolist()) for i, q in tracks.items()], root=hip,
                  origin=origin.tolist(), expected=expected, targetRig=report)
    if rig.get("uneven"):
        result["loose"] = sorted(below(rig["names"], parents, rig["uneven"]))
    if held:
        result["hands"] = held
    if lock is not None:
        result["footLock"] = lock
    if closure is not None:
        result["cycleClosure"] = closure
        if closure["periodFrames"] is not None:
            result["cycleEdges"] = (edges(tracks), edges(original))
    return result


def playback_axes(rig):
    """Local channels for the hips position and the facing direction in the hip's rest frame."""
    import numpy as np
    idx = indices(rig["names"], rig["parents"], rig["mapping"])
    rest, basis, _, _ = rest_pose(rig)
    axes, _ = frame(rest, idx, rig.get("up", (0., 1., 0.)))
    hip = idx["hips"]
    parent = rig["parents"][hip]
    up = axes[:, 1] if parent < 0 else basis[parent].T @ axes[:, 1]
    forward = basis[hip].T @ axes[:, 2]
    if not np.isfinite(up).all() or not np.isfinite(forward).all():
        raise ValueError("Invalid hips orientation")
    return dict(hip=hip, hipName=rig["names"][hip], up=up.tolist(), forward=forward.tolist())
