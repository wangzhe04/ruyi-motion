"""Run this script in UE 5.5 or 5.9 with one Manny/Quinn skeletal mesh selected.
The adjacent JSON is data only. No project script, remote server or pip packages required.
"""
import json
import math
from pathlib import Path

IDENTITY = (0., 0., 0., 1.)
ZERO = (0., 0., 0.)
# An arm neither locks straight nor folds flat. Before it is straight the shoulder blade comes along, then the back.
STRAIGHT, FOLDED, EASY = .995, .27, .93
SHRUG, STOOP = math.radians(20), math.radians(12)
REACHED = .02                                 # metres a palm may miss its place


def add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def scale(a, k):
    return tuple(x*k for x in a)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def unit(a):
    s = math.sqrt(dot(a, a))
    if not math.isfinite(s) or s < 1e-8:
        raise ValueError("Degenerate direction or rotation")
    return scale(a, 1/s)


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)


def inv(q):
    return (-q[0], -q[1], -q[2], q[3])


def mul(a, b):
    x, y, z, w = a
    i, j, k, v = b
    return (w*i+x*v+y*k-z*j, w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v, w*v-x*i-y*j-z*k)


def apply(q, v):
    return mul(mul(q, (*v, 0.)), inv(q))[:3]


def blend(a, b, weight):
    if dot(a, b) < 0:
        b = scale(b, -1.)
    return unit(add(scale(a, 1-weight), scale(b, weight)))


def swing(a, b):
    a, b = unit(a), unit(b)
    if dot(a, b) < -.999999:
        return (*unit(cross(a, (0, 0, 1) if abs(a[2]) < .9 else (1, 0, 0))), 0.)
    return unit((*cross(a, b), 1+dot(a, b)))


def yaw(radians):
    return (0., 0., math.sin(radians/2), math.cos(radians/2))


def unwrapped(angle, previous):
    return previous + math.remainder(angle-previous, 2*math.pi)


def reference(mesh):
    import unreal as ue
    component = ue.SkeletalMeshComponent()
    component.set_skeletal_mesh_asset(mesh)
    local, world = {}, {None: (ZERO, IDENTITY)}
    for index in range(component.get_num_bones()):
        name = component.get_bone_name(index)
        parent = str(component.get_parent_bone(name)) if index else None
        transform = component.get_ref_pose_transform(index)
        if max(abs(x-1) for x in transform.scale3d.to_tuple()) > .001:
            raise ValueError("Expected unit-scale bones")
        p, q = transform.translation.to_tuple(), unit(transform.rotation.to_tuple())
        local[str(name)] = (parent, p, q)
        origin, rotation = world[parent]
        world[str(name)] = add(origin, apply(rotation, p)), mul(rotation, q)
    return local, world


def proportion(bind, ref):
    """How much longer the legs of the target are. Travel and height are multiplied by it."""
    return (bind["pelvis"][0][2] - bind["foot_l"][0][2]) / (ref["Hips"][2] - ref["LeftFoot"][2])


def facing(bind):
    left = sub(bind["thigh_l"][0], bind["thigh_r"][0])
    return yaw(math.atan2(left[1], left[0]))


def middle(bind, a, b):
    return scale(add(bind[a][0], bind[b][0]), .5)


def arm_goals(row, bind, names, turn, base, ratio, grown, back):
    """One arm, and where its palm belongs while it touches or holds something or rests on the body.

    Joint angles alone leave it beside that, because this character has other arms, shoulders and another back. A place in
    the scene is the palm of the master in the size of this character, seen from the actor. A place on the body is the same
    spot of the body, measured by the length from hips to shoulders. bind has position and rotation of each bone, names are
    the hips, the spine, clavicle, upper and lower arm and hand, and both thighs and upper arms.
    """
    hips, spine, bones, hand, thighs, shoulders = names

    def seen(bone, point):
        return apply(inv(bind[bone][1]), sub(point, bind[bone][0]))
    chain = [*spine, *bones, hand]
    links = [seen(a, bind[b][0]) for a, b in zip(chain, chain[1:])]
    upper, lower = bones[1:]
    line = unit(sub(bind[hand][0], bind[upper][0]))
    fold = sub(bind[lower][0], bind[upper][0])
    fold = sub(fold, scale(line, dot(fold, line)))
    fold = unit(fold if size(fold) > .002*size(links[-1]) else back)
    arm = dict(hips=hips, spine=spine, bones=bones, hand=hand, back=links[:len(spine)], offsets=links[len(spine):],
               palm=apply(inv(base), scale(apply(turn, row["palmCm"]), grown)), hinge=apply(inv(bind[upper][1]), fold))
    if "weight" in row:
        arm["scene"] = dict(weights=row["weight"], goals=[scale(apply(turn, p), ratio) for p in row["goalCm"]])
    if "body" in row:
        body, low, high = row["body"], middle(bind, *thighs), middle(bind, *shoulders)
        grown = size(sub(high, low))/body["trunkCm"]
        arm["body"] = dict(weights=body["weight"], chest=body["chest"], spots=[
            tuple(seen(bone, add(centre, scale(apply(turn, p), grown))) for bone, centre, p in ((hips, low, a), (spine[-1], high, b)))
            for a, b in zip(body["hipsCm"], body["chestCm"])])
    return arm


def spot(body, frame, hips, chest):
    """The place on the body, from the position and rotation of the hips and of the chest."""
    (low, high), share = body["spots"][frame], body["chest"][frame]
    low, high = (add(at, apply(rotation, p)) for (at, rotation), p in ((hips, low), (chest, high)))
    return add(scale(low, 1-share), scale(high, share))


def hand_goals(data, bind, mapping):
    """The arms of the packet that have a place to meet."""
    rows, n, number = data.get("hands", []), len(data["pelvisCm"]), (int, float)
    ref, axis, arms = dict(zip(data["names"], data["referenceCm"])), facing(bind), {}
    ratio = proportion(bind, ref)

    def sound(weights, *points):
        return (len(weights) == n and all(type(w) in number and 0 <= w <= 1 for w in weights) and all(len(p) == n for p in points)
                and all(len(p) == 3 and all(math.isfinite(x) and abs(x) < 1e6 for x in p) for track in points for p in track))
    for row in rows:
        side, source, body = {"left": "_l", "right": "_r"}[row["side"]], row["side"].capitalize()+"Hand", row.get("body")
        if (side in arms or not sound([0]*n, [row["palmCm"]]*n) or "weight" in row and not sound(row["weight"], row["goalCm"])
                or body and not (sound(body["weight"], body["hipsCm"], body["chestCm"]) and sound(body["chest"])
                                 and 1 < body["trunkCm"] < 1000)):
            raise ValueError("Invalid hand goals")
        if data["rootMotion"] == "inPlace" and "weight" in row:
            row = dict(row, goalCm=[(p[0]-at[0], p[1]-at[1], p[2]) for p, at in zip(row["goalCm"], data["pelvisCm"])])
        hand, knuckle, grown = "hand"+side, "middle_01"+side, ratio
        if source+"Middle2" in ref and knuckle in bind:
            # The same spot of the palm on a hand of another length.
            grown = math.dist(bind[knuckle][0], bind[hand][0])/math.dist(ref[source+"Middle2"], ref[source])
        names = ("pelvis", [f"spine_0{i}" for i in range(1, 6)], [part+side for part in ("clavicle", "upperarm", "lowerarm")], hand,
                 ("thigh_l", "thigh_r"), ("upperarm_l", "upperarm_r"))
        arms[side] = arm_goals(row, bind, names, axis, mapping[hand][1], ratio, grown, apply(axis, (0., -1., 0.)))
    return list(arms.values())


def within(value, low, high):
    return max(low, min(high, value))


def size(v):
    return math.sqrt(dot(v, v))


def turning(axis, angle):
    return (*scale(unit(axis), math.sin(angle/2)), math.cos(angle/2)) if angle else IDENTITY


def follow(part, length, away, limit):
    """The turn of a bone that leads an arm of this length towards a place, at most by the limit. It sets in softly."""
    aside, long, far = cross(part, away), size(part), size(away)
    if size(aside) < 1e-6 or math.dist(away, part) <= length*EASY:
        return IDENTITY
    apart = math.atan2(size(aside), dot(part, away))
    more = apart-math.acos(within((long*long+far*far-(length*EASY)**2)/(2*long*far), -1., 1.))
    return turning(aside, limit*math.tanh(more*more/(more+.1)/limit))


def stretched(rot, arm, start, places):
    """Shoulder, elbow and wrist, each from the joint before, and how far the wrist has to be from the clavicle."""
    shoulder, elbow, end = (apply(rot[bone], p) for bone, p in zip(arm["bones"], arm["offsets"]))
    away, palm = add(shoulder, add(elbow, end)), apply(rot[arm["hand"]], arm["palm"])
    for place, weight in places:
        away = add(scale(away, 1-weight), scale(sub(sub(place, palm), start), weight))
    return shoulder, elbow, end, away


def climb(rot, arm, start):
    """The chest and the clavicle of an arm, from the first bone of the spine."""
    for bone, link in zip(arm["spine"], arm["back"]):
        chest, start = start, add(start, apply(rot[bone], link))
    return chest, start


def stoop(rot, arms, frame, start):
    """Bend the back a little if a shoulder alone cannot bring a hand to its object. Head and arms keep their rotation."""
    turns = []
    for arm in arms:
        weight = arm["scene"]["weights"][frame] if "scene" in arm else 0
        if weight == 0:
            continue
        top = climb(rot, arm, start)[1]
        shoulder, elbow, end, away = stretched(rot, arm, top, [(arm["scene"]["goals"][frame], weight)])
        length, top = size(elbow)+size(end), sub(top, start)
        shoulder = apply(follow(shoulder, length, away, SHRUG), shoulder)
        turns.append(scale(follow(add(top, shoulder), length*1.03, add(top, away), STOOP)[:3], weight))
    total = sum(map(size, turns))
    if total > 0:
        # Two hands that ask for the same bow get it once.
        turn, spine = ZERO, arms[0]["spine"]
        for part in turns:
            turn = add(turn, scale(part, size(part)/total))
        for i, bone in enumerate(spine, 1):
            rot[bone] = mul(unit((*scale(turn, min(1., 5/3*i/len(spine))), 1.)), rot[bone])


def reach(rot, arm, start, places, help):
    """Turn the clavicle, upper and lower arm until the palm is there. The hand keeps its rotation.

    The whole arm turns first, so the elbow keeps its side. Then it bends in its own plane.
    """
    clavicle, upper, lower = arm["bones"]
    shoulder, elbow, end, away = stretched(rot, arm, start, places)
    a, b, line = size(elbow), size(end), add(elbow, end)
    if help > 0:
        turn = blend(IDENTITY, follow(shoulder, a+b, away, SHRUG), help)
        rot[clavicle], shoulder = mul(turn, rot[clavicle]), apply(turn, shoulder)
    straight = sub(away, shoulder)
    # A place inside the shoulder has no direction, nor has an arm folded onto itself. They keep the one of the upper arm.
    line = line if size(line) > .01*(a+b) else elbow
    straight = straight if size(straight) > .01*(a+b) else line
    way, turn = unit(straight), swing(line, straight)
    distance = within(size(straight), (a+b)*FOLDED, (a+b)*STRAIGHT)
    elbow, end = apply(turn, elbow), apply(turn, end)
    # An almost straight arm has no plane of its own. It folds the way an elbow does.
    side = add(elbow, scale(apply(mul(turn, rot[upper]), arm["hinge"]), .004*(a+b)))
    side = unit(sub(side, scale(way, dot(side, way))))
    along = (a*a+distance*distance-b*b)/(2*distance)
    bent = add(scale(way, along), scale(side, math.sqrt(max(0., a*a-along*along))))
    rot[upper] = mul(mul(swing(elbow, bent), turn), rot[upper])
    rot[lower] = mul(mul(swing(end, sub(scale(way, distance), bent)), turn), rot[lower])


def hold(rot, arms, frame, hips, start):
    """Bring the hands of one frame to their places. rot has the rotation of every bone, start is the first bone of the spine."""
    stoop(rot, arms, frame, start)
    for arm in arms:
        chest, top = climb(rot, arm, start)
        places, help = [], arm["scene"]["weights"][frame] if "scene" in arm else 0
        if "body" in arm and arm["body"]["weights"][frame] > 0:
            places.append((spot(arm["body"], frame, hips, (chest, rot[arm["spine"][-1]])), arm["body"]["weights"][frame]))
        if help > 0:
            places.append((arm["scene"]["goals"][frame], help))
        if places:
            reach(rot, arm, top, places, help)


def correspond(data, local, bind):
    """Check the packet and the mesh, and find the source joint and the corrected rest rotation of every bone."""
    if data["schema"] != "ruyi.ue.motion.v1" or data["fps"] != 30:
        raise ValueError("Unsupported Ruyi motion packet")
    names = data["names"]
    n = len(data["pelvisCm"])
    if (len(names) not in (22, 30, 77) or len(set(names)) != len(names)
            or not 3 <= n <= 3600 or n != len(data["rotations"])
            or data["rootMotion"] not in ("travel", "inPlace", "pelvis")):
        raise ValueError("Invalid motion packet")
    ref = dict(zip(names, data["referenceCm"]))
    expected = {"Hips", "Spine1", "Spine2", "Chest", "Head", "Neck1"}
    for side in ("Left", "Right"):
        expected.update(side+name for name in ("Leg", "Shin", "Foot", "ToeBase", "Shoulder", "Arm", "ForeArm", "Hand"))
    if (expected - ref.keys() or len(ref) != len(names)
            or any(len(p) != 3 or not all(math.isfinite(x) and abs(x) < 1000 for x in p) for p in ref.values())):
        raise ValueError("Invalid source reference skeleton")
    required = {"root", "pelvis", "head", "spine_05", "neck_02"}
    for side in ("_l", "_r"):
        required.update(x+side for x in ("thigh", "calf", "foot", "ball", "upperarm", "lowerarm", "hand", "clavicle"))
    if required - local.keys() or local["root"][0] is not None or local["pelvis"][0] != "root":
        raise ValueError("Select an Unreal 5 Manny/Quinn compatible Skeletal Mesh")
    axis = facing(bind)
    ratio = proportion(bind, ref)
    if not .25 < ratio < 4:
        raise ValueError("Expected a centimetre-scale humanoid reference pose")
    mapping = {}
    twist = {}
    ik = {}
    def link(dst, src, child=None, next_src=None):
        if dst not in local or src not in ref:
            return
        adjust = IDENTITY
        if child in bind and next_src in ref:
            actual = sub(bind[child][0], bind[dst][0])
            ideal = apply(axis, sub(ref[next_src], ref[src]))
            adjust = swing(actual, ideal)
        mapping[dst] = (src, mul(adjust, bind[dst][1]))

    link("pelvis", "Hips")
    link("head", "Head")
    link("neck_01", "Neck1")
    if "Neck2" in ref:
        link("neck_02", "Neck2")
    for side, prefix in [("_l", "Left"), ("_r", "Right")]:
        def limb(dst, src, child, next_src):
            link(dst+side, prefix+src, child+side, prefix+next_src)
        limb("clavicle", "Shoulder", "upperarm", "Arm")
        limb("upperarm", "Arm", "lowerarm", "ForeArm")
        limb("lowerarm", "ForeArm", "hand", "Hand")
        limb("thigh", "Leg", "calf", "Shin")
        limb("calf", "Shin", "foot", "Foot")
        limb("foot", "Foot", "ball", "ToeBase")
        link("ball"+side, prefix+"ToeBase")
        palm = prefix+"Hand"
        if palm+"Middle2" in ref and "middle_01"+side in local:
            limb("hand", "Hand", "middle_01", "HandMiddle2")
            # Resolve palm roll with the index-to-pinky span, in addition to the hand axis.
            if all(f+"_01"+side in local for f in ("index", "pinky")):
                hand = "hand"+side
                q = mul(mapping[hand][1], inv(bind[hand][1]))
                along = unit(apply(axis, sub(ref[palm+"Middle2"], ref[palm])))
                actual = apply(q, sub(bind["index_01"+side][0], bind["pinky_01"+side][0]))
                ideal = apply(axis, sub(ref[palm+"Index2"], ref[palm+"Pinky2"]))
                roll = swing(cross(along, actual), cross(along, ideal))
                mapping[hand] = (palm, mul(roll, mapping[hand][1]))
        else:
            mapping["hand"+side] = (palm, mul(mul(mapping["lowerarm"+side][1],
                                                inv(bind["lowerarm"+side][1])), bind["hand"+side][1]))
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            slots = ["01", "02", "03"]
            if finger != "Thumb":
                slots.insert(0, "metacarpal")
            for j, slot in enumerate(slots):
                dst = finger.lower()+"_"+slot+side
                child = finger.lower()+"_"+slots[j+1]+side if j+1 < len(slots) else ""
                link(dst, palm+finger+str(j+1), child, palm+finger+str(j+2))
                if dst in mapping and not child and local[dst][0] in mapping:
                    mapping[dst] = (mapping[dst][0], mul(mapping[local[dst][0]][1], local[dst][2]))
        for start, end in (("upperarm", "lowerarm"), ("lowerarm", "hand"), ("thigh", "calf"), ("calf", "foot")):
            base, tip = start+side, end+side
            segment = sub(bind[tip][0], bind[base][0])
            for i in ("01", "02"):
                name = start+"_twist_"+i+side
                if name in local and local[name][0] == base:
                    fraction = dot(sub(bind[name][0], bind[base][0]), segment)/dot(segment, segment)
                    twist[name] = (base, tip, unit(local[tip][1]), min(1., max(0., fraction)))
        for part in ("hand", "foot"):
            ik["ik_"+part+side] = part+side
    ik["ik_hand_gun"] = "hand_r"
    return mapping, twist, ik


def solve(data, local, bind):
    """Retarget global rotation deltas, correcting T/A rest directions from the actual mesh.

    Where a hand touches or holds something, the arm is then solved for the place of its palm.
    """
    mapping, twist, ik = correspond(data, local, bind)
    names, axis, ref = data["names"], facing(bind), dict(zip(data["names"], data["referenceCm"]))
    ratio = proportion(bind, ref)
    spine = [f"spine_0{i}" for i in range(1, 6)]
    # The pelvis bone lies elsewhere between the hips than the one of the master. A body that turns, leans or rolls does so
    # about its hips, so it is they that have to be in place.
    middle_hips = scale(add(ref["LeftLeg"], ref["RightLeg"]), .5)
    apart = sub(scale(apply(axis, sub(middle_hips, ref["Hips"])), ratio), sub(middle(bind, "thigh_l", "thigh_r"), bind["pelvis"][0]))
    arms = hand_goals(data, bind, mapping)
    for arm in arms:
        if [local[b][0] for b in (*arm["spine"][1:], *arm["bones"], arm["hand"])] != [*arm["spine"], *arm["bones"]]:
            raise ValueError("Select an Unreal 5 Manny/Quinn compatible Skeletal Mesh")
    active = set(mapping) | set(twist) | set(ik) | set(spine) | {"root"}
    tracks = {name: ([], []) for name in local if name in active}
    previous_twist = {}
    heading = 0.
    for frame, (xyz, quats) in enumerate(zip(data["pelvisCm"], data["rotations"])):
        if (len(quats) != len(names) or any(len(q) != 4 or abs(dot(q, q)-1) > .005 for q in quats)
                or len(xyz) != 3 or not all(math.isfinite(x) and abs(x) < 1e6 for x in xyz)):
            raise ValueError("Invalid root or joint tracks")
        source = {k: mul(mul(axis, unit(q)), inv(axis)) for k, q in zip(names, quats)}
        rot = {k: mul(source[src], base) for k, (src, base) in mapping.items()}
        # Three source spine segments drive five separate target tracks.
        curve = [source[k] for k in ("Hips", "Spine1", "Spine2", "Chest")]
        for i, name in enumerate(spine, 1):
            t = i*3/5
            j = min(2, int(t))
            rot[name] = mul(blend(curve[j], curve[j+1], t-j), bind[name][1])
        mode = data["rootMotion"]
        travel = apply(axis, (xyz[0]*ratio, xyz[1]*ratio, 0.))
        if mode == "inPlace":
            travel = ZERO
        # Absolute vertical twist avoids accumulating spurious yaw over a looping sway.
        hips = source["Hips"]
        if math.hypot(hips[2], hips[3]) > 1e-6:
            heading = unwrapped(2*math.atan2(hips[2], hips[3]), heading)
        if not tracks["root"][0]:
            initial = heading
        turn = yaw(heading-initial) if mode == "travel" else IDENTITY
        rot["root"] = mul(turn, bind["root"][1])
        targets = {"root": add(bind["root"][0], travel if mode == "travel" else ZERO),
                   "pelvis": add(travel, add(bind["pelvis"][0], (0., 0., (xyz[2]+ref["LeftFoot"][2]-7.5)*ratio)))}
        targets["pelvis"] = add(targets["pelvis"], sub(apply(hips, apart), apart))
        world = {None: (ZERO, IDENTITY)}
        for name, (parent, p, q) in local.items():
            origin, rotation = world[parent]
            if name in ik:
                targets[name], rot[name] = world[ik[name]]
            if name in targets:
                p = apply(inv(rotation), sub(targets[name], origin))
            if arms and name == spine[0]:
                hold(rot, arms, frame, world["pelvis"], add(origin, apply(rotation, p)))
            if name in rot:
                q = mul(inv(rotation), rot[name])
            if name in twist:
                base, tip, line, fraction = twist[name]
                joint = mul(mul(inv(rot[base]), rot[tip]), inv(local[tip][2]))
                sin_half = dot(line, joint[:3])
                angle = previous_twist.get(name, 0.)
                if math.hypot(sin_half, joint[3]) > 1e-7:
                    angle = unwrapped(2*math.atan2(sin_half, joint[3]), angle)
                previous_twist[name] = angle
                half = angle*fraction/2
                q = mul((*scale(line, math.sin(half)), math.cos(half)), q)
            q = unit(q)
            world[name] = add(origin, apply(rotation, p)), mul(rotation, q)
            if name in tracks:
                positions, rotations = tracks[name]
                positions.append(p)
                rotations.append(scale(q, -1.) if rotations and dot(q, rotations[-1]) < 0 else q)
    return tracks


def missed(arms, play):
    """How far the palms stay from their places. play gives the position and rotation of a bone at a frame."""
    rows = []
    for arm in arms:
        held = arm["scene"]["weights"] if "scene" in arm else None
        for on in ("scene", "body"):
            errors = {}
            for frame, weight in enumerate(arm[on]["weights"] if on in arm else ()):
                if weight < 1 or on == "body" and held and held[frame] > 0:
                    continue
                at, rotation = play(frame, arm["hand"])
                place = (arm["scene"]["goals"][frame] if on == "scene" else
                         spot(arm["body"], frame, play(frame, arm["hips"]), play(frame, arm["spine"][-1])))
                errors[frame] = math.dist(add(at, apply(rotation, arm["palm"])), place)
            if errors:
                rows.append((arm["hand"], on, errors))
    return rows


def hand_report(rows, metres, sides):
    """The same in metres of the scene, one short row for each hand and kind of place."""
    report = []
    for hand, on, errors in rows:
        peak = max(errors, key=errors.get)
        report.append(dict(joint=sides[hand], on=on, frames=len(errors), missedFrames=sum(v*metres > REACHED for v in errors.values()),
                           maxErrorMetres=round(errors[peak]*metres, 4), peakFrame=peak))
    return report


def check_hands(sequence, mesh, data):
    """How far the palms of the saved animation stay from their places, read back from the engine."""
    import unreal as ue
    local, bind = reference(mesh)

    def play(frame, bone):
        pose = sequence.get_anim_pose_at_frame(frame, ue.AnimPoseEvaluationOptions())
        at = ue.AnimPoseExtensions.get_bone_pose(pose, bone, ue.AnimPoseSpaces.WORLD)
        return at.translation.to_tuple(), unit(at.rotation.to_tuple())
    if not data.get("hands"):
        return []
    arms = hand_goals(data, bind, correspond(data, local, bind)[0])
    return hand_report(missed(arms, play), .01, dict(hand_l="left-hand", hand_r="right-hand"))


def import_motion(mesh, packet, asset_name=None):
    import unreal as ue
    data = json.loads(Path(packet).read_text("utf8"))
    tracks = solve(data, *reference(mesh))
    tools = ue.AssetToolsHelpers.get_asset_tools()
    factory = ue.AnimSequenceFactory()
    factory.set_editor_property("target_skeleton", mesh.get_editor_property("skeleton"))
    factory.set_editor_property("preview_skeletal_mesh", mesh)
    directory = "/Game/RuyiMotion"
    if asset_name is None:
        _, name = tools.create_unique_asset_name(directory + "/Ruyi_" + mesh.get_name(), "")
    else:
        import re
        if not re.fullmatch(r"Ruyi_[0-9a-f]{32}", asset_name) or ue.EditorAssetLibrary.does_asset_exist(
                directory + "/" + asset_name):
            raise ValueError("Invalid or occupied new asset name")
        name = asset_name
    asset = tools.create_asset(name, directory, ue.AnimSequence, factory)
    if not asset:
        raise RuntimeError("Cannot create AnimSequence")
    n = len(data["pelvisCm"])
    ctrl = asset.controller
    ctrl.open_bracket("Ruyi Motion Engine", False)
    try:
        ctrl.remove_all_bone_tracks(False)
        ctrl.set_frame_rate(ue.FrameRate(data["fps"], 1), False)
        ctrl.set_number_of_frames(ue.FrameNumber(n-1), False)
        scales = [ue.Vector(1, 1, 1)] * n
        for bone, (positions, rotations) in tracks.items():
            if not ctrl.add_bone_curve(bone, False) or not ctrl.set_bone_track_keys(
                    bone, [ue.Vector(*p) for p in positions], [ue.Quat(*q) for q in rotations], scales, False):
                raise RuntimeError("Cannot write bone " + bone)
    finally:
        ctrl.close_bracket(False)
    asset.set_editor_property("enable_root_motion", data["rootMotion"] == "travel")
    if not ue.EditorAssetLibrary.save_loaded_asset(asset):
        raise RuntimeError("Unable to save animation")
    ue.log(f"Ruyi Motion Engine: {asset.get_path_name()}  {len(tracks)} tracks  {n} keys")
    if asset_name is None:
        for row in check_hands(asset, mesh, data):
            ue.log("Ruyi Motion Engine: {joint} up to {maxErrorMetres} m from its place ({on}), at frame {peakFrame}".format(**row))
    return asset


def main():
    import unreal as ue
    selected = [x for x in ue.EditorUtilityLibrary.get_selected_assets() if isinstance(x, ue.SkeletalMesh)]
    if len(selected) != 1:
        raise ValueError("Select exactly one UE5 Manny/Quinn Skeletal Mesh in Content Browser")
    import_motion(selected[0], Path(__file__).with_name("motion.ue.json"))


if __name__ == "__main__":
    main()
