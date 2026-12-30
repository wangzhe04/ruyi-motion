"""One pose of a clip changed, and the motion around it made again: `edit` of kimodo_generate.

A hand, a foot or the pelvis goes to a place in one frame. The body of that frame is bent so that it gets there, the clip is pinned on both sides, and the
model draws the frames between. Where both feet stand the model is told where, because it lets them slide otherwise. The feet are held afterwards, and if the
first result is not good two more are made and the best one is taken. Everything farther than AROUND frames plus the pins from the frame keeps its bytes.
What earlier edits put somewhere in that part is pinned as well: meta.json beside a clip lists them under `edits`.

Works on the 30 joints of SOMA that the model knows. Other joints of the clip, such as fingers, stay as they are. Metres, Y up, 30 frames a second.
"""
import motion_rules as rules
from motion_quality import PALM, uses_palm

FPS = 30
JOINTS = ("pelvis", "left-hand", "right-hand", "left-foot", "right-foot")
AROUND, PINS, MORE = (rules.generated("edit.window")[key] for key in ("frames", "pins", "more"))
EDGE, LONGEST = rules.generated("edit.edge"), 300                     # The model draws at most 10 seconds at once.
BEND, BEYOND, LEAN = rules.generated("edit.heel"), rules.generated("edit.weight"), rules.generated("edit.lean")
BAD, OFF, SAME = rules.generated("edit.again"), rules.generated("edit.off"), rules.generated("edit.same")
ALONE = ("samples", "promptBatch", "quality", "replaceRange", "scene", "space", "biomechanics", "pins", "constraints", "constraintFile", "transition", "heading",
         "rootMargin", "postprocess", "guidance", "weights")


def bone(joint):
    """The name that the skeleton has for a joint of an edit."""
    return "Hips" if joint == "pelvis" else joint.title().replace("-", "")


def edits_of(clip):
    """The edits that are still in a generated clip, oldest first: rows of joint, frame and position. clip: its name in the studio."""
    import plugin
    if plugin.motion_library.real(clip):
        return []
    try:
        meta = plugin.read((plugin.HOME/clip).with_name("meta.json"))        # Beside the clip itself. A job reads a copy of it that has no neighbours.
    except (OSError, ValueError):
        return []
    return meta.get("edits", []) if meta.get("sha256") == plugin.rlink.sha256(plugin.source(clip, {".npz"})) else []


def _miss(distance, short=0.):
    """Metres outside the reachable tolerance, ignoring subtraction noise at the boundary."""
    excess = distance-OFF-short
    return 0. if excess <= 1e-12 else excess


def _place(data, sk, row):
    """Saved edits without a point label targeted the wrist, even when replayed on a newer engine."""
    joint, frame = row["joint"], row["frame"]
    index = sk.bone_order_names.index(bone(joint))
    palm = row.get("point") == "palm"
    if "posed_joints" in data and (not palm or "global_rot_mats" in data):
        point = data["posed_joints"][frame, index]
        world = data["global_rot_mats"][frame, index] if palm else None
    else:
        pose = Pose(data["local_rot_mats"][frame], data["root_positions"][frame], sk)
        point, world = pose.at[index], pose.world[index]
    return point+world @ PALM[joint.split("-")[0]] if palm else point


def still_there(edits, data, *, keep_misses=False):
    """A range replacement drops displaced targets. A pose edit keeps the delivered positions."""
    import numpy as np
    from compose import skeleton
    places = data["posed_joints"]
    sk = skeleton(places.shape[1])
    kept = []
    for row in edits:
        if not 0 <= row["frame"] < len(places):
            continue
        there = _place(data, sk, row)
        if _miss(np.linalg.norm(there-row["position"])) == 0:
            kept.append(row)
        elif keep_misses:
            kept.append(dict(row, position=there.tolist()))
    return kept


def context(count, frame):
    """[first, end) of the frames of the clip that the model sees: the whole clip, or the ten seconds around the frame."""
    first = max(0, min(frame-LONGEST//2, count-LONGEST))
    return first, min(count, first+LONGEST)


def span(count, frame):
    """[first, end) of what can change. At both ends of it the clip is pinned and the new part fades in."""
    return max(0, frame-AROUND-PINS), min(count, frame+AROUND+PINS+1)


def validate(args, count):
    """Refuse what cannot work, before there is a job. count: frames of the clip."""
    edit = args["edit"]
    if others := sorted(set(ALONE) & args.keys()):
        raise ValueError(f"edit pins, checks and chooses by itself. Leave out {', '.join(others)}.")
    if count < 2*EDGE+1 or not EDGE <= edit["frame"] < count-EDGE:
        raise ValueError(f"edit.frame has to be at least {EDGE} frames from both ends of the clip, so that the body can get there and back. This clip has {count} frames"+(
            f": {EDGE} to {count-EDGE-1}." if count > 2*EDGE else ", which is too short."))
    first, end = context(count, edit["frame"])
    from motion_revise import frames_of
    if len(args["segments"]) != 1 or not args["segments"][0]["text"].strip() or frames_of(args["segments"], FPS, end-first) != [end-first]:
        raise ValueError(f"With edit write one segment: the sentence of the clip, and seconds {round((end-first)/FPS, 4):g}, "+(
            "which is its length." if count <= LONGEST else "the part of it that the model sees."))


class Pose:
    """One body of 30 joints with its rotations in the world and its places."""

    def __init__(self, r, p, sk):
        self.names, self.parents = sk.bone_order_names, sk.joint_parents.tolist()
        rest = sk.neutral_joints.numpy().astype(float)
        self.bones = [rest[j]-rest[a] if a >= 0 else rest[j]*0. for j, a in enumerate(self.parents)]
        self.sk, self.r, self.p = sk, r.astype(float).copy(), p.astype(float).copy()
        self.follow()

    def follow(self):
        import numpy as np
        self.world, self.at = np.empty_like(self.r), np.empty((len(self.r), 3))
        for j, parent in enumerate(self.parents):
            if parent < 0:
                self.world[j], self.at[j] = self.r[j], self.p
            else:
                self.world[j], self.at[j] = self.world[parent] @ self.r[j], self.at[parent]+self.world[parent] @ self.bones[j]

    def of(self, name):
        return self.at[self.names.index(name)]

    def shift(self, way):
        self.p = self.p+way
        self.at = self.at+way

    def turn(self, name, rotation):
        """Turn a joint by a rotation of the world."""
        j = self.names.index(name)
        parent = self.parents[j]
        self.r[j] = rotation @ self.world[j] if parent < 0 else self.world[parent].T @ rotation @ self.world[j]
        self.follow()

    def length(self, *names):
        import numpy as np
        return float(sum(np.linalg.norm(self.bones[self.names.index(name)]) for name in names))


def _between(a, b):
    from motion_edit import _swing
    return _swing(a[None], b[None])[0]


def _lack(far, easy, most):
    """How much of a way a limb leaves to the body. It begins before the limb is straight, so that no elbow snaps."""
    room, over = max(most-easy, .0002), far-easy
    return 0. if over <= 0 else over*over/(4*room) if over < 2*room else over-room


def _legs(pose, places, lift=(0., 0.)):
    """Put the ankles at these places ({side: (ankle, rotation of the foot)}), and turn the foot about its ball if its heel is up."""
    import numpy as np
    from motion_feet import Legs, _reach
    for side, (ankle, sole) in places.items():
        legs = Legs(pose.r[None], pose.p[None], pose.sk)
        thigh, shin, foot = (m[0] for m in _reach(legs, side, ankle[None], sole[None], np.array([lift[side]]), np.array([0])))
        top, knee, heel, toe = legs.ids[side]
        if lift[side]:
            pose.r[toe] = foot.T @ sole @ pose.r[toe]
        pose.r[top], pose.r[knee], pose.r[heel] = legs.hips[0].T @ thigh, thigh.T @ shin, shin.T @ foot
        pose.follow()


def bend(r, p, sk, joint, target, standing, also=None):
    """(rotations, hips, how far the joint is off, degrees that each heel comes up) of the body of one frame that reaches a place.

    standing: whether the left and the right foot stand. They keep their places, and their legs their length, whatever the rest does. also: other joints
    of this frame with their places, which an earlier edit gave them.
    """
    import numpy as np
    from motion_feet import Legs, SIDES, _bent
    pose = Pose(r, p, sk)
    wanted = {name: np.asarray(place, float) for name, place in {joint: target, **(also or {})}.items()}
    target, hands = wanted[joint], {name.split("-")[0].title(): place for name, place in wanted.items() if name.endswith("hand")}
    long = pose.length("LeftShin", "LeftFoot")
    ankles = {side: (pose.of(name+"Foot").copy(), pose.world[pose.names.index(name+"Foot")].copy()) for side, name in enumerate(SIDES)}
    places = {side: ankles[side] for side in (0, 1) if standing[side]}
    was = {side: np.linalg.norm(ankles[side][0]-pose.of(SIDES[side]+"Leg")) for side in (0, 1)}

    def come(side, most):
        """Bring the hips so near that this leg reaches its place."""
        way = places[side][0]-pose.of(SIDES[side]+"Leg")
        far = np.linalg.norm(way)
        if far > most:
            pose.shift(way*(far-most)/far)
    def reach(name):
        arm, far = pose.length(name+"ForeArm", name+"Hand"), np.linalg.norm(hands[name]-pose.of(name+"Arm"))
        return far, far-_lack(far, .975*arm, .9995*arm)
    for side, name in enumerate(("left-foot", "right-foot")):
        if name in wanted:
            places[side] = wanted[name], ankles[side][1]
    if "pelvis" in wanted:
        pose.shift(wanted["pelvis"]-pose.p)
    else:
        for name in hands:
            far, near = reach(name)
            if far > near:
                pose.shift((hands[name]-pose.of(name+"Arm"))*.5*(far-near)/far)
    for _ in range(30):
        for side in places:
            come(side, max(.985*long, was[side] if standing[side] else 0.))
    for _ in range(12 if len(hands) > 1 else 1):                        # The trunk has to find a middle between two hands.
        for name in hands:
            _, near = reach(name)
            for _ in range(8):
                way = hands[name]-pose.of(name+"Arm")
                far = np.linalg.norm(way)
                if abs(far-near) < 1e-7:
                    break
                for part, share in (("Spine1", .25), ("Spine2", .22), ("Chest", .4), (name+"Shoulder", .13)):
                    lever = pose.of(name+"Arm")-pose.of(part)
                    pose.turn(part, _between(lever, lever+way*(far-near)*share/far))
    for name in hands:
        _arm(pose, name, hands[name])
    _legs(pose, places)
    lift = [0., 0.]
    for side in places:
        if not standing[side]:
            continue
        ankle = Legs(pose.r[None], pose.p[None], sk).ids[side][2]
        if _bent(pose.r[ankle][None])[0] <= BEND:
            continue
        low, high, before = 0., 75., pose.r.copy()
        for _ in range(16):
            half = (low+high)/2
            pose.r = before.copy()
            _legs(pose, {side: places[side]}, [half if k == side else 0. for k in (0, 1)])
            low, high = (half, high) if _bent(pose.r[ankle][None])[0] > BEND else (low, half)
        pose.r = before.copy()
        lift[side] = high
        _legs(pose, {side: places[side]}, [high if k == side else 0. for k in (0, 1)])
    return pose.r, pose.p, float(np.linalg.norm(pose.of(bone(joint))-target)), lift


def _arm(pose, name, target):
    """The two bones of an arm. The elbow keeps its side, and the hand stays as it is in the forearm."""
    import numpy as np
    from motion_edit import _orthogonal, _unit
    shoulder, elbow, hand = (pose.of(name+part) for part in ("Arm", "ForeArm", "Hand"))
    upper, lower = pose.length(name+"ForeArm"), pose.length(name+"Hand")
    way, old = target-shoulder, hand-shoulder
    before = _unit(old, pose.world[pose.names.index(name+"Arm")][:, 0])
    axis = _unit(way, before)
    far = np.clip(np.linalg.norm(way), abs(upper-lower)+1e-8, (upper+lower)*.99999)
    plane = elbow-shoulder-before*((elbow-shoulder) @ before)
    # A straight arm has no plane of its own: its elbow goes back.
    behind = -pose.world[pose.names.index("Chest")][:, 2]
    behind = behind-before*(behind @ before)
    plane = plane+behind/max(np.linalg.norm(behind), 1e-8)*max(0., .02-np.linalg.norm(plane))
    plane = _between(before, axis) @ plane
    plane = plane-axis*(plane @ axis)
    along = (upper**2-lower**2+far**2)/(2*far)
    bent = axis*along+_unit(plane, _orthogonal(axis))*np.sqrt(max(0., upper**2-along**2))
    pose.turn(name+"Arm", _between(elbow-shoulder, bent))
    pose.turn(name+"ForeArm", _between(pose.of(name+"Hand")-pose.of(name+"ForeArm"), shoulder+axis*far-pose.of(name+"ForeArm")))


# Shares and middles of the parts of an adult body, after de Leva 1996.
_PARTS = [("Hips", "Chest", .5, .275), ("Chest", "Neck1", .5, .16), ("Neck2", "Head", 1., .07)]+[(side+a, side+b, k, m) for side in ("Left", "Right") for a, b, k, m in (
    ("Arm", "ForeArm", .58, .027), ("ForeArm", "Hand", .6, .0225), ("Leg", "Shin", .41, .1415), ("Shin", "Foot", .45, .0435), ("Foot", "ToeBase", .5, .0135))]


def weight(at, names):
    """Where the weight of a body is. at: joints x 3."""
    return sum(m*(at[names.index(a)]+(at[names.index(b)]-at[names.index(a)])*k) for a, b, k, m in _PARTS)/sum(row[3] for row in _PARTS)


def beside(at, names, moving=None):
    """Metres over the ground from the weight to the area of both feet, 0 above it. moving: the speed of the weight, which may carry it for .3 s."""
    import numpy as np
    corners = []
    for side in ("Left", "Right"):
        toe, ankle = at[names.index(side+"ToeBase")], at[names.index(side+"Foot")]
        ahead = (toe-ankle)[[0, 2]]
        ahead = ahead/max(np.linalg.norm(ahead), 1e-8)
        corners += [toe[[0, 2]], toe[[0, 2]]+ahead*.07]
        if ankle[1]-max(0., toe[1]-.05) < .105:                        # The heel is down as well, on the floor or on a step.
            corners.append(ankle[[0, 2]]-ahead*.03)
    here = weight(at, names)[[0, 2]]
    ways = [here] if moving is None else [here+moving[[0, 2]]*.3*k for k in np.linspace(-1, 1, 21)]
    return max(0., min(_outside(np.array(corners), point) for point in ways)-.04)


def _outside(corners, point):
    """Distance of a point to the convex area of some others."""
    import numpy as np
    from itertools import combinations
    away = corners-point
    # Inside, the directions to the corners leave no gap of half a turn.
    turns = np.sort(np.arctan2(away[:, 1], away[:, 0]))
    if np.diff(np.r_[turns, turns[0]+2*np.pi]).max() < np.pi:
        return 0.
    best = np.inf
    for a, b in combinations(corners, 2):
        line = b-a
        t = np.clip((point-a) @ line/max(line @ line, 1e-12), 0., 1.)
        best = min(best, float(np.linalg.norm(point-a-line*t)))
    return best


def leaning(at, names):
    """Degrees that the trunk leans forwards in every frame, backwards below zero. at: frames x joints x 3."""
    import numpy as np
    trunk = at[:, names.index("Neck1")]-at[:, names.index("Hips")]
    left = at[:, names.index("LeftLeg")]-at[:, names.index("RightLeg")]
    left = left*[1., 0., 1.]
    left = left/np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-8)
    return np.degrees(np.arctan2(np.sum(trunk*np.cross(left, [0., 1., 0.]), axis=1), trunk[:, 1]))


class Edit:
    """What is known of a request before the model is asked."""

    def __init__(self, original, request, held=True, edits=()):
        import numpy as np
        from compose import skeleton
        from motion_feet import Legs, footing
        self.request, self.frame, self.joint = request, request["frame"], request["joint"]
        self.sk, self.full = skeleton(30), skeleton(original["local_rot_mats"].shape[1])
        if uses_palm(self.sk, self.joint):
            self.request = dict(request, point="palm")
        names = self.full.bone_order_names
        self.names, self.mine = self.sk.bone_order_names, [names.index(name) for name in self.sk.bone_order_names]
        self.r, self.p = original["local_rot_mats"][:, self.mine].astype(float), original["root_positions"].astype(float)
        self.count = len(self.p)
        self.first, self.end = span(self.count, self.frame)
        self.seen = context(self.count, self.frame)
        self.at = self.places(self.r, self.p)
        legs = Legs(self.r, self.p, self.sk)
        self.stand = [any(a <= self.frame-2 and self.frame+2 < b for a, b in footing(legs, side)) for side in (0, 1)]
        feet = ("left-foot", "right-foot")
        # What was edited before stays where it is, unless this is the same joint again.
        self.edits = [row for row in edits if row["joint"] != self.joint or abs(row["frame"]-self.frame) > SAME]
        self.earlier = [row for row in self.edits if self.first <= row["frame"] < self.end]
        self.also = {row["joint"]: row["position"] for row in self.earlier if row["frame"] == self.frame}
        keep = [held and stood and name != self.joint and name not in self.also for stood, name in zip(self.stand, feet)]
        self.key, self.short, after = self._bend(keep)
        speed = (weight(self.at[self.frame+4], self.names)-weight(self.at[self.frame-4], self.names))/8*FPS
        # The weight of a walker is beside his feet in many frames. What counts is how much farther the edit takes it.
        self.farther = beside(after, self.names, speed)-beside(self.at[self.frame], self.names, speed)
        self.why = "feet: model" if not held else "a foot is what moves" if self.joint in feet else "not both feet stand" if not all(self.stand) else None
        if self.why is None and self.farther > BEYOND:
            self.why = "the weight would be too far beside them, so it may take a step"
            self.key, self.short, _ = self._bend([False, False])
        self.told = self.why is None

    def _bend(self, keep):
        import numpy as np
        r, p = self.r[self.frame], self.p[self.frame]
        # The model pins the wrist. Keep the hand's world orientation and subtract its rotated offset.
        goals = {self.joint: self.request["position"], **self.also}
        hands = [row["joint"] for row in (self.request, *self.earlier) if row["frame"] == self.frame and row.get("point") == "palm"]
        if hands:
            before = Pose(r, p, self.sk)
            for joint in hands:
                goals[joint] = goals[joint]-before.world[self.names.index(bone(joint))] @ PALM[joint.split("-")[0]]
        key = bend(r, p, self.sk, self.joint, goals.pop(self.joint), keep, goals)
        if hands:
            bent = Pose(key[0], key[1], self.sk)
            for joint in hands:
                index = self.names.index(bone(joint))
                key[0][index] = bent.world[bent.parents[index]].T @ before.world[index]
        after = self.places(key[0][None], key[1][None])[0]
        short = [float(np.linalg.norm(after[self.names.index(bone(row["joint"]))]-goals[row["joint"]])) if row["frame"] == self.frame else 0. for row in self.earlier]
        return key, short, after

    def pose(self, told):
        """The retry with free feet needs its own target and reach estimates."""
        if told or not self.told:
            return self.key, self.short
        if not hasattr(self, "free"):
            self.free = self._bend([False, False])[:2]
        return self.free

    def places(self, r, p):
        import numpy as np
        import torch
        return self.sk.fk(torch.as_tensor(np.asarray(r, float)), torch.as_tensor(np.asarray(p, float)))[1].numpy()

    def tracks(self, told):
        """(constraints for the model, where its origin is, which way it begins)."""
        import numpy as np
        import torch
        from kimodo.motion_rep.smooth_root import get_smooth_root_pos
        from scipy.spatial.transform import Rotation
        a, b = self.seen
        smooth = get_smooth_root_pos(torch.from_numpy(self.p[None]).float())[0].numpy().astype(float)
        origin = smooth[a]*[1., 0., 1.]

        def track(kind, frames, r, p, path=None, **more):
            row = dict(type=kind, frame_indices=[int(f)-a for f in frames], root_positions=(p-origin).tolist(),
                       local_joints_rot=Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(*r.shape[:2], 3).tolist(), **more)
            return dict(row, smooth_root_2d=(path-origin)[:, [0, 2]].tolist()) if path is not None else row
        near = [*range(self.first, self.first+PINS), *range(self.end-PINS, self.end)]
        # A few more frames of the rest of the clip, so that the model knows how it goes on.
        rest = [*range(a, max(a, self.first-PINS)), *range(min(b, self.end+PINS), b)]
        far = [rest[int(k)] for k in np.linspace(0, len(rest)-1, 8)] if len(rest) >= 8 else rest
        frames = sorted({*near, *far})
        rows = [track("fullbody", frames, self.r[frames], self.p[frames], smooth[frames]),
                track("end-effector", frames, self.r[frames], self.p[frames], smooth[frames], joint_names=["LeftHand", "RightHand", "LeftFoot", "RightFoot"])]
        def put(joint, frame, r, p):
            here = [frame], r[None], p[None]
            return [track(joint, *here)] if joint != "pelvis" else [
                dict(type="root2d", frame_indices=[frame-a], smooth_root_2d=(p-origin)[None, [0, 2]].tolist()), track("end-effector", *here, joint_names=["Hips"])]
        r, p, _, _ = self.pose(told)[0]
        if told:
            for foot in ("right-foot", "left-foot"):
                if foot not in self.also:
                    rows += put(foot, self.frame, r, p)
        rows += put(self.joint, self.frame, r, p)
        for row in self.earlier:
            if row["frame"] not in near:
                rows += put(row["joint"], row["frame"], *((r, p) if row["frame"] == self.frame else (self.r[row["frame"]], self.p[row["frame"]])))
        across = self.at[a, self.names.index("RightLeg")]-self.at[a, self.names.index("LeftLeg")]
        return rows, origin, float(np.arctan2(across[2], -across[0]))

    def joined(self, original, drawn, origin):
        """The clip with the new part in it. drawn: one result of the model for the frames that it saw."""
        from motion_revise import patch
        a, inner = self.seen[0], slice(self.first-self.seen[0], self.end-self.seen[0])
        from compose import skeleton
        r = drawn["local_rot_mats"]
        made = skeleton(r.shape[1]).bone_order_names
        fresh = original["local_rot_mats"][a+inner.start:a+inner.stop].copy()
        fresh[:, self.mine] = r[inner][:, [made.index(name) for name in self.names]]
        data = patch(original, dict(local_rot_mats=fresh, root_positions=(drawn["root_positions"][inner]+origin).astype("float32")),
                     dict(startFrame=self.first, endFrame=self.end, blendFrames=PINS+1))
        # Keep boundary contacts and both samples that define each loop velocity.
        edge = [self.first, self.end-1, 0, 1, -2, -1]
        for name, channel in data.items():
            channel[edge] = original[name][edge]
        return data

    def still(self):
        """Frames that holding the feet must not touch, for the hips and for the two feet."""
        around, put = [*range(self.first+PINS), *range(self.end-PINS, self.count)], [(self.joint, self.frame), *((row["joint"], row["frame"]) for row in self.earlier)]
        return sorted({*around, *(frame for _, frame in put)}), tuple(sorted({*around, *(frame for joint, frame in put if joint == name)}) for name in ("left-foot", "right-foot"))

    def judge(self, data, receipt=None, told=True):
        """How good a result is, against the clip that it came from: a row for pick()."""
        import numpy as np
        from motion_feet import HIGH, SIDES, Legs, _ruler, _step, beyond, gap, sliding
        r, p = data["local_rot_mats"][:, self.mine], data["root_positions"]
        near = slice(max(0, self.frame-AROUND-PINS-1), min(self.count, self.frame+AROUND+PINS+2))
        close = slice(max(0, self.frame-AROUND), self.frame+AROUND+1)
        middle = slice(max(0, self.frame-AROUND//2), self.frame+AROUND//2+1)

        def turns(r, p):
            """Metres a second by which a knee, an ankle or a toe changes its speed from one frame to the next, the most of all of them."""
            legs = Legs(r[near], p[near], self.sk)
            return np.max([np.linalg.norm(np.diff(legs.places[side][k], 2, axis=0), axis=1) for side in (0, 1) for k in (1, 2, 3)], axis=0)*FPS
        def contacts(r, p):
            return _ruler(Legs(r, p, self.sk), (near.start, near.stop))
        def distance(r, p, ruler):
            return sliding(Legs(r[near], p[near], self.sk), ruler)[0]
        if not hasattr(self, "own"):
            self.ruler = contacts(self.r, self.p)
            self.own = distance(self.r, self.p, self.ruler), np.maximum(beyond(self.r[near], self.sk)[0], 0.), turns(self.r, self.p).max()
        past, names = beyond(r[near], self.sk)
        worse = np.maximum(past-self.own[1], 0.)
        joint = int(worse.max(axis=0).argmax())
        at = self.places(r, p)
        back = np.maximum(np.minimum(leaning(self.at[middle], self.names), 0.)-leaning(at[middle], self.names), 0.).max()
        def off(row):
            place = _place(data, self.full, row) if "posed_joints" in data or row.get("point") else at[row["frame"], self.names.index(bone(row["joint"]))]
            return float(np.linalg.norm(place-row["position"]))
        ruler = contacts(r, p) if receipt is None else None
        slide = receipt["slideMetres"] if receipt is not None else distance(r, p, ruler)
        row = dict(slideMetres=None if slide is None else round(slide, 4), beyondDegrees=round(float(worse.max()), 2), legsMetres=round(gap(Legs(r[close], p[close], self.sk)), 3),
                   leansBackDegrees=round(float(back), 1), offMetres=off(self.request), **({"earlierOffMetres": [off(old) for old in self.earlier]} if self.earlier else {}))
        if worse.max() >= 1:
            row["beyondJoint"] = names[joint]
        # Nobody gets where the arm does not reach.
        key, earlier = self.pose(told)
        misses = sum(_miss(far, short) for far, short in zip([row["offMetres"], *row.get("earlierOffMetres", ())], [key[2], *earlier]))
        jump = turns(r, p)-self.own[2]
        flaw = "the body leans back" if back > LEAN else f"a leg jumps at frame {near.start+1+int(jump.argmax())}" if jump.max() > BAD["jump"] else None
        if flaw is None and (slide is None or self.own[0] is None):
            # An unknown total still leaves intervals where the same foot is down in both clips.
            ruler = ruler or contacts(r, p)

            def wavering(masks, side):
                doubt, other_steps = masks[side][2], masks[1-side][3]
                frames = doubt & (other_steps >= HIGH["step"])
                return frames[1:] & frames[:-1]

            planted = np.zeros(len(SIDES))
            wavered, dragged = 0., False
            for side, name in enumerate(SIDES):
                # Earlier pins are already in the source. Only the current request asks a foot to move.
                if name.lower()+"-foot" == self.joint:
                    continue
                toe = self.names.index(name+"ToeBase")
                old, new = self.at[near, toe], at[near, toe]
                added = _step(new)-_step(old)
                shared = self.ruler[side][0] & ruler[side][0]
                planted[side] = max(0., added[shared].sum())
                # A toe wavering on stairs in either clip can travel farther without proven contact.
                same = np.abs(new[:, 1]-old[:, 1]) < HIGH["near"]
                uncertain = wavering(self.ruler, side) | wavering(ruler, side)
                extra = max(0., float(added[uncertain & same[1:] & same[:-1]].sum()))
                wavered += extra
                if flaw is None and round(extra, 4) > BAD["slide"]:
                    dragged = True
                    flaw = f"the {name.lower()} foot travels {extra*100:.0f} cm farther at the same height"
            extra = round(float(planted.sum()), 4)
            if extra > BAD["slide"]:
                row["addedPlantedMetres"] = round(float(planted.sum())+wavered, 4)
                side = SIDES[planted.argmax()].lower()
                subject = "the feet together slide" if planted.round(4).all() else f"the {side} foot slides"
                flaw = f"{subject} {extra*100:.0f} cm farther while planted"
            elif dragged:
                row["addedPlantedMetres"] = round(wavered, 4)
        return dict(row, fit=flaw is None, **({"flaw": flaw} if flaw else {}), **({"missesMetres": misses} if misses > 0 else {}))

    def bad(self, row):
        from motion_feet import APART
        slid = row["slideMetres"] is not None and self.own[0] is not None and row["slideMetres"]-self.own[0] > BAD["slide"]
        return bool(slid or row["beyondDegrees"] > BAD["joint"] or row["legsMetres"] < APART or not row["fit"] or "missesMetres" in row)


def generate(args, progress, device, model):
    """The draft of one edit, in the form of engine._generate_clip."""
    import gc
    import numpy as np
    import torch
    from engine import arrays, clear_model_frames, feet_way, timed
    from kimodo.constraints import load_constraints_lst
    from kimodo.tools import seed_everything
    from motion_feet import chosen, finish, pick
    from motion_revise import validate as check
    from plugin import DEFAULT, source
    request, text = args["edit"], args["segments"][0]["text"]
    original = arrays(source(request["source"], {".npz"}))
    held = feet_way(args) == "held"
    edit = Edit(original, request, held, edits_of(request["source"]))
    seed, steps, margin = args.get("seed", 42), args.get("steps", 100), 0.
    still, still_feet = edit.still()
    made, stopped = [], None

    def report(sequence, **_):
        for index, item in enumerate(sequence):
            if index % 5 == 0:
                progress(f"diffusion {index+1}/{steps}")
            yield item

    def ask(told, current, size, batch):
        progress("text encoding and diffusion")
        tracks, origin, heading = edit.tracks(told)
        conditions = load_constraints_lst(tracks, model.skeleton)
        seed_everything(current)
        with timed(progress, "inferenceMs", seed=current, samples=size):
            output = model([text], [edit.seen[1]-edit.seen[0]], num_denoising_steps=steps, constraint_lst=conditions, num_samples=size, multi_prompt=True, post_processing=True,
                           root_margin=margin, first_heading_angle=heading, progress_bar=report, return_numpy=True)
        for k in range(size):
            drawn = {key: output[key][k] for key in ("local_rot_mats", "root_positions")}
            if len(drawn["root_positions"]) != edit.seen[1]-edit.seen[0] or not all(np.isfinite(value).all() for value in drawn.values()):
                raise ValueError("Invalid generated motion")
            data, feet = finish(edit.joined(original, drawn, origin), edit.full, "held" if held else "model", still=still, still_feet=still_feet, window=(max(0, edit.first-1), min(edit.count, edit.end+1)))
            check(data)
            made.append(dict(data=data, feet=feet, told=told, tracks=tracks, heading=heading, origin=origin.tolist(),
                             provenance=dict(seed=current, batch=batch, sample=k+1, batchSize=size), row=edit.judge(data, feet, told)))
    def more(told, current, size, batch):
        """Whatever becomes of these, there is a result already. Only who cancels gets nothing. False if they failed."""
        nonlocal stopped
        before = len(made)
        try:
            ask(told, current, size, batch)
        except InterruptedError:
            raise
        except Exception as error:
            why = "the card had no memory for them" if "out of memory" in str(error).lower() else f"they failed ({(str(error) or type(error).__name__).splitlines()[0][:100]})"
            stopped = f"{size-len(made)+before} more were to be made, but {why}. "
            clear_model_frames(error)
            gc.collect()
            torch.cuda.empty_cache()
        return stopped is None
    try:
        ask(edit.told, seed, 1, 1)
        if held and edit.bad(made[0]["row"]) and more(edit.told, (seed+1) % 2**32, MORE, 2) and edit.told and all(row["row"]["leansBackDegrees"] > LEAN for row in made):
            # Held to their places the feet make this body lean back. It may step instead.
            more(False, seed, 1+MORE, 3)
    finally:
        del model
    rows = [one["row"] for one in made]
    pool = [k for k, one in enumerate(made) if one["told"] == made[-1]["told"]]                # What was asked for last, if the feet were let go.
    used = pool[pick([rows[k] for k in pool], edit.own[0])]
    best = made[used]
    heel = (best["feet"] or {}).get("heelDegrees")
    told = dict(joint=request["joint"], frame=request["frame"], position=request["position"], offMetres=rows[used]["offMetres"], arrived=_miss(rows[used]["offMetres"]) == 0,
                feetTold=best["told"], **({} if best["told"] else {"feetFree": edit.why or "told where they stand, the body leans back"}),
                **({"heelDegrees": heel} if best["told"] and heel else {}), slideOfTheClipMetres=None if edit.own[0] is None else round(edit.own[0], 4))
    if edit.earlier:
        told["earlier"] = [dict(joint=old["joint"], frame=old["frame"], offMetres=far, stayed=_miss(far) == 0) for old, far in zip(edit.earlier, rows[used]["earlierOffMetres"])]
    if not rows[used]["fit"]:
        told["flaw"] = rows[used]["flaw"]
    told["note"] = _say(told, rows[used])
    if fix := _fix(edit, told, len(made)):
        told["fix"] = fix
    choice = {}
    if len(made) > 1 or stopped:
        choice = dict(choice=dict(made=len(rows), used=used+1, rows=[dict(sample=k+1, **row) for k, row in enumerate(rows)],
                                  note="The first result was not good. "+(stopped or "")+chosen(rows, used)))
    where = dict(source=request["source"], startFrame=edit.first, endFrame=edit.end, blendFrames=PINS+1)
    meta = dict(texts=[text], durations=[(edit.seen[1]-edit.seen[0])/FPS], diffusion_steps=steps, num_samples=1, seed=best["provenance"]["seed"], model=args.get("model", DEFAULT), replaceRange=where)
    current = dict(joint=edit.joint, frame=edit.frame, position=request["position"])
    if "point" in edit.request:
        current["point"] = edit.request["point"]
    meta["edits"] = still_there([*edit.edits, current], best["data"], keep_misses=True)
    provenance = best["provenance"]
    return dict(batch=[best["data"]], quality=None, original=original, meta=meta, tracks=best["tracks"], segmentFrames=[edit.seen[1]-edit.seen[0]], fps=FPS, device=device,
                heading=best["heading"], origin=best["origin"], contextStartFrame=edit.seen[0], rootMargin=margin,
                feet={(provenance["seed"], provenance["sample"]): best["feet"]}, provenance=provenance, edit=told, **choice)


def _say(told, row):
    text = f"In frame {told['frame']} the {told['joint'].replace('-', ' ')} is {told['offMetres']*100:.1f} cm from where it was asked for."
    for old in told.get("earlier", ()):
        text += f" The {old['joint'].replace('-', ' ')} of frame {old['frame']}, moved before, "+("stayed." if old["stayed"] else f"is now {old['offMetres']*100:.0f} cm from its place.")
    text += " Both feet stand, and the model was told where." if told["feetTold"] else f" The model was not told where the feet stand: {told['feetFree']}."
    if "flaw" in told:
        text += f" Look at it: {told['flaw']}."
    if row["slideMetres"] is None or told["slideOfTheClipMetres"] is None:
        return text+" We are not sure where the feet stand in every frame, so total sliding cannot be compared."
    return text+f" In the new part the feet slide {row['slideMetres']*100:.0f} cm, in the clip {told['slideOfTheClipMetres']*100:.0f} cm."


def _fix(edit, told, made):
    """The next step if something is not at its place. Whether the body or the model is to blame makes all the difference for it."""
    key, earlier = edit.pose(told["feetTold"])
    missed, moved = not told["arrived"], [(old, short) for old, short in zip(told.get("earlier", ()), earlier) if not old["stayed"]]
    if missed and _miss(key[2]) > 0:
        return "The body does not get there: ask for a nearer place"+("." if told["joint"] == "pelvis" else ", or move the pelvis first.")
    if any(_miss(short) > 0 for _, short in moved):
        return "The body does not reach both places in one frame: ask for one that is nearer to the other, or move the pelvis first."
    if missed or moved:
        far = max(told["offMetres"] if missed else 0., *(old["offMetres"] for old, _ in moved), 0.)
        return (f"The body can reach it, but the model did not follow in {made} result{'s' if made > 1 else ''}: take another seed, set the pose with motion_keyframe on this clip (base), "
                f"or accept {far*100:.0f} cm.")
    return None
