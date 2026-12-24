"""Hands of an imported Unreal animation, on a character with other arms, shoulders and a longer back than the master."""
import json
from pathlib import Path
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import compose
from motion_editor_comparison import Comparison
import motion_editor_rig as rig
import motion_hyperlink as link
import motion_keys
import motion_keys_solve as solver
from motion_quality import pose_tracks
from test_compose import idle
import test_motion_editor_rig as characters
import test_motion_keys as keys
import unreal_import as ue

BAR = dict(left=[.25, 1.03, .45], right=[-.25, 1.03, .45])
STAND = {"frame": 0, "leftHand": {"relax": True}, "rightHand": {"relax": True}}


def mannequin():
    """Rest pose in centimetres, +X left and +Y forward: a long back, broad shoulders, longer arms, hands turned in."""
    spots = dict(root=(None, (0, 0, 0)), pelvis=("root", (0, 2, 96)), spine_01=("pelvis", (0, 2, 99)), spine_02=("spine_01", (0, 3, 105)),
                 spine_03=("spine_02", (0, 3, 112)), spine_04=("spine_03", (0, 2, 120)), spine_05=("spine_04", (0, 0, 138)),
                 neck_01=("spine_05", (0, -2, 152)), neck_02=("neck_01", (0, 0, 157)), head=("neck_02", (0, 1, 162)))
    for side, x in (("_l", 1), ("_r", -1)):
        for name, parent, at in (("clavicle", "spine_05", (2, -1, 146)), ("upperarm", "clavicle", (19, -4, 144)),
                                 ("lowerarm", "upperarm", (39, -7, 125)), ("hand", "lowerarm", (57, 2, 106)),
                                 ("middle_01", "hand", (63, 6, 100)), ("index_01", "hand", (62, 9, 101)), ("pinky_01", "hand", (61, 2, 99)),
                                 ("ik_hand", "root", (57, 2, 106)), ("lowerarm_twist_01", "lowerarm", (48, -3, 115)),
                                 ("thigh", "pelvis", (10, 2, 94)), ("calf", "thigh", (12, 2, 52)), ("foot", "calf", (14, -1, 8)),
                                 ("ball", "foot", (15, 13, 2)), ("ik_foot", "root", (14, -1, 8))):
            spots[name+side] = (parent if parent in spots else parent+side, (at[0]*x, *at[1:]))
    local, world = {}, {None: (ue.ZERO, ue.IDENTITY)}
    for i, (name, (parent, at)) in enumerate(spots.items()):
        rotation = ue.IDENTITY if name in ("root", "pelvis") else ue.unit((.3*math.sin(i), .4*math.cos(i), .2, 1.))
        origin, base = world[parent]
        local[name] = (parent, ue.apply(ue.inv(base), ue.sub(at, origin)), ue.mul(ue.inv(base), rotation))
        world[name] = (tuple(map(float, at)), rotation)
    return local, world


def play(local, tracks, frame):
    world = {None: (ue.ZERO, ue.IDENTITY)}
    for name, (parent, p, q) in local.items():
        if name in tracks:
            p, q = (row[frame] for row in tracks[name])
        origin, rotation = world[parent]
        world[name] = ue.add(origin, ue.apply(rotation, p)), ue.mul(rotation, q)
    return world


def angle(a, b):
    return math.degrees(2*math.acos(min(1., abs(ue.dot(a, b)))))


class HandTests(unittest.TestCase):
    author = keys.KeyTests.author

    def setUp(self):
        keys.KeyTests.setUp(self)
        self.local, self.bind = mannequin()

    def packet(self, **args):
        """Author a take for Unreal. Returns the packet, the report and the wanted palms in centimetres of the character."""
        result, _, tracks = self.author(unreal=True, **args)
        data = json.loads((self.home / "jobs" / f"{self.count:032x}" / "motion.ue.json").read_text("utf8"))
        size = ue.proportion(self.bind, dict(zip(data["names"], data["referenceCm"])))
        start = tracks["root_positions"][0]*[1, 0, 1]
        return data, result, {s: (solver.points(tracks, keys.SK, s+"-hand")-start)[:, [0, 2, 1]]*100*size for s in solver.SIDES}

    def palm(self, data, world, side):
        """The palm by the fingers alone: the importer must not be asked where it put it."""
        hand, middle, index, pinky = (np.array(world[b+"_"+side[0]][0]) for b in ("hand", "middle_01", "index_01", "pinky_01"))
        ref, source = dict(zip(data["names"], map(np.array, data["referenceCm"]))), side.capitalize()+"Hand"

        def axes(origin, along, a, b):
            x = (along-origin)/np.linalg.norm(along-origin)
            z = np.cross(x, a-b)
            z /= np.linalg.norm(z)
            return np.stack((x, np.cross(z, x), z))
        grown = np.linalg.norm(middle-hand)/np.linalg.norm(ref[source+"Middle2"]-ref[source])
        spot = axes(ref[source], *(ref[source+f] for f in ("Middle2", "Index2", "Pinky2"))) @ (solver.SIDES[side]["palm"][[0, 2, 1]]*100)
        return hand+spot @ axes(hand, middle, index, pinky)*grown

    def held(self, **more):
        hands = {s+"Hand": {"position": BAR[s], "palm": "down", "fingers": "grip"} for s in BAR}
        return dict(poses=[STAND, {"frame": 30, **hands}, {"frame": 50, **hands}, dict(STAND, frame=85), dict(STAND, frame=100)],
                    contacts=[dict(joint=s+"-hand", startFrame=30, endFrame=51) for s in BAR], frames=101, **more)

    def test_palms_meet_the_places_they_hold(self):
        data, result, want = self.packet(**self.held())
        self.assertIn(dict(joint="left-hand", startFrame=30, endFrame=51), result["hands"])
        free = ue.solve({k: v for k, v in data.items() if k != "hands"}, self.local, self.bind)
        tracks = ue.solve(data, self.local, self.bind)
        for frame in (30, 40, 50):
            before, after = (play(self.local, t, frame) for t in (free, tracks))
            for side in BAR:
                with self.subTest(frame=frame, side=side):
                    self.assertGreater(np.linalg.norm(self.palm(data, before, side)-want[side][frame]), 5.)
                    self.assertLess(np.linalg.norm(self.palm(data, after, side)-want[side][frame]), .1)
                    hand = "hand_"+side[0]
                    # The grip keeps its direction, and the IK bones and the twist follow the arm.
                    self.assertLess(angle(before[hand][1], after[hand][1]), .01)
                    self.assertLess(math.dist(after[hand][0], after["ik_"+hand][0]), 1e-6)
        # The arm comes in and leaves without a jump that the free arm does not have.
        for name in ("clavicle_l", "upperarm_l", "lowerarm_l", "spine_05", "clavicle_r", "upperarm_r", "lowerarm_r"):
            steps = [max(angle(a, b) for a, b in zip(t[name][1], t[name][1][1:])) for t in (free, tracks)]
            self.assertLess(steps[1], steps[0]+6., name)

    def test_the_turn_of_a_forearm_goes_into_its_twist_bones(self):
        _, _, tracks = self.author(frames=41, poses=[
            {"frame": 0}, {"frame": 20, "leftHand": {"position": [.2, 1.1, .4], "palm": "up"}}, {"frame": 40}], unreal=True)
        data = json.loads((self.home / "jobs" / f"{self.count:032x}" / "motion.ue.json").read_text("utf8"))
        data.pop("hands", None)
        del tracks
        plain = {name: row for name, row in self.local.items() if "twist" not in name}
        spread, whole = ue.solve(data, self.local, self.bind), ue.solve(data, plain, {name: self.bind[name] for name in (None, *plain)})

        def turned(tracks, bone):
            """Degrees about the bone from the first to the middle frame."""
            line = ue.unit(self.local["hand_l"][1])
            q = ue.mul(ue.inv(tracks[bone][1][0]), tracks[bone][1][20])
            return abs(math.degrees(2*math.atan2(ue.dot(line, q[:3]), q[3])+math.pi) % 360-180)
        self.assertGreater(turned(whole, "lowerarm_l"), 40.)
        self.assertLess(turned(spread, "lowerarm_l"), 10.)
        self.assertGreater(turned(spread, "lowerarm_twist_01_l"), 15.)
        for frame in (0, 10, 20, 30):
            a, b = play(self.local, spread, frame), play(plain, whole, frame)
            self.assertLess(angle(a["hand_l"][1], b["hand_l"][1]), .01)
            self.assertLess(math.dist(a["hand_l"][0], b["hand_l"][0]), 1e-6)

    def test_a_joint_has_no_second_turn(self):
        """A few frames beyond half a turn, as a bad script or a foreign clip has them, must not wring the skin of all that follow."""
        from motion_edit import wound
        wrap = lambda degrees: [math.remainder(math.radians(v), 2*math.pi) for v in degrees]  # noqa: E731
        shown = lambda degrees: [round(math.degrees(v)) for v in ue.wound(wrap(degrees))]  # noqa: E731
        self.assertEqual(shown([0, 145, 210, 275, 0, 0, 0])[-4:], [-85, 0, 0, 0])
        self.assertEqual(shown([0, 100, 170, 190, 200, 170, 100, 0]), [0, 100, 170, 190, 200, 170, 100, 0])       # Over it and back: no jump.
        self.assertEqual(shown([0, -100, -170, -190, -170, 0]), [0, -100, -170, -190, -170, 0])
        self.assertEqual([shown(row) for row in ([], [170], [190])], [[], [170], [-170]])
        rng = np.random.default_rng(3)
        for _ in range(40):
            # The same as the rest of the engine has it, which works on rotations.
            degrees = np.cumsum(rng.normal(0, 45, 60))
            turns = Rotation.from_rotvec(np.radians(degrees)[:, None]*[1., 0, 0]).as_matrix()
            np.testing.assert_allclose(ue.wound(wrap(degrees)), wound(turns, np.array([1., 0, 0])), atol=1e-6)

    def test_the_twist_bones_of_a_leg_come_back(self):
        data = self.packet(frames=30, poses=[dict(STAND), dict(STAND, frame=29)], layers=dict(alive=0), face=False)[0]
        for side, x in (("_l", 1), ("_r", -1)):
            for name, parent, at in (("thigh_twist_01", "thigh", (11, 2, 73)), ("calf_twist_01", "calf", (13, .5, 30))):
                origin, base = self.bind[parent+side]
                spot = (at[0]*x, *at[1:])
                self.local[name+side] = (parent+side, ue.apply(ue.inv(base), ue.sub(spot, origin)), ue.IDENTITY)
                self.bind[name+side] = spot, base
        calm = ue.solve(data, self.local, self.bind)
        names, ref = data["names"], dict(zip(data["names"], data["referenceCm"]))
        line = ue.unit(ue.sub(ref["LeftFoot"], ref["LeftShin"]))
        # The shin turns about itself for three frames, and foot and toes with it.
        for frame, degrees in {10: 145., 11: 210., 12: 275.}.items():
            half = math.radians(degrees)/2
            for joint in ("LeftShin", "LeftFoot", "LeftToeBase"):
                k = names.index(joint)
                data["rotations"][frame][k] = ue.unit(ue.mul(data["rotations"][frame][k], (*ue.scale(line, math.sin(half)), math.cos(half))))
        wrung = ue.solve(data, self.local, self.bind)
        off = [angle(a, b) for a, b in zip(wrung["thigh_twist_01_l"][1], calm["thigh_twist_01_l"][1])]
        self.assertGreater(min(off[10:13]), 20.)
        self.assertLess(max(off[:10]+off[13:]), .01)
        for name in ("calf_twist_01_l", "thigh_twist_01_r", "lowerarm_twist_01_l"):
            self.assertLess(max(angle(a, b) for a, b in zip(wrung[name][1][13:], calm[name][1][13:])), .01, name)
        # Neighbouring keys stay on the short way round.
        for rows in (wrung, calm):
            for q in rows["thigh_twist_01_l"], rows["lowerarm_twist_01_r"]:
                self.assertGreater(min(ue.dot(a, b) for a, b in zip(q[1], q[1][1:])), 0.)

    def test_arms_that_hold_nothing_keep_their_motion(self):
        data, _, _ = self.packet(**self.held())
        free = ue.solve({k: v for k, v in data.items() if k != "hands"}, self.local, self.bind)
        tracks = ue.solve(data, self.local, self.bind)
        touched = np.max([row["weight"] for row in data["hands"]], axis=0) > 0
        self.assertTrue(touched[30-compose.HAND_FADE+1:50+compose.HAND_FADE].all())
        for name in tracks:
            for new, old in zip(tracks[name], free[name]):
                self.assertEqual([a for a, t in zip(new, touched) if not t], [a for a, t in zip(old, touched) if not t], name)
        # Legs, pelvis and head turn as before all the time, and no bone changes its length.
        for frame in range(0, 101, 10):
            before, after = (play(self.local, t, frame) for t in (free, tracks))
            for name in ("pelvis", "foot_l", "foot_r", "head"):
                self.assertLess(angle(before[name][1], after[name][1]), .01, name)
        for name in ("upperarm_l", "lowerarm_l", "hand_l", "spine_05"):
            self.assertEqual(set(tracks[name][0]), {self.local[name][1]})

    def test_which_frames_have_a_place(self):
        """Free and swinging arms have none. A place on the body is told apart from one in the scene."""
        def ask(*hands, **more):
            poses = [dict(frame=20*i, **({"leftHand": h} if h else {})) for i, h in enumerate(hands)]
            data, result, _ = self.packet(poses=poses, frames=20*len(hands), **more)
            return data.get("hands"), [(w["startFrame"], w["endFrame"], w.get("body", False)) for w in result.get("hands", [])]
        free, bar = {"relax": True}, {"position": [.3, 1.1, .4]}
        belt, heart = {"position": [.1, .05, .2], "space": "pelvis"}, {"position": [-.05, 0., .2], "space": "chest"}
        self.assertEqual(ask(free, None, free), (None, []))
        rows, spans = ask(free, bar, free)
        self.assertEqual((spans, [row["side"] for row in rows], "body" in rows[0]), ([(20, 21, False)], ["left"], False))
        self.assertEqual([i for i, w in enumerate(rows[0]["weight"]) if w == 1], [20])
        rows, spans = ask(free, belt, None, heart, free)
        self.assertEqual((spans, "weight" in rows[0]), ([(20, 61, True)], False))
        self.assertEqual(set(rows[0]["body"]["weight"][20:61]), {1.})
        self.assertLess(rows[0]["body"]["chest"][20], rows[0]["body"]["chest"][60])
        # What nobody calls back stays. A hand at the own face goes with the body, however its place is written.
        self.assertEqual(ask(free, bar)[1], [(20, 40, False)])
        self.assertEqual(ask(free, {"position": [0., 1.62, .12]}, free)[1], [(20, 21, True)])
        # An arm that hangs straight down rests on nothing.
        rows, _ = ask(free, {"position": [.22, -.27, 0.], "space": "pelvis"}, free)
        self.assertLess(rows[0]["body"]["weight"][20], .2)

    def test_walking_arms_have_no_place(self):
        poses = [dict(STAND, move="walk", pelvis={"position": [0., .98, 0.]}), dict(frame=90, pelvis={"position": [0., .98, 2.4]})]
        stepped, _, _ = motion_keys.walked(dict(poses=poses), None, 100)
        self.assertTrue(any(row.get("leftHand", {}).get("swings") for row in stepped["poses"]))
        data, result, _ = self.packet(poses=poses, frames=100)
        self.assertNotIn("hands", result)
        self.assertNotIn("hands", data)

    def test_hands_on_the_body_follow_the_body(self):
        """The same spot between hips and shoulders, wherever the body goes and however large it is."""
        hands = {s+"Hand": {"position": [x, .04, .17], "space": "pelvis", "palm": "backward", "fingers": "grip"}
                 for s, x in (("left", .08), ("right", -.06))}
        poses = [dict(hands, frame=f, pelvis={"position": [x, .95, 0.], "yawDegrees": yaw}, spine={"leanDegrees": 12, "twistDegrees": yaw/2})
                 for f, x, yaw in ((0, 0., 0), (30, .1, 25), (59, -.1, -20))]
        data, _, want = self.packet(poses=poses, frames=60)
        tracks = ue.solve(data, self.local, self.bind)
        free = ue.solve({k: v for k, v in data.items() if k != "hands"}, self.local, self.bind)
        ref = dict(zip(data["names"], map(np.array, data["referenceCm"])))
        trunk = np.linalg.norm(np.subtract(*(sum(np.array(self.bind[b+s][0]) for s in ("_l", "_r"))/2 for b in ("upperarm", "thigh"))))
        trunk /= np.linalg.norm(sum(ref[s+"Arm"]-ref[s+"Leg"] for s in ("Left", "Right"))/2)
        for frame in (0, 20, 40, 59):
            hips = data["rotations"][frame][data["names"].index("Hips")]
            master = np.array([*data["pelvisCm"][frame]])+ue.apply(hips, tuple((ref["LeftLeg"]+ref["RightLeg"])/2-ref["Hips"]))
            size = ue.proportion(self.bind, dict(zip(data["names"], data["referenceCm"])))
            for side in BAR:
                spot = (want[side][frame]/size-master)*trunk
                far = []
                for track in (free, tracks):
                    world = play(self.local, track, frame)
                    thighs = sum(np.array(world["thigh"+s][0]) for s in ("_l", "_r"))/2
                    far.append(np.linalg.norm(self.palm(data, world, side)-thighs-spot))
                with self.subTest(frame=frame, side=side):
                    self.assertGreater(far[0], 4.)
                    self.assertLess(far[1], 1.)
        for name in ("clavicle_l", "spine_03", "foot_l", "head"):
            self.assertEqual(tracks[name], free[name], name)

    def test_hands_stay_at_places_close_in_time(self):
        motion = dict(root_positions=torch.zeros(100, 3), posed_joints=torch.zeros(100, 77, 3),
                      global_rot_mats=torch.eye(3).repeat(100, 77, 1, 1))
        windows = [dict(joint="left-hand", startFrame=a, endFrame=b) for a, b in ((10, 20), (30, 40), (80, 81))]
        row, = compose.hand_goals(motion, keys.NAMES, keys.SK.neutral_joints.numpy(), dict(hands=windows))
        weight = row["weight"]
        self.assertEqual((row["side"], set(weight[10:40]), weight[80]), ("left", {1.}, 1.))
        self.assertEqual((weight[60], weight[79] < 1, weight[40] < 1), (0., True, True))
        # A cycle goes on where it ends.
        for window in (dict(joint="left-hand", startFrame=0, endFrame=5), dict(joint="left-hand", startFrame=95, endFrame=100)):
            row, = compose.hand_goals(motion, keys.NAMES, keys.SK.neutral_joints.numpy(), dict(hands=[window], loop=dict(periodFrames=99)))
            self.assertEqual((row["weight"][0], row["weight"][99]), (1., 1.))
            self.assertLess(max(abs(np.diff(row["weight"]))), .15)

    def test_out_of_reach_stays_a_whole_arm(self):
        data, _, _ = self.packet(**self.held())
        for row in data["hands"]:
            row["goalCm"] = [[x, y+150., z] for x, y, z in row["goalCm"]]
        tracks = ue.solve(data, self.local, self.bind)
        free = ue.solve({k: v for k, v in data.items() if k != "hands"}, self.local, self.bind)
        world, rest = (play(self.local, t, 40) for t in (tracks, free))
        arm = sum(math.dist(self.bind[a+"_l"][0], self.bind[b+"_l"][0]) for a, b in (("upperarm", "lowerarm"), ("lowerarm", "hand")))
        self.assertAlmostEqual(math.dist(world["upperarm_l"][0], world["hand_l"][0]), arm*ue.STRAIGHT, places=3)
        self.assertLess(angle(world["clavicle_l"][1], rest["clavicle_l"][1]), math.degrees(ue.SHRUG)+.1)
        self.assertLess(angle(world["spine_05"][1], rest["spine_05"][1]), math.degrees(ue.STOOP)+.1)

    def test_in_place_goals_move_with_the_body(self):
        args = self.held()
        args["poses"] = [dict(p, pelvis={"position": [0., .98, p["frame"]*.004]}) for p in args["poses"]]
        data, _, want = self.packet(**args, rootMotion="inPlace")
        world = play(self.local, ue.solve(data, self.local, self.bind), 40)
        size = ue.proportion(self.bind, dict(zip(data["names"], data["referenceCm"])))
        path = np.array([*data["pelvisCm"][40][:2], 0.])*size
        self.assertGreater(np.linalg.norm(path), 5.)
        self.assertLess(np.linalg.norm(self.palm(data, world, "left")-(want["left"][40]-path)), .1)

    def test_broken_goals_are_refused(self):
        data, _, _ = self.packet(**self.held())
        for change in (dict(side="left"), dict(weight=[2.]*101), dict(goalCm=[[0., 0., 0.]]), dict(palmCm=[math.nan, 0., 0.])):
            bad = dict(data, hands=[data["hands"][0], dict(data["hands"][1], **change)])
            with self.subTest(change), self.assertRaisesRegex(ValueError, "Invalid hand goals"):
                ue.solve(bad, self.local, self.bind)

    def test_the_engine_is_asked_where_the_palms_are(self):
        data, _, want = self.packet(**self.held())
        tracks = ue.solve(data, self.local, self.bind)
        vector = lambda v: SimpleNamespace(to_tuple=lambda: v)  # noqa: E731

        def bone(world, name, space):
            p, q = world[name]
            return SimpleNamespace(translation=vector(ue.add(p, (0., 0., 3.*(name == "hand_r")))), rotation=vector(q))
        unreal = SimpleNamespace(AnimPoseEvaluationOptions=lambda: None, AnimPoseSpaces=SimpleNamespace(WORLD=0),
                                 AnimPoseExtensions=SimpleNamespace(get_bone_pose=bone))
        sequence = SimpleNamespace(get_anim_pose_at_frame=lambda frame, options: play(self.local, tracks, frame))
        with patch.dict("sys.modules", unreal=unreal), patch.object(ue, "reference", return_value=(self.local, self.bind)):
            left, right = ue.check_hands(sequence, None, data)
            self.assertEqual(ue.check_hands(sequence, None, {k: v for k, v in data.items() if k != "hands"}), [])
        self.assertEqual((left["joint"], left["frames"], left["missedFrames"]), ("left-hand", 21, 0))
        self.assertLess(left["maxErrorMetres"], .001)
        self.assertEqual((right["joint"], right["missedFrames"]), ("right-hand", 21))
        self.assertAlmostEqual(right["maxErrorMetres"], .03, delta=.001)

    def test_godot_characters_get_the_same_arms(self):
        """A character with other arms holds the bar and its own belt. Without places in the receipt nothing changes."""
        hands = {s+"Hand": {"position": [x, .05, .2], "space": "pelvis", "fingers": "grip"} for s, x in (("left", .1), ("right", -.1))}
        args = self.held()
        args["poses"] += [dict(hands, frame=130), dict(hands, frame=150)]
        result, data, tracks = self.author(**dict(args, frames=151))
        sk = dict(names=keys.NAMES, parents=keys.SK.joint_parents.tolist(), rest=keys.SK.neutral_joints.tolist())
        for motion in ("travel", "inPlace"):
            hero = dict(characters.target(characters.humanoid()), rootMotion=motion)
            free = rig.retarget(data, sk, hero, [0, 40, 140])
            held = rig.retarget(data, sk, hero, [0, 40, 140], source=dict(result=result))
            self.assertEqual(rig.retarget(data, sk, hero, [0, 40, 140], source=dict(result={}))["tracks"], free["tracks"])
            self.assertEqual(free["origin"], held["origin"])
            comparison = Comparison(data, sk, hero, held)
            comparison.hands = held["hands"]
            rows = comparison.hand_errors(comparison.expected)
            self.assertEqual([(r["joint"], r["on"], r["missedFrames"]) for r in rows],
                             [(s+"-hand", on, 0) for s in ("left", "right") for on in ("scene", "body")])
            before = comparison.hand_errors(Comparison(data, sk, hero, free).expected)
            self.assertGreater(min(r["maxErrorMetres"] for r in before), .03)
            names = hero["names"]
            for old, new in zip(free["tracks"], held["tracks"]):
                name, turned = names[old["index"]], [i for i, (a, b) in enumerate(zip(old["rotations"], new["rotations"])) if not np.allclose(a, b, atol=1e-9)]
                if "Leg" in name or "Foot" in name or "Toes" in name or name == "Hips":
                    self.assertEqual(turned, [], name)
                self.assertFalse({0, 10, 75, 100} & set(turned), name)
            if motion == "travel":
                # The held bar is where the scene has it, seen from the actor.
                wrist = held["expected"][1]
                places = [np.array(wrist["positions"][names.index(s+"Hand")])+Rotation.from_quat(wrist["rotations"][names.index(s+"Hand")]).apply(
                    solver.SIDES[s.lower()]["palm"])*held["targetRig"]["scale"] for s in ("Left", "Right")]
                for side, place in zip(BAR, places):
                    start = tracks["root_positions"][0]*[1, 0, 1]
                    goal = (solver.points(tracks, keys.SK, side+"-hand")[40]-start)*held["targetRig"]["scale"]
                    self.assertLess(np.linalg.norm(place-goal), .002)

    def test_a_character_that_rests_with_low_arms_holds_the_bar(self):
        """The palm, as the master turns it, is at the bar, also if the hand of the character rests turned down."""
        result, data, tracks = self.author(**self.held())
        sk = dict(names=keys.NAMES, parents=keys.SK.joint_parents.tolist(), rest=keys.SK.neutral_joints.tolist())
        hero = json.loads(json.dumps(characters.target(characters.humanoid())))
        for side, degrees in (("Left", -40), ("Right", 40)):
            hero["rotations"][hero["names"].index(side+"UpperArm")] = Rotation.from_euler("z", degrees, degrees=True).as_quat().tolist()
        held = rig.retarget(data, sk, hero, [40], source=dict(result=result))
        size, world = held["targetRig"]["scale"], data["local_rot_mats"][40].astype(float)
        for j, parent in enumerate(sk["parents"]):
            world[j] = world[parent] @ world[j] if parent >= 0 else world[j]
        for side in ("Left", "Right"):
            palm = world[keys.NAMES.index(side+"Hand")] @ solver.SIDES[side.lower()]["palm"]*size
            goal = (solver.points(tracks, keys.SK, side.lower()+"-hand")[40]-tracks["root_positions"][0]*[1, 0, 1])*size
            wrist = held["expected"][0]["positions"][hero["names"].index(side+"Hand")]
            self.assertLess(np.linalg.norm(wrist+palm-goal), .003, side)

    def test_a_body_that_leans_or_rolls_turns_about_its_hips(self):
        """The bone of the pelvis lies elsewhere in every character. The hips have to take the way of the master."""
        tips = ((0, {}), (20, dict(pitchDegrees=40)), (40, dict(pitchDegrees=90, rollDegrees=20)), (60, dict(pitchDegrees=200)), (80, dict(pitchDegrees=360)))
        data, _, _ = self.packet(poses=[dict(frame=f, pelvis=dict(position=[0., 1.2, f/60], **tip)) for f, tip in tips])
        file = np.load(self.home / "jobs" / f"{self.count:032x}" / "motion.npz")
        names, xyz = list(keys.NAMES), file["posed_joints"].astype(float)
        way = (xyz[:, names.index("LeftLeg")]+xyz[:, names.index("RightLeg")])/2
        way = way-way[0]
        frames = range(0, 81, 4)
        size = ue.proportion(self.bind, dict(zip(data["names"], data["referenceCm"])))
        tracks = ue.solve(data, self.local, self.bind)
        hips = np.array([(np.array(world["thigh_l"][0])+world["thigh_r"][0])/2 for world in (play(self.local, tracks, f) for f in frames)])
        np.testing.assert_allclose(hips-hips[0], way[list(frames)][:, [0, 2, 1]]*100*size, atol=.05)
        # Many characters have the joint of the hips away from between the legs. Those that stay in place sway the same way.
        hero = json.loads(json.dumps(characters.target(characters.humanoid())))
        for i, parent in enumerate(hero["parents"]):
            if parent <= 0:
                hero["positions"][i] = (np.array(hero["positions"][i])+np.array([0., .03, .1])*(1 if parent < 0 else -1)).tolist()
        sk = dict(names=names, parents=keys.SK.joint_parents.tolist(), rest=keys.SK.neutral_joints.tolist())
        legs = [hero["mapping"][side+"upperleg"] for side in ("left", "right")]
        legs = [hero["names"].index(x) if isinstance(x, str) else x for x in legs]
        for mode in ("travel", "inPlace"):
            result = rig.retarget({k: file[k] for k in file.files}, sk, dict(hero, rootMotion=mode), list(frames))
            hips = np.array([np.mean([row["positions"][i] for i in legs], axis=0) for row in result["expected"]])
            goal = way[list(frames)]*result["targetRig"]["scale"]
            if mode == "inPlace":
                root = file["root_positions"].astype(float)[list(frames)]
                goal = goal-(root-root[0])*[1, 0, 1]*result["targetRig"]["scale"]
            with self.subTest(mode):
                np.testing.assert_allclose(hips-hips[0], goal, atol=2e-3)

    def test_the_actor_does_not_whirl_round_while_the_body_rolls(self):
        """Upside down a body faces nowhere. The root went once round the vertical there, up to 160 degrees in a frame."""
        for lean, turn in ((3, 0), (10, 0), (30, 60), (-8, -40)):
            tips = ((0, 0, 0, 0), (12, 90, lean, turn*.3), (20, 200, lean, turn*.6), (32, 360, 0, turn))
            data, _, _ = self.packet(poses=[dict(frame=f, pelvis=dict(position=[0., 1.1, f/40], pitchDegrees=pitch, rollDegrees=roll, yawDegrees=yaw)) for f, pitch, roll, yaw in tips])
            tracks = ue.solve(data, self.local, self.bind)
            way = np.degrees(np.unwrap([2*math.atan2(q[2], q[3]) for q in tracks["root"][1]], period=2*math.pi))
            with self.subTest(lean=lean, turn=turn):
                self.assertLess(abs(np.diff(way)).max(), 20.)
                self.assertAlmostEqual(abs(way[-1]-way[0]), abs(turn), delta=2.)
                # Where the body is does not depend on it.
                still = ue.solve(dict(data, rootMotion="inPlace"), self.local, self.bind)
                for frame in (6, 14, 18, 26):
                    a, b = (play(self.local, t, frame)["head"][1] for t in (tracks, still))
                    self.assertLess(angle(a, b), .1)

    def test_what_a_hand_holds_goes_along_with_a_root_of_its_own(self):
        """The root of an Unreal clip walks its whole way on a character of any size. The place of the hand has to walk as far."""
        data, _, _ = self.packet(**self.held())
        self.assertGreater(max(data["hands"][0]["weight"]), .99)
        n, axis = len(data["pelvisCm"]), ue.facing(self.bind)
        self.assertGreater(abs(ue.proportion(self.bind, dict(zip(data["names"], data["referenceCm"])))-1), .02)
        for far in (0., 200., 400.):
            way = [(.3*far*k/(n-1), far*k/(n-1), 0.) for k in range(n)]
            moved = json.loads(json.dumps(data))
            moved["pelvisCm"] = [ue.add(p, w) for p, w in zip(moved["pelvisCm"], way)]
            for row in moved["hands"]:
                row["goalCm"] = [ue.add(p, w) for p, w in zip(row["goalCm"], way)]
            moved["rootXYCmYaw"] = [(*ue.apply(axis, w)[:2], 0.) for w in way]
            tracks, frame = ue.solve(moved, self.local, self.bind), int(np.argmax(moved["hands"][0]["weight"]))
            frames = [f for f in range(n) if moved["hands"][0]["weight"][f] > .99]
            seen = [np.subtract(play(self.local, tracks, f)["hand_l"][0], play(self.local, tracks, f)["pelvis"][0]) for f in frames]
            if not far:
                want = seen
            with self.subTest(far=far):
                np.testing.assert_allclose(seen, want, atol=.05)

    def test_every_human_skeleton_is_served(self):
        """Wrist targets of motion_compose, also on the two smaller skeletons, whose joints have other names or are fewer."""
        for n in (22, 30):
            r, p = idle(40, n)
            np.savez(self.home / "inbox" / "clip.npz", local_rot_mats=r, root_positions=p)
            sk, job = compose.skeleton(n), self.home / "jobs" / f"small{n}"
            job.mkdir()
            wrist = pose_tracks(r.astype(float), p.astype(float), sk, 30)["posed_joints"][20, (compose.SMPL_NAMES if n == 22 else sk.bone_order_names).index("LeftHand")]
            report = compose.compose(job, dict(clips=[dict(source="inbox/clip.npz")], blender=False, unreal=True, targets=[
                dict(joint="left-hand", frame=20, position=(wrist+[0., .15, .15]).tolist())]), lambda stage: None)
            data = json.loads((job / "motion.ue.json").read_text("utf8"))
            tracks = ue.solve(data, self.local, self.bind)
            rows = ue.missed(ue.hand_goals(data, self.bind, ue.correspond(data, self.local, self.bind)[0]),
                             lambda frame, bone: play(self.local, tracks, frame)[bone])
            self.assertLess(rows[0][2][20], .01)
            names = dict(names=sk.bone_order_names, parents=sk.joint_parents.tolist(), rest=sk.neutral_joints.tolist())
            hero, motion = characters.target(characters.humanoid()), compose.arrays(job / "motion.npz")
            held = rig.retarget(motion, names, hero, [20], source=dict(result=report))
            comparison = Comparison(motion, names, hero, held)
            comparison.hands = held["hands"]
            self.assertEqual([(r["joint"], r["frames"], r["missedFrames"]) for r in comparison.hand_errors(comparison.expected)],
                             [("left-hand", 1, 0)])

    def test_cut_and_joined_takes_keep_their_places(self):
        self.packet(**self.held())
        source = "jobs/"+f"{self.count:032x}"+"/motion.npz"
        status = dict(result=dict(hands=[dict(joint="left-hand", startFrame=30, endFrame=51)]))
        (self.home / "jobs" / f"{self.count:032x}" / "status.json").write_text("{}", "utf8")
        job = self.home / "jobs" / "joined"
        job.mkdir()
        clips = [dict(source=source, startFrame=20, endFrame=90), dict(source=source, startFrame=25)]
        with patch.object(link, "checked_status", return_value=status):
            report = compose.compose(job, dict(clips=clips, blendFrames=8, blender=False, unreal=True,
                                               targets=[dict(joint="left-foot", frame=2, position=[0., 0., 0.])]), lambda stage: None)
        self.assertEqual(report["hands"], [dict(joint="left-hand", startFrame=10, endFrame=31), dict(joint="left-hand", startFrame=70, endFrame=88)])
        weight = json.loads((job / "motion.ue.json").read_text("utf8"))["hands"][0]["weight"]
        self.assertEqual((weight[10:31], weight[70:88], weight[50]), ([1.]*21, [1.]*18, 0.))
        # A clip without a receipt, such as generated or foreign motion, asks for nothing.
        with patch.object(link, "checked_status", return_value=dict(state="failed")):
            report = compose.compose(job, dict(clips=clips[:1], blender=False, unreal=True), lambda stage: None)
        self.assertNotIn("hands", report)
        self.assertNotIn("hands", json.loads((job / "motion.ue.json").read_text("utf8")))

    def test_foreign_motion_keeps_its_hands_on_the_body(self):
        belt = dict(leftHand=dict(space="pelvis", position=[.1, .05, .15], palm="backward"), rightHand=dict(space="pelvis", position=[-.1, .05, .15], palm="backward"))
        _, _, want = self.packet(poses=[dict(belt, frame=0), dict(belt, frame=40, pelvis=dict(yawDegrees=30))])
        source, job = "inbox/foreign.npz", self.home / "jobs" / "foreign"
        (self.home / "inbox").mkdir(exist_ok=True)
        (self.home / source).write_bytes((self.home / "jobs" / f"{self.count:032x}" / "motion.npz").read_bytes())
        job.mkdir()
        report = compose.compose(job, dict(clips=[dict(source=source)], blender=False, unreal=True), lambda stage: None)
        self.assertEqual(report["hands"], [dict(joint=s+"-hand", startFrame=0, endFrame=41, body=True, found=True) for s in ("left", "right")])
        data = json.loads((job / "motion.ue.json").read_text("utf8"))
        self.assertTrue(all(row["body"]["found"] and min(row["body"]["weight"]) == 1 for row in data["hands"]))
        _, arms = ue.retarget(data, self.local, self.bind)
        self.assertTrue(all(arm["body"]["found"] for arm in arms))
        # What was asked for wins over what is found.
        report = compose.compose(job, dict(clips=[dict(source=source)], blender=False, unreal=True,
                                           targets=[dict(joint="left-hand", frame=5, position=[.1, 1.1, .3])]), lambda stage: None)
        self.assertEqual(report["hands"][0], dict(joint="left-hand", startFrame=5, endFrame=6))
        self.assertTrue(all(row["found"] and not row["startFrame"] <= 5 < row["endFrame"] for row in report["hands"][1:] if row["joint"] == "left-hand"))
        self.assertIn(dict(joint="right-hand", startFrame=0, endFrame=41, body=True, found=True), report["hands"])

    def test_places_follow_a_changed_timing(self):
        status = dict(result=dict(hands=[dict(joint="left-hand", startFrame=30, endFrame=51)]))
        (self.home / "jobs" / "timed").mkdir()
        (self.home / "jobs" / "timed" / "status.json").write_text("{}", "utf8")
        args = dict(timeMap=dict(startFrame=0, endFrame=90, keys=[dict(frame=50, sourceFrame=30.)]))
        clip = dict(source="jobs/timed/motion.npz", startFrame=0, endFrame=90, sourceFps=30.)
        with patch.object(link, "checked_status", return_value=status):
            row, = compose.carried_hands(args, [clip], [], 90, dict(status="applied"))
            kept, = compose.carried_hands(args, [clip], [], 90, dict(status="reverted"))
            slow, = compose.carried_hands({}, [dict(clip, startFrame=19, sourceFps=60.)], [], 90)
        from motion_time_map import curve
        shown = curve(args["timeMap"], 90)[0]
        self.assertEqual((row["startFrame"], kept["startFrame"], kept["endFrame"]), (50, 30, 51))
        self.assertTrue(shown[row["endFrame"]-1] <= 50 < shown[row["endFrame"]])
        # Output frame k shows source frame 19+2k, so frame 30 is first passed at 6 and 50 last shown before 16.
        self.assertEqual((slow["startFrame"], slow["endFrame"]), (6, 16))

    def test_an_unreal_clip_comes_back_to_its_own_skeleton(self):
        """Read from a mannequin, made a master and written again: the shoulders, elbows, feet, hands and height it had."""
        import motion_asset
        names, count = list(self.local), 12
        def pose(k):
            wave = math.sin(k*2*math.pi/count)
            bends = dict(root=((0, 0, 1), 10*k/count), pelvis=((.2, .1, 1), 12*wave), thigh_l=((1, 0, 0), 25*wave), thigh_r=((1, 0, 0), -25*wave),
                         calf_l=((1, 0, 0), -20), foot_l=((1, .2, .1), 15*wave), clavicle_l=((0, 1, .3), 8*wave), clavicle_r=((0, 1, .3), 5),
                         upperarm_l=((1, .5, .2), 30*wave), upperarm_r=((1, -.5, .2), -30*wave), hand_l=((.3, 1, .5), 25*wave),
                         head=((0, 0, 1), 15*wave), **{f"spine_0{i}": ((.3, .1, 1), 3*wave) for i in range(1, 6)})
            world, rolls = {None: (ue.ZERO, ue.IDENTITY)}, dict(lowerarm_l=50*wave, lowerarm_r=0.)
            for name, (parent, at, turn) in self.local.items():
                origin, base = world[parent]
                if name in bends:
                    axis, degrees = bends[name]
                    # About axes of the character, so that the rolled bones of this rest pose do not matter.
                    axis = ue.apply(ue.inv(self.bind[name][1]), ue.unit(axis))
                    turn = ue.mul(turn, tuple(Rotation.from_rotvec(np.multiply(axis, math.radians(degrees))).as_quat()))
                if name in rolls:
                    line = ue.unit(self.local["hand"+name[-2:]][1])
                    turn = ue.mul(turn, tuple(Rotation.from_rotvec(np.multiply(line, math.radians(rolls[name]))).as_quat()))
                if name == "root":
                    at = (2.*k, 5.*k, 0.)
                if name == "pelvis":
                    at = ue.add(at, (3*wave, 1., 4*wave-3))
                world[name] = ue.add(origin, ue.apply(base, at)), ue.mul(base, turn)
            return world

        def read(world):
            # The reader reflects to a right-handed scene in metres.
            return [[x/100, -y/100, z/100, -a, b, -c, d] for (x, y, z), (a, b, c, d) in (world[n] for n in names)]
        data = dict(names=names, parents=[names.index(p) if p else -1 for p, _, _ in self.local.values()], fps=30, rest=read(self.bind),
                    frames=[read(pose(k)) for k in range(count)], meta=dict(format="ue", rootMotion=True, action="Walk"))
        job = self.home / "jobs" / ("e"*32)
        job.mkdir()
        report = motion_asset._master(job, data, dict(source="inbox/walk.ruyi.json", unreal=True), lambda stage: None)
        self.assertLess(report["poseDifference"]["bones"]["maxMetres"], .005)
        packet = json.loads((job / "motion.ue.json").read_text("utf8"))
        tracks = ue.solve(packet, self.local, self.bind)
        for k in range(count):
            wanted, got = pose(k), play(self.local, tracks, k)
            for name in ("root", "pelvis", "head", *(bone+side for side in ("_l", "_r") for bone in (
                    "clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "ball"))):
                with self.subTest(frame=k, bone=name):
                    self.assertLess(angle(wanted[name][1], got[name][1]), 1.)
                    self.assertLess(math.dist(wanted[name][0], got[name][0]), .5)
        # What does not come back is told.
        for frame in data["frames"]:
            frame[names.index("spine_03")][3:] = Rotation.from_euler("x", 40, degrees=True).as_quat().tolist()
        told = motion_asset._master(job, data, dict(source="inbox/walk.ruyi.json", unreal=True), lambda stage: None)
        self.assertGreater(told["poseDifference"]["bones"]["maxDegrees"], 10.)
        self.assertTrue(any("differs from the source by up to" in w for w in told["warnings"]))

    def test_level_feet_stay_level(self):
        data, _, _ = self.packet(poses=[STAND, dict(STAND, frame=20)], frames=21)
        world = play(self.local, ue.solve(data, self.local, self.bind), 10)
        for side in ("_l", "_r"):
            down = ue.apply(ue.mul(world["foot"+side][1], ue.inv(self.bind["foot"+side][1])), (0., 0., 1.))
            self.assertGreater(down[2], math.cos(math.radians(1.)))

    def test_a_place_in_the_shoulder_does_not_stop_the_import(self):
        local, bind = mannequin()
        arm = dict(bones=("clavicle_l", "upperarm_l", "lowerarm_l"), hand="hand_l", palm=ue.ZERO, hinge=(0., -1., 0.),
                   offsets=[ue.apply(ue.inv(bind[a][1]), ue.sub(bind[b][0], bind[a][0])) for a, b in (
                       ("clavicle_l", "upperarm_l"), ("upperarm_l", "lowerarm_l"), ("lowerarm_l", "hand_l"))])
        start = bind["clavicle_l"][0]
        for place in (bind["upperarm_l"][0], ue.add(bind["upperarm_l"][0], (1e-9, 0., 0.)), start):
            rot = {name: q for name, (_, q) in bind.items()}
            ue.reach(rot, arm, start, [(place, 1.)], 0)
            self.assertTrue(all(math.isfinite(v) for q in rot.values() for v in q))

    def test_a_bent_start_does_not_change_the_size_of_the_body(self):
        rows = [self.packet(poses=[dict(frame=0, spine=dict(leanDegrees=lean)), dict(frame=30, leftHand=dict(space="pelvis", position=[.1, .1, .25]))])[0]
                for lean in (0, 60)]
        one, two = (next(row for row in packet["hands"] if row["side"] == "left")["body"]["trunkCm"] for packet in rows)
        self.assertEqual(one, two)


if __name__ == "__main__":
    unittest.main()
