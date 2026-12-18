"""Hands of an imported Unreal animation, on a character with other arms, shoulders and a longer back than the master."""
import json
from pathlib import Path
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import compose
import motion_hyperlink as link
import motion_keys_solve as solver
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

    def test_only_places_in_the_scene_are_goals(self):
        near = [0., 1.62, .12]
        for hand in ({"relax": True}, {"position": [.3, .2, .3], "space": "pelvis"}, {"position": [.2, .1, .3], "space": "chest"},
                     {"position": near}):
            with self.subTest(hand):
                data, result, _ = self.packet(poses=[{"frame": 0}, {"frame": 20, "leftHand": hand}], frames=30)
                self.assertNotIn("hands", data)
                self.assertNotIn("hands", result)
        data, result, _ = self.packet(poses=[{"frame": 0}, {"frame": 20, "leftHand": {"position": [.3, 1.1, .4]}}], frames=41)
        self.assertEqual(result["hands"], [dict(joint="left-hand", startFrame=20, endFrame=21)])
        self.assertEqual([row["side"] for row in data["hands"]], ["left"])
        self.assertEqual([i for i, w in enumerate(data["hands"][0]["weight"]) if w == 1], [20])

    def test_hands_stay_at_places_close_in_time(self):
        motion = dict(root_positions=torch.zeros(100, 3), posed_joints=torch.zeros(100, 77, 3),
                      global_rot_mats=torch.eye(3).repeat(100, 77, 1, 1))
        windows = [dict(joint="left-hand", startFrame=a, endFrame=b) for a, b in ((10, 20), (30, 40), (80, 81))]
        (side, _, _, weight), = compose.hand_goals(motion, keys.NAMES, windows)
        self.assertEqual((side, set(weight[10:40]), weight[80]), ("left", {1.}, 1.))
        self.assertEqual((weight[60], weight[79] < 1, weight[40] < 1), (0., True, True))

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


if __name__ == "__main__":
    unittest.main()
