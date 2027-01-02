"""Getting up from a named way, and what a look alone can ask of the body."""
import json
import unittest

import numpy as np

import motion_keys
import motion_rules as rules
import motion_ways as ways
from test_motion_keys import SK, KeyTests


def getting_up(way, **end):
    return dict(poses=[dict(frame=0, way="stand"), dict(frame=45, way=way, rightHand=dict(position=[-.17, .2, .35])),
                       dict(frame=90, way="stand", **end)])


class Posture(KeyTests):
    def check_stand(self, args):
        result, data, _ = self.author(**args)
        rows = result["keys"]["ways"]
        self.assertTrue(all(row["done"] for row in rows), rows)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"][:3])
        hips = data["root_positions"][:, 1]
        self.assertLess(hips[45], .7)
        self.assertAlmostEqual(hips[90], hips[0], delta=.02)
        motion_keys.verify(data, args, result, new=True)
        return next(pose for row in rows for pose in row["wrote"] if pose["frame"] == 90)

    def test_the_turn_for_a_new_hand_target_keeps_the_reset_of_height_and_pitch(self):
        for way in ("squat", "kneel"):
            with self.subTest(way=way):
                up = self.check_stand(getting_up(way, rightHand=dict(position=[.3, 1.3, .35])))
                self.assertNotEqual(up["pelvis"]["yawDegrees"], 0)
                self.assertEqual(up["pelvis"]["pitchDegrees"], 0)
                self.assertNotIn("rightHand", up)

    def test_bare_stand_ends_the_low_reach(self):
        for way in ("squat", "kneel"):
            with self.subTest(way=way):
                up = self.check_stand(getting_up(way))
                self.assertEqual(up["rightHand"], dict(relax=True))

    def test_a_hand_that_must_stay_gets_an_explanation_instead(self):
        args = getting_up("kneel")
        contact = dict(joint="right-hand", startFrame=45, endFrame=91)
        filled, rows = motion_keys.chosen(motion_keys.prepared(dict(args, contacts=[contact])))
        self.assertNotIn("rightHand", filled["poses"][-1])
        failures = [row for row in rows if row.get("done") is False]
        self.assertEqual([(row["frame"], row["way"]) for row in failures], [(90, "stand")])
        self.assertIn("right hand", failures[0]["why"])

    def test_the_low_hand_lets_go_even_when_the_other_hand_takes_over(self):
        args = getting_up("squat", leftHand=dict(position=[.17, 1.3, .35]))
        filled, rows = motion_keys.chosen(motion_keys.prepared(args))
        self.assertTrue(all(row["done"] for row in rows))
        last = filled["poses"][-1]
        self.assertEqual(last["rightHand"], dict(relax=True))
        self.assertEqual(last["leftHand"], args["poses"][-1]["leftHand"])
        self.assertEqual(last["pelvis"]["position"][1], 1.)

    def test_bare_stand_needs_time_after_a_contact(self):
        args = getting_up("kneel")
        args["contacts"] = [dict(joint="right-hand", startFrame=45, endFrame=90)]
        filled, rows = motion_keys.chosen(motion_keys.prepared(args))
        self.assertFalse(rows[-1]["done"])
        self.assertIn("frame 104 or later", rows[-1]["why"])
        self.assertNotIn("pelvis", filled["poses"][-1])
        args["poses"][-1]["frame"] = 104
        filled, rows = motion_keys.chosen(motion_keys.prepared(args))
        self.assertTrue(all(row["done"] for row in rows))
        self.assertEqual(filled["poses"][-1]["pelvis"]["position"][1], 1.)

    def test_a_look_does_not_claim_a_posture_it_never_took(self):
        for way in ("squat", "kneel", "bend", "tiptoe"):
            with self.subTest(way=way):
                poses = [dict(frame=0, way="stand"), dict(frame=45, way=way, head=dict(lookAt=[0, .2, .4])), dict(frame=90, way="stand")]
                filled, (row,) = motion_keys.chosen(motion_keys.prepared(dict(poses=poses)))
                self.assertEqual((row["frame"], row["way"], row["done"]), (45, way, False))
                self.assertIn("hand", row["why"])
                self.assertEqual(poses, filled["poses"])

    def test_changed_hand_target_after_a_named_way_is_advice_only(self):
        poses = [dict(frame=0), dict(frame=60, way="kneel", rightHand=[-.2, .06, .35]),
                 dict(frame=90, rightHand=[-.35, .06, .35]), dict(frame=130, rightHand=dict(relax=True))]
        _, (first, second) = motion_keys.chosen(motion_keys.prepared(dict(poses=poses)))
        self.assertTrue(first["done"])
        self.assertNotIn("done", second)
        self.assertIn("kneel", second["why"])
        self.assertIn("frame 90", second["why"])
        self.assertIn("auto", second["why"])


def lifting(high=.2, far=.35, way="squat", **more):
    """Both hands on a box on the floor, and up again."""
    box = dict(leftHand=dict(position=[.18, high, far]), rightHand=dict(position=[-.18, high, far]), way=way, **more)
    return dict(frames=110, poses=[dict(frame=0, way="stand"), dict(frame=40, **box), dict(frame=60, **box),
                                   dict(frame=100, way="stand", leftHand=dict(relax=True), rightHand=dict(relax=True))])


class Squat(KeyTests):
    """74 recorded people who got a hand to between 20 and 50 cm in a deep squat leaned by 36 degrees in the middle and by 53 at most in nine of ten."""

    def trunk(self, tracks, frame=50):
        """Degrees of the line from hips to neck from upright, and of the knees."""
        at = {name: tracks["posed_joints"][frame][self.names.index(name)] for name in ("Hips", "Neck1", "LeftLeg", "LeftShin", "LeftFoot")}
        angle = lambda u, v: float(np.degrees(np.arccos(u @ v/np.linalg.norm(u)/np.linalg.norm(v))))  # noqa: E731
        return angle(at["Neck1"]-at["Hips"], np.array([0., 1., 0.])), 180-angle(at["LeftLeg"]-at["LeftShin"], at["LeftFoot"]-at["LeftShin"])

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.names = list(SK.bone_order_names)

    def test_it_goes_down_with_the_knees_and_not_with_the_back(self):
        with rules.by(63):
            _, _, tracks = self.author(**lifting())
        self.assertGreater(self.trunk(tracks)[0], 50)
        result, data, tracks = self.author(**lifting())
        lean, knee = self.trunk(tracks)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"][:3])
        self.assertLess(lean, 45)
        self.assertGreater(knee, 130)
        motion_keys.verify(data, lifting(), json.loads(json.dumps(result)), new=True)

    def test_who_is_down_stays_with_one_squat(self):
        """The lowest of these places is only reached with the back of before. The hips came up 9 cm for it in 4 frames and went down again."""
        hand = lambda frame, y, **more: dict(frame=frame, rightHand=dict(position=[-.15, y, .48], palm="down", **more))  # noqa: E731
        _, _, tracks = self.author(frames=130, poses=[dict(frame=0, way="auto"), hand(40, .14), hand(50, .075, wristDegrees=-25), hand(66, .075, wristDegrees=-25), hand(78, .2),
                                                      dict(frame=110, rightHand=dict(relax=True))])
        high = tracks["posed_joints"][40:78, 0, 1]
        self.assertLess(high.max(), .7)
        self.assertLess(np.ptp(high), .04, high.round(2).tolist())

    def test_a_lean_that_is_written_is_a_wish_that_the_squat_works_with(self):
        for more in (dict(spine=dict(leanDegrees=10)), dict(spine=dict(leanDegrees=20)), dict(pelvis=dict(pitchDegrees=30)),
                     dict(pelvis=dict(pitchDegrees=30), spine=dict(leanDegrees=6))):
            with self.subTest(more):
                args = lifting(**more)
                result, data, _ = self.author(**args)
                keys = result["keys"]
                self.assertTrue(keys["passed"], keys["warnings"][:3])
                self.assertEqual([(row["way"], row["done"]) for row in keys["ways"]], [("squat", True)])
                # What is written is not said again, and the hips come up at the end.
                down = next(pose for pose in keys["ways"][0]["wrote"] if pose["frame"] == 40)
                for part, values in more.items():
                    self.assertFalse(values.keys() & down.get(part, {}).keys())
                self.assertAlmostEqual(data["root_positions"][100, 1], data["root_positions"][0, 1], delta=.02)
                motion_keys.verify(data, args, json.loads(json.dumps(result)), new=True)

    def test_one_lean_holds_for_as_long_as_the_hand_stays(self):
        poses = lifting(spine=dict(leanDegrees=10))["poses"]
        del poses[2]["spine"]
        poses[2]["pelvis"] = dict(pitchDegrees=25)
        np.testing.assert_array_equal(ways.leans_as_written(poses, [1, 2]), [[np.nan, 10], [25, 10]])
        self.assertIsNone(ways.leans_as_written(lifting()["poses"], [1, 2]))

    def test_hips_that_a_later_pose_writes_do_not_call_the_squat_off(self):
        """Somebody squats for a box, holds on for a moment and writes the hips of the lift. The body used to stay up, and the hands missed by half a metre."""
        args = lifting()
        poses = args["poses"]
        poses[0]["way"] = "auto"
        hands = {key: poses[1][key] for key in ("leftHand", "rightHand")}
        poses[2] = dict(frame=60, **hands)
        poses[3] = dict(frame=85, way="stand", pelvis=dict(position=[0, .7, -.12], pitchDegrees=18), **{key: dict(position=[x, .5, .4]) for key, x in (("leftHand", .18), ("rightHand", -.18))})
        poses.append(dict(frame=105, pelvis=dict(position=[0, 1., 0], pitchDegrees=0), leftHand=dict(relax=True), rightHand=dict(relax=True)))
        result, _, tracks = self.author(**args)
        self.assertEqual([(row["way"], row["done"]) for row in result["keys"]["ways"] if row["startFrame"] == 40], [("squat", True)])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"][:3])
        for frame in (40, 60):
            self.assertGreater(self.trunk(tracks, frame)[1], 125)
        # A lean in the pose that only holds on is a wish like the one where the squat begins.
        poses[1]["spine"] = poses[2]["spine"] = dict(leanDegrees=15)
        result, _, _ = self.author(**args)
        self.assertEqual([(row["way"], row["done"]) for row in result["keys"]["ways"] if row["startFrame"] == 40], [("squat", True)])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"][:3])
        with rules.by(63):
            _, rows = motion_keys.chosen(motion_keys.prepared(args))
        self.assertFalse(any(row["done"] for row in rows if row["way"] == "squat"))

    def done(self, args):
        """What became of every way, without solving."""
        filled, rows = motion_keys.chosen(motion_keys.prepared(args))
        return filled, [(row["frame"], row["way"], row["done"]) for row in rows], rows

    def test_one_hand_lets_go_when_a_later_pose_writes_the_hips_too(self):
        args = dict(poses=[dict(frame=0, way="stand"), dict(frame=40, way="squat", rightHand=dict(position=[-.18, .2, .35]), spine=dict(leanDegrees=15)),
                           dict(frame=80, way="stand", pelvis=dict(position=[0, 1, -.12]))])
        filled, rows, _ = self.done(args)
        self.assertEqual(rows, [(40, "squat", True)])
        last = filled["poses"][-1]
        self.assertEqual((last["pelvis"]["position"], last["pelvis"]["pitchDegrees"], last["spine"]["leanDegrees"], last["rightHand"]), ([0, 1, -.12], 0, 0, dict(relax=True)))

    def test_hands_that_stay_are_known_by_their_place(self):
        """With space written the one time and not the other, or a centimetre beside, the squat used to end there."""
        for more in (dict(space="world"), dict(position=[.18, .21, .35])):
            args = lifting()
            held = args["poses"][2]
            del held["way"]
            held.update(spine=dict(leanDegrees=10), leftHand=dict(held["leftHand"], **more))
            self.assertEqual(self.done(args)[1], [(60, "squat", True)])

    def test_a_lean_between_two_poses_of_the_hands_is_heard(self):
        args = lifting()
        args["poses"][2] = dict(frame=50, pelvis=dict(pitchDegrees=0), spine=dict(leanDegrees=0))
        args["poses"].insert(3, dict(frame=60, **{key: args["poses"][1][key] for key in ("leftHand", "rightHand")}))
        for hands in (2, 1):
            _, rows, told = self.done(args)
            self.assertEqual(rows, [(50, "none", False)])
            self.assertIn("trunk as written", told[0]["why"])
            for pose in args["poses"]:
                pose.pop("leftHand", None)

    def test_degrees_of_the_engine_can_be_written(self):
        for pitch in (-50, 120):
            filled, _, _ = self.done(lifting(pelvis=dict(pitchDegrees=pitch)))
            self.assertLessEqual(abs(filled["poses"][1].get("spine", {}).get("leanDegrees", 0)), 60)

    def test_the_advice_names_the_pose_that_wrote_the_trunk(self):
        args = lifting(.1, .2)
        args["poses"][2].update(pelvis=dict(pitchDegrees=60), spine=dict(leanDegrees=80), leftHand=dict(position=[.18, .3, .2]), rightHand=dict(position=[-.18, .3, .2]))
        for pose in args["poses"][1:3]:
            pose.update(leftFoot=dict(position=[.1, 0, 0]), rightFoot=dict(position=[-.1, 0, 0]))
        _, rows, told = self.done(args)
        self.assertEqual(rows, [(60, "none", False)])
        self.assertRegex(told[0]["why"], r"Leave out pelvis\.pitchDegrees and spine\.leanDegrees, or write")

    def test_when_somebody_squats_is_as_before(self):
        """Only how it is done is new. Where the new squat does not get, the old one still does."""
        far = np.arange(.2, 1., .1)[:, None]
        for hands in (1, 2):
            for high in (.08, .2, .35, .5, .7):
                taken = {}
                for version in (63, 64):
                    with rules.by(version):
                        taken[version] = [ways.choose(at[None], [high], 1., hands=hands)["way"] for at in far]
                self.assertEqual(taken[63], taken[64])

    def test_a_trunk_that_keeps_the_hands_away_is_named(self):
        """It used to stop looking for the body without a word, and the hands missed by more than half a metre."""
        args = lifting(pelvis=dict(pitchDegrees=0), spine=dict(leanDegrees=0))
        _, rows = motion_keys.chosen(motion_keys.prepared(args))
        self.assertEqual([row["done"] for row in rows], [False])
        self.assertRegex(rows[0]["why"], r"trunk as written does not bring both hands there.* Leave out pelvis\.pitchDegrees and spine\.leanDegrees, or write pelvis\.pitchDegrees \d+, spine\.leanDegrees \d+\.$")
        with rules.by(63):
            _, rows = motion_keys.chosen(motion_keys.prepared(args))
        self.assertIn("nothing to do", rows[0]["why"])

    def test_a_back_that_the_engine_bent_far_comes_with_what_to_write(self):
        def first(way):
            args = lifting(.1, .4, way)
            for pose in args["poses"][1:3]:
                del pose["leftHand"]
            return self.author(**args)[0]["measured"][0]
        self.assertRegex(first("auto"), r'^You left the trunk to me: .* from frame \d+ to \d+\. For bent knees and a straighter back write "way":"squat" at frame 40\.$')
        self.assertNotIn("write", first("bend"))
        self.assertNotIn("write", first("squat"))



if __name__ == "__main__":
    unittest.main()
