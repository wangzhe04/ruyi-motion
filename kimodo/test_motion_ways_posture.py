"""Getting up from a named way, and what a look alone can ask of the body."""
import unittest

import motion_keys
from test_motion_keys import KeyTests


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


if __name__ == "__main__":
    unittest.main()
