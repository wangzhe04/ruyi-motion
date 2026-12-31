"""Leaning towards what the arm alone does not reach: the numbers get the hand there, and nothing is said where they would not."""
from copy import deepcopy
import re
import unittest
from unittest import mock

import numpy as np

import motion_findings
import motion_keys
import motion_keys_solve as solver
import motion_lean
import motion_rules
import motion_said
from test_motion_keys import SK, KeyTests

STAND = [{"frame": 0}, {"frame": 45, "leftHand": {"relax": True}}]


def pasted(poses, write):
    """What somebody does who follows the advice to the letter."""
    poses = {row["frame"]: row for row in deepcopy(poses)}
    for row in write:
        for part in ("pelvis", "spine"):
            if part in row:
                poses[row["frame"]].setdefault(part, {}).update(row[part])
    return [poses[frame] for frame in sorted(poses)]


class LeanTests(KeyTests):
    def reaching(self, *places, frames=60, **more):
        """Standing with the pelvis written down, and the right hand sent to these places."""
        poses = [{"frame": 0, "pelvis": {"position": [0, 1., 0]}}]
        poses += [{"frame": 20+12*i, "pelvis": {"position": [0, 1., 0]}, "rightHand": {"position": place}} for i, place in enumerate(places)]
        return poses, self.author(frames=frames, poses=poses, **more)

    def lean(self, keys):
        text = next((text for text in keys["warnings"] if text.startswith("rightHand is ")), "")
        write = [pose for row in keys["reach"] if row["joint"] == "right-hand" for change in row.get("write", ()) for pose in change["poses"]]
        return text, write

    def test_the_numbers_bring_the_hand_there_and_leave_hips_and_feet(self):
        poses, (result, _, before) = self.reaching([-.2, 1.1, .85])
        keys = result["keys"]
        self.assertFalse(keys["passed"])
        text, write = self.lean(keys)
        self.assertRegex(text, r"^rightHand is 0\.\d\d m out of reach at frame \d+ \(frames \d+ to \d+\)\. Lean towards it, the hips and feet can stay: write .*"
                               r"(pelvis\.pitchDegrees|spine\.leanDegrees) \d+.* in the pose at 20\. Or move the pelvis or the target\.")
        self.assertEqual([row["frame"] for row in write], [20])
        for part, name, value in re.findall(r"(pelvis|spine)\.(\w+) (-?\d+)", text):
            self.assertEqual(write[0][part][name], int(value))
        after, _, tracks = self.author(frames=60, poses=pasted(poses, write))
        self.assertTrue(after["keys"]["passed"], after["keys"]["warnings"])
        self.assertLess(after["keys"]["targets"][0]["errorMetres"], .02)
        np.testing.assert_allclose(tracks["root_positions"][20, [0, 2]], before["root_positions"][20, [0, 2]], atol=.03)

    def test_the_sentence_is_read_as_the_same_finding(self):
        _, (result, _, _) = self.reaching([-.2, 1.1, .85])
        text, _ = self.lean(result["keys"])
        self.assertEqual({key: motion_said.said(text)[key] for key in ("code", "part")}, {"code": "out_of_reach_note", "part": "right-hand"})
        left = motion_findings.Left()
        row = next(row for row in motion_findings.poses(result["keys"], left) if row["code"] == "out_of_reach")
        self.assertTrue(row["fix"].startswith("Lean towards it"), row)

    def test_neighbours_share_their_numbers(self):
        poses, (result, _, _) = self.reaching([-.2, 1.1, .85], [-.17, 1.12, .84], [-.2, 1.08, .85], frames=70)
        text, write = self.lean(result["keys"])
        self.assertIn("in the poses at 20, 32 and 44.", text)
        self.assertEqual(len({repr({k: v for k, v in row.items() if k != "frame"}) for row in write}), 1)
        after, _, _ = self.author(frames=70, poses=pasted(poses, write))
        self.assertTrue(after["keys"]["passed"], after["keys"]["warnings"])

    def test_nothing_is_promised_where_a_lean_does_not_do_it(self):
        for place in ([-.2, 1.2, 2.], [-.2, 2.6, .1], [-.2, 1.2, -1.2]):
            with self.subTest(place):
                _, (result, _, _) = self.reaching(place)
                text, write = self.lean(result["keys"])
                self.assertIn("Move the pelvis or the target.", text)
                self.assertNotIn("Lean", text)
                self.assertFalse(write)

    def test_an_older_report_keeps_its_words(self):
        with mock.patch.object(motion_rules, "NOW", 62), motion_rules.by(62):
            _, (result, _, _) = self.reaching([-.2, 1.1, .85])
        text, write = self.lean(result["keys"])
        self.assertIn("Move the pelvis or the target.", text)
        self.assertNotIn("Lean", text)
        self.assertFalse(write)


class ShoulderTests(unittest.TestCase):
    def test_the_same_angles_give_the_same_shoulder(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            joints, turned = rng.normal(size=(77, 3)), np.tile(np.eye(3), (77, 1, 1))
            yaw, pitch, roll, lean, side, twist = rng.uniform([-170, -40, -30, -30, -30, -40], [170, 60, 30, 50, 30, 40])
            turned[0] = solver.body(yaw, pitch, roll)
            turned[3] = turned[0] @ solver.body(twist, lean, side)
            at, now = motion_lean.shoulder(dict(posed_joints=joints[None], global_rot_mats=turned[None]), 0, "right")
            np.testing.assert_allclose(at(now), joints[solver.SIDES["right"]["arm"][1]], atol=1e-6)
            self.assertAlmostEqual(now[0], pitch, places=4)

    def test_only_bending_forward_moves_the_shoulder_forward(self):
        joints, turned = SK.neutral_joints.numpy().astype(float), np.tile(np.eye(3), (77, 1, 1))
        at, now = motion_lean.shoulder(dict(posed_joints=joints[None], global_rot_mats=turned[None]), 0, "left")
        here = at(now)
        self.assertGreater(at(now+[20, 0, 0, 0])[2], here[2]+.1)
        self.assertGreater(at(now+[0, 20, 0, 0])[2], here[2]+.08)

    def test_hips_over_a_knee_on_the_ground_do_not_tip(self):
        joints, turned = SK.neutral_joints.numpy().astype(float), np.tile(np.eye(3), (77, 1, 1))
        rest, tracks = solver.offsets_of(SK), dict(posed_joints=joints[None].copy(), global_rot_mats=turned[None])
        _, upper, _, hand = solver.SIDES["right"]["arm"]
        arm = joints[hand]-joints[upper]
        off = joints[upper]+[0., -.05, np.linalg.norm(arm)+.12]-joints[hand]
        floor = float(joints[solver.SIDES["left"]["leg"][1], 1]-.05)
        standing, _ = motion_lean.least(tracks, rest, 0, "right", off, ground=floor-1.)
        self.assertIsNotNone(standing[0])
        kneeling, _ = motion_lean.least(tracks, rest, 0, "right", off, ground=floor)
        self.assertIsNone(kneeling[0])
        self.assertGreater(kneeling[1], standing[1] or 0)


if __name__ == "__main__":
    unittest.main()
