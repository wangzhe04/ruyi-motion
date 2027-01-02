"""The sway that starts a step moves the pelvis over the waiting feet."""
from copy import deepcopy
import json
import math
import unittest

from jsonschema import ValidationError, validate
import numpy as np

import motion_keys
import motion_rules as rules
import motion_steps
import plugin
from test_motion_keys import KeyTests, LEG


def launch(move="walk", yaw=0., scale=1., alive=.6):
    here = [0., .99*scale, 0.]
    distance = {"walk": .69, "turn": 0., "run": 4.2}[move]*scale
    angle = math.radians(yaw)
    there = [distance*math.sin(angle), here[1], distance*math.cos(angle)]
    last = {"walk": 37, "turn": 47, "run": 61}[move]

    def pose(frame, place, facing):
        return dict(frame=frame, pelvis=dict(position=place, yawDegrees=facing), support=["left-foot@ground", "right-foot@ground"])

    first = dict(pose(5, here, yaw), move=move)
    if move == "walk":
        first["steps"] = 2
    return dict(frames=last+7, characterScale=scale, layers=dict(alive=alive),
                poses=[pose(0, here, yaw), first, pose(last, there, yaw+110. if move == "turn" else yaw)])


class Departure(KeyTests):
    def test_walking_preserves_receipts_and_weight_shift(self):
        args = launch()
        args["layers"]["upright"] = False                       # The height that is written, to compare the steps alone.
        keep = deepcopy(args)
        with rules.by(34):
            old, old_data, previous = self.author(**args)
        self.assertFalse(old["keys"]["passed"])
        self.assertFalse(motion_keys.verify(old_data, args, json.loads(json.dumps(old)))["passed"])
        self.assertAlmostEqual(old["keys"]["contacts"][0]["maxDriftMetres"], .0112, places=5)
        current, data, tracks = self.author(**args)
        self.assertTrue(current["keys"]["passed"], current["keys"]["warnings"])
        self.assertTrue(motion_keys.verify(data, args, json.loads(json.dumps(current)), new=True)["passed"])
        self.assertEqual(keep, args)
        self.assertEqual(old["keys"]["targets"], current["keys"]["targets"])
        np.testing.assert_array_equal(old_data["root_positions"], data["root_positions"])
        for side in LEG:
            foot = LEG[side][2]
            self.assertGreater(abs(previous["posed_joints"][5, foot, 0]-previous["posed_joints"][4, foot, 0]), .01)
            self.assertLess(np.max(np.ptp(tracks["posed_joints"][:6, foot], axis=0)), 1e-6)
        self.assertGreater(tracks["posed_joints"][0, 0, 0], .01)

    def test_turn_and_run_at_an_angle_and_another_size(self):
        for move in ("turn", "run"):
            with self.subTest(move=move):
                args = launch(move, yaw=37., scale=1.07)
                args["poses"][0]["pose"] = dict(preset="stand")
                report, _, tracks = self.author(**args)
                self.assertTrue(report["keys"]["passed"], report["keys"]["warnings"])
                for side in LEG:
                    self.assertLess(np.max(np.ptp(tracks["posed_joints"][:6, LEG[side][2]], axis=0)), 1e-3)     # A nearly straight leg gives by less than a millimetre.

    def test_only_the_inherited_preset_is_frozen(self):
        args = launch()
        args["poses"][0]["leftFoot"] = dict(position=[.14, 0., 0.], yawDegrees=9.)
        kept = deepcopy(args)
        planned, _ = motion_steps.expand(args)
        self.assertEqual(args, kept)
        self.assertEqual(set(planned["poses"][0]["presetFeet"]), {"right"})
        self.assertEqual(planned["poses"][0]["leftFoot"], kept["poses"][0]["leftFoot"])
        for other in (launch(alive=0.), dict(args, poses=args["poses"][:1])):
            self.assertFalse(any("presetFeet" in p for p in motion_steps.expand(other)[0]["poses"]))
        with rules.by(34):
            self.assertFalse(any("presetFeet" in p for p in motion_steps.expand(args)[0]["poses"]))

    def test_repeated_stands_keep_the_first_support_anchor(self):
        for when in (2, 5):
            args = launch(yaw=-96., scale=1.16, alive=1.)
            if when < 5:
                args["poses"].insert(1, dict(args["poses"][0], frame=when))
            args["poses"][1]["pose"] = dict(preset="stand")
            report, _, tracks = self.author(**args)
            self.assertTrue(report["keys"]["passed"], report["keys"]["warnings"])
            for side in LEG:
                self.assertLess(np.max(np.ptp(tracks["posed_joints"][:6, LEG[side][2]], axis=0)), 1e-3)

    def test_a_different_stance_does_not_rewrite_an_earlier_pose(self):
        args = launch()
        args["poses"].insert(1, dict(args["poses"][0], frame=2, pose=dict(preset="stand")))
        args["poses"][0]["pelvis"] = dict(position=[0., .99, -.25], yawDegrees=0.)
        planned, _ = motion_steps.expand(args)
        self.assertNotIn("presetFeet", planned["poses"][0])
        self.assertEqual(set(planned["poses"][1]["presetFeet"]), {"left", "right"})

    def test_private_footprints_never_come_from_the_caller(self):
        args = launch()
        report, data, _ = self.author(**args)
        args["poses"][0]["presetFeet"] = dict(left=dict(position=[0., 0., 0.], yawDegrees=0.))
        with self.assertRaises(ValidationError):
            validate(args, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        with self.assertRaisesRegex(ValueError, "presetFeet"):
            motion_keys.verify(data, args, report)


if __name__ == "__main__":
    unittest.main()
