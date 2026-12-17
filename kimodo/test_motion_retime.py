"""Godot retiming verifier checks. These fixtures need neither a model nor a user project."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import verify_motion_retime as retime


class RetimeReview(unittest.TestCase):
    def test_source_curve_protects_interior_pins_and_rollback(self):
        q = np.array([0., 1., 1.5, 1.5, 4., 5.])
        original = dict(local_rot_mats=np.tile(np.eye(3), (6, 1, 1, 1)), root_positions=np.zeros((6, 3)),
                        posed_joints=np.zeros((6, 1, 3)), smooth_root_pos=np.zeros((6, 3)))
        original["global_rot_mats"] = original["local_rot_mats"].copy()
        original["root_positions"][:, 0] = np.arange(6)
        timed, revert = deepcopy(original), deepcopy(original)
        timed["root_positions"][:, 0] = q
        timed["smooth_root_pos"] += .01
        report = retime.source_review([original, timed, revert], q)
        self.assertEqual(report["root_positions"]["changedWindows"], [[2, 4]])
        self.assertEqual(report["smooth_root_pos"]["changedOnPinnedFrames"], 4)
        for scene, index, value in ((timed, 0, -0.), (timed, 4, .1), (revert, 2, .1), (timed, 3, .1)):
            scene["root_positions"][index, 1] = value
            with self.assertRaises(ValueError):
                retime.source_review([original, timed, revert], q)
            scene["root_positions"][index, 1] = 0.

    def test_reference_needs_same_rig_and_verified_constant_shift(self):
        rig = dict(profile="a", metresPerUnit=1., scales=[1., 1.])
        target = dict(profile="a", scale=1.1, supportFrames=4, rootMotion="travel", heightOffsetMetres=.002)
        original = dict(origin=[[0., 1., float(i)] for i in range(8)], targetRig=target)
        timed = dict(origin=[[0., 1.0002, float(i)] for i in range(8)],
                     targetRig=dict(target, heightOffsetMetres=.0022))
        pins = np.array([True, True, False, False, False, True, True, True])
        with patch.object(retime.character, "playback_axes", return_value=dict(up=[0., 1., 0.])):
            plan = retime.height_plan(original, timed, rig, pins)
            self.assertTrue(np.allclose(plan["origin"], original["origin"]))
            self.assertEqual(timed["origin"][0][1], 1.0002)
            for error in (dict(profile="b"), dict(scale=1.), dict(rootMotion="inPlace"),
                          dict(supportFrames=0), dict(heightOffsetMetres=.004)):
                altered = dict(timed, targetRig=dict(timed["targetRig"], **error))
                with self.assertRaises(ValueError):
                    retime.height_plan(original, altered, rig, pins)
            timed["origin"][1][2] += .00001
            with self.assertRaises(ValueError):
                retime.height_plan(original, timed, rig, pins)

    def test_raw_keys_reject_nonvertical_or_unexpected_changes(self):
        names = [str(i) for i in range(21)]
        channels = {k: dict(frameHashes=["a"*64]*6, interpolation=1) for k in names+["RootPosition"]}
        original = dict(names=names, channels=channels, rootPositions=np.zeros((6, 3)))
        fixed = np.array([True, True, False, False, True, True])
        trial = deepcopy(original)
        trial["rootPositions"][:, 1] = .00003
        trial["channels"]["RootPosition"]["frameHashes"] = ["b"*64]*6
        proof = retime.native_channels(original, trial, fixed, root_shift=.00003)
        self.assertEqual(proof["RootPosition"]["changedOnPinnedFrames"], 4)
        with self.assertRaises(ValueError):
            retime.native_channels(original, trial, fixed, root_shift=0.)
        trial["rootPositions"][4, 0] = .000001
        with self.assertRaises(ValueError):
            retime.native_channels(original, trial, fixed, root_shift=.00003)
        trial["rootPositions"][4, 0] = 0.
        trial["channels"]["18"]["frameHashes"][0] = "c"*64
        with self.assertRaises(ValueError):
            retime.native_channels(original, trial, fixed, root_shift=.00003)

    def test_lowest_vertex_requires_both_height_and_same_point_velocity(self):
        neutral = dict(vertices=6, lowestY=-.005)
        mesh = dict(rest=dict(LeftFoot=neutral, RightFoot=neutral),
                    samples=[[dict(lowestY=-.006, speed=0.) for _ in range(2)] for _ in range(6)])
        scene = dict(footMesh=mesh, names=["Hips"])
        data = np.zeros((6, 1, 3))
        summary = retime.window(scene, data, 0, 6)
        self.assertEqual(summary["elapsedIntervals"], 5)
        self.assertEqual(summary["bothSupportIntervals"], 5)
        self.assertAlmostEqual(summary["minimumRelativeToRest"][0], -.001)
        self.assertIsNone(summary["brakingFraction"])
        mesh["samples"][3][0]["speed"] = .2
        mesh["samples"][1][1]["lowestY"] = -.055
        summary = retime.window(scene, data, 0, 6)
        self.assertEqual(summary["bothSupportIntervals"], 2)
        self.assertEqual(summary["lowestFoot"], "right")
        self.assertEqual(summary["lowestFrame"], 1)
        mesh["samples"][3][0]["speed"] = float("nan")
        with self.assertRaises(ValueError):
            retime.window(scene, data, 0, 6)


if __name__ == "__main__":
    unittest.main()
