"""Parity, diagnostic coverage and missing-evidence behavior for native retargeting."""
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from motion_editor_comparison import Comparison
import motion_editor_rig as rig
from test_motion_editor_rig import humanoid, motion, target


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.sk = humanoid()
        self.rig = target(self.sk)
        self.data = motion(self.sk)

    def compare(self):
        actor = rig.retarget(self.data, self.sk, self.rig, list(range(len(self.data["root_positions"]))))
        probe = Comparison(self.data, self.sk, self.rig, actor)
        native = np.asarray([row["positions"] for row in actor["expected"]])[:, probe.bones]
        return probe, native

    def test_identical_poses_do_not_claim_support_without_evidence(self):
        self.data["posed_joints"] = np.ones((3, 21, 3)) * 876.
        probe, native = self.compare()
        result = probe.report(native)
        self.assertEqual(result["framesChecked"], 3)
        self.assertLess(result["wristOffsetMaxMetres"], 1e-9)
        self.assertLess(result["ankleOffsetMaxMetres"], 1e-9)
        self.assertLess(result["nativePositionMaxMetres"], 1e-9)
        self.assertEqual((result["supportFrames"], result["supportRuns"]), (0, 0))
        for key in ("targetDriftMetres", "scaledSourceDriftMetres", "driftPeakFrame", "driftPeakJoint",
                    "driftWindow", "supportPeakJoint", "supportHeightP95Metres"):
            self.assertIsNone(result[key])
        self.assertNotIn("positions", json.dumps(result, allow_nan=False))
        self.assertLess(len(json.dumps(result)), 1400)

    def test_arm_length_is_a_proportion_delta_not_a_serialization_error(self):
        self.rig["positions"][self.sk["names"].index("LeftHand")][0] += .11
        self.data["local_rot_mats"][2, 0] = Rotation.from_euler("y", 43, degrees=True).as_matrix()
        probe, native = self.compare()
        result = probe.report(native)
        self.assertAlmostEqual(result["wristOffsetP95Metres"], .11)
        self.assertEqual(result["wristPeakSide"], "left")
        self.assertLess(result["nativePositionMaxMetres"], 1e-12)
        self.assertLess(result["ankleOffsetP95Metres"], 1e-12)

    def test_rotated_scaled_hips_and_world_units(self):
        self.rig["positions"] = (np.asarray(self.rig["positions"])*100).tolist()
        self.rig["positions"][0] = [0., 0., 100.]
        self.rig["up"] = [0., 0., 1.]
        self.rig["metresPerUnit"] = .01
        self.rig["rotations"][0] = Rotation.from_euler("x", 90, degrees=True).as_quat().tolist()
        self.data["foot_contacts"] = np.zeros((3, 6))
        self.data["foot_contacts"][:, 4] = 1.
        probe, native = self.compare()
        result = probe.report(native)
        self.assertLess(result["ankleOffsetP95Metres"], 1e-12)
        self.assertAlmostEqual(result["supportHeightMaxMetres"], .1)
        self.assertAlmostEqual(result["targetDriftMetres"], np.sqrt(5))
        self.assertAlmostEqual(result["scaledSourceDriftMetres"], result["targetDriftMetres"])
        self.assertEqual((result["driftPeakJoint"], result["driftPeakFrame"], result["driftWindow"]),
                         ("right-toes", 2, [0, 3]))
        self.assertEqual((result["supportPeakJoint"], result["supportPeakFrame"]), ("right-toes", 1))

    def test_optional_toe_and_single_sample_are_not_sustained_contact(self):
        del self.rig["mapping"]["righttoes"]
        self.data["foot_contacts"] = np.zeros((3, 6))
        self.data["foot_contacts"][:, [2, 4, 5]] = 1.
        probe, native = self.compare()
        self.assertEqual(probe.report(native)["supportFrames"], 0)
        self.data["foot_contacts"][1, 0] = 1.
        probe, native = self.compare()
        result = probe.report(native)
        self.assertEqual((result["supportFrames"], result["supportRuns"]), (1, 0))
        self.assertEqual(result["supportPeakJoint"], "left-foot")
        self.assertIsNone(result["targetDriftMetres"])

    def test_contact_gaps_are_not_bridged_and_in_place_does_not_claim_ground_drift(self):
        self.data["foot_contacts"] = np.zeros((3, 4))
        self.data["foot_contacts"][[0, 2], 1] = 1.
        self.data["foot_contacts"][:2, 2] = 1.
        probe, native = self.compare()
        result = probe.report(native)
        self.assertEqual(result["supportRuns"], 1)
        self.assertEqual(result["driftWindow"], [0, 2])
        self.assertAlmostEqual(result["targetDriftMetres"], np.sqrt(1.25))
        self.rig["rootMotion"] = "inPlace"
        probe, native = self.compare()
        result = probe.report(native)
        self.assertIsNone(result["targetDriftMetres"])
        self.assertIsNone(result["scaledSourceDriftMetres"])
        self.assertLess(result["wristOffsetMaxMetres"], 1e-12)

    def test_native_error_cannot_hide_between_sparse_full_pose_samples(self):
        self.data["root_positions"] = np.tile([0., 1., 0.], (61, 1))
        self.data["local_rot_mats"] = np.tile(np.eye(3), (61, 21, 1, 1))
        probe, native = self.compare()
        native[47, 1, 0] += .0006
        report = probe.report(native)
        self.assertEqual((report["framesChecked"], report["nativePeakFrame"]), (61, 47))
        self.assertAlmostEqual(report["nativePositionMaxMetres"], .0006)
        for value in (None, native[:-1], native[:, :-1], native.astype(str), native.astype(bool)):
            with self.assertRaises(ValueError):
                probe.report(value)
        for value in (.003, np.inf, np.nan):
            native[47, 1, 0] = value
            with self.assertRaises(ValueError):
                probe.report(native)


if __name__ == "__main__":
    unittest.main()
