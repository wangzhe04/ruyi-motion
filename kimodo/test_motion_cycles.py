"""Readback checks must fail on perturbed native traces even with a valid loop receipt."""
import copy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from verify_motion_cycles import contacts, difference, geometry, start_phase


class ThreeCycles(unittest.TestCase):
    def setUp(self):
        self.p = 20
        self.mask = np.ones((self.p, 4), bool)
        pose = dict(points=np.zeros((5, 3)).tolist(), rotations=[[0, 0, 0, 1] for _ in range(21)])
        self.trace = dict(period=self.p, phase=0, delta=[0, 0, 0], targetYaw=0.,
                          samples=[copy.deepcopy(pose) for _ in range(3*self.p+3)],
                          terminal=[copy.deepcopy(pose) for _ in range(3)], naive=pose, rest=pose["points"],
                          tracks=["Chest", "RightFoot"] + [str(i) for i in range(19)])
        self.row = dict(mode="inPlace", targetRig=dict(scale=1.))
        self.data = np.zeros((self.p+1, 3)), self.mask, 0.

    def test_only_last_join_velocity_failure_is_visible(self):
        self.assertEqual(geometry(self.trace, self.data, self.row)["failed"], [])
        self.trace["samples"][3*self.p+1]["rotations"][0] = Rotation.from_euler("x", .01, degrees=True).as_quat()
        self.assertIn("angularVelocityGapDegreesPerSecond", geometry(self.trace, self.data, self.row)["failed"])

    def test_wrong_middle_frame_root_is_not_hidden_by_matching_endpoints(self):
        self.trace["samples"][self.p+5]["points"][0][2] = .00011
        failures = geometry(self.trace, self.data, self.row)["failed"]
        self.assertIn("maxRootTrajectoryErrorMetres", failures)
        self.assertIn("positionRepeatErrorMetres", failures)

    def test_walk_phase_selected_before_native_validation_and_replay_must_match(self):
        self.mask[:] = False
        self.mask[2:6, 0] = self.mask[11:17, 1] = True
        phase = start_phase(self.mask)
        self.assertEqual(phase, 14)
        shifted = np.zeros((3*self.p+3, 5, 3))
        self.trace.update(phase=phase, shifted=shifted, phaseTerminal=np.zeros((3, 5, 3)))
        report = contacts(self.trace, self.mask)
        self.assertEqual(report["defaultJoin"]["status"], "inconclusive")
        self.assertEqual(report["phaseJoin"]["status"], "supported")
        shifted[2*self.p, 2, 0] = .006
        self.assertEqual(contacts(self.trace, self.mask)["phaseJoin"]["status"], "failed")

    def test_sparse_or_missing_support_never_means_clean_contact(self):
        self.mask[:] = False
        for label in (False, True):
            self.mask[10, 2] = label
            report = contacts(self.trace, self.mask)
            self.assertEqual(report["defaultJoin"]["status"], "inconclusive")
            self.assertNotIn("phaseJoin", report)
            self.assertIsNone(report["driftDuringSourceSupport"])

    def test_unauthorized_key_or_track_is_rejected(self):
        for frame, track in [(0, 0), (2, 0), (1, 1)]:
            changed = copy.deepcopy(self.trace)
            changed["samples"][frame]["rotations"][track] = Rotation.from_euler("x", .004, degrees=True).as_quat()
            with self.assertRaises(ValueError):
                difference(self.trace, changed, dict(status="applied", adjustedTracks=1))


if __name__ == "__main__":
    unittest.main()
