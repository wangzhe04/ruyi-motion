"""Calibration sanity checks independent of the pose detector and renderer."""
import unittest

import numpy as np

from verify_motion_capture import LANDMARKS, score


class Capture(unittest.TestCase):
    def setUp(self):
        row = [[480, 280], [480, 180], [480, 128], [531, 180], [563, 235], [566, 293],
               [429, 180], [397, 235], [394, 293], [503, 280], [503, 375], [505, 456],
               [457, 280], [457, 375], [455, 456]]
        self.target = np.tile(np.asarray(row, float), (3, 1, 1))
        self.target[1:] += [20., -10.]
        self.truth = dict(points=(self.target*4/3).tolist(), frames=3, size=[1280, 720], fps=30)
        self.xyz = np.zeros((3, 15, 3))
        self.xyz[..., [0, 2]] = (self.target-self.target[:, 0:1])*[.0052, -.0052]
        self.motion = dict(source="video", joints=LANDMARKS, start=0, fps=30, positions=self.xyz,
                           confidence=np.ones((3, 15)))

    def test_hip_centering_and_single_scale(self):
        self.xyz[1:] += [5., -4., .03]
        result = score(self.truth, self.motion)
        self.assertEqual(result["points"], 42)
        self.assertAlmostEqual(result["meanErrorPx"], 0.)
        self.assertAlmostEqual(result["torsoPx"], 100.)
        self.assertEqual(result["reversedFrames"], 0)
        self.assertAlmostEqual(result["pck20Torso"], 1.)

    def test_low_confidence_points_and_flipped_labels_are_counted(self):
        self.xyz[0, 5, 0] += .52
        self.motion["confidence"][0, 5] = .1
        one = score(self.truth, self.motion)
        self.assertAlmostEqual(one["confidentErrorPx"], 0.)
        self.assertAlmostEqual(one["meanErrorPx"], 100./42)
        self.assertAlmostEqual(one["meanWristErrorPx"], 100./6)
        self.assertEqual((one["peakLandmark"], one["peakFrame"]), ("wrist.L", 0))
        self.xyz[1, [3, 6, 9, 12]] = self.xyz[1, [6, 3, 12, 9]]
        self.assertEqual(score(self.truth, self.motion)["reversedFrames"], 1)

    def test_no_silent_truncation_or_collapsed_torso(self):
        for motion in (dict(self.motion, positions=self.xyz[:2]), dict(self.motion, start=1),
                       dict(self.motion, positions=np.zeros_like(self.xyz)), dict(self.motion, fps=24),
                       dict(self.motion, source="motion"), dict(self.motion, joints=LANDMARKS[::-1])):
            with self.assertRaises(ValueError):
                score(self.truth, motion)


if __name__ == "__main__":
    unittest.main()
