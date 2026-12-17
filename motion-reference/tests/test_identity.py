"""Identity, turn and jitter counterexamples without a model or video decoder."""
import json
import unittest

import numpy as np

from ruyi_motion_reference.identity import SWAP, smooth_tracks, stabilize_video


def subject(angles):
    """Yaw a symmetric body in a fixed camera, X right, Z up."""
    frame = np.array([[0., 0., 0.], [0., 0., 1.], [0., -.08, 1.5],
                      [.42, 0., 1.], [.58, .08, .52], [.65, -.2, .12],
                      [-.42, 0., 1.], [-.58, .08, .52], [-.65, -.2, .12],
                      [.22, 0., 0.], [.22, -.32, -.8], [.22, 0., -1.65],
                      [-.22, 0., 0.], [-.22, -.32, -.8], [-.22, 0., -1.65]])
    theta = np.radians(angles)[:, None]
    poses = np.tile(frame[None], (len(theta), 1, 1))
    poses[:, :, 0] = np.cos(theta) * frame[:, 0] - np.sin(theta) * frame[:, 1]
    poses[:, :, 1] = np.sin(theta) * frame[:, 0] + np.cos(theta) * frame[:, 1]
    poses[:, :, 0] += .05 * np.arange(len(theta))[:, None]
    return poses, np.ones((len(theta), 15))


def stabilize(poses, conf, facing="auto", fps=30):
    evidence = {}
    count = stabilize_video(poses, conf, facing, fps=fps, evidence=evidence)
    assert evidence["correctionFrames"] == count
    json.dumps(evidence, allow_nan=False)
    return evidence


class IdentityTests(unittest.TestCase):
    def test_wrong_first_frame_and_repeated_bilateral_flips_move_confidence(self):
        poses, conf = subject(np.zeros(24))
        conf[:, 5] = .24
        original, prior = poses.copy(), conf.copy()
        bad = [0, 1, 5, 8, 9, 10, 16, 20]
        poses[bad], conf[bad] = poses[bad][:, SWAP], conf[bad][:, SWAP]
        result = stabilize(poses, conf)
        self.assertEqual(result["initialFacing"], "front")
        self.assertEqual(result["projectionCrossings"], 0)
        self.assertEqual(result["correctionFrames"], len(bad))
        self.assertTrue(result["reviewRequired"])
        np.testing.assert_array_equal(poses, original)
        np.testing.assert_array_equal(conf, prior)

    def test_no_front_prior_and_no_turn_from_one_collapsed_frame(self):
        poses, conf = subject(np.full(36, 180.))
        # The first label run is wrong and the detector collapses at the handoff.
        poses[:8] = poses[:8, SWAP]
        poses[8, :, 0] = poses[8, 0, 0]
        result = stabilize(poses, conf)
        self.assertEqual(result["initialFacing"], "back")
        self.assertEqual(result["projectionCrossings"], 0)
        self.assertTrue((poses[:, 3, 0] <= poses[:, 6, 0]).all())

    def test_depth_only_discounts_conflicting_votes_it_never_overrides_consensus(self):
        poses, conf = subject(np.zeros(30))
        poses[:, [10, 13], 1] = .8
        result = stabilize(poses, conf)
        self.assertEqual(result["initialFacing"], "front")
        self.assertEqual(result["correctionFrames"], 0)
        self.assertTrue(result["reviewRequired"])

    def test_a_contradictory_hint_is_applied_but_must_be_reviewed(self):
        poses, conf = subject(np.full(30, 180.))
        result = stabilize(poses, conf, "front")
        self.assertEqual(result["status"], "guided")
        self.assertEqual(result["correctionFrames"], 30)
        self.assertTrue(result["reviewRequired"])
        self.assertTrue((poses[:, 3, 0] > poses[:, 6, 0]).all())

    def test_profile_or_hidden_first_anchor_cannot_be_forced(self):
        for hint in ("auto", "front", "back"):
            poses, conf = subject(np.full(30, 90.))
            result = stabilize(poses, conf, hint)
            self.assertEqual(result["status"], "side_view")
            self.assertEqual(result["initialFacing"], "unknown")
            self.assertTrue(result["reviewRequired"])
            self.assertEqual(result["unreliableFrames"], 30)
        poses, conf = subject(np.full(30, 180.))
        poses[:10], conf[:10] = np.nan, 0.
        result = stabilize(poses, conf, "front")
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["initialFacing"], "unknown")
        self.assertLess(poses[-1, 3, 0], poses[-1, 6, 0])
        conf[:] = 0.
        self.assertTrue(stabilize(poses, conf, "back")["reviewRequired"])
        with self.assertRaisesRegex(ValueError, "invalid_facing"):
            stabilize(poses, conf, "other")

    def test_projection_turns_in_both_directions_with_a_single_initial_hint(self):
        for fps in (24, 25, 30, 60):
            for origin, hint in ((0., "front"), (180., "back")):
                for parity in (False, True):
                    poses, conf = subject(np.linspace(origin, origin + 360., 2 * fps + 1))
                    original = poses.copy()
                    if parity:
                        poses = poses[:, SWAP].copy()
                    result = stabilize(poses, conf, hint, fps)
                    self.assertEqual(result["status"], "guided")
                    self.assertEqual(result["initialFacing"], hint)
                    self.assertEqual(result["projectionCrossings"], 2)
                    self.assertTrue(result["reviewRequired"])
                    # Includes profile samples. A hint cannot lock the full clip.
                    np.testing.assert_allclose(poses, original)

    def test_one_profile_sample_and_a_missing_profile_are_not_locked(self):
        for lost in (False, True):
            poses, conf = subject(np.linspace(0., 180., 7))
            if lost:
                poses[3], conf[3] = np.nan, 0.
            result = stabilize(poses, conf, "front")
            self.assertEqual(result["projectionCrossings"], 1)
            self.assertLess(poses[-1, 3, 0], poses[-1, 6, 0])

    def test_a_single_flip_anywhere_across_a_turn_cannot_erase_it(self):
        for fps in (24, 25, 30, 60):
            for start, hint in ((0., "front"), (180., "back")):
                original, conf = subject(np.linspace(start, start + 180., fps + 1))
                for at in range(len(original)):
                    poses = original.copy()
                    poses[at] = poses[at, SWAP]
                    result = stabilize(poses, conf.copy(), hint, fps)
                    self.assertEqual(result["projectionCrossings"], 1, (fps, hint, at))
                    np.testing.assert_allclose(poses[[0, -1]], original[[0, -1]])

    def test_seeded_noisy_half_turns_in_both_directions(self):
        # Synthetic perturbations in projected torso units. This checks the
        # tracker under identity noise, not accuracy on real human subjects.
        for variable, seed, noise, rates in (
                (False, 136, .015, (24, 30, 60)), (True, 31079, .023, (24, 25, 30, 60))):
            rng = np.random.default_rng(seed)
            for fps in rates:
                missed = 0
                for _ in range(100):
                    if variable:
                        start = rng.choice([0., 180.])
                        angle = rng.choice([-180., 180.])
                        t = np.linspace(0., 1., round(rng.uniform(.8, 1.5) * fps) + 1)
                        yaw = start + angle * t**2 * (3. - 2. * t)
                    else:
                        start, yaw = 0., np.linspace(0., 180., fps + 1)
                    poses, conf = subject(yaw)
                    poses += rng.normal(size=poses.shape) * noise
                    swapped = rng.choice(len(yaw), size=max(1, len(yaw) // 12), replace=False)
                    poses[swapped] = poses[swapped][:, SWAP]
                    evidence = stabilize(poses, conf, "back" if start else "front", fps)
                    widths = poses[:, 3, 0] - poses[:, 6, 0]
                    if evidence["projectionCrossings"] != 1 or widths[0] * widths[-1] >= 0:
                        self.assertTrue(evidence["reviewRequired"])
                        missed += 1
                self.assertLessEqual(missed, 5 if variable else 0, (seed, fps))

    def test_wrist_crossing_is_not_a_label_exchange(self):
        poses, conf = subject(np.zeros(40))
        poses[:, 5, 0] -= np.linspace(0., 1.6, 40)
        poses[:, 8, 0] += np.linspace(0., 1.6, 40)
        prior = poses.copy()
        self.assertEqual(stabilize(poses, conf)["correctionFrames"], 0)
        np.testing.assert_array_equal(poses, prior)

    def test_screen_roll_scale_translation_and_detector_depth_unavailable(self):
        poses, conf = subject(np.zeros(23))
        poses[:, :, 1] = 0.
        poses[:, :, [0, 2]] = poses[:, :, [2, 0]] * [-1., 1.]
        poses *= 94.
        poses += [410., 0., -244.]
        poses[5:10] = poses[5:10, SWAP]
        result = stabilize(poses, conf)
        self.assertEqual((result["initialFacing"], result["correctionFrames"]), ("front", 5))

    def test_smoothing_is_centered_and_preserves_linear_motion_and_confidence(self):
        for fps in (24, 25, 30, 60):
            poses, conf = subject(np.zeros(fps))
            prior = poses.copy()
            conf[3:6, 8] = .15
            weights = conf.copy()
            smooth_tracks(poses, conf, fps)
            np.testing.assert_allclose(poses, prior, atol=1e-11)
            np.testing.assert_array_equal(conf, weights)
            poses[fps // 2, 5, 0] += 1.
            smooth_tracks(poses, conf, fps)
            self.assertLess(np.abs(poses - prior).max(), .12)
            np.testing.assert_array_equal(conf, weights)

    def test_short_clips_do_not_get_fabricated_motion(self):
        poses, conf = subject([0., 15., 20.])
        prior = poses.copy()
        smooth_tracks(poses, conf, 30)
        np.testing.assert_array_equal(poses, prior)


if __name__ == "__main__":
    unittest.main()
