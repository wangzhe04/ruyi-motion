"""Calibration sanity checks independent of the pose detector and renderer."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from verify_motion_capture import LANDMARKS, cases, compare, digest, reuse, save, score, shot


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
        self.assertAlmostEqual(result["velocityErrorPxPerFrame"], 0.)
        self.assertAlmostEqual(result["accelerationErrorPxPerFrame2"], 0.)
        self.assertEqual(result["identitySwitches"], 0)

    def test_low_confidence_points_and_flipped_labels_are_counted(self):
        self.xyz[0, 5, 0] += .52
        self.motion["confidence"][0, 5] = .1
        one = score(self.truth, self.motion)
        self.assertAlmostEqual(one["confidentErrorPx"], 0.)
        self.assertAlmostEqual(one["meanErrorPx"], 100./42)
        self.assertAlmostEqual(one["meanWristErrorPx"], 100./6)
        self.assertEqual((one["peakLandmark"], one["peakFrame"]), ("wrist.L", 0))
        self.assertAlmostEqual(one["velocityErrorPxPerFrame"], 100./28)
        self.assertAlmostEqual(one["accelerationErrorPxPerFrame2"], 100./14)
        self.xyz[1, [3, 6, 9, 12]] = self.xyz[1, [6, 3, 12, 9]]
        report = score(self.truth, self.motion)
        self.assertEqual(report["reversedFrames"], 1)
        self.assertEqual(report["identitySwitches"], 2)

    def test_matching_fast_turn_is_not_a_tracking_error(self):
        self.target[1:, :, 0] = 2 * self.target[1:, 0:1, 0] - self.target[1:, :, 0]
        self.truth["points"] = (self.target * 4 / 3).tolist()
        self.xyz[1:, :, 0] *= -1
        result = score(self.truth, self.motion)
        self.assertEqual(result["identitySwitches"], 0)
        self.assertAlmostEqual(result["velocityErrorPxPerFrame"], 0.)
        self.assertAlmostEqual(result["accelerationErrorPxPerFrame2"], 0.)

    def test_uncomparable_frame_does_not_fabricate_a_switch(self):
        self.target[1, [3, 6, 9, 12], 0] = self.target[1, 0, 0]
        self.truth["points"] = (self.target * 4 / 3).tolist()
        self.xyz[2, [3, 6, 9, 12]] = self.xyz[2, [6, 3, 12, 9]]
        result = score(self.truth, self.motion)
        self.assertEqual(result["sideComparableFrames"], 2)
        self.assertEqual(result["reversedFrames"], 1)
        self.assertEqual(result["identitySwitches"], 0)

    def test_no_silent_truncation_or_collapsed_torso(self):
        for motion in (dict(self.motion, positions=self.xyz[:2]), dict(self.motion, start=1),
                       dict(self.motion, positions=np.zeros_like(self.xyz)), dict(self.motion, fps=24),
                       dict(self.motion, source="motion"), dict(self.motion, joints=LANDMARKS[::-1])):
            with self.assertRaises(ValueError):
                score(self.truth, motion)


class Protocol(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for view, facing, trial in cases(True):
            turn = shot(view)["action"] == "Turn"
            row = dict(view=view, facing=facing, trial=trial, degrees=shot(view)["degrees"], videoSha256=view,
                       motionSha256=view + facing, state="done", frames=30, points=420, sideComparableFrames=24,
                       identitySwitches=0, reversedFrames=0, pck20Torso=.75, meanErrorPx=12., velocityErrorPxPerFrame=2.,
                       accelerationErrorPxPerFrame2=1., facingEvidence=dict(requested=facing,
                       initialFacing="back" if view in ("back", "turnback") else "front",
                       projectionCrossings=int(turn), status="guided" if facing == "front" else "ambiguous",
                       reviewRequired=True))
            if view == "side":
                row.update(state="failed", reason="occluded_body")
            self.rows.append(row)
        self.baseline = copy.deepcopy(self.rows)
        for row in self.baseline:
            row.update(meanErrorPx=36., pck20Torso=.4, velocityErrorPxPerFrame=4., accelerationErrorPxPerFrame2=3.)
            del row["facingEvidence"]

    def test_require_real_replays_unchanged_clips_coverage_and_turns(self):
        compare(self.baseline, self.rows)
        for view, trial, mutation in [
                ("front", 2, dict(motionSha256="changed")), ("front", 2, dict(trial=1)),
                ("back", 1, dict(videoSha256="other")), ("back", 1, dict(points=419)),
                ("oblique", 1, dict(reversedFrames=1)), ("oblique", 1, dict(pck20Torso=.3)),
                ("oblique", 1, dict(accelerationErrorPxPerFrame2=4.)),
                ("turnback", 1, dict(sideComparableFrames=1)), ("front", 1, dict(meanErrorPx=27.)),
                ("side", 1, dict(state="done")), ("side", 1, dict(reason="internal_error"))]:
            changed = copy.deepcopy(self.rows)
            next(row for row in changed if row["view"] == view and row["trial"] == trial).update(mutation)
            with self.subTest(view=view, mutation=mutation), self.assertRaises(ValueError):
                compare(self.baseline, changed)

    def test_replay_binds_original_video_bytes_and_never_copies_a_previous_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old, new, altered = (root / name for name in ("old", "new", "altered"))
            for folder in (old, new, altered):
                folder.mkdir()
            (old / "stage").mkdir()
            (old / "stage" / "plugin.py").write_text("raise AssertionError")
            for row in self.baseline:
                view = row["view"]
                (old / view).mkdir(exist_ok=True)
                save(old / view / "truth.json", dict(shot=shot(view), fps=30, frames=3, points=[[], [], []]))
                video = old / (view + ".mp4")
                video.write_bytes(view.encode())
                row["videoSha256"] = digest(video)
            save(old / "metrics.json", self.baseline)
            self.assertEqual(reuse(old, new), self.baseline)
            self.assertEqual((new / "front.mp4").read_bytes(), b"front")
            self.assertFalse((new / "stage").exists())
            (old / "front.mp4").write_bytes(b"substituted")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                reuse(old, altered)

    def test_orientation_claims_must_match_the_view(self):
        for view, mutation in [("turnsharp", dict(projectionCrossings=0)), ("front", dict(reviewRequired=False)),
                               ("back", dict(initialFacing="front"))]:
            changed = copy.deepcopy(self.rows)
            next(row for row in changed if row["view"] == view)["facingEvidence"].update(mutation)
            with self.subTest(view=view, mutation=mutation), self.assertRaises(ValueError):
                compare(self.baseline, changed)


if __name__ == "__main__":
    unittest.main()
