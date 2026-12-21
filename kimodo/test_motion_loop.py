"""Cycle closure, phase search and boundary evidence on real skeletons."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import motion_hyperlink
from motion_edit import close_cycle, cycle_window
from motion_quality import cycle_evidence, pose_tracks
import plugin


def moving(n=77, frames=61):
    r = np.tile(np.eye(3), (frames, n, 1, 1))
    p = np.tile([0., .88, 0.], (frames, 1))
    p[:, 2] = np.arange(frames)*.02
    p[-8:, 1] -= np.linspace(0, .025, 8)
    r[:, 1] = Rotation.from_euler("x", np.linspace(0, 50, frames)[:, None], degrees=True).as_matrix()
    return r, p


class LoopTests(unittest.TestCase):
    def test_all_skeletons_match_position_rotation_and_velocity(self):
        for n in (22, 30, 34, 77):
            sk = compose.skeleton(n)
            for mode in ("inPlace", "travel"):
                with self.subTest(joints=n, mode=mode):
                    src_r, src_p = moving(n)
                    r, p = close_cycle(src_r, src_p, mode, 9)
                    result = cycle_evidence(pose_tracks(r, p, sk, 30), sk, 30, mode)
                    self.assertLess(result["rootGapMetres"], 1e-8)
                    self.assertLess(result["rotationGapDegrees"], 1e-6)
                    self.assertLess(result["rootVelocityGapMetresPerSecond"], 1e-7)
                    self.assertLess(result["angularVelocityGapDegreesPerSecond"], 1e-6)
                    self.assertLess(result["footGapMetres"], 1e-6)
                    self.assertAlmostEqual(result["travelMetres"][2], 1.2 if mode == "travel" else 0.)
                    np.testing.assert_allclose(np.linalg.det(r), 1., atol=1e-6)
                    np.testing.assert_array_equal(r[9:-9], src_r[9:-9])
                    np.testing.assert_array_equal(src_r, moving(n)[0])

    def test_already_closed_curved_paths_unchanged(self):
        r, p = moving()
        cycle = np.sin(np.linspace(0, np.pi*2, len(r)))
        r[:, 1] = Rotation.from_euler("x", cycle[:, None]).as_matrix()
        p[:, 1] = .81+.07*cycle
        out_r, out_p = close_cycle(r, p, "travel", 12)
        np.testing.assert_allclose(r, out_r, atol=1e-8)
        np.testing.assert_allclose(p, out_p, atol=1e-8)

    def test_match_compatible_cycle_window(self):
        sk = compose.skeleton(77)
        r, p = moving()
        r[:] = np.eye(3)
        p[:, 1] = .88
        r[[0, -1], 12] = Rotation.from_euler("y", [[60], [-70]], degrees=True).as_matrix()
        a, b, info = cycle_window(r, p, sk, 30, 5)
        self.assertEqual((a, b), (1, 60))
        self.assertEqual(info["checked"], 36)
        a, b, _ = cycle_window(r, p, sk, 30, 5, 55)
        self.assertEqual(b-a, 55)
        with self.assertRaisesRegex(ValueError, "No permitted"):
            cycle_window(r, p, sk, 30, 5, 50)

    def test_phase_search_preserves_frames_and_eases_conflict(self):
        r, p = moving()
        r[:] = np.eye(3)
        v = r.copy()
        v[9:14, 12] = Rotation.from_euler("x", 100, degrees=True).as_matrix()
        (out, _), seam = compose.stitch((r, p), (v, p), 24, phase_search=12)
        phase = seam["phase"]
        self.assertEqual(len(out), 98)
        self.assertGreaterEqual(phase["startFrame"], seam["startFrame"])
        self.assertLessEqual(phase["endExclusive"], seam["startFrame"] + seam["frames"])
        self.assertLess(phase["scoreAfter"], phase["scoreBefore"])
        np.testing.assert_allclose(np.linalg.det(out), 1., atol=1e-6)
        (original, _), _ = compose.stitch((r, p), (r, p), 24)
        (optimized, _), _ = compose.stitch((r, p), (r, p), 24, phase_search=12)
        np.testing.assert_array_equal(original, optimized)

    def test_trimmed_timeline_and_exact_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.enterContext(patch.object(plugin, "HOME", root))
            (root / "inbox").mkdir()
            r, p = moving()
            np.savez(root / "inbox/pose.npz", local_rot_mats=r, root_positions=p)
            clips = [dict(source="inbox/pose.npz", startFrame=3, endFrame=60)]
            args = dict(clips=clips, blender=False, unreal=False, loopMode="travel", searchFrames=5, expectedFrames=52)
            report = compose.compose(root, args, lambda _: None)
            spec = report["clips"][0]
            self.assertEqual(spec["endFrame"]-spec["startFrame"], 52)
            self.assertEqual(spec["startFrame"], 3+report["loop"]["search"]["startTrim"])
            self.assertEqual(spec["endFrame"], 60-report["loop"]["search"]["endTrim"])
            timeline = motion_hyperlink.timeline(report)
            self.assertEqual(timeline["requestedRanges"], [
                dict(source=clips[0]["source"], sourceStart=3, sourceEnd=60, sourceFps=30)])
            self.assertEqual(timeline["ranges"][0]["sourceStart"], spec["startFrame"])
            self.assertLess(report["loop"]["after"]["angularVelocityGapDegreesPerSecond"], .001)
            with self.assertRaisesRegex(ValueError, "30 fps"):
                plugin.call("motion_loop", dict(source="inbox/pose.npz", sourceFps=60, searchFrames=1,
                                                loopMode="inPlace"))
            with self.assertRaisesRegex(ValueError, "too short"):
                compose.compose(root, dict(args, loopBlendFrames=30), lambda _: None)

    def test_tool_text_says_the_last_frame_is_the_first_of_the_next_round(self):
        text = plugin.TOOLS["motion_loop"]["description"]
        self.assertIn("end the window on the frame that repeats the first", text)
        self.assertIn("periodFrames", text)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.enterContext(patch.object(plugin, "HOME", root))
            (root / "inbox").mkdir()
            r, p = moving()
            r[:] = np.eye(3)
            p[:] = [0., .88, 0.]
            r[:, 1] = Rotation.from_euler("x", 20*np.sin(np.arange(61)*2*np.pi/60)[:, None], degrees=True).as_matrix()
            np.savez(root / "inbox/cycle.npz", local_rot_mats=r, root_positions=p)
            # The period is one frame shorter than the window. Frames 0..60 repeat the first pose at 60: that is the whole
            # cycle of 60, left as it is. A window that ends before the repeat has to bend its last pose to the first.
            for end, frames in ((61, 61), (60, 60)):
                report = compose.compose(root, dict(clips=[dict(source="inbox/cycle.npz", endFrame=end)], blender=False,
                                                    unreal=False, loopMode="travel"), lambda _: None)
                self.assertEqual((report["frames"], report["loop"]["periodFrames"]), (frames, frames-1))
                with np.load(root / "motion.npz") as out:
                    moved = abs(out["local_rot_mats"]-r[:end]).max()
                (self.assertLess if end == 61 else self.assertGreater)(moved, .001)

    def test_a_loop_in_place_says_what_it_is(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.enterContext(patch.object(plugin, "HOME", root))
            (root / "inbox").mkdir()
            r, p = moving()
            t = np.linspace(0., 1., len(p))
            for sway in (0., .2):
                p[:] = np.column_stack((0*t, .88+0*t, t+sway*np.sin(2*np.pi*t)))
                np.savez(root / "inbox/walk.npz", local_rot_mats=r, root_positions=p)
                report = compose.compose(root, dict(clips=[dict(source="inbox/walk.npz")], blender=False, unreal=False,
                                                    loopMode="inPlace"), lambda _: None)
                self.assertEqual(report["rootMotion"], "pelvis")
                self.assertAlmostEqual(report["loop"]["swayMetres"], 2*sway, delta=.05)
                self.assertEqual(any("to and fro" in w for w in report.get("warnings", [])), sway > 0)


if __name__ == "__main__":
    unittest.main()
