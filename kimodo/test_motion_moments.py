"""Automatic contact sheets are review aids. Declared boundaries and measured steps stay distinct."""
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_landings
import motion_moments as cues
import motion_views


def stage(n=60, scale=1.):
    xyz = np.zeros((n, 4, 3))
    spin = np.tile(np.eye(3), (n, 4, 1, 1))
    names = ["Hips", "RightHand", "Head", "RightFoot"]
    return SimpleNamespace(names=names, size=scale, xyz=xyz, turned=spin, root=xyz[:, 0], n=n,
                           joint=lambda name: xyz[:, names.index(name)], turn=lambda name: spin[:, names.index(name)],
                           moving={}, objects=[], placed=[], contacts=[])


def args(n=6, **other):
    return dict(keyMoments=n, quick=True, views=["front", "side"]) | other


class MotionMoments(unittest.TestCase):
    def test_explicit_times_legacy_sources_and_sheet_capacity(self):
        motion_views.validate(args(12, views=["front", "side", "head"]), ".npz")
        for options in (dict(views=[]), dict(frames=[1, 3]), dict(quick=False), dict(keyMoments=2), dict(keyMoments=True)):
            with self.assertRaisesRegex(ValueError, "keyMoments"):
                motion_views.validate(args(**options), ".npz")
        # Four views of twelve moments are 48 pictures and 36 fit. The sheet takes nine, and the caller is told.
        many, notes = args(12, views=["front", "side", "top", "head"]), []
        motion_views.fit(many, notes)
        self.assertEqual(many["keyMoments"], 9)
        self.assertIn("36 pictures", notes[0])
        with self.assertRaisesRegex(ValueError, "human motion.npz"):
            motion_views.validate(args(), ".mp4")
        motion_views.validate(dict(views=["front"], frames=[0, 2]), ".npz")

    def test_half_open_crop_and_the_end_of_the_film(self):
        self.assertEqual(cues.window(args(start=.1, seconds=.5), 60), (3, 18))
        self.assertEqual(cues.window(args(start=.11, seconds=.5), 60), (4, 19))
        self.assertEqual(cues.window(args(film=True, start=.1, seconds=.5, fps=30), 60), (3, 18))
        with self.assertRaisesRegex(ValueError, "source frame"):
            cues.window(args(start=3.), 60)
        for n in range(1, 14):
            frames, info = cues.select(stage(n), args(12), None)
            self.assertEqual((frames[0], frames[-1]), (0, n-1))
            self.assertEqual(len(set(frames)), min(n, 12))
            self.assertEqual(frames, sorted(frames))
            self.assertIsNone(info["levelTravel"])

    def test_brief_reach_and_gaze_are_kept_even_if_the_endpoints_match(self):
        for scale in (1., .45, 2.3):
            s = stage(scale=scale)
            s.xyz[:] = np.linspace([.5, 0., 0.], [-.7, 0., 3.], s.n)[:, None]*scale
            s.joint("RightHand")[15:20, 0] += scale*np.array([.1, .2, .3, .2, .1])
            s.turn("Head")[45] = Rotation.from_euler("y", 72, degrees=True).as_matrix()
            choices, info = cues.select(s, args(7), None)
            self.assertTrue({0, 17, 45, 59} <= set(choices))
            self.assertEqual(choices, [r["frame"] for r in info["selected"]])
            json.dumps(info, allow_nan=False)

    def test_spin_without_translation_and_declared_hold(self):
        s = stage()
        angles = np.interp(np.arange(s.n), [0, 21, 46, 59], [0, 84, 0, 0])
        s.moving["lid"] = (Rotation.from_euler("y", angles[:, None], degrees=True).as_matrix(), np.zeros((s.n, 3)))
        s.objects.append(dict(name="lid", held=[dict(joint="left-hand", startFrame=10, endFrame=40)]))
        s.contacts.append(dict(joint="right-hand", object="lid", startFrame=11, endFrame=39))
        _, info = cues.select(s, args(7), None)
        chosen = {v["cue"]: v["frame"] for v in info["selected"]}
        self.assertEqual((chosen["propChange"], chosen["holdStart"], chosen["release"]), (21, 10, 40))
        self.assertNotIn("contactStart", chosen)
        self.assertNotIn("passed", info)

    def test_measured_landings_are_not_a_guess_from_the_number_of_stills(self):
        s = stage()
        land = [9, 16, 24, 36, 49]
        events = [dict(foot="left", startFrame=f-5, frame=f, focus="travel") for f in land]
        events.extend([dict(frame=36, focus="travel"), dict(frame=46, focus="uncertain"),
                       dict(frame=30, focus="pivot"), dict(frame=31, focus="slide")])
        trace = motion_landings.Trace(events, np.ones(s.n, bool), tuple((f-5, f-2, f) for f in land))
        with patch("motion_picture_issues._sit", return_value=(28, 19)):
            frames, info = cues.select(s, args(7), trace)
        self.assertTrue({0, 28, 34, 47, 59} <= set(frames))
        self.assertEqual(info["levelTravel"], dict(count=5, landingFrames=land, uncertain=1))
        frames, info = cues.select(s, args(5, start=1.), trace)
        self.assertEqual(info["levelTravel"]["count"], 2)
        self.assertTrue({30, 34, 47, 59} <= set(frames))
        self.assertIsNone(cues.select(s, args(sourceFps=24), trace)[1]["levelTravel"])
        trace.support[:] = False
        self.assertIsNone(cues.select(s, args(), trace)[1]["levelTravel"])

    def test_unmeasured_subwindow_and_truncated_history(self):
        s = stage(100)
        events = [dict(frame=5*i, focus="travel") for i in range(18)]
        trace = motion_landings.Trace(events, np.ones(100, bool))
        info = cues.select(s, args(), trace)[1]["levelTravel"]
        self.assertEqual((info["count"], len(info["landingFrames"]), info["truncated"]), (18, 16, True))
        trace.support[:60] = False
        self.assertIsNone(cues.select(s, args(seconds=1.), trace)[1]["levelTravel"])


if __name__ == "__main__":
    unittest.main()
