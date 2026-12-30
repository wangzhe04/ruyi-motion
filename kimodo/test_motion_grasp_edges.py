"""A good hold cannot hide a changed approach, release, or collision with another object."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import motion_grasp_edges as edges
import motion_grasp_fit as fingers
import motion_grasp_offset as offset
import motion_rules
from test_motion_grasp_fit import scene


def compare(old, new):
    return list(edges._windows("load", "left-hand", 20, "release", 20,
                               np.asarray(old, float)*.001, np.asarray(new, float)*.001))


def middle(x=.08):
    args = scene(x=x)
    args["frames"] = 22
    args["objects"][0]["held"][0]["startFrame"] = 4
    return args


class Windows(unittest.TestCase):
    def test_free_frames_are_counted_once_even_on_regripping(self):
        spans = list(edges._intervals([(15, 18), (2, 8), (8, 10)], 23))
        self.assertEqual(spans, [(0, 2, "approach", 2), (10, 13, "release", 10),
                                 (13, 15, "approach", 15), (18, 23, "release", 18)])
        self.assertFalse(list(edges._intervals([(0, 18)], 18)))

    def test_near_is_not_inside_and_lingering_is_observable(self):
        windows = compare([12., 13., 7., 8., 9., 8., 21.], [10., 0., 6., -8., -10., 12., 22.])
        self.assertTrue(all(rank[0] for rank, _ in windows))
        a, b, c = [row for _, row in windows]
        self.assertEqual((a["startFrame"], a["endFrame"], a["beforeState"], a["state"]), (20, 22, "away", "near"))
        self.assertEqual(a["insideFrames"], 0)
        self.assertEqual((b["startFrame"], b["endFrame"], b["frame"]), (22, 25, 24))
        self.assertEqual((b["beforeInsideFrames"], b["insideFrames"]), (0, 2))
        self.assertEqual((b["beforeMetres"], b["signedMetres"]), (.009, -.01))
        self.assertEqual((c["beforeState"], c["state"]), ("near", "away"))

    def test_reject_new_or_materially_deeper_intrusion(self):
        rows = compare([-10., -12., -14., -12.], [-10.01, -12.2, -15., -8.])
        self.assertEqual([not rank[0] for rank, _ in rows], [True, False, True, False])

    def test_blocking_evidence_survives_the_cap(self):
        old = np.full(50, 30.)
        new = np.tile([2., 30.], 25)
        new[-1] = -20.
        report = edges._report(compare(old, new))
        self.assertEqual(len(report["changes"]), edges.LIMIT)
        self.assertEqual(report["omitted"], 26-edges.LIMIT)
        self.assertEqual(report["changes"][0]["frame"], 69)

    def test_a_deep_release_returns_the_affected_hand_and_frame(self):
        class Study:
            holds = [("load", "left-hand", 0, 18)]
            def measure(self, name, hand):
                return dict(parts=[object()])
        take = SimpleNamespace(study=Study(), stage=SimpleNamespace(n=22))
        samples = [dict(gap=np.zeros(4)), dict(gap=np.array([.002, -.001, -.012, .014]))]
        result = {}
        with patch.object(edges.grasp, "_series", side_effect=samples):
            why = edges.check(result, take, take, {"left-hand"})
        self.assertIn("frame 20", why)
        self.assertIn("release", why)
        self.assertIn("left-hand", why)
        self.assertEqual(result["outsideHolds"]["changes"][0]["state"], "deep")


class Proposals(unittest.TestCase):
    def test_only_the_new_version_measures_off_grip_intervals(self):
        args = middle()
        untouched = deepcopy(args)
        with motion_rules.by(17):
            prior = fingers.propose(args)
        self.assertTrue(prior["recommended"], prior["why"])
        self.assertNotIn("outsideHolds", prior)
        with motion_rules.by(18):
            current = fingers.propose(args)
        self.assertTrue(current["recommended"], current["why"])
        self.assertEqual(current["edits"], prior["edits"])
        rows = current["outsideHolds"]["changes"]
        self.assertIn(("release", 18, 22), [(r["phase"], r["startFrame"], r["endFrame"]) for r in rows])
        self.assertIn(("approach", 0, 4), [(r["phase"], r["startFrame"], r["endFrame"]) for r in rows])
        self.assertEqual(untouched, args)

    def test_both_paths_protect_non_target_clearance(self):
        with motion_rules.by(18), patch.object(offset, "_clear", return_value=False) as clear:
            for module, x in ((fingers, .08), (offset, .064)):
                out = module.propose(scene(x=x))
                self.assertIn("outsideHolds", out)
                self.assertIn("scenery", out["why"])
                self.assertFalse(out["recommended"])
                self.assertFalse(out["edits"])
                self.assertTrue(clear.call_args.kwargs["external"])
            self.assertEqual(clear.call_count, 2)


if __name__ == "__main__":
    unittest.main()
