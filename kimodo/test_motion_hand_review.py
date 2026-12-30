"""Independent frame and interval witnesses for the opposite hands. No recording or network required."""
from copy import deepcopy
from unittest import TestCase, mock

import numpy as np
from scipy.spatial.transform import Rotation

from compose import skeleton
from motion_around import Stage
import motion_findings as findings
import motion_geometry_cache as cache
import motion_hand_cross as mesh
import motion_hand_review as review
import motion_hand_sweep as sweep
import motion_keys_solve as solver
import motion_picture_issues as pictures
import motion_rules as rules
import motion_task as task


def sample(left=.72, right=.72, offsets=(0.,), scale=1., yaw=0.):
    # Rotate the arms of a T pose so points at the two selected radii coincide.
    # Shorten one radius for hand/forearm cases. Vary just one arm over time.
    sk = skeleton(77)
    names = list(sk.bone_order_names)
    local = np.tile(np.eye(3), (len(offsets), 77, 1, 1))
    x = (right**2-left**2)/.66
    z = np.sqrt(left**2-(.165-x)**2)
    a, b = np.degrees(np.arctan2(z, [x-.165, -x-.165]))
    local[:, names.index("LeftArm")] = Rotation.from_euler("y", np.array(offsets)[:, None]-a, degrees=True).as_matrix()
    local[:, names.index("RightArm")] = Rotation.from_euler("y", b, degrees=True).as_matrix()
    local[:, 0] = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    origin = np.zeros((len(local), 3))
    origin[:, 0] = np.linspace(-.5, .5, len(local))
    world, xyz = solver.forward(local, origin, sk, solver.offsets_of(sk))
    return Stage(dict(local_rot_mats=local, global_rot_mats=world, posed_joints=xyz), sk, size=scale)


class Hands(TestCase):
    def test_all_pairs_on_the_skin_match_a_full_search_after_scale_and_turn(self):
        for cfg, pair in zip(((.72, .72), (.68, .46), (.46, .68)), mesh.PAIRS):
            stage = sample(*cfg, scale=.73, yaw=58.)
            with self.subTest(pair=pair):
                ref = mesh.inspect(stage)
                self.assertEqual(len(ref["events"]), 1)
                row, = review.report(stage)["events"]
                self.assertEqual((row["joint"], row["other"]), pair)
                self.assertEqual((row["frame"], row["startFrame"], row["endFrame"]), (0, 0, 1))
                self.assertEqual(row["point"], ref["events"][0]["point"])
                self.assertEqual(row.get("depthEstimateMetres"), ref["events"][0].get("depthEstimateMetres"))
                self.assertIn("fix", row)

    def test_rapid_crossing_with_both_endpoints_clear_is_not_assigned_to_either_frame(self):
        stage = sample(.68, .46, offsets=(-30., 30.))
        full = review.report(stage)
        row, = full["events"]
        self.assertEqual(row["betweenFrames"], [0, 1])
        self.assertNotIn("frame", row)
        self.assertEqual(row["wholeFrames"], 0)
        self.assertIn("sampling", full)
        self.assertFalse(review.report(stage, (1, 2)))
        self.assertFalse(review.report(stage, (0, 1)))
        notes = findings.poses(dict(handCrossings=full), findings.Left())
        cut = next(n for n in notes if n["code"] == "opposite_limb_cut")
        self.assertNotIn("frame", cut)
        self.assertEqual(cut["frames"], [0, 2])
        self.assertIn("hand_sampling", [n["code"] for n in notes])
        views = pictures.opposite_hands(stage)
        self.assertEqual([v["frame"] for v in views], [0, 1])
        self.assertTrue(all("between" in v["text"] for v in views))

    def test_diagnostic_is_versioned_and_not_an_author_goal(self):
        stage = sample()
        keys = dict(passed=True)
        with rules.by(54):
            task.physical(stage, keys, {})
        self.assertNotIn("handCrossings", keys)
        task.physical(stage, keys, {}, category="support")
        self.assertNotIn("handCrossings", keys)
        task.physical(stage, keys, {})
        self.assertIn("handCrossings", keys)
        summary = task.report(stage, keys, {}, {})
        self.assertIsNone(summary["declaredPassed"])
        self.assertTrue(summary["geometryPassed"])
        self.assertEqual(summary["review"][0]["kind"], "oppositeLimbCut")
        with self.assertRaises(ValueError):
            review.report(stage, (-1, 1))

    def test_clearance_prunes_far_spans_but_not_inconsistent_imports(self):
        stage = sample(offsets=(110., 110., 110.))
        self.assertEqual(sweep.candidates(stage, 0, 3), [])
        with mock.patch.object(mesh, "inspect", side_effect=AssertionError):
            self.assertFalse(review.report(stage))
        stage.xyz[2, 14, 0] -= .5
        self.assertEqual(sweep.candidates(stage, 1, 3), [(1, 3)])

    def test_unsupported_or_capped_sampling_makes_no_clearance_claim(self):
        stage = sample(offsets=(25., 35.))
        limited = review.report(stage)
        self.assertEqual(limited["eventCount"], 0)
        self.assertGreater(limited["sampling"]["cappedHalfIntervals"], 0)
        stage.local = None
        self.assertFalse(review.report(stage))

    def test_memo_uses_the_whole_pose_and_window_and_returns_a_private_copy(self):
        stage = sample(offsets=(0., 0.))
        with cache.job() as stats:
            old = review.report(stage)
            old["events"].clear()
            self.assertTrue(review.report(stage)["events"])
            self.assertEqual(stats["hits"]["oppositeHands"], 1)
            self.assertTrue(review.report(stage, (0, 1))["events"])
            stage.local[0, 0] = Rotation.from_euler("y", .01).as_matrix()
            self.assertTrue(review.report(stage, (0, 1))["events"])
            self.assertEqual(stats["hits"]["oppositeHands"], 1)

    def test_cuts_cannot_be_introduced_deepened_or_shifted_by_a_repair(self):
        keys = dict(handCrossings=review.report(sample()))
        self.assertTrue(review.preserved(keys, deepcopy(keys)))
        self.assertTrue(review.preserved(keys, {}))
        self.assertFalse(review.preserved({}, keys))
        for field, value in (("depthEstimateMetres", .3), ("lastSample", 6.), ("other", "left-arm")):
            changed = deepcopy(keys)
            changed["handCrossings"]["events"][0][field] = value
            self.assertFalse(review.preserved(keys, changed))

    def test_sheet_keeps_pairs_together_without_discarding_a_prior_singleton(self):
        rows = [dict(frame=4), dict(frame=7, part="hand", cameraFrame=7),
                dict(frame=3), dict(frame=8, part="hand", cameraFrame=7)]
        self.assertEqual([r["frame"] for r in pictures.page(rows, 4)], [7, 8, 4, 3])
        self.assertEqual([r["frame"] for r in pictures.page(rows, 2)], [4, 3])
        self.assertEqual([r["frame"] for r in pictures.page(rows, 3)], [7, 8, 4])
