"""A triangle can cut a finite box with every sampled vertex outside it."""

from types import SimpleNamespace as Record
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_geometry_cache as cache
import motion_grasp_mesh as mesh
import motion_grasp_pinch as pinch
import motion_keys as keys
import motion_palm_fit as pickup
import motion_rules
from test_motion_grasp_pinch import box
from test_motion_palm_author import fixture


class Skin(unittest.TestCase):
    def setUp(self):
        self.solid = Record(
            name="plate",
            carrier="load",
            shape="box",
            middle=np.zeros(3),
            turned=np.eye(3),
            half=np.array([0.01, 0.01, 0.006]),
            ghost=False,
            soft=0.0,
        )
        self.face = np.array([[0, 1, 2]])
        self.points = np.array([[-0.05, -0.04, 0.0], [0.05, -0.04, 0.0], [0.0, 0.04, 0.0]])

    def scene(self, at, pieces=None):
        pieces = [self.solid] if pieces is None else pieces
        return Record(n=14, obstacles=pieces, moving={"load": True}, placed=Record(solids=pieces), hit=at)

    def samples(self, scene, ticks):
        # The contact appears in the second batch only, between saved frames.
        points = np.tile(self.points, (len(ticks), 1, 1))
        points[ticks != scene.hit, :, 2] += 0.1

        def way(solid, n):
            return (np.repeat(np.eye(3)[None], n, axis=0), np.zeros((n, 3))) if solid.carrier is not None else None

        return Record(placed=Record(way=way), points=points)

    def run_check(self, s, saved):
        result = {}
        with (
            patch.object(mesh.transfer, "_samples", side_effect=self.samples),
            patch.object(mesh.transfer, "exported", return_value=saved),
            patch.object(mesh, "_faces", return_value=self.face),
            patch.object(mesh.grasp, "_points", side_effect=lambda sc, h, t: sc.points),
        ):
            why = mesh.review(result, s, "left-hand", "load", pinch=True)
        return why, result["handMesh"]

    def test_subframe_only_and_rounded_only_both_decline(self):
        good, cut = self.scene(None), self.scene(12.25)
        self.assertTrue((np.abs(self.points) > self.solid.half).any(axis=1).all())
        for source, saved, track in ((good, cut, "exported"), (cut, good, "solved")):
            why, info = self.run_check(source, saved)
            self.assertFalse(info["passed"])
            self.assertEqual((info["track"], info["sampleFrame"], info["solid"], info["triangle"]), (track, 12.25, "plate", 0))
            self.assertAlmostEqual(info["depthMetres"], 0.006)
            self.assertIn("frame 12.25", why)
            self.assertEqual(info[track]["samples"], 53)
        why, info = self.run_check(good, good)
        self.assertTrue(info["passed"])
        self.assertIsNone(why)

    def test_rotated_and_translated_frame_convention(self):
        aligned = self.points[None]
        for moving in (False, True):
            b = self.solid
            b.turned = Rotation.from_euler("yxz", [0.4, 0.5, 0.3]).as_matrix()
            b.middle = np.array([0.2, -0.7, 0.8])
            q = aligned @ b.turned.T + b.middle
            way = None
            if moving:
                spin = Rotation.from_euler("y", 0.9).as_matrix()[None]
                shift = np.array([[0.5, 0.8, -0.2]])
                q = q @ spin.swapaxes(-1, -2) + shift[:, None]
                way = spin, shift
            rows, local = mesh._local(b, way, q, q.min(axis=1), q.max(axis=1))
            np.testing.assert_array_equal(rows, [0])
            np.testing.assert_allclose(aligned, local, atol=1.0e-12)

    def test_separate_box_and_ghost_do_not_inflate_grip_allowance(self):
        env = Record(**dict(vars(self.solid), name="shelf", carrier=None, soft=0.0005))
        self.solid.middle = np.array([1.0, 0.0, 0.0])
        s = self.scene(3.25, [self.solid, env])
        why, info = self.run_check(s, s)
        self.assertIn("shelf", why)
        self.assertEqual(info["limitMetres"], 0.0005)
        self.assertEqual(info["solved"]["peakHeldMetres"], 0.0)
        env.ghost = True
        why, info = self.run_check(s, s)
        self.assertTrue(info["passed"])
        self.assertEqual(info["solved"]["boxes"], 1)

    def test_absent_and_untracked_boxes_are_not_clean_results(self):
        with self.assertRaisesRegex(ValueError, "visible box"):
            self.run_check(self.scene(0, []), self.scene(None))
        bad = self.scene(0)
        bad.moving = {}
        with self.assertRaisesRegex(ValueError, "Missing motion"):
            self.run_check(bad, bad)


class Integrated(unittest.TestCase):
    def test_pinch_and_tray_on_real_skin(self):
        with motion_rules.by(62), cache.job():
            for report, n in (
                (pinch.propose(box()), 41),
                (pickup.propose(dict(keys.prepared(fixture("early")), graspFit="pickup")), 597),
            ):
                self.assertTrue(report["recommended"], report["why"])
                info = report["handMesh"]
                self.assertTrue(info["passed"])
                for name in ("solved", "exported"):
                    self.assertGreater(info[name]["handTriangles"], 500)
                    self.assertGreaterEqual(info[name]["boxes"], 1)
                    self.assertEqual(info[name]["samples"], n)
                    self.assertLessEqual(info[name]["peakHeldMetres"], info["heldLimitMetres"])

    def test_no_candidate_when_mesh_check_fails(self):
        with patch.object(mesh, "review", return_value="Blocked at frame 6.25.") as test:
            with motion_rules.by(61):
                old = pinch.propose(box())
                self.assertTrue(old["recommended"])
                self.assertNotIn("handMesh", old)
                test.assert_not_called()
            with motion_rules.by(62):
                trial = pinch.propose(box())
                self.assertFalse(trial["recommended"])
                self.assertEqual(trial["edits"], [])
                self.assertNotIn("candidate", trial)
                self.assertTrue(test.called)
                self.assertIn("6.25", trial["why"])
