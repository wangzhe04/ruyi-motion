"""Vertical projection is a diagnostic on the same palm samples, independent of the grip decision."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import motion_grasp_contact as observed
import motion_rules
import motion_solids
import motion_focus
from test_motion_focus import job
from test_motion_grasp_contact import box, sample


class Footprint(unittest.TestCase):
    def test_margin_is_inward_normal_distance_and_has_no_value_on_a_line(self):
        p = np.array([[-.02, -.01], [.02, -.01], [.02, .01], [-.02, .01]])
        self.assertAlmostEqual(observed._margin(p), .01)
        self.assertEqual(observed._margin(p+[.02, 0.]), 0.)
        self.assertAlmostEqual(observed._margin(p+[.04, .04]), -.03)
        self.assertTrue(np.isnan(observed._margin(p[:2])))
        self.assertTrue(np.isnan(observed._margin(p[[0, 1, 0]])))

    def test_world_projection_follows_the_turn_and_the_requested_frames(self):
        solid = motion_solids.Solid(dict(name="box", boxMin=[1., 2., -.1], boxMax=[1.6, 2.2, .1]))
        turn = Rotation.from_euler("x", [[0.], [30.], [-30.]], degrees=True).as_matrix()
        patch_points = solid.middle+np.array([[-.07, -.10, -.02], [.07, -.10, -.02], [.07, -.10, .02], [-.07, -.10, .02]])
        area = observed.Projection([solid], "box", 10, 14, capture=True)
        area.record(slice(11, 14), solid, turn, np.arange(3).repeat(4), np.tile(patch_points, (3, 1)))
        full = area.summary(10, 14, np.ones(4, bool))
        self.assertEqual((full["eligibleFrames"], full["measuredFrames"], full["insideFrames"], full["frame"]), (4, 3, 1, 12))
        self.assertAlmostEqual(full["leastMarginMetres"], .02*np.cos(np.pi/6)-.05)
        self.assertEqual(set(area.points), {11, 12, 13})
        brief = area.summary(11, 13, np.array([True, False]))
        self.assertEqual((brief["frame"], brief["insideFrames"], brief["measuredFrames"]), (11, 1, 1))
        self.assertIn("unmeasured", area.summary(13, 14, np.array([False])))

    def test_only_the_named_visible_part_contributes(self):
        a = box(-.05, .05)
        b = motion_solids.Solid(dict(name="other", boxMin=[-.05, -.01, -.03], boxMax=[.05, .01, .03]))
        area = observed.Projection([a, b], None, 0, 1)
        self.assertIsNone(area.box)
        picked = observed.Projection([a, b], "other", 0, 1)
        p = np.array([[-.01, -.01, -.001], [.01, -.01, -.001], [0., -.01, .001]])
        turn = np.eye(3)[None]
        picked.record(slice(0, 1), a, turn, np.zeros(3, int), p)
        self.assertTrue(np.isnan(picked.margin[0]))
        picked.record(slice(0, 1), b, turn, np.zeros(3, int), p)
        self.assertGreater(picked.margin[0], 0.)

    def test_exact_box_face_has_direction_corners_do_not(self):
        shape = box(-.025, .025)
        args = [shape], [[0., -.01, 0.]], [[0., 1., 0.]], [0]
        with motion_rules.by(40):
            self.assertFalse(sample(*args)[4, 0])
        self.assertTrue(sample(*args)[4, 0])
        self.assertFalse(sample([shape], [[.025, -.01, 0.]], [[0., 1., 0.]], [0])[4, 0])
        self.assertFalse(sample(*args, valid=False)[4, 0])
        self.assertFalse(sample([shape], [[0., -.01, 0.]], [[0., -1., 0.]], [0])[4, 0])

    def test_contact_mask_is_authoritative_and_shared_with_overlay(self):
        st = SimpleNamespace(turned=np.eye(3)[None, None])
        skin = SimpleNamespace(normals_at=lambda _: np.tile([0., 1., 0.], (1, 4, 1)))
        shape = box(-.05, .05)
        view = observed.Projection([shape], None, 3, 4, capture=True)
        p = np.array([[[-.01, -.012, -.004], [.01, -.012, -.004], [.01, -.012, .004], [-.01, -.012, .004]]])
        d = shape.distance(p)
        with patch.object(observed, "_regions", return_value=np.array([0, 0, 0, 0])), patch.object(observed.motion_skin, "_every", return_value=skin):
            for limit, expected in [(.001, 0), (.005, 1)]:
                contact = observed.collect(st, "left-hand", slice(3, 4), [shape], np.eye(3)[None], p, d,
                                           np.zeros((1, 4), int), np.array([True]), band_limit=limit, projection=view)
                self.assertEqual(contact[0, 4], expected)
                self.assertEqual(int(np.isfinite(view.margin[0])), expected)
        np.testing.assert_allclose(view.points[3], p[0, :, ::2])
        self.assertAlmostEqual(view.margin[0], .004)

    def test_agent_can_see_a_passed_grip_with_an_outside_reference(self):
        status = job()
        coverage = dict(solid="base", frame=14, measuredFrames=8, insideFrames=0, leastMarginMetres=-.04)
        item = dict(passed=True, evidence="palmBelow", object="load", joint="left-hand",
                    startFrame=10, endFrame=18, palmProjection=coverage)
        status["result"]["keys"].update(task=dict(declaredPassed=True, checks=dict(touches=[item])))
        answer = motion_focus.show(status, "focus")
        self.assertTrue(answer["task"]["declaredPassed"])
        self.assertEqual(answer["palmProjection"][0]["leastMarginMetres"], -.04)
        self.assertNotIn("unmet", answer)
