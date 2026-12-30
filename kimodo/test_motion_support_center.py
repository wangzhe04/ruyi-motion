"""Bottom overlap, central projection and full containment answer different questions."""
from copy import deepcopy
import json
import unittest

from jsonschema import validate
import numpy as np

import motion_focus
import motion_rules
import motion_task
from motion_support_path import Study
from test_motion_support_path import BOOK, DESK, shelf, box, cylinder, check


def centered(stage, **kw):
    return check(stage, containment="center", **kw)


class Center(unittest.TestCase):
    def test_ledge_overlap_and_center_are_distinct(self):
        shelf_top = box("desk", .626, 1.35, .5, .05)
        item = box("body", .264, 1.4, .26, .08, object="book")
        s = shelf(item, shelf_top, dx=[0., 0., 0., .112, .136, .136, .136])
        a = check(s)
        self.assertTrue(a["passed"])
        p = a["links"][0]["centerProjection"]
        self.assertEqual((p["frame"], p["insideFrames"], p["minMarginMetres"]), (0, 4, -.112))
        self.assertEqual(p["toRimXZMetres"], [.112, 0.])
        b = centered(s)
        self.assertEqual((b["passed"], b["why"], b["frame"]), (False, "centerOutside", 0))
        self.assertTrue(centered(s, startFrame=3)["passed"])
        self.assertFalse(check(s, startFrame=4, containment="full")["passed"])
        self.assertEqual(list(motion_focus.support_risks({"checks": {"supports": [a, b]}}, {}))[0]["minMarginMetres"], -.112)
        self.assertEqual(len(list(motion_focus.support_risks({"checks": {"supports": [a, b]}}, {}))), 1)
        with motion_rules.by(48):
            self.assertNotIn("centerProjection", check(s)["links"][0])
        json.dumps([a, b], allow_nan=False)
        obj = dict(name="book", held=[dict(joint="left-hand", startFrame=3, endFrame=6)])
        first, = Study(s).rests(obj, (0, 7))
        self.assertEqual((first["item"], first["surface"], first["minMarginMetres"]), ("book", "desk", -.112))
        self.assertFalse(Study(s).rests(obj, (1, 7)))
        alt = dict(shelf_top, name="other")
        both = shelf(item, shelf_top, alt)
        with motion_rules.by(50):
            self.assertFalse(Study(both).rests(obj, (0, 7)))
        # Duplicate geometry cannot increase the contact hull.
        shared, = Study(both).rests(obj, (0, 7))
        self.assertEqual(shared["surfaces"], ["desk", "other"])
        self.assertEqual((shared["insideFrames"], shared["minMarginMetres"]), (0, -.112))

    def test_corner_distance_and_rotation_world_correction(self):
        support = box("desk", 0., .8, .4, .1)
        item = box("foot", .23, .9, .25, .04, z=.24, object="book")
        for angle in (0, 71, -130, 180):
            s = shelf(item, dict(support, turn=[0, angle, 0]), yaw=angle)
            p = check(s)["links"][0]["centerProjection"]
            self.assertAlmostEqual(p["minMarginMetres"], -.05, places=6)
            world = s.moving["book"][0][0] @ np.array([-.03, 0., -.04])
            np.testing.assert_allclose(p["toRimXZMetres"], world[[0, 2]], atol=1.e-6)
            self.assertIs(centered(s)["passed"], False)

    def test_circle_and_moving_surface(self):
        disc = cylinder("desk", 0., .87, .2, .03)
        item = cylinder("body", .23, .9, .12, .09, object="book")
        top = np.tile(np.eye(3), (7, 1, 1))
        pos = np.zeros((7, 3))
        pos[3:, 0] += .05
        s = shelf(item, dict(disc, object="moving"), others={"moving": (top, pos)})
        bad = centered(s)
        self.assertEqual(bad["links"][0]["centerProjection"]["toRimXZMetres"], [-.03, 0.])
        ok = centered(s, startFrame=3)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["links"][0]["centerProjection"]["minMarginMetres"], .02)
        self.assertFalse(check(s, startFrame=3, containment="full")["passed"])

    def test_unknown_shapes_do_not_hide_definite_misses(self):
        extra = dict(BOOK, name="hinge")
        s = shelf(BOOK, extra, DESK)
        self.assertTrue(check(s)["passed"])
        self.assertIsNone(centered(s)["passed"])
        self.assertEqual(centered(s)["why"], "compoundCenter")
        self.assertIsNone(centered(shelf(BOOK, dict(DESK, turn=[5., 0., 0.])))["passed"])
        gone = shelf(BOOK, extra, DESK, dh=[0.]*6+[.04])
        b = centered(gone)
        self.assertEqual((b["passed"], b["why"], b["frame"]), (False, "above", 6))
        self.assertIsNone(centered(shelf(BOOK, dict(DESK, ghost=True)))["passed"])

    def test_intermediate_link_and_old_request(self):
        s = shelf(BOOK, box("tray", .13, .82, .3, .08), box("desk", .13, .6, .38, .22))
        self.assertTrue(check(s, via=["tray"])["passed"])
        self.assertTrue(centered(s, via=["tray"])["passed"])
        goal = dict(object="book", containment="center", surface="desk", via=["tray"], startFrame=0, endFrame=7)
        request = dict(taskChecks=dict(supports=[goal]))
        snapshot = deepcopy(request)
        validate(request["taskChecks"], motion_task.SCHEMA)
        motion_task.validate(request, 7)
        result = motion_task.report(s, {}, request["taskChecks"], {})
        self.assertTrue(result["declaredPassed"])
        self.assertEqual(request, snapshot)
        with motion_rules.by(48), self.assertRaisesRegex(ValueError, "49"):
            motion_task.validate(request, 7)
