"""Surface sequences, moving carriers, and independent review of object support."""
import unittest
from types import SimpleNamespace

import numpy as np

import motion_rules
import motion_solids
import motion_support_path as path
import motion_task


def box(name, x, y, w, h, z=0., d=None, **extra):
    d = w if d is None else d
    return dict(name=name, boxMin=[x-w/2., y, z-d/2.], boxMax=[x+w/2., y+h, z+d/2.], **extra)


def cylinder(name, x, y, radius, height, z=0., **extra):
    return dict(name=name, shape="cylinder", to=[x, y+height, z], radius=radius, **{"from": [x,y,z]}, **extra)


def shelf(*rows, dx=None, dh=None, yaw=0., others=None):
    n = 7
    a = np.radians(yaw)
    spin = np.broadcast_to([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]], (n, 3, 3))
    shift = np.zeros((n, 3))
    if dx is not None:
        shift[:, 0] = dx
    if dh is not None:
        shift[:, 1] = dh
    moving = dict(book=(spin, shift), **(others or {}))
    placed = motion_solids.Placed(rows, moving, {key:np.zeros(3) for key in moving})
    return SimpleNamespace(n=n, placed=placed, obstacles=rows, moving=moving, ground=0.)


def check(s, **more):
    row = dict(dict(object="book", surface="desk", startFrame=0, endFrame=s.n), **more)
    return path.Study(s).check(row)


BOOK = box("cover", 0, .90, .24, .04, object="book")
DESK = box("desk", 0, .60, .75, .30)


class Support(unittest.TestCase):
    def test_deck_and_intermediate_solid(self):
        s = shelf(BOOK, box("tray", 0, .83, .35, .07), box("desk", 0, .75, 1.1, .08))
        self.assertFalse(check(s)["passed"])
        report = check(s, via=["tray"])
        self.assertTrue(report["passed"])
        self.assertEqual([x["nearFrames"] for x in report["links"]], [7, 7])
        # A floating tray is insufficient.
        s = shelf(BOOK, box("tray", 0, .83, .35, .07), box("desk", 0, .70, 1.1, .08))
        report = check(s, via=["tray"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["links"][1]["why"], "above")

    def test_ground_and_half_open_boundary(self):
        s = shelf(BOOK, dh=[-.90]*5+[-.908, -.88])
        self.assertTrue(check(s, surface="ground", endFrame=5)["passed"])
        bad = check(s, surface="ground")
        self.assertEqual((bad["frame"], bad["why"]), (5, "below"))
        self.assertEqual((bad["links"][0]["peakFrame"], bad["links"][0]["peakGapMetres"]), (6, .02))

    def test_rotate_and_separate_rectangles_even_with_aabb_overlap(self):
        s = shelf(box("cover", 0, .9, .40, .04, d=.03, object="book"),
                  box("desk", .08, .8, .40, .10, z=.08, d=.03, turn=[0, 45, 0]), yaw=45.)
        self.assertEqual(check(s)["why"], "noOverlap")
        self.assertTrue(check(s, toleranceMetres=.03)["passed"] is False)
        self.assertTrue(check(shelf(BOOK, DESK, yaw=72))["passed"])

    def test_circular_faces_use_the_disc(self):
        for upper in (BOOK, cylinder("cover",0,.90,.12,.04,object="book")):
            for lower in (DESK, cylinder("desk",0,.60,.375,.30)):
                with self.subTest(upper=upper, lower=lower):
                    self.assertTrue(check(shelf(upper,lower))["passed"])
                    self.assertFalse(check(shelf(upper,lower,dx=.51))["passed"])
        s = shelf(cylinder("cover",0,.9,.12,.04,object="book"),box("desk",.20,.7,.2,.2,z=.20))
        self.assertEqual(check(s)["why"], "noOverlap")

    def test_moving_tray_needs_continuous_overlap(self):
        spin = np.broadcast_to(np.eye(3), (7,3,3))
        p = np.zeros((7,3))
        p[:,0] = np.arange(7)/8
        s = shelf(BOOK,dict(DESK,object="lift"),others=dict(lift=(spin,p)))
        self.assertEqual(check(s)["frame"], 4)
        s = shelf(BOOK,dict(DESK,object="lift"),dx=p[:,0],others=dict(lift=(spin,p)))
        self.assertTrue(check(s)["passed"])

    def test_ghost_missing_and_self_support_are_not_success(self):
        for x in (dict(DESK, ghost=True), dict(DESK,object="book"), dict(DESK,object="lift")):
            self.assertIsNone(check(shelf(BOOK,x))["passed"])
        self.assertIsNone(check(shelf(dict(BOOK,ghost=True),DESK))["passed"])

    def test_an_unsupported_face_needs_review(self):
        s = shelf(BOOK,dict(DESK,turn=[0, 0, 3]))
        self.assertIsNone(check(s, toleranceMetres=.03)["passed"])

    def test_declaration_and_external_window(self):
        row = dict(object="book", surface="desk", startFrame=1,endFrame=7)
        request = lambda obj: dict(taskChecks=dict(supports=[obj]))
        with motion_rules.by(17), self.assertRaisesRegex(ValueError,"18"):
            motion_task.validate(request(row),7)
        with motion_rules.by(18):
            for kw in (dict(via=["desk"]),dict(via=["a","a"]),dict(via=["ground"]),dict(toleranceMetres=True)):
                with self.assertRaises(ValueError):
                    motion_task.validate(request(dict(row,**kw)),7)
            result = {}
            s = shelf(BOOK, DESK)
            motion_task.independently(s,request(row),result,1,7)
            self.assertTrue(result["task"]["declaredPassed"])
            with self.assertRaisesRegex(ValueError,"window"):
                motion_task.independently(s,request(row),{},2,7)


class Containment(unittest.TestCase):
    def setUp(self):
        context = motion_rules.by(22)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def full(self, s, **kw):
        return check(s, containment="full", **kw)

    def test_partial_overlap_is_the_default_and_height_tolerance_cannot_expand_the_desk(self):
        s = shelf(BOOK, DESK, dx=[.4, .255, .256, .3, -.27, 0., -.4])
        original = check(s)
        self.assertTrue(original["passed"])
        self.assertNotIn("edgeFrame", original)
        with motion_rules.by(21):
            self.assertEqual(check(s), original)
        r = self.full(s, startFrame=1, endFrame=6, toleranceMetres=.03)
        self.assertFalse(r["passed"])
        self.assertEqual((r["why"], r["frame"]), ("overhang", 2))
        self.assertEqual((r["edgeFrame"], r["minEdgeMarginMetres"]), (3, -.045))
        self.assertEqual(r["links"][0]["nearFrames"], 2)
        self.assertTrue(self.full(s, startFrame=1, endFrame=2)["passed"])
        self.assertEqual(self.full(shelf(BOOK, DESK, dx=.55))["why"], "noOverlap")

    def test_moving_rotated_top_and_rotated_item(self):
        top = box("desk", 0, .6, .6, .3, d=.25, object="cart")
        spin = np.broadcast_to([[0,0,1],[0,1,0],[-1,0,0]], (7,3,3))
        pos = np.zeros((7,3))
        pos[:,0] = np.arange(7)/10
        cart = dict(cart=(spin,pos))
        s = shelf(BOOK, top, dx=pos[:,0], others=cart)
        self.assertAlmostEqual(self.full(s)["minEdgeMarginMetres"], .005)
        s = shelf(BOOK, top, dx=pos[:,0], others=cart, yaw=45)
        self.assertAlmostEqual(self.full(s)["minEdgeMarginMetres"], .125-.12*np.sqrt(2))
        s = shelf(BOOK, top, dx=pos[:,0]+.01, others=cart)
        self.assertEqual(self.full(s)["why"], "overhang")

    def test_round_bases_and_tops_include_the_farthest_corner(self):
        upper = cylinder("cap",0,.90,.12,.04,object="book")
        lower = cylinder("desk",0,.60,.2,.30)
        for a, b, expected in [(upper, DESK, .2-.12), (upper, lower, .025-.12),
                               (BOOK, lower, .2-np.hypot(.295,.12))]:
            with self.subTest(expected=expected):
                row = self.full(shelf(a,b,dx=.175))
                self.assertAlmostEqual(row["minEdgeMarginMetres"], expected)
                self.assertIs(row["passed"], bool(expected > 0))

    def test_all_low_parts_count_excluding_handles_and_ghosts(self):
        leg = box("leg", .39, .90, .04, .02, object="book")
        self.assertEqual(self.full(shelf(BOOK, leg, DESK))["minEdgeMarginMetres"], -.035)
        handle = box("handle", .39, .94, .04, .02, object="book")
        self.assertTrue(self.full(shelf(BOOK, handle, dict(leg,ghost=True), DESK))["passed"])
        other = dict(leg, turn=[0.,0.,1.])
        s = shelf(BOOK, other, DESK)
        self.assertTrue(check(s)["passed"])
        self.assertIsNone(self.full(s)["passed"])
        self.assertIsNone(self.full(shelf(BOOK,dict(DESK, ghost=True)))["passed"])

    def test_every_bounded_link_but_ground_has_no_edge(self):
        tray = box("tray", 0, .83, .45, .07)
        s = shelf(BOOK, tray, box("desk", 0, .75, .38, .08))
        row = self.full(s, via=["tray"])
        self.assertEqual(row["minEdgeMarginMetres"], -.035)
        self.assertTrue(row["links"][0]["passed"])
        self.assertFalse(row["links"][1]["passed"])
        row = self.full(shelf(BOOK, box("tray", 0, 0., .45, .90)), via=["tray"], surface="ground")
        self.assertTrue(row["passed"])
        self.assertNotIn("edgeFrame", row["links"][1])

    def test_tilt_is_unmeasured_and_declaration_is_versioned(self):
        row = dict(object="book", surface="desk", startFrame=1, endFrame=7, containment="full")
        request = dict(taskChecks=dict(supports=[row]))
        result = {}
        s = shelf(BOOK,dict(DESK,turn=[0,0,.2]))
        motion_task.independently(s,request,result,1,7)
        self.assertIsNone(result["task"]["declaredPassed"])
        link = result["task"]["checks"]["supports"][0]["links"][0]
        self.assertEqual((link["why"], link["unmeasuredFrames"]), ("tiltedOrCurved", 6))
        self.assertNotIn("edgeFrame", link)
        with motion_rules.by(21), self.assertRaisesRegex(ValueError,"22"):
            motion_task.validate(request,7)
        for change in (dict(containment=True), dict(containment="partial"), dict(surface="ground")):
            with self.assertRaisesRegex(ValueError,"containment"):
                motion_task.validate(dict(taskChecks=dict(supports=[dict(row,**change)])),7)


if __name__ == "__main__":
    unittest.main()
