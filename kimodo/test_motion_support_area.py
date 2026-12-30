"""A centre can lie between two separate tops, or outside both finite contacts."""
from copy import deepcopy
import json
import unittest

from jsonschema import validate
import numpy as np

import motion_focus as focus
import motion_rules
from motion_support_path import Study
from motion_task import validate as validate_task, report, SCHEMA
from test_motion_support_path import BOOK, shelf, box, cylinder, check


A = box("desk", -.14, .8, .10, .10, .06, .16)
B = box("support", .14, .8, .10, .10, .06, .16)
ROW = dict(object="book", surface="desk", togetherWith=["support"], containment="center", startFrame=0, endFrame=7)


def shared(s, **options):
    return Study(s).check(dict(ROW, **options))


class Area(unittest.TestCase):
    def test_declared_and_independent(self):
        s = shelf(BOOK, A, B)
        for k in ("desk", "support"):
            self.assertTrue(check(s, surface=k)["passed"])
            self.assertFalse(check(s, surface=k, containment="center")["passed"])
            self.assertFalse(check(s, surface=k, containment="full")["passed"])
        request = dict(taskChecks=dict(supports=[ROW]))
        first = deepcopy(request)
        validate(request["taskChecks"], SCHEMA)
        validate_task(request, 7)
        data = report(s, {}, request["taskChecks"], {})
        self.assertEqual(first, request)
        self.assertTrue(data["declaredPassed"])
        row = data["checks"]["supports"][0]
        self.assertEqual([x["nearFrames"] for x in row["links"]], [7, 7])
        area = row["sharedProjection"]
        self.assertEqual((area["measuredFrames"], area["insideFrames"], area["minMarginMetres"]), (7,7,.02))
        self.assertEqual(list(focus.support_risks(data, {})), [])
        self.assertEqual(list(focus.shared_areas(data, {}))[0]["surfaces"], ["desk","support"])
        json.dumps(data, allow_nan=False)

    def test_rotated_shared_frame(self):
        t = np.linspace(.25, 2.5, 7)
        spin = np.eye(3)[None].repeat(7, axis=0)
        spin[:, 0, 0] = spin[:, 2, 2] = np.cos(t)
        spin[:, 0, 2], spin[:, 2, 0] = np.sin(t), -np.sin(t)
        delta = np.stack((t,t*0,t*.3), axis=1)
        s = shelf(BOOK, dict(A,object="l"), dict(B,object="r"),
                  others=dict(l=(spin, delta),r=(spin,delta)))
        s.moving["book"] = (spin,delta)
        import motion_solids
        s.placed = motion_solids.Placed(s.obstacles, s.moving, {x:np.zeros(3) for x in s.moving})
        area = shared(s)["sharedProjection"]
        self.assertEqual((area["insideFrames"],area["minMarginMetres"]), (7,.02))

    def test_intersect_with_foot_before_hull(self):
        # The slab outlines would enclose (0,0). Inside the foot, the far
        # positive X slab reaches the centre line too far to the back.
        l = box("desk", -.555,.8, .93,.1, .06,.02)
        r = box("support", .105,.8, .03,.1, -.02,.02)
        a = shared(shelf(BOOK,l,r))
        self.assertTrue(all(entry["passed"] for entry in a["links"]))
        self.assertEqual((a["passed"],a["why"],a["frame"]), (False,"centerOutside",0))
        p = a["sharedProjection"]
        self.assertLess(p["minMarginMetres"],-.0005)
        self.assertAlmostEqual(np.linalg.norm(p["toRimXZMetres"]),-p["minMarginMetres"],6)
        b = shared(shelf(BOOK,l,r),surface="support",togetherWith=["desk"])
        self.assertEqual(b["sharedProjection"]["minMarginMetres"],p["minMarginMetres"])

    def test_unknown_coplanarity_and_actual_failure(self):
        spin = np.broadcast_to(np.eye(3), (7,3,3))
        delta = np.zeros((7,3))
        delta[3:,1] = -.001
        def stage():
            return shelf(BOOK,A,dict(B,object="lift"),others={"lift":(spin,delta.copy())})
        r = shared(stage())
        self.assertIsNone(r["passed"])
        self.assertEqual((r["frame"], r["sharedProjection"]["insideFrames"]), (3,3))
        self.assertTrue(shared(stage(), endFrame=3)["passed"])
        delta[5:,1] = -.008
        bad = shared(stage())
        self.assertEqual((bad["passed"], bad["frame"], bad["why"]), (False,5,"above"))
        delta[1:2,2] = .025
        delta[1:2,1] = 0.
        # The successful links cannot erase a later separation.
        self.assertFalse(shared(stage())["passed"])

    def test_one_sided_bridge(self):
        for sign in (1,-1):
            s = shelf(BOOK, box("desk",sign*.075,.8,.04,.1),box("support",sign*.04,.8,.02,.1),
                      dx=[sign*.056]*3+[0.]*4)
            p = shared(s)
            self.assertEqual((p["passed"],p["frame"],p["sharedProjection"]["insideFrames"]), (False,3,3))
            self.assertEqual(p["sharedProjection"]["toRimXZMetres"], [sign*.03,0.])
            self.assertEqual(p["sharedProjection"]["minMarginMetres"],-.03)

    def test_each_contact_required(self):
        hidden = shared(shelf(BOOK,A,dict(B,ghost=True)))
        self.assertIsNone(hidden["passed"])
        self.assertIsNone(shared(shelf(BOOK,A,B), togetherWith=["cover"])["passed"])
        self.assertIsNone(shared(shelf(BOOK,A,dict(B,turn=[8.,0.,0.])))["passed"])
        self.assertIsNone(shared(shelf(BOOK,A,cylinder("support",.095,.8,.025,.1)))["passed"])
        c = box("far",.20,.8,.02,.1)
        a = shared(shelf(BOOK,A,B,c),togetherWith=["support","far"])
        self.assertFalse(a["passed"])
        self.assertEqual(a["why"],"noOverlap")

    def test_default_observation_and_old_version(self):
        s = shelf(BOOK,A,B)
        goals = dict(supports=[dict(object="book",surface=k,startFrame=0,endFrame=5) for k in ("desk","support")])
        thing = dict(name="book",held=[dict(startFrame=5,endFrame=7)])
        with motion_rules.by(50):
            old = report(s,{},goals,{})
            self.assertNotIn("sharedSupport",old)
            self.assertEqual(Study(s).rests(thing,(0,7)),[])
            with self.assertRaisesRegex(ValueError,"51"):
                validate_task(dict(taskChecks=dict(supports=[ROW])),7)
        now = report(s,{},goals,{})
        self.assertEqual(now["checks"],old["checks"])
        self.assertEqual((now["checked"],now["sharedSupport"][0]["insideFrames"]),(2,5))
        raw = Study(s).rests(thing,(0,7))
        self.assertEqual(raw[0]["insideFrames"],3)
        inter = dict(propSupport=dict(objects=[dict(restProjections=raw)]))
        self.assertEqual(list(focus.support_risks(now,inter)),[])
        self.assertEqual(len(list(focus.shared_areas(now,inter))),1)
        goals["supports"].append(dict(goals["supports"][0],containment="center"))
        must = report(s,{},goals,{})
        self.assertFalse(must["declaredPassed"])
        self.assertEqual(len(list(focus.support_risks(must,inter))),1)

    def test_reject_ambiguous_or_unbounded(self):
        for more in [dict(containment="full"),dict(via=["part"]),dict(surface="ground")]+[
                dict(togetherWith=v) for v in ([],{},None,[None],[0],["desk"],["ground"],["q","q"],["x"*41],
                                                ["x","y","z","w"])]:
            with self.subTest(more=more), self.assertRaises(ValueError):
                validate_task(dict(taskChecks=dict(supports=[dict(ROW,**more)])),7)
