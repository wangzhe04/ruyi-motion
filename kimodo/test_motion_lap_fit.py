"""No change without an explicit request. Exercise the private proposal, audit and public replay paths."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from jsonschema import ValidationError, validate
import numpy as np

import motion_geometry_cache as memo
import motion_keys as keys
import motion_lap_fit as lap
import motion_lap_geometry as geometry
import motion_lap_path as path
import motion_lap_pose as pose
import motion_rules as rules
import plugin
from test_motion_seat_fit import sit
from test_motion_keys import KeyTests, older_legs


class Admission(TestCase):
    def test_side_and_version(self):
        schema = plugin.TOOLS["motion_keyframe"]["inputSchema"]
        for side in (False, "left", "right", "both"):
            q = dict(sit(), layers=dict(lapFit=side))
            validate(q, schema)
            keys.validate(q)
            self.assertEqual(keys.prepared(q)["layers"], dict(alive=.6, lapFit=side))
            with rules.by(53), self.assertRaisesRegex(ValueError, "54"):
                keys.validate(q)
        for wrong in (True, 0, 1, "Left", [], None, "auto", {}):
            q = dict(sit(), layers=dict(lapFit=wrong))
            with self.assertRaises(ValidationError):
                validate(q, schema)
            with self.assertRaises(ValueError):
                keys.validate(q)

    def test_mirror_preserves_scope_and_original(self):
        import motion_fit
        for side, flipped in (("left", "right"), ("right", "left"), ("both", "both"), (False, False)):
            q = dict(sit(), layers=dict(lapFit=side, alive=.6))
            m = motion_fit.mirror(q)
            self.assertEqual(m["layers"], dict(lapFit=flipped, alive=.6))
            self.assertEqual(q["layers"]["lapFit"], side)
            self.assertEqual(motion_fit.mirror(m)["layers"], q["layers"])

    def test_explicit_link_only_and_no_forged_traces(self):
        q = dict(sit(), layers=dict(lapFit="both"))
        with self.assertRaises(ValueError):
            keys.validate(dict(q, draft=True))
        linked = dict(q, layers=dict(q["layers"], seatFit="linkedHands"))
        with rules.by(57), self.assertRaises(ValueError):
            keys.validate(linked)
        keys.validate(linked)
        with self.assertRaises(ValueError):
            keys.validate(dict(q, layers=dict(q["layers"], seatFit=True)))
        for field in ("lapFitReport", "seatFitReport", "_panelReach", "eased", "pelvisShift"):
            with self.assertRaisesRegex(ValueError, "internal"):
                keys.validate(dict(q, **{field: []}))

    def test_wrist_is_local_and_never_replaced(self):
        q = dict(poses=[dict(frame=i, leftHand=dict(palm="down", position=[0., 0., 0.]),
                             rightHand=dict(wristDegrees=18)) for i in (0, 17, 40)])
        fixed = deepcopy(q)
        revised = pose.bend(q, {"left": {17: -12}})
        self.assertEqual(q, fixed)
        fixed["poses"][1]["leftHand"]["wristDegrees"] = -12
        self.assertEqual(revised, fixed)
        with self.assertRaises(ValueError):
            pose.bend(q, {"right": {17: -10}})

    def test_relative_places_and_contact_veto_the_selected_hand(self):
        seat = SimpleNamespace(still=20, fixed=20)
        fields = (("places",dict(joint="left-hand",frame=28),"places"),
                  ("relative",dict(joint="left-elbow",endFrame=38),"relative"),
                  ("bodyTouches",dict(joint="left-hand",part="right-leg"),"bodyTouch"),
                  ("touches",dict(joint="left-hand"),"contact"))
        with patch.object(pose.seat_geometry, "measure", return_value=(seat,None)), patch.object(pose.review,"check_seat",return_value=(seat,None)):
            for name, row, expected in fields:
                stage = SimpleNamespace(n=68,args=dict(taskChecks={name:[row]}),poses=[],placed=[])
                self.assertEqual(pose.inspect(stage,["left"],38)[1],expected)

    def test_numeric_and_no_budget_both_restore_the_original(self):
        q = dict(sit(), layers=dict(lapFit="left"))
        result = (np.zeros(12), np.ones(12))
        for n in (62, 361):
            with patch.object(lap, "_proposal", side_effect=ValueError("no solution")) as proposed:
                a, p, r = lap.select(q,q,None,n,{},None,result,lambda *a:None)
                self.assertIs(a,q)
                self.assertIs(r,result)
                self.assertFalse(p["lapFitReport"]["kept"])
                self.assertEqual(proposed.call_count, int(n == 62))


class Path(TestCase):
    def test_triangle_sign_and_outside(self):
        tri = np.array([[[0.,0.,0.],[.3,0.,0.],[0.,0.,.3]]])
        points = np.array([[.1,.007,.1],[.1,-.03,.1],[.1,.03,.3]])
        values = geometry.vertical(points,tri)
        np.testing.assert_allclose(values[:2],[-.007,.03])
        self.assertTrue(np.isneginf(values[2]))

    def test_bounds_apply_only_between_anchors(self):
        t = np.arange(20,40)
        heights = np.zeros((20,2))-2.
        heights[7:12] = -6.1
        shift = path.curve(1.,t,24,[27,39],t>=26,t>=34,heights)
        np.testing.assert_array_equal(shift[:4],0.)
        self.assertEqual(shift[7],0.)
        self.assertEqual(shift[-1],0.)
        self.assertTrue(np.all(shift[8:12] <= -1.999))
        self.assertLessEqual(np.abs(shift).max(),7.)
        heights[10] = -20.
        with self.assertRaises(ValueError):
            path.curve(1.,t,24,[27,39],t>=26,t>=34,heights)

    def test_minimum_zero_and_infeasible(self):
        np.testing.assert_array_equal(path.minimal(np.array([[-2.,2.],[0.,0.]])),[0.,0.])
        for bounds in ([[1.,0.]],[[0.,np.nan]]):
            with self.assertRaises(ValueError):
                path.minimal(np.array(bounds))


class Published(KeyTests):
    @older_legs()
    def test_unsuitable_seat_rolls_back_and_replay_checks_the_report_and_fingers(self):
        q = keys.prepared(dict(sit(), layers=dict(lapFit="left")))
        with memo.job():
            report, data, _ = self.author(**q)
            self.assertFalse(report["keys"]["lapFit"]["kept"])
            keys.verify(data,q,report,new=True)
            wrong = deepcopy(report)
            wrong["keys"]["lapFit"]["kept"] = True
            with self.assertRaisesRegex(ValueError,"Lap fit"):
                keys.verify(data,q,wrong,new=True)
            for key, index in (("root_positions",(27,1)),("local_rot_mats",(38,16,1,1))):
                bad = dict(data)
                bad[key] = data[key].copy()
                bad[key][index] += .01
                with self.assertRaisesRegex(ValueError,"Lap fit"):
                    keys.verify(bad,q,report,new=True)
        for old in (False, True):
            plain = deepcopy(q)
            if old:
                del plain["layers"]["lapFit"]
            else:
                plain["layers"]["lapFit"] = False
            with rules.by(53 if old else rules.NOW):
                receipt, original, _ = self.author(**plain)
            self.assertNotIn("lapFit",receipt["keys"])
            # Since rules 64 the seat carries the skin, so an older take sits a little differently anyway.
            for k in () if old else ("root_positions","local_rot_mats","foot_contacts"):
                np.testing.assert_array_equal(data[k],original[k])
            keys.verify(original,plain,receipt,new=not old)
