"""Rules 60. A measured gap is advice only. Suppress opportunistic changes to supported seats."""
from types import SimpleNamespace as Row
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import motion_lap_fit as hands
import motion_rules as rules
import motion_seat_back as back
import motion_seat_fit as fit
import motion_seat_kinematics as kine


class Standalone(TestCase):
    def test_rule_gate_excludes_linked_layer(self):
        request = dict(layers=dict(seatFit="linkedHands"))
        with rules.by(59):
            self.assertFalse(fit._single(request))
        with rules.by(60):
            self.assertTrue(fit._single(request))
            self.assertTrue(fit._single(dict(layers={"seatFit": True})))
            self.assertFalse(fit._single(dict(layers=dict(request["layers"], lapFit="both"))))

    def test_near_on_reported_hold_only(self):
        a, b = np.full(30, .035), np.full(30, .026)
        b[6:8] = .051
        b[18] = .011
        a[18] = .09
        note = back._near(a, b, 97, "rest", 1.)
        self.assertEqual(note["frame"], 115)
        self.assertEqual((note["startFrame"], note["endFrame"]), (105, 127))
        self.assertEqual((note["gapMetres"], note["beforeGapMetres"]), (.011, .09))
        self.assertNotIn("why", note)
        self.assertIn("shallow", note["hint"])
        self.assertNotIn("edits", note)
        self.assertEqual(b[18], .011)

    def test_skip_contact_deep_short_distant_and_invalid_gaps(self):
        for sample in ([.005]+[.02]*9, [-.008]+[.011]*9, [.021]*5, [.055]*19, [np.inf]*10,
                       [np.nan]*10, [.049]*5+[.15]+[.006]*5):
            group = np.array(sample)
            self.assertFalse(back._near(group, group, 0, "rest", 1.))
        group = np.full(16, .039)
        self.assertFalse(back._near(group, group, 0, "rest", .75))
        self.assertTrue(back._near(group, group, 0, "rest", 1.))

    def test_no_moving_ghost_or_unlabelled_object_advice(self):
        items = [Row(kind="back", name="wall", carrier="sliding", ghost=False),
                 Row(kind="back", name="hint", ghost=True),
                 Row(kind="seat", name="flat", ghost=False)]
        stage = Row(n=150, size=1., placed=items, root=np.zeros((150, 3)), turn=lambda _: np.eye(3)[None])
        seat = Row(still=122, fixed=95)
        with patch.object(hands, "_back", side_effect=AssertionError):
            self.assertEqual(back.describe(stage, stage, seat), {})
        items.extend(Row(kind="back", name=k, carrier=None, ghost=False, middle=np.array([0., .8, -.2]))
                     for k in ("far", "near"))
        with patch.object(hands, "_back", side_effect=(np.full(28, .04), np.full(28, .009))) as measure:
            brief = back.describe(stage, stage, seat)["backNear"]
        self.assertEqual((brief["solid"], brief["startFrame"], brief["endFrame"]), ("near", 122, 150))
        self.assertEqual(measure.call_count, 2)
        items[-1].middle = np.array([0., .8, .2])
        items[-2].middle = np.array([.15, .8, 0.])
        with patch.object(hands, "_back", return_value=np.full(28, .012)):
            self.assertFalse(back.describe(stage, stage, seat))

    def test_dont_encourage_a_recline_while_moving_away(self):
        group = np.linspace(.021, .071, 30)
        self.assertFalse(back._near(group, group, 100, "rest", 1.))

    def test_veto_evidence_is_labelled_for_trial_and_separate_from_seat(self):
        a = np.full(40, .03)
        b = a.copy()
        c, d = a[1:].copy(), b[1:].copy()
        c[15] = .003
        obj = Row(kind="back", ghost=False, name="cushion", carrier=None)
        stage = Row(n=40, placed=[obj], args={})
        with patch.object(hands, "_back", side_effect=(a,b,c,d)), patch.object(kine, "midframes", return_value=Row(n=39)):
            report = back.protect(stage, stage)
        self.assertEqual(report, dict(why="back", frame=15, betweenFrames=True,
                                      backSolid="cushion", beforeGapMetres=.003, trialGapMetres=.03))
        self.assertNotIn("solid", report)
        self.assertNotIn("backNear", report)
        self.assertIn("backrest", fit.FIX["back"])
