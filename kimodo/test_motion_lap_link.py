from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import motion_lap_link as link
import motion_geometry_cache as memo
import motion_keys as keys
import motion_rules as rules
import motion_seat_back as back
from test_motion_keys import KeyTests
from test_motion_seat_fit import sit


class LocalDraft(TestCase):
    def test_palm_needs_three_points_and_a_clear_finger(self):
        def measured(p):
            return link._offset(np.array(p), True, np.array([0, 1, 2]), np.ones(3) / 3, -1.0, -18, 8.0)

        self.assertIsNone(measured([-12.0, -2.0, -2.0, 0.0]))
        self.assertIsNone(measured([-1.0, -2.0, -2.0, 3.0]))
        self.assertIsNone(measured([-4.0, -3.0, -np.inf, -1.0]))
        self.assertIsNone(measured([-16.0, -15.0, -15.0, -14.0]))
        _, adjustment = measured([-8.0, -7.0, -7.0, -7.0])
        self.assertGreater(adjustment, -8.0)
        self.assertLess(adjustment, -3.9)

    def test_prelanding_reaches_clean_contact_without_forcing_a_palm(self):
        x = np.array([-1.0, -5.0, -10.0, 0.0])
        values = np.arange(3)
        self.assertIsNone(link._offset(x, True, values, np.ones(3), -1.0, 0, 8.0))
        self.assertAlmostEqual(link._offset(x, False, values, np.ones(3), -1.0, 0, 8.0)[1], 2.15)

    def test_authority_cannot_be_inferred(self):
        for allowed, sides in ((1, ["left"]), ("linkedHands", ["right"]), (None, ["left"]), (True, []), (True, ["auto"])):
            with patch.object(link.lap, "inspect") as inspected:
                self.assertEqual(link.propose(None, sides, 0, None, authorized=allowed)[1]["why"], "scope")
                inspected.assert_not_called()

    def test_locked_and_other_controls(self):
        for why in ("relative", "handControl", "contact", "bodyTouch", "initialSeat"):
            with patch.object(link.lap, "inspect", return_value=(None, why)):
                self.assertEqual(link.propose(None, ["left"], 0, None, authorized=True)[1]["why"], why)

    def test_copy_keeps_other_arm_and_any_existing_tasks(self):
        q = dict(
            poses=[
                dict(
                    frame=80,
                    leftHand=dict(position=[0.1, 0.6, 0.2], palm="down"),
                    rightHand=dict(position=[-0.1, 0.6, 0.2], wristDegrees=18),
                )
            ],
            taskChecks=dict(seats=[dict(startFrame=50, endFrame=80, solid="seat")]),
        )
        original = deepcopy(q)
        s = SimpleNamespace(args=q, size=1.0)
        plan = {"left": dict(keys=[80], landing=76)}
        with (
            patch.object(link.lap, "inspect", return_value=((None, plan), None)),
            patch.object(link.lap.Sweep, "from_trial", return_value=None),
            patch.object(link, "move", return_value=-5.3),
        ):
            draft, changes = link.propose(s, ["left"], 76, lambda req: None, authorized=True)
        self.assertEqual(q, original)
        self.assertEqual(len(changes["positions"]), 1)
        self.assertAlmostEqual(draft["poses"][0]["leftHand"]["position"][1], 0.5947)
        self.assertEqual(draft["poses"][0]["rightHand"], q["poses"][0]["rightHand"])
        self.assertEqual(draft["taskChecks"], q["taskChecks"])

    def test_feasible_angle_never_proposes_a_move(self):
        sweep = SimpleNamespace(choose=lambda final: (-8, [(12.0, -8)]))
        self.assertEqual(link.move(sweep, 1.0, True), 0.0)


class Backrest(TestCase):
    def test_transit_is_not_a_clean_hold_and_tail_is_protected(self):
        old, new = np.full(90, 0.04), np.full(90, 0.04)
        old[20:23] = 0.002
        old[23:38] = -0.014
        new[24:39] = 0.002
        t = np.arange(90)
        self.assertEqual(back.compare(old, new, t, 90), {})
        self.assertEqual(back.compare(old, new, t, 90, [(21, 23)])["frame"], 21)
        self.assertEqual(back.compare(old, new, t, 50)["frame"], 20)
        new[24:39] = 0.04
        self.assertEqual(back.compare(old, new, t, 90)["frame"], 20)

    def test_keep_intermediate_clean_holds_not_only_the_tail(self):
        old, new = np.zeros(75), np.zeros(75)
        new[6] = 0.008
        issue = back.compare(old, new, np.arange(75) + 0.5, 76)
        self.assertTrue(issue["betweenFrames"])
        self.assertEqual(issue["frame"], 6)
        new[6] = -0.0008
        self.assertEqual(back.compare(old, new, np.arange(75), 75)["why"], "back")
        new[6] = np.nan
        self.assertEqual(back.compare(old, new, np.arange(75), 75)["why"], "back")

    def test_named_earlier_interval_protected(self):
        obj = SimpleNamespace(kind="back", ghost=False, name="cushion", carrier=None)
        args = dict(surfaceChecks=[dict(surface="cushion", startFrame=7, endFrame=8)])
        stage = SimpleNamespace(placed=[obj], n=90, args=args)
        a, b = np.ones(90) * 0.03, np.ones(90) * 0.03
        a[7], a[8], b[8] = 0.004, -0.009, 0.002
        with patch.object(link.hands, "_back", side_effect=(a, b)):
            self.assertEqual(back.check(stage, stage)["frame"], 7)


class Combined(TestCase):
    @staticmethod
    def pair(**extra):
        q = dict(layers=dict(lapFit="left", seatFit="linkedHands"), frames=60)
        original = (q, q, (np.zeros(3), np.zeros(3)))
        report = dict(dict(kept=True, attempts=2), **extra)
        seated = (q, dict(q, seatFitReport=report), (np.ones(3), np.ones(3)))
        return original, seated

    def test_denied_seat_never_allows_joint_correction(self):
        old, seat = self.pair(kept=False, why="reach")
        with patch.object(link, "_proposal", side_effect=AssertionError):
            _, p, r = link.select(old, seat, None, lambda *a: None)
        self.assertIs(r, seat[2])
        self.assertFalse(p["lapFitReport"]["seatKept"])
        self.assertEqual(p["lapFitReport"]["seatWhy"], "reach")

    def test_rejecting_an_unsafe_seat_returns_original_tracks(self):
        old, seat = self.pair()
        with patch.object(link, "_check", return_value=dict(why="back", frame=23)):
            q, p, r = link.select(old, seat, None, lambda *a: None)
        self.assertIs(q, old[0])
        self.assertIs(r, old[2])
        for k in ("seatFitReport", "lapFitReport"):
            self.assertFalse(p[k]["kept"])
            self.assertEqual(p[k]["frame"], 23)
        self.assertFalse(p["lapFitReport"]["seatKept"])

    def test_saved_seat_survives_declined_hand_and_numeric_error(self):
        old, seat = self.pair()
        with (
            patch.object(link, "_check", return_value={}),
            patch.object(link, "_proposal", side_effect=[(None, dict(why="handControl")), ValueError("numeric")]),
        ):
            for why in ("handControl", "numeric"):
                q, p, r = link.select(old, seat, None, lambda *a: None)
                self.assertIs(r, seat[2])
                self.assertTrue(p["lapFitReport"]["seatKept"])
                self.assertEqual(p["lapFitReport"]["why"], why)
                self.assertTrue(p["seatFitReport"]["kept"])

    def test_original_to_final_is_checked_after_successful_local_gate(self):
        old, seat = self.pair()
        offer = (("trial", {}), dict(linkedEdits=[], attempts=4))
        with (
            patch.object(link, "_check", return_value={}),
            patch.object(link, "_proposal", return_value=offer),
            patch.object(link, "_trial", return_value=seat),
            patch.object(link.hands, "_audit", return_value={}),
            patch.object(link.seating, "_audit", return_value=dict(why="reach", frame=31)) as audit,
        ):
            _, p, r = link.select(old, seat, None, lambda *a: None)
        self.assertIs(audit.call_args.args[0], old[0])
        self.assertIs(r, seat[2])
        self.assertTrue(p["lapFitReport"]["seatKept"])
        self.assertEqual(p["lapFitReport"]["frame"], 31)

    def test_private_residuals_are_composed_without_changing_the_prior_plan(self):
        q = dict(poses=[dict(frame=0), dict(frame=19)], characterScale=0.8)
        raw = dict(
            _panelReach={"left": np.ones((20, 3)), "right": -np.ones((20, 3))},
            pelvisShift=np.arange(60).reshape(20, 3),
            gait=[dict(frame=0)],
        )
        with (
            patch.object(keys, "walked", return_value=({}, None, {})),
            patch.object(keys, "_solved", side_effect=lambda a, b, *xs, **kw: (a, b, ())),
            patch.object(link.seating, "_finish", side_effect=lambda a, b, c, d, e: (b, d)),
        ):
            _, p, _ = link._trial(q, raw, None, {"left": np.full((20, 3), 4.0)})
        np.testing.assert_array_equal(p["pelvisShift"], raw["pelvisShift"])
        np.testing.assert_array_equal(p["_panelReach"]["right"], -1.0)
        np.testing.assert_array_equal(p["_panelReach"]["left"], 1.005)
        np.testing.assert_array_equal(raw["_panelReach"]["left"], 1.0)
        self.assertEqual(p["gait"], raw["gait"])


class Published(KeyTests):
    def test_combination_requires_explicit_permission_and_checks_both_reports(self):
        q = keys.prepared(dict(sit(), layers=dict(seatFit="linkedHands", lapFit="both")))
        for side in ("left", "right", "both"):
            keys.validate(dict(q, layers=dict(q["layers"], lapFit=side)))
        with rules.by(55), self.assertRaises(ValueError):
            keys.validate(q)
        with self.assertRaises(ValueError):
            keys.validate(dict(q, layers=dict(q["layers"], seatFit=True)))
        with memo.job():
            report, data, _ = self.author(**q)
            keys.verify(data, q, report, new=True)
            self.assertEqual(report["keys"]["lapFit"]["seatKept"], report["keys"]["seatFit"]["kept"])
            for field, flag in (("seatFit", "kept"), ("lapFit", "seatKept")):
                forged = deepcopy(report)
                forged["keys"][field][flag] = not forged["keys"][field][flag]
                with self.assertRaisesRegex(ValueError, "fit"):
                    keys.verify(data, q, forged, new=True)
