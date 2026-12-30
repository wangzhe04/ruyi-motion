"""The final file, the repair experiments and untested advice have distinct evidence."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import motion_fixes as fixes
import motion_focus as focus
import motion_interaction as judge
import motion_keys as keys
import motion_rules
import motion_ways as ways
from test_motion_fixes import box
from test_motion_focus import job
from test_motion_keys import KeyTests
from test_motion_ways import reach


def hand(side="right"):
    return judge.find(
        "clipping",
        "error",
        (0, 12),
        1,
        "Hand in box.",
        "Move the hand.",
        value=0.06,
        part=side + "-hand",
        expected=[0, 0],
        edit=(0, side + "Hand", "position", np.array([-0.35, 1.2, 0.37])),
    )


def trial(rows):
    return dict(passed=False, interaction=dict(counts=dict(error=len(rows)), worst=[judge.public(r) for r in rows]))


def advice():
    return dict(
        part="left-hand",
        startFrame=0,
        endFrame=12,
        way="turn",
        why="Turn the body.",
        tried=False,
        write=[dict(frame=4, pelvis=dict(yawDegrees=12))],
    )


class Checks(unittest.TestCase):
    def test_partial_sweep_is_neither_a_rejection_nor_an_approved_edit(self):
        rows = [hand()]
        report = trial(rows)
        old = deepcopy(report)
        with patch.object(fixes, "measure", side_effect=[(report, rows), fixes._TrialExpired()]) as run:
            fixes.check(box(0.48), report, rows, None, 12, None, 5.0)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(report, old)
        states = fixes.outcomes(report["interaction"], rows)
        self.assertEqual(states[0]["trialState"], "unverified")
        self.assertIs(states[0]["tried"], False)
        self.assertNotIn("trialState", report["interaction"]["worst"][0])
        with motion_rules.by(56), patch.object(fixes, "measure", side_effect=[(report, rows), fixes._TrialExpired()]):
            fixes.check(box(0.48), report, rows, None, 12, None, 5.0)
            self.assertEqual(report["interaction"]["worst"][0]["fix"], fixes.FAILED)
            self.assertIsNone(fixes.verify(box(0.48), report["interaction"], rows))

    def test_one_try_per_subject_before_revisiting_an_unresolved_hand(self):
        rows = [hand(), hand("left")]
        req = box(0.48)
        pose = req["poses"][0]
        pose["leftHand"] = deepcopy(pose["rightHand"])
        report = trial(rows)

        def attempt(proposal):
            recorded.append([k for k in ("leftHand", "rightHand") if pose[k] != proposal["poses"][0][k]])
            return report, rows

        recorded = []
        fixes._rounds(req, report, rows, attempt, float("inf"))
        self.assertEqual(recorded, [["rightHand"], ["leftHand"]] * 4)
        states = fixes.outcomes(report["interaction"], rows)
        self.assertEqual([s["trialState"] for s in states], ["insufficient"] * 2)
        self.assertEqual([s["worstIndex"] for s in states], [0, 1])
        self.assertEqual([s["part"] for s in states], ["right-hand", "left-hand"])

    def test_unavailable_edits_do_not_prove_a_negative(self):
        rows = [hand()]
        report = trial(rows)
        with patch.object(fixes, "measure", side_effect=[ValueError(), (report, rows), (report, rows), (report, rows)]):
            fixes.check(box(0.48), report, rows, None, 12, None, 4.0)
        self.assertEqual(fixes.outcomes(report["interaction"], rows)[0]["trialState"], "unverified")
        with patch.object(fixes, "measure", return_value=(report, [hand("left")])):
            fixes.check(box(0.48), report, rows, None, 12, None, 4.0)
        self.assertEqual(fixes.outcomes(report["interaction"], rows)[0]["trialState"], "regression")

    def test_shared_allowance_prioritizes_way_and_does_not_charge_the_main_solve(self):
        for frames in (121, 240, 9500):
            report = dict(trial([]), ways=[advice()])
            with (
                patch.object(fixes, "monotonic", side_effect=[10.0, 11.0]),
                patch.object(fixes, "ways") as body,
                patch.object(fixes, "check") as local,
            ):
                fixes.review({}, report, [], None, frames, None, loaded={}, calm=False, edits=True)
                allowed = body.call_args.args[6]
                self.assertAlmostEqual(allowed, min(8.2, 1.6 + frames / 72.0))
                self.assertAlmostEqual(local.call_args.args[6], allowed - 1.0)
                self.assertLess(allowed * 1.2 + 0.05, 10.0)

    def test_aborted_reach_loses_write_and_stays_different_from_a_regression(self):
        for seconds, problem in ((0.0, ValueError()), (5.0, ValueError()), (5.0, fixes._TrialExpired()), (5.0, RuntimeError())):
            report = dict(ways=[advice()])
            with patch.object(fixes, "measure", side_effect=problem):
                fixes.ways(box(0.48), report, [], None, 12, None, seconds)
            row = report["ways"][0]
            self.assertNotIn("write", row)
            self.assertNotIn("tried", row)
            self.assertEqual(row["trialState"], "unverified")
            self.assertTrue(row["why"].endswith(ways.UNVERIFIED))
            candidate = dict(ways=[advice()])
            ways.verify(report["ways"], candidate)
            self.assertEqual(report, candidate)
        with self.assertRaises(ValueError):
            ways.verify([advice()], dict(ways=[advice()]))

    def test_focus_keeps_exact_subject_time_and_units(self):
        status = job()
        faults = [hand()]
        source = trial(faults)
        row = advice()
        ways.unverified(row)
        status["result"]["keys"].update(
            ways=[row], interaction=source["interaction"], repairTrials=fixes.outcomes(source["interaction"], faults)
        )
        out = focus.focus(status, status["result"]["keys"])
        self.assertEqual(out["repairTrials"][0]["part"], "right-hand")
        self.assertEqual(out["repairTrials"][0]["frame"], 1)
        self.assertEqual(out["repairTrials"][0]["frames"], [0, 12])
        self.assertEqual(out["unverifiedWays"][0]["way"], "turn")
        self.assertNotIn("keys.repairTrials", out.get("unreadFields", ()))
        self.assertTrue(any(s.get("fix", "").startswith("Unverified") for s in out["failed"]))
        self.assertEqual(source["interaction"]["worst"][0]["fix"], "Move the hand.")
        self.assertLessEqual(focus.size(out), focus.LIMIT)

    def test_edit_values_do_not_inherit_display_tolerances(self):
        for field in ("candidate", "edits", "write", "wrote"):
            expected = {field: [dict(frame=3, y=0.45, side="L2")]}
            self.assertTrue(keys._same_edits(expected, {field: [dict(y=0.45, side="L2", frame=3)]}))
            for forged in (dict(y=0.45001), dict(frame=3.0), dict(side="L3")):
                copy = deepcopy(expected)
                copy[field][0].update(forged)
                self.assertFalse(keys._same_edits(expected, copy))


class Published(KeyTests):
    def test_claim_cannot_be_downgraded_or_upgraded(self):
        request = box(0.48)
        with patch.object(fixes, "monotonic", lambda: 0):
            result, saved, _ = self.author(**request)
        advice = result["keys"]["repairTrials"][0]
        self.assertEqual(advice["trialState"], "improved")
        self.assertEqual(advice["tried"]["unit"], "m")
        keys.verify(saved, request, result, new=True)
        advice.update(trialState="unverified")
        with self.assertRaises(ValueError):
            keys.verify(saved, request, result, new=True)

    def test_unfinished_way_cannot_be_reinstated_in_a_saved_report(self):
        request = reach(-0.17, 0.5, 0.35)
        with patch.object(fixes, "measure", side_effect=fixes._TrialExpired()):
            result, saved, _ = self.author(**request)
        advice = result["keys"]["ways"][0]
        self.assertEqual(advice["trialState"], "unverified")
        self.assertNotIn("write", advice)
        keys.verify(saved, request, result, new=True)
        advice.update(write=[dict(frame=45, pelvis=dict(yawDegrees=60))], tried=False)
        with self.assertRaises(ValueError):
            keys.verify(saved, request, result, new=True)
