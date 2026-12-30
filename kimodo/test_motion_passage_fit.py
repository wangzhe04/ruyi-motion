"""A crossing remains an observation until the author also asks to adjust the walk."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import motion_fixes
import motion_focus
import motion_keys
import motion_passage_fit as fit
import motion_rules
import test_motion_keys as examples
from test_motion_focus import job
from test_motion_passage import boxes, wish


def walk(goal=35., width=.82, n=90):
    check = wish(endFrame=n, minSideDegrees=goal, clearanceMetres=.01)
    return dict(frames=n, layers=dict(alive=.6, passageFit=True), obstacles=boxes(width/2), taskChecks=dict(passages=[check]),
                poses=[dict(frame=0, pelvis=dict(position=[0., 1., -.96]), move="walk"),
                       dict(frame=n-1, pelvis=dict(position=[0., 1., .95]))])


def baseline(args):
    n = args["frames"]
    step, _, sources = motion_keys.walked(args, None, n)
    return motion_keys._solved(args, step, None, n, sources, examples.SK, lambda stage: None)


class PassageFit(unittest.TestCase):
    def setUp(self):
        self.enterContext(motion_rules.by(27))

    def test_default_layers_and_rule_boundary(self):
        request = dict(walk(), layers=dict(passageFit=True))
        args = motion_keys.prepared(request)
        self.assertEqual(args["layers"], dict(alive=.6, passageFit=True))
        self.assertEqual(request["layers"], dict(passageFit=True))
        with motion_rules.by(26), self.assertRaisesRegex(ValueError, "27"):
            motion_keys.validate(args)
        with self.assertRaisesRegex(ValueError, "draft"):
            motion_keys.validate(dict(args, draft=True))
        with self.assertRaisesRegex(ValueError, "boolean"):
            motion_keys.validate(dict(args, layers=dict(passageFit=1)))
        without = {k: v for k, v in args.items() if k != "taskChecks"}
        with self.assertRaisesRegex(ValueError, "passages"):
            motion_keys.validate(without)
        motion_keys.validate(dict(without, layers=dict(passageFit=False)))

    def test_existing_clearance_and_unavailable_opening_leave_motion_untouched(self):
        missing = walk(n=61)
        missing["taskChecks"]["passages"][0]["avoid"] = ["absent"]
        for req in (walk(0., n=61), missing, walk(width=.19, n=61)):
            with self.subTest(req=req):
                args, step, found = baseline(req)
                trial, chosen = fit.select(args, step, None, args["frames"], {}, examples.SK, found)
                self.assertIs(chosen, found)
                self.assertFalse(trial["passageFitReport"]["kept"])

    def test_shift_respects_original_gait_and_world_units(self):
        args = dict(walk(n=61), characterScale=1.4)
        _, planned, _ = baseline(args)
        row = args["taskChecks"]["passages"][0]
        old = np.array(planned["gait"][0]["pelvis"], copy=True)
        delta = np.array([.014, 0., -.007])
        trial, changes = fit._trial(args, planned, row, {}, [(30., delta)], 61)
        self.assertTrue(changes)
        np.testing.assert_array_equal(old, planned["gait"][0]["pelvis"])
        at = 30-trial["gait"][0]["startFrame"]
        np.testing.assert_allclose(np.asarray(trial["gait"][0]["pelvis"])[at]-old[at], delta/1.4)
        self.assertIs(planned["gait"][0]["feet"], trial["gait"][0]["feet"])
        blocked, _ = fit._trial(args, planned, row, {}, [(30., 6.*delta)], 61)
        self.assertIsNone(blocked)

    def test_failed_safety_check_leaves_original_solution(self):
        args, step, found = baseline(walk())
        with patch.object(motion_fixes, "safer", return_value=False) as safety:
            trial, chosen = fit.select(args, step, None, args["frames"], {}, examples.SK, found)
        self.assertTrue(safety.called)
        self.assertIs(found, chosen)
        self.assertFalse(trial["passageFitReport"]["kept"])

    def test_a_gained_turn_cannot_displace_contact_or_hide_a_warning(self):
        report = dict(passed=True, interaction=dict(scoreV2=89, counts=dict(error=0, warning=1)),
                      contacts=[dict(joint="right-foot", startFrame=8, endFrame=18, maxDriftMetres=.0003, passed=True)])
        prior = dict(kind="off_balance", part="torso", severity="warning", frames=[8, 18], value=.18, expected=[0., .08], _={})
        self.assertTrue(fit._kept(report, [prior], report, [dict(prior, value=.181)], 1.))
        self.assertFalse(fit._kept(report, [prior], report, [dict(prior, value=.183)], 1.))
        self.assertFalse(fit._kept(report, [prior], report, [dict(prior, kind="frozen_part")], 1.))
        for change in (dict(endFrame=17), dict(maxDriftMetres=.001)):
            revised = dict(report, contacts=[dict(report["contacts"][0], **change)])
            self.assertFalse(fit._kept(report, [prior], revised, [prior], 1.))

    def test_focus_distinguishes_applied_steps_from_trial_suggestions(self):
        status = job()
        status["result"]["keys"]["passageFit"] = dict(kept=True, why="Retained.", edits=[dict(frame=14, auto=True)])
        report = motion_focus.show(status, "focus")
        self.assertEqual(report["passageFit"], [dict(kept=True, why="Retained.", editCount=1)])
        self.assertNotIn("trials", report)
        self.assertNotIn("passageFit", report.get("unreadFields", []))


class Delivered(unittest.TestCase):
    setUp = examples.KeyTests.setUp
    author = examples.KeyTests.author

    def test_switch_replays_motion_and_report(self):
        args = walk()
        old = deepcopy(args)
        with motion_rules.by(27):
            prior, initial, _ = self.author(**dict(args, layers=dict(alive=.6)))
            result, data, _ = self.author(**args)
            self.assertEqual(old, args)
            self.assertNotIn("passageFit", prior["keys"])
            self.assertFalse(prior["keys"]["task"]["declaredPassed"])
            self.assertTrue(result["keys"]["task"]["declaredPassed"])
            report = result["keys"]["passageFit"]
            self.assertTrue(report["kept"], report)
            self.assertTrue(any(e.get("auto") for e in report["edits"]))
            np.testing.assert_array_equal(data["root_positions"], initial["root_positions"])
            for leg in examples.LEG.values():
                np.testing.assert_array_equal(data["local_rot_mats"][:, leg], initial["local_rot_mats"][:, leg])
            motion_keys.verify(data, args, result)
            bad = deepcopy(result)
            bad["keys"]["passageFit"]["edits"][0]["frame"] += 1
            with self.assertRaises(ValueError):
                motion_keys.verify(data, args, bad)
            with self.assertRaises(ValueError):
                motion_keys.verify(initial, args, result)


if __name__ == "__main__":
    unittest.main()
