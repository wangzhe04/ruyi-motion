"""A hand target keeps its authored arc. Protection only reduces the optional secondary motion."""
from copy import deepcopy
import unittest

from jsonschema import validate
import numpy as np

import motion_alive
import motion_body_touch
import motion_fixes
import motion_keys
import motion_keys_solve
import motion_rules
import plugin
import test_motion_keys as examples
from motion_around import of_request
from motion_kneeling import kneel_slide
from test_motion_body_guidance import contact, stretch


def trial(args):
    facts = motion_fixes.evidence(args, None, args["frames"], examples.SK, {}, False)
    return of_request(facts[0], motion_keys_solve.replay(facts[3], examples.SK), examples.SK)


class Protection(unittest.TestCase):
    def setUp(self):
        self.enterContext(motion_rules.by(31))

    def test_admission_and_default(self):
        raw = dict(stretch(), layers=dict(protectTouches=True), taskChecks=contact())
        validate(raw, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        ready = motion_keys.prepared(raw)
        motion_keys.validate(ready)
        self.assertEqual(ready["layers"], dict(alive=.6, protectTouches=True))
        self.assertEqual(raw["layers"], dict(protectTouches=True))
        with motion_rules.by(30), self.assertRaisesRegex(ValueError, "31"):
            motion_keys.validate(ready)
        for value in ("true", 1, {}, None):
            with self.assertRaisesRegex(ValueError, "boolean"):
                motion_keys.validate(dict(ready, layers=dict(protectTouches=value)))
        foot = dict(part="left-foot", surface="ground", startFrame=0, endFrame=30)
        with self.assertRaisesRegex(ValueError, "hand window"):
            motion_keys.validate(dict(stretch(), layers=raw["layers"], surfaceChecks=[foot]))
        motion_keys.validate(dict(stretch(), layers=dict(protectTouches=False)))
        motion_keys.validate(dict(stretch(), layers=raw["layers"], surfaceChecks=[dict(foot, part="left-hand")]))

    def test_overlapping_targets_only_protect_their_side_and_window(self):
        args = dict(stretch(), layers=dict(alive=.8, protectTouches=True), taskChecks=contact(startFrame=16, endFrame=32))
        args["taskChecks"]["touches"] = [dict(joint="right-hand", object="bar", startFrame=30, endFrame=40)]
        args["surfaceChecks"] = [dict(part="left-hand", surface="ground", startFrame=29, endFrame=36),
                                 dict(part="right-knee", surface="ground", startFrame=0, endFrame=60)]
        life = motion_alive.Life(args, 60)
        left, right = life.arm_gain["left"], life.arm_gain["right"]
        np.testing.assert_array_equal(np.flatnonzero(left == 0.), np.arange(16, 36))
        np.testing.assert_array_equal(np.flatnonzero(right == 0.), np.arange(30, 40))
        np.testing.assert_array_equal(np.flatnonzero(life.gain == 0.), np.arange(16, 40))
        self.assertTrue((life.head_gain == 1.).all())
        self.assertEqual((left[1], right[-1]), (1., 1.))
        self.assertTrue(0. < left[15] < left[10] < 1.)
        self.assertTrue(0. < right[40] < right[44] < 1.)
        with motion_rules.by(30):
            self.assertTrue((motion_alive.Life(args, 60).gain == 1.).all())

    def test_disabled_matches_earlier_motion_and_checks_alone_are_passive(self):
        plain = dict(stretch(), layers=dict(alive=.6))
        with motion_rules.by(30):
            reference = trial(plain)
        for args in (plain, dict(plain, taskChecks=contact()),
                     dict(plain, layers=dict(alive=.6, protectTouches=False), taskChecks=contact())):
            actual = trial(args)
            np.testing.assert_array_equal(actual.local, reference.local)
            np.testing.assert_array_equal(actual.root, reference.root)

    def test_brace_stays_in_place_during_a_slide(self):
        base = kneel_slide(period=24, frames=24, brace=True, tool="pad", scale=1.15, yaw=-65., origin=(1.2, .4, -.8))
        protected = dict(base, layers=dict(alive=.6, protectTouches=True))
        copy = deepcopy(protected)
        s = trial(protected)
        row, = motion_body_touch.checks(s, protected["taskChecks"]["bodyTouches"])
        self.assertTrue(row["passed"], row)
        self.assertEqual((row["withinFrames"], row["handCrossFrames"]), (24, 0))
        self.assertGreater(np.ptp(s.palms["right"][0][84:108, ::2], axis=0).max(), .15)
        self.assertEqual(copy, protected)

    def test_guard_does_not_convert_a_miss_to_a_contact(self):
        args = dict(stretch(), layers=dict(alive=.7, protectTouches=True), taskChecks=contact(part="right-ankle"))
        s = trial(args)
        row, = motion_body_touch.checks(s, args["taskChecks"]["bodyTouches"])
        self.assertFalse(row["passed"])
        self.assertEqual(row["withinFrames"], 0)

    def test_secondary_motion_survives_away_from_the_reach(self):
        args = dict(stretch(), layers=dict(alive=.7, protectTouches=True), taskChecks=contact())
        for p in args["poses"]:
            p["rightHand"] = dict(relax=True)
        s = trial(args)
        arms = motion_keys_solve.SIDES
        spins = np.degrees(np.linalg.norm(motion_keys_solve.vector(motion_keys_solve.inv(s.local[0]) @ s.local), axis=-1))
        self.assertLess(spins[:, arms["left"]["arm"]].max(), .01)
        self.assertGreater(spins[:, arms["right"]["arm"]].max(), .1)
        self.assertGreater(spins[:, s.names.index("Head")].max(), .1)


class Delivery(unittest.TestCase):
    setUp = examples.KeyTests.setUp
    author = examples.KeyTests.author

    def test_receipt_replays_the_protected_take(self):
        args = dict(stretch(), layers=dict(alive=.6, protectTouches=True), taskChecks=contact())
        with motion_rules.by(31):
            result, data, _ = self.author(**args)
            motion_keys.verify(data, args, result)
            self.assertTrue(result["keys"]["task"]["declaredPassed"])
            altered = deepcopy(data)
            altered["local_rot_mats"][20, 13] = motion_keys_solve.turn("x", 25.)
            with self.assertRaisesRegex(ValueError, "Touch protection"):
                motion_keys.verify(altered, args, result)
