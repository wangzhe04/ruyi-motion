"""A short, verified reach separates idle-arm runs even when it fits in the usual six-frame gap."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import motion_body_touch
import motion_fixes
import motion_interaction as interaction
import motion_keys
import motion_keys_solve as solver
import motion_rules
from motion_around import of_request
from test_motion_readback import SK


def take(side, hold):
    raw = dict(sequence=dict(example="ankle-stretch", holdFrames=hold, side=side, yawDegrees=-720.,
                             origin=[.1, 0., 1.]), poses=[dict(frame=0)], characterScale=.94)
    args = motion_keys.prepared(raw)
    proof = motion_fixes.evidence(args, None, args["frames"], SK, {}, False)
    return args, solver.replay(proof[3], SK)


def scene(take, **row):
    args, tracks = take
    q = deepcopy(args)
    for claim in q["taskChecks"]["bodyTouches"]:
        claim.update(row)
    return interaction.Scene(of_request(q, tracks, SK))


def idle(s):
    return [r["frames"] for r in interaction._folded(s, None)]


class BriefReach(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with motion_rules.by(34):
            cls.one = take("right", 1)
            cls.six = take("left", 6)
            cls.long = take("left", 90)

    def setUp(self):
        self.enterContext(motion_rules.by(34))

    def test_old_score_and_old_warning_replay(self):
        s = scene(self.one)
        with motion_rules.by(33):
            old = interaction.report(s.stage, every=True)
        def behind(report):
            return [r["frames"] for r in report["findings"] if r["kind"] == "arm_behind"]
        self.assertEqual(behind(old), [[44, 82]])
        new = interaction.report(s.stage, every=True)
        self.assertEqual(behind(new), [])
        self.assertEqual((new["score"], new["scores"]), (old["score"], old["scores"]))
        with patch("motion_skin.can", return_value=False):
            self.assertEqual(behind(interaction.report(s.stage, every=True)), [[44, 82]])
        self.assertEqual(interaction.report(s.stage, every=True), new)
        with motion_rules.by(33):
            self.assertEqual(interaction.report(s.stage, every=True), old)
            self.assertTrue(idle(scene(self.six)))
        self.assertFalse(idle(scene(self.six)))

    def test_a_declaration_alone_does_not_split_the_run(self):
        for changes in (dict(joint="left-hand"), dict(part="left-ankle"), dict(startFrame=52, endFrame=53)):
            with self.subTest(changes=changes):
                s = scene(self.one, **changes)
                self.assertEqual(idle(s), [[44, 82]])
        s = scene(self.one)
        with patch("motion_skin.can", return_value=False):
            self.assertEqual(idle(s), [[44, 82]])

    def test_the_palm_cannot_stand_in_for_failed_digits(self):
        s = scene(self.one, startFrame=60, endFrame=61)
        claims = s.stage.args["taskChecks"]["bodyTouches"]
        self.assertEqual([r["passed"] for r in motion_body_touch.checks(s.stage, claims)], [True, False])
        self.assertEqual(idle(s), [[44, 82]])
        claims.reverse()
        self.assertEqual(idle(s), [[44, 82]])

    def test_long_idle_time_on_either_side_remains_visible(self):
        self.assertEqual(idle(scene(self.long)), [])
        self.assertEqual(idle(scene(self.long, startFrame=105, endFrame=106)), [[44, 105], [106, 171]])
        mask = np.ones(93, bool)
        mask[8:10] = False
        self.assertEqual(list(interaction._fold_runs(mask, [(29, 31), (30, 36), (61, 65)])),
                         [(0, 29), (36, 61), (65, 93)])


if __name__ == "__main__":
    unittest.main()
