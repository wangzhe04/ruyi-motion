"""Event timing and the protected spans of an acting layer."""
from copy import deepcopy
import unittest

import numpy as np

import motion_alive
import motion_keys
import motion_phrasing as act
import motion_rules
from test_motion_keys import KeyTests, LEG
from test_motion_timeline import BOTH


def sit(a=32, b=68):
    def row(f, y, z, seat=False):
        return dict(frame=f, support=[*BOTH, "pelvis@chair"] if seat else BOTH,
                    pelvis=dict(position=[0, y, z], yawDegrees=0),
                    leftFoot=dict(position=[.12, 0, .06]), rightFoot=dict(position=[-.12, 0, .04]))
    return dict(poses=[row(0, .98, 0), row(a, .55, -.345, True), row(b, .55, -.345, True)],
                layers=dict(alive=.5, phrasing=1.), style=dict(tired=.85))


def sample(args, *, gain=None, **options):
    n = args["poses"][-1]["frame"]+1
    return act.plan(args, np.arange(n, dtype=float), np.ones(n) if gain is None else gain, **options)


class Timing(unittest.TestCase):
    def test_preserves_key_frames_and_start_and_end_rates(self):
        for style in (dict(heavy=1), dict(tired=.7), dict(heavy=1, tired=1)):
            for n in (11, 20, 40, 91, 190):
                with self.subTest(n=n, style=style):
                    args = dict(sit(n, n+36), style=style)
                    before = deepcopy(args)
                    plan = sample(args)
                    self.assertEqual(args, before)
                    self.assertLess(plan.clock[n//2], n//2-.4)
                    np.testing.assert_array_equal(plan.clock[[0, n, -1]], [0, n, n+36])
                    self.assertLess(np.abs(np.diff(plan.clock)-1.).max(), .44)
                    self.assertLess(abs(plan.clock[1]-1.), .05)
                    np.testing.assert_array_equal(plan.chest[[0, n, -1]], 0.)
                    self.assertLess(np.argmax(plan.chest), np.argmax(plan.head))
                    self.assertLessEqual(np.argmax(plan.head), np.argmin(plan.shoulders)+1)
                    for track in (plan.chest, plan.head, -plan.shoulders):
                        self.assertEqual(np.sum((track[1:-1] > track[:-2]) & (track[1:-1] >= track[2:])), 1)

    def test_turn_checks_then_follows_through_without_reversing(self):
        args = sit()
        args.update(style=dict(nervous=1), poses=[dict(frame=f, pelvis=dict(yawDegrees=v)) for f, v in ((0, 0), (40, 95))])
        clock = sample(args).clock
        self.assertGreater(clock[9], 9.)
        self.assertLess(clock[26], 26.)
        self.assertTrue(np.all(np.diff(clock) > .5))

    def test_do_not_compete_with_the_scene_or_authored_timing(self):
        args = sit()
        item = dict(joint="right-hand", startFrame=6, endFrame=28)
        for extra in (dict(base={}), dict(contacts=[item]), dict(objects=[dict(name="apple", held=[item])]),
                      dict(objects=[dict(keys=[dict(frame=12)])]), dict(offsets=[dict(part="spine", frames=2)]),
                      dict(tempo=dict(bpm=100)), dict(style=dict(proud=1)), dict(layers=dict(alive=1, phrasing=0))):
            self.assertIsNone(sample(dict(args, **extra)), extra)
        for options in (dict(still=[(0, 32)]), dict(loop=True), dict(gain=np.zeros(69))):
            self.assertIsNone(sample(args, **options))
        self.assertIsNone(sample(sit(7, 10)))
        for extra in (dict(accent=.6), dict(holdFrames=5), dict(rightHand=dict(position=[-.2, 1., .2], space="door")),
                      dict(leftHand=dict(anchor="handle")), dict(support=["right-hand@seat"])):
            changed = sit()
            changed["poses"][0].update(extra)
            self.assertIsNone(sample(changed))

    def test_free_hand_keys_move_with_the_body_between_keys(self):
        args = sit()
        for p in args["poses"]:
            p["rightHand"] = dict(position=[-.2, 1., .2], palm="down")
        plan = sample(args)
        self.assertLess(plan.clock[16], 15.)
        np.testing.assert_array_equal(plan.clock[[0, 32, 68]], [0., 32., 68.])

    def test_no_second_expression_and_no_unrequested_gaze(self):
        args = sit()
        args["poses"][1]["head"] = dict(lookAt=[2, 1, 1])
        np.testing.assert_array_equal(sample(args).head, 0.)
        args["poses"][1].update(accent=.8)
        self.assertIsNone(sample(args))

    def test_requires_compatible_rules_style_and_strength(self):
        with motion_rules.by(17), self.assertRaisesRegex(ValueError, "phrasing"):
            motion_keys.validate(sit())
        with motion_rules.by(18):
            for value in (True, 4, -1, float("nan")):
                with self.assertRaisesRegex(ValueError, "phrasing"):
                    motion_keys.validate(dict(sit(), layers=dict(phrasing=value)))
            with self.assertRaisesRegex(ValueError, "phrasing"):
                motion_keys.validate(dict(sit(), style=dict(proud=.2)))

    def test_old_rules_and_no_strength_leave_the_clock_alone(self):
        args = sit()
        with motion_rules.by(17):
            self.assertIsNone(motion_alive.Life(args, 69).phrase)
        with motion_rules.by(18):
            self.assertIsNotNone(motion_alive.Life(args, 69).phrase)
            args["layers"]["phrasing"] = 0
            self.assertIsNone(motion_alive.Life(args, 69).phrase)


class Delivery(KeyTests):
    def test_free_foot_does_not_authorize_losing_a_hand_target(self):
        req = dict(style=dict(tired=.85, heavy=.55), layers=dict(phrasing=1.), poses=[
            dict(frame=0, support=BOTH, pelvis=dict(position=[0,.99,.8], yawDegrees=180),
                 spine=dict(leanDegrees=14), head=dict(pitchDegrees=24)),
            dict(frame=22, support=BOTH, pelvis=dict(position=[0,.85,.92], yawDegrees=180),
                 spine=dict(leanDegrees=22), head=dict(pitchDegrees=26),
                 leftHand=dict(position=[-.24,.7,.92], swivelDegrees=25),
                 rightHand=dict(position=[.24,.7,.92], swivelDegrees=-25))])
        base, still, _ = self.author(**dict(req, layers=dict(phrasing=0)))
        with motion_rules.by(28):
            old, _, _ = self.author(**req)
        self.assertGreater(max(row["maxShortfallMetres"] for row in old["keys"]["reach"]), motion_keys.TARGET)
        result, motion, _ = self.author(**req)
        report = result["keys"]["phrasing"]
        self.assertEqual(report["protectedHandWindows"], 1)
        self.assertFalse(report["applied"])
        self.assertEqual(base["keys"]["reach"], result["keys"]["reach"])
        for key in ("local_rot_mats", "root_positions"):
            np.testing.assert_array_equal(still[key], motion[key])
        motion_keys.verify(motion, req, result, new=True)

    def test_feet_and_duration_stay_and_zero_repeats(self):
        for version in sorted({18, motion_rules.NOW}):
            with self.subTest(version=version), motion_rules.by(version):
                self._delivery(version == motion_rules.NOW)

    def _delivery(self, current):
        with self.subTest(current=current):
            args = sit()
            base = dict(args, layers=dict(alive=.5))
            _, first, _ = self.author(**base)
            _, zero, _ = self.author(**dict(args, layers=dict(alive=.5, phrasing=0)))
            result, changed, tracks = self.author(**args)
            for field in ("local_rot_mats", "root_positions"):
                np.testing.assert_array_equal(zero[field], first[field])
            self.assertEqual(result["frames"], 69)
            self.assertTrue(result["keys"]["phrasing"]["applied"])
            for key in ("root_positions", "local_rot_mats"):
                np.testing.assert_array_equal(changed[key][[0,32,68]], first[key][[0,32,68]])
            self.assertGreater(np.max(abs(changed["root_positions"]-first["root_positions"])), .008)
            for side in ("left", "right"):
                ankle = LEG[side][2]
                pos = tracks["posed_joints"][:, [ankle, ankle+1]]
                self.assertLess(np.max(np.abs(pos-pos[0])), .002)
            motion_keys.verify(changed, args, result, new=current)
            if not current:
                with self.assertRaisesRegex(ValueError, "older engine"):
                    motion_keys.verify(changed, args, result, new=True)
            result["keys"]["phrasing"]["changedFrames"] += 1
            with self.assertRaisesRegex(ValueError, "Phrasing"):
                motion_keys.verify(changed, args, result, new=current)


if __name__ == "__main__":
    unittest.main()
