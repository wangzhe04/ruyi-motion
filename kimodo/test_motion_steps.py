import unittest

import numpy as np

import motion_steps as steps
import motion_rules as rules

BOTH = ["left-foot@ground", "right-foot@ground"]


def pose(frame, x=0., z=0., yaw=0., support=BOTH, **extra):
    return dict(frame=frame, pelvis=dict(position=[x, 1., z], yawDegrees=yaw), support=list(support), **extra)


def go(*poses, **extra):
    return steps.expand(dict(poses=list(poses), **extra))


def track(args, side):
    return [(p["frame"], p[side+"Foot"]["position"]) for p in args["poses"] if side+"Foot" in p]


class StepTests(unittest.TestCase):
    def test_without_a_journey_the_request_is_untouched(self):
        args = dict(poses=[pose(0), pose(30, z=.1)])
        self.assertIs(steps.expand(args)[0], args)

    def test_walk_alternates_and_arrives_under_the_body(self):
        args, notes = go(pose(0, move="walk"), pose(90, z=2.6))
        self.assertEqual(notes, [])
        lifted = [p["support"][0] for p in args["poses"] if len(p.get("support", ())) == 1]
        self.assertGreaterEqual(len(lifted), 4)
        self.assertTrue(all(a != b for a, b in zip(lifted, lifted[1:])), lifted)
        for side, sign in (("left", 1), ("right", -1)):
            rows = track(args, side)
            np.testing.assert_allclose(rows[-1][1], [sign*steps.WIDTH, 0, 2.6], atol=1e-6)
            # Never more than two steps long, and never backwards.
            gone = np.diff([r[1][2] for r in rows])
            self.assertTrue((gone > -1e-6).all() and gone.max() < 2*steps.STRIDE+.05, gone)
        self.assertTrue(all("move" not in p for p in args["poses"]))

    def test_the_number_of_steps_can_be_asked_for(self):
        for wanted in range(3, 8):
            for end in (BOTH, ["left-foot@ground"], ["right-foot@ground"]):
                if wanted == 3 and end == BOTH:                # Two strides of a metre do not end well. The feet close with a fourth step since rules 63.
                    self.assertEqual(len(go(pose(0, move="walk", steps=3), pose(100, z=2.))[0]["gait"][0]["falls"]), 4)
                    continue
                args, notes = go(pose(0, move="walk", steps=wanted), pose(100, z=2., support=end))
                self.assertEqual((len(args["gait"][0]["falls"]), notes), (wanted, []))
                self.assertTrue(all("steps" not in p for p in args["poses"]))
        turned = go(pose(0, move="turn", steps=4), pose(60, yaw=90))[0]
        self.assertEqual(len(turned["gait"][0]["falls"]), 4)
        args, notes = go(pose(0, move="walk", steps=2), pose(100, z=4.))
        self.assertIn("not 2: the way is too long for so few", " ".join(notes))
        self.assertIn("needs both", " ".join(go(pose(0, move="walk", steps=1), pose(60, z=.3))[1]))
        self.assertIn("neither travels nor turns", " ".join(go(pose(0, move="walk", steps=3), pose(60))[1]))
        _, notes = go(pose(0, move="walk"), pose(40, z=1., move="walk", steps=2), pose(100, z=2.))
        self.assertIn("belongs on the pose at frame 0", " ".join(notes))

    def test_a_foot_never_moves_while_it_is_the_only_support(self):
        args, _ = go(pose(0, move="walk"), pose(45, z=1.3, move="walk"), pose(100, x=1.4, z=2.2, yaw=80))
        rows = args["poses"]
        for a, b in zip(rows, rows[1:]):
            if len(a.get("support", ())) == 1:
                side = a["support"][0][:-12]
                here = [p for f, p in track(args, side) if f <= a["frame"]]
                later = [p for f, p in track(args, side) if a["frame"] < f <= b["frame"]]
                for p in later:
                    np.testing.assert_allclose(p, here[-1], atol=1e-6)

    def test_turning_on_the_spot_starts_with_the_foot_on_that_side(self):
        for yaw, first in ((170, "right"), (-170, "left")):
            args, _ = go(pose(0, move="turn"), pose(50, yaw=yaw))
            lifted = [p["support"][0][:-12] for p in args["poses"] if len(p["support"]) == 1]
            self.assertEqual(lifted[0], first)
            self.assertGreaterEqual(len(lifted), 3)

    def test_arrives_on_the_foot_the_next_pose_stands_on(self):
        for last in ("left", "right"):
            for start in (BOTH, ["left-foot@ground"], ["right-foot@ground"]):
                with self.subTest(last=last, start=start):
                    args, _ = go(pose(0, support=start, move="walk"), pose(80, z=1.9, support=[last+"-foot@ground"]))
                    frame, where = track(args, last)[-1]
                    self.assertEqual(frame, 80)
                    self.assertAlmostEqual(where[2], 1.9, places=6)
                    lifted = [p["support"][0][:-12] for p in args["poses"][1:-1] if len(p["support"]) == 1]
                    self.assertTrue(all(a != b for a, b in zip(lifted, lifted[1:])), lifted)

    def test_what_the_caller_wrote_wins(self):
        mine = dict(position=[.2, 0, 1.2])
        args, _ = go(pose(0, move="walk"), pose(60, z=1.2, leftFoot=mine, rightHand=dict(position=[0, 1, 2])))
        self.assertEqual(args["poses"][-1]["leftFoot"], mine)
        self.assertEqual(track(args, "left")[-1][1], mine["position"])
        self.assertFalse(any("rightHand" in p for p in args["poses"][:-1]))

    def test_arms_swing_against_the_legs_unless_they_hold_something(self):
        poses = pose(0, move="walk"), pose(90, z=2.6)
        args, _ = go(*poses)
        swung = [p for p in args["poses"] if "position" in p.get("leftHand", {})]
        self.assertTrue(swung)
        for p in swung:
            self.assertLess(p["leftHand"]["position"][2]*p["rightHand"]["position"][2], 0)
        self.assertEqual(args["poses"][-1]["leftHand"], dict(relax=True))
        held, _ = go(*poses, contacts=[dict(joint="left-hand", startFrame=0, endFrame=91, object="box")])
        self.assertFalse(any("leftHand" in p for p in held["poses"]))

    def test_too_little_time_and_missing_pelvis_are_said(self):
        self.assertRegex(go(pose(0, move="walk"), pose(15, z=4))[1][0], r"do not fit .* Give it about \d+ frames")
        self.assertIn("needs pelvis.position", go(dict(frame=0, move="walk"), pose(30, z=1))[1][0])

    def test_small_shifts_make_no_steps_and_results_repeat(self):
        args, _ = go(pose(0, move="walk"), pose(20, z=.05))
        self.assertEqual([p["frame"] for p in args["poses"]], [0, 20])
        self.assertEqual(go(pose(0, move="walk"), pose(90, z=2.6)), go(pose(0, move="walk"), pose(90, z=2.6)))


class ForwardWalkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import motion_keys_solve as solver
        args, _ = go(pose(0, move="walk"), pose(155, z=4.))
        cls.gait = args["gait"][0]
        cls.p = np.array(cls.gait["pelvis"])
        cls.falls = cls.gait["falls"]
        cls.feet = {}
        for side, track in cls.gait["feet"].items():
            foot = np.array(track)
            foot[:, 1] += solver.foot_height(solver.body(foot[:, 3], foot[:, 4]), foot[:, 4])
            cls.feet[side] = foot

    def test_first_step_from_rest_is_low(self):
        side, land = self.falls[0]
        y = self.feet[side][:land, 1]
        self.assertTrue(.035 < y.max()-y[0] < .07)

    def test_middle_swing_keeps_the_heel_lift_and_comes_down_early(self):
        (side, start), _, (_, end) = self.falls[:3]
        foot = self.feet[side][start+3:end+4]
        height = foot[:, 1]-foot[0, 1]
        self.assertTrue(.12 < height.max() < .17)
        t = np.interp(.8, (foot[:, 2]-foot[0, 2])/np.ptp(foot[:, 2]), np.arange(len(foot)))
        self.assertTrue(3 < end-start-3-t < 5.5)
        self.assertLess(np.interp(t, np.arange(len(foot)), height), .04)

    def test_weight_moves_before_the_first_foot_leaves(self):
        side, end = self.falls[0]
        foot = self.feet[side][:end]
        lift = np.flatnonzero(foot[:, 1] > foot[0, 1]+.01)[0]
        self.assertGreater(-steps.SIDES[side]*self.p[lift, 0], .025)

    def test_hips_speed_up_then_slow_down_over_each_support(self):
        for (_, a), (_, b) in zip(self.falls[1:-3], self.falls[2:-2]):
            speed = np.diff(self.p[a:b+1, 2])
            self.assertGreater(speed[len(speed)//4], 1.12*speed[3*len(speed)//4])
            self.assertTrue(.08 <= np.argmin(self.p[a:b, 1])/(b-a) <= .3)

    def test_sway_and_rise(self):
        p = self.p[self.falls[1][1]:self.falls[-3][1]]
        self.assertTrue(.05 < np.ptp(p[:, 0]) < .085)
        self.assertTrue(.022 < np.ptp(p[:, 1]) < .05)

    def test_start_and_stop_with_time_to_settle(self):
        self.assertGreaterEqual(155-self.falls[-1][1], 12)
        speed = np.diff(self.p[:, 2])
        for v in (speed, speed[::-1]):
            self.assertLess(v[12], .55*np.median(v))

    def test_heel_meets_the_floor_before_the_toes_even_when_closing(self):
        for side, land in self.falls:
            self.assertLess(self.feet[side][land, 4], -6.)
            self.assertGreater(self.gait["feet"][side][land-1][1], .004)

    def test_lean_and_side_at_a_footfall_leave_room_for_counter_rotation(self):
        import motion_keys
        _, f = self.falls[1]
        lean = dict(leanDegrees=8., sideDegrees=3.)
        poses = [pose(0, move="walk"), dict(frame=f, spine=lean), pose(155, z=4.), pose(180, z=4., spine=dict(twistDegrees=15.))]
        walked = motion_keys.walked(dict(poses=poses), None, 181)[0]
        spine = next(p["spine"] for p in walked["poses"] if p["frame"] == f)
        self.assertGreater(abs(spine.get("twistDegrees", 0.)), 4.)
        self.assertEqual((spine["leanDegrees"], spine["sideDegrees"]), (8., 3.))

    def test_zero_twist_is_a_direction_too(self):
        args, _ = go(pose(0, move="walk", spine=dict(twistDegrees=0.)), pose(155, z=4.))
        self.assertFalse(any(p.get("spine", {}).get("twistDegrees") for p in args["poses"]))

    def test_landings_keep_their_places_and_old_rules_keep_their_clock(self):
        with rules.by(63):
            old = go(pose(0, move="walk"), pose(155, z=4.))[0]["gait"][0]
        self.assertEqual([f for _, f in old["falls"]], [19, 39, 58, 78, 98, 117, 137, 153])
        self.assertEqual([s for s, _ in old["falls"]], [s for s, _ in self.falls])
        for (side, f), (_, g) in zip(old["falls"], self.falls):
            np.testing.assert_allclose(old["feet"][side][min(155, f+3)][:3], self.gait["feet"][side][min(155, g+3)][:3], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
