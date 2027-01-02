import unittest

import numpy as np

import motion_keys_solve as solver
import motion_steps as steps
import motion_rules as rules
from test_motion_keys import KeyTests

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
        self.assertEqual(len(notes), 1)
        self.assertIn("4.4 seconds", notes[0])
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
                self.assertEqual(len(args["gait"][0]["falls"]), wanted)
                # 100 frames over 2 m is 91% of the usual time. More short steps
                # do not put it below the recorded fifth percentile (75.955%).
                self.assertEqual(notes, [])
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
        self.assertTrue(.03 < np.interp(t, np.arange(len(foot)), height) < .05)
        self.assertTrue(.015 < height[-5] < .035)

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

    def test_turn_is_local_to_one_walk_and_joins_both_written_ends(self):
        rows = [pose(0, move="walk", spine=dict(twistDegrees=0.)),
                pose(155, z=4., spine=dict(twistDegrees=21.)),
                pose(185, z=4., move="walk"), pose(250, z=6., move="walk", spine=dict(twistDegrees=0.)),
                pose(340, z=8.)]
        args, _ = go(*rows)
        turns = {p["frame"]: p["spine"]["twistDegrees"] for p in args["poses"] if "twistDegrees" in p.get("spine", {})}
        self.assertEqual((turns[0], turns[155]), (0., 21.))
        self.assertGreater(abs(turns[args["gait"][0]["falls"][-2][1]]), 4.)
        self.assertFalse(any(v for f, v in turns.items() if f > 185))
        rows[3]["auto"] = True
        self.assertTrue(any(p.get("spine", {}).get("twistDegrees") for p in go(*rows)[0]["poses"] if p["frame"] > 185))

    def test_written_hand_has_room_to_take_over_from_swing(self):
        import motion_keys
        f = self.falls[2][1]+7
        hand = dict(position=[.35, .2, .4], space="pelvis")
        args = dict(poses=[pose(0, move="walk"), dict(frame=f, leftHand=hand), pose(155, z=4.)])
        rows = motion_keys.walked(args, None, 156)[0]["poses"]
        self.assertEqual(next(p["leftHand"] for p in rows if p["frame"] == f), hand)
        swings = [p["frame"] for p in rows if p.get("leftHand", {}).get("swings")]
        self.assertTrue(swings)
        self.assertGreaterEqual(min(abs(t-f) for t in swings), 8)

    def test_trunk_fill_does_not_claim_a_neutral_turn(self):
        import motion_keys
        rows = [pose(0, move="walk"), dict(frame=64, spine=dict(twistDegrees=0., leanDegrees=6.)), pose(155, z=4.)]
        for written in ([], [64]):
            args = dict(poses=rows, _writtenTwists=written)
            poses = motion_keys.walked(args, None, 156)[0]["poses"]
            self.assertEqual(any(p.get("spine", {}).get("twistDegrees") for p in poses), not written)

    def test_time_note_below_the_recorded_fifth_percentile(self):
        # 75.955% of the usual 4.4 s over 2.6 m falls between frames 100 and 101.
        for frames, expected in ((100, True), (101, False)):
            _, notes = go(pose(0, move="walk"), pose(frames, z=2.6))
            self.assertEqual(notes, [f"People usually take 4.4 seconds to walk from rest to rest between frames 0 and {frames}."] if expected else [])

    def test_cruise_and_ramps_share_the_written_time(self):
        gait = go(pose(0, move="walk"), pose(210, z=5.))[0]["gait"][0]
        v = np.diff(np.array(gait["pelvis"])[:, 2])*30
        self.assertLess(v.max(), 1.6)
        self.assertGreaterEqual(min(np.diff([f for _, f in gait["falls"][:-1]])), 14)
        for speed, least in ((v, 25), (v[::-1], 32)):
            top = np.quantile(speed, .8)
            self.assertGreaterEqual(np.argmax(speed > .85*top)-np.argmax(speed > .15*top), least)
        quick, notes = go(pose(0, move="walk"), pose(75, z=2.6))
        self.assertEqual(quick["gait"][0]["endFrame"], 75)
        self.assertEqual(len(notes), 1)
        self.assertRegex(notes[0], r"\d+\.\d seconds")

    def test_speed_peaks_early_and_dips_after_midstep(self):
        (_, a), (_, b) = self.falls[2:4]
        speed = np.diff(self.p[a:b+1, 2])
        self.assertTrue(.06 < (np.argmax(speed)+.5)/len(speed) < .23)
        self.assertTrue(.50 < (np.argmin(speed)+.5)/len(speed) < .72)

    def test_ramps_leave_waypoint_times_alone(self):
        for yaw in (0., 8.):
            args, _ = go(pose(0, move="walk"), pose(35, z=.935, yaw=yaw, move="walk"), pose(61, z=1.495))
            self.assertAlmostEqual(args["gait"][0]["pelvis"][35][2], .935, delta=.005)

    def test_a_long_bend_is_judged_one_step_at_a_time(self):
        for sign in (-1, 1):
            rows = [pose(30*i, x=sign*1.4*(1-np.cos(a)), z=1.4*np.sin(a),
                         yaw=sign*30*i, move="walk") for i, a in enumerate(np.linspace(0, np.pi, 7))]
            gait = go(*rows)[0]["gait"][0]
            self.assertTrue(gait.get("walking"))
            for row in rows:
                np.testing.assert_allclose(gait["pelvis"][row["frame"]][::2],
                                           row["pelvis"]["position"][::2], atol=.001)
            with rules.by(63):
                self.assertNotIn("walking", go(*rows)[0]["gait"][0])

    def test_a_sharp_bend_is_not_diluted_by_straight_steps(self):
        rows = [pose(0, move="walk"), pose(80, z=2., move="walk"),
                pose(95, x=.2, z=2.2, yaw=90, move="walk"), pose(180, x=2.4, z=2.2, yaw=90)]
        self.assertNotIn("walking", go(*rows)[0]["gait"][0])

    def test_two_steps_between_stands_allow_time_at_both_ends(self):
        for distance, span in ((.9, 38), (1.12, 39), (1., 50)):
            gait = go(pose(0), pose(30, move="walk"), pose(30+span, z=distance),
                      pose(110, z=distance))[0]["gait"][0]
            self.assertTrue(gait.get("walking"))
            self.assertEqual(len(gait["falls"]), 3)
            self.assertLess(30*np.diff(np.array(gait["pelvis"])[:, 2]).max(), 1.6)
            # Measure horizontal speed including the transfer of weight.
            # Smooth positions over five frames and speed over nine.
            p = np.pad(np.array(gait["pelvis"])[:, ::2], ((10, 10), (0, 0)), mode="edge")
            p = np.stack([np.convolve(axis, np.ones(5)/5, "valid") for axis in p.T], axis=1)
            speed = np.convolve(np.linalg.norm(np.gradient(p, axis=0), axis=1)*30, np.ones(9)/9, "valid")
            for v in (speed, speed[::-1]):
                top = np.quantile(v[v > .35], .8)
                self.assertGreaterEqual(np.argmax(v > .85*top)-np.argmax(v >= .15*top)+1, 11)

    def test_diagonal_departure_keeps_the_thighs_apart(self):
        import motion_keys
        import motion_keys_solve as solver
        import motion_selfclip
        sk = solver.skeleton(77)
        feet = dict(leftFoot=dict(position=[.1, 0., 0.]), rightFoot=dict(position=[-.1, 0., 0.]))
        low = pose(0, **feet)
        low["pelvis"]["position"][1] = .62
        rows = [low, pose(32, move="walk", **feet), pose(129, x=.76, z=1.52),
                pose(147, x=.76, z=1.52, rightHand=dict(position=[.6, 1.7, 2.]))]
        args = dict(poses=rows, layers=dict(alive=0))
        planned, _, source = motion_keys.walked(args, None, 148)
        gait = planned["gait"][0]
        for side in steps.SIDES:
            np.testing.assert_allclose(gait["feet"][side][0][:3], feet[side+"Foot"]["position"])
        r, p = motion_keys.solved(args, planned, None, 148, source, sk, lambda *a: None)[2][:2]
        g, xyz = solver.forward(r, p, sk, solver.offsets_of(sk))
        self.assertFalse(motion_selfclip.measure(g[32:], xyz[32:], pairs=(("left-leg", "right-leg"),)))

    def test_walking_away_from_a_turn_leaves_room_for_the_swing(self):
        rows = [pose(0, move="turn", steps=4), pose(39, yaw=-141, move="walk"),
                pose(77, x=-.06, z=-.97, yaw=-158)]
        gait = go(*rows)[0]["gait"][-1]
        self.assertTrue(gait.get("walking"))
        self.assertGreaterEqual(steps._gap(gait["feet"]["left"], gait["feet"]["right"]).min(), steps.APART)

    def test_a_free_arm_swing_does_not_release_the_other_hands_reach(self):
        import motion_keys

        def reach(frame, point, z, pitch, lean):
            return dict(frame=frame, rightHand=dict(position=point), leftHand=dict(relax=True),
                        pelvis=dict(position=[0., .95, z], pitchDegrees=pitch),
                        spine=dict(leanDegrees=lean))

        low, high = [-.3, .5, .35], [-.17, .85, 1.7]
        rows = [pose(0), reach(50, low, -.1, 38, 41), reach(65, low, -.1, 38, 41),
                pose(80, move="walk"), reach(160, high, 1.15, 16, 23), reach(180, high, 1.15, 16, 23)]
        planned = motion_keys.walked(dict(poses=rows), None, 181)[0]
        at = {row["frame"]: row for row in planned["poses"]}
        for frame, target in ((50, low), (65, low), (160, high), (180, high)):
            self.assertEqual(at[frame]["rightHand"]["position"], target)

    def test_solved_knee_gives_then_extends_without_moving_the_foot(self):
        import motion_keys
        import motion_keys_solve as solver
        args = dict(poses=[pose(0, move="walk"), pose(155, z=4.)], layers=dict(alive=0))
        planned, _, source = motion_keys.walked(args, None, 156)
        sk = solver.skeleton(77)
        r, p = motion_keys.solved(args, planned, None, 156, source, sk, lambda *a: None)[2][:2]
        _, xyz = solver.forward(r, p, sk, solver.offsets_of(sk))
        (side, a), (_, b) = planned["gait"][0]["falls"][2:4]
        hip, knee, ankle = solver.SIDES[side]["leg"]
        u, v = xyz[:, knee]-xyz[:, hip], xyz[:, ankle]-xyz[:, knee]
        bend = np.degrees(np.arccos((u*v).sum(1)/np.linalg.norm(u, axis=1)/np.linalg.norm(v, axis=1)))
        self.assertTrue(2 <= bend[a] < 10, bend[a])
        self.assertTrue(10 < bend[a+2] < 20, bend[a+2])
        self.assertLess(bend[(a+b)//2], 12)
        self.assertLess(np.abs(np.diff(bend[a-2:a+4])).max(), 10)
        flat = np.array(planned["gait"][0]["feet"][side])[a:b, 4] == 0.
        self.assertLess(np.ptp(xyz[a:b, ankle][flat], axis=0).max(), .0005)

    def test_curves_and_height_changes_keep_their_waypoints(self):
        for y in (1., .87):
            middle = pose(75, z=1.9, yaw=45., move="walk")
            middle["pelvis"]["position"][1] = y
            gait = go(pose(0, move="walk"), middle, pose(150, x=1.9, z=2.6, yaw=90.))[0]["gait"][0]
            self.assertTrue(gait.get("walking"))
            np.testing.assert_allclose(gait["pelvis"][75][::2], [0., 1.9], atol=.001)
            self.assertAlmostEqual(gait["pelvis"][75][1], y, delta=.04)
            self.assertLess(np.abs(np.diff(np.array(gait["pelvis"])[:, 1], 2)).max(), .012)

    def test_a_foot_contact_only_restricts_the_frames_it_covers(self):
        contact = dict(joint="left-foot", startFrame=0, endFrame=8)
        gait = go(pose(0, move="walk"), pose(155, z=4.), contacts=[contact])[0]["gait"][0]
        self.assertTrue(gait.get("walking"))
        self.assertEqual(np.ptp(gait["feet"]["left"][:8], axis=0).max(), 0.)

    def test_checked_walk_waits_for_the_support_to_change(self):
        rows = [pose(0, move="walk")]
        for f, side in ((8, "left"), (16, "left"), (24, None), (32, "right"), (40, "right"), (48, None)):
            rows.append(pose(f, z=f*.023, support=[side+"-foot@ground"] if side else BOTH, move="walk"))
        gait = go(*rows, pose(62, z=1.14))[0]["gait"][0]
        self.assertTrue(gait.get("walking"))
        for side, f in (("left", 8), ("right", 32)):
            # On toe-off the ankle moves but the footprint must not.
            places = [np.array([x, y, z])-steps.rolled(0., 0., 0., yaw, pitch)
                      for x, y, z, yaw, pitch in gait["feet"][side][f:f+9]]
            self.assertLess(np.abs(np.array(places)[:, 1]).max(), 1e-8)
            self.assertLess(np.ptp(places, axis=0).max(), 1e-8)

    def test_marching_steps_are_longer_than_the_ends_and_slow_steps_shorter(self):
        lengths = []
        for end in (155, 260):
            gait = go(pose(0, move="walk"), pose(end, z=4.))[0]["gait"][0]
            z = [gait["feet"][side][f+3][2] for side, f in gait["falls"][:-1]]
            stride = np.diff([0., *z])
            self.assertTrue(.39 <= stride[0] <= .51 and .39 <= stride[-1] <= .51, stride)
            lengths.append(np.median(stride[1:-1]))
        self.assertAlmostEqual(lengths[0], .61, delta=.045)
        self.assertLess(lengths[1], lengths[0])

    def test_last_step_skims_the_floor(self):
        side, land = self.falls[-1]
        y = np.array(self.gait["feet"][side])[land-10:land, 1]
        self.assertTrue(.005 < y.max() < .036, y)

    def test_body_over_the_stance_and_the_stand_afterwards(self):
        import motion_keys
        import motion_keys_solve as solver
        sk = solver.skeleton(77)
        for upright in (True, False):
            args = dict(poses=[pose(0, move="walk"), pose(155, z=4.), pose(205, z=4.)],
                        layers=dict(alive=0, upright=upright))
            planned, _, source = motion_keys.walked(args, None, 206)
            r, p = motion_keys.solved(args, planned, None, 206, source, sk, lambda *a: None)[2][:2]
            g, xyz = solver.forward(r, p, sk, solver.offsets_of(sk))
            hip, knee, ankle = solver.SIDES["left"]["leg"]
            u, v = xyz[:, knee]-xyz[:, hip], xyz[:, ankle]-xyz[:, knee]
            bend = np.degrees(np.arccos((u*v).sum(1)/np.linalg.norm(u, axis=1)/np.linalg.norm(v, axis=1)))
            if upright:
                self.assertLess(bend[-20:].max(), 5.)
            else:
                self.assertGreater(bend[-1], 10.)
            self.assertLess(np.ptp(xyz[155:, ankle], axis=0).max(), .0005)
            (side, a), (_, b) = planned["gait"][0]["falls"][2:4]
            mid = (a+b)//2
            self.assertGreater(g[mid, 0, 1, 0]*steps.SIDES[side], .025)
            self.assertLess(g[mid, 3, 1, 0]*steps.SIDES[side], -.015)
            self.assertGreater(np.ptp(g[a:b, 3, 1, 2]), .045)
            self.assertLess(np.ptp(g[a:b, 6, 1, 2]), .03)

    def test_trunk_fill_does_not_claim_an_interpolated_turn(self):
        import motion_keys
        rows = [pose(0, move="walk"), dict(frame=70, spine=dict(leanDegrees=8., twistDegrees=3.)),
                pose(155, z=4.), pose(185, z=4., spine=dict(twistDegrees=10.))]
        poses = motion_keys.walked(dict(poses=rows, _writtenTwists=[185]), None, 186)[0]["poses"]
        self.assertTrue(any(abs(p.get("spine", {}).get("twistDegrees", 0)) > 4 for p in poses if p["frame"] < 155))

    def test_a_twist_where_the_feet_settle_belongs_to_the_arrival(self):
        rows = [pose(0, move="walk"), pose(80, z=2.3, move="walk", spine=dict(twistDegrees=0.)),
                pose(88, z=2.32), pose(130, z=2.32, spine=dict(twistDegrees=14.))]
        poses = go(*rows)[0]["poses"]
        self.assertTrue(any(abs(p.get("spine", {}).get("twistDegrees", 0)) > 4 for p in poses if p["frame"] < 80))
        self.assertEqual(next(p for p in poses if p["frame"] == 80)["spine"]["twistDegrees"], 0.)

    def test_no_extra_rise_while_reaching_down_at_arrival(self):
        import motion_keys
        rows = [pose(0, move="walk"), pose(100, z=2., rightHand=dict(position=[-.2, .86, 2.3])),
                pose(145, z=2.)]
        gait = motion_keys.walked(dict(poses=rows), None, 146)[0]["gait"][0]
        self.assertTrue(gait.get("walking"))
        self.assertNotIn("standUntil", gait)

    def test_written_landings_keep_their_places_and_old_rules_keep_their_clock(self):
        with rules.by(63):
            old = go(pose(0, move="walk"), pose(155, z=4.))[0]["gait"][0]
        self.assertEqual([f for _, f in old["falls"]], [19, 39, 58, 78, 98, 117, 137, 153])
        asked = go(pose(0, move="walk", steps=8), pose(155, z=4.))[0]["gait"][0]
        self.assertEqual([s for s, _ in old["falls"]], [s for s, _ in asked["falls"]])
        for (side, f), (_, g) in zip(old["falls"], asked["falls"]):
            np.testing.assert_allclose(old["feet"][side][min(155, f+3)][:3], asked["feet"][side][min(155, g+3)][:3], atol=1e-6)


class Forgotten(KeyTests):
    def test_who_writes_a_way_without_steps_hears_of_move(self):
        """Both feet stayed 2 m behind, and the answer said only to move the pelvis or the target."""
        way = lambda *rows, **first: [dict(frame=f, pelvis=dict(position=[0, 1.008, z]), **(first if not f else {})) for f, z in rows]      # noqa: E731
        keys = self.author(poses=way((0, 0), (90, 2.)))[0]["keys"]
        self.assertFalse(keys["passed"])
        self.assertIn("No steps from frame 0 to 90, although the body travels 2.0 m", keys["warnings"][0])
        self.assertIn('"move":"walk" in the pose at frame 0', keys["warnings"][0])
        self.assertNotIn("out of reach", str(keys["warnings"]))
        keys = self.author(poses=way((0, 0), (40, 2.), (90, 4.)))[0]["keys"]
        self.assertIn('although the body travels 4.0 m: the feet stay where they stand. Write "move":"walk" in the poses at frame 0 and 40', keys["warnings"][0])
        # What it says helps.
        self.assertTrue(self.author(poses=way((0, 0), (90, 2.), move="walk"))[0]["keys"]["passed"])
        # Who leans out over feet that are written hears of the reach as before.
        poses = way((0, 0), (90, .6))
        poses[1]["leftFoot"] = dict(position=[.1, 0, 0])
        self.assertIn("out of reach", str(self.author(poses=poses)[0]["keys"]["warnings"]))


class Arrivals(KeyTests):
    def test_a_hand_that_sets_out_before_the_walk_ends_only_has_to_reach_its_place(self):
        """The body brakes longer than it used to. Nine frames before the end the hand was 2.6 cm short of a point on its way that nobody wrote, and the take failed."""
        at = dict(rightHand=dict(position=[-.2, 1.3, 2.75]))
        poses = [dict(frame=0, move="walk", pelvis=dict(position=[0, 1.008, 0])), dict(frame=80, pelvis=dict(position=[0, 1.008, 2.3]), **at), dict(frame=150, **at)]
        keys = self.author(poses=poses)[0]["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertEqual([row for row in keys["reach"] if row["maxShortfallMetres"] > .02], [])
        # The place itself is measured as strictly as ever, and so is a hand that holds something on the way.
        far = dict(rightHand=dict(position=[-.2, 1.3, 3.3]))
        self.assertFalse(self.author(poses=[poses[0], dict(poses[1], **far), dict(poses[2], **far)])[0]["keys"]["passed"])
        hold = [dict(joint="right-hand", startFrame=60, endFrame=70)]
        self.assertFalse(solver.under_way(dict(poses=poses), hold, "right-hand", 66, 78))
        self.assertTrue(solver.under_way(dict(poses=poses), [], "right-hand", 66, 78))
        self.assertFalse(solver.under_way(dict(poses=poses), [], "right-hand", 66, 81))
        # Between two places it is on its way, too. Where it is to stay it has to.
        there = [dict(frame=60, **at), dict(frame=100, rightHand=dict(position=[-.2, 1.3, 2.3]))]
        self.assertTrue(solver.under_way(dict(poses=there), [], "right-hand", 70, 80))
        self.assertFalse(solver.under_way(dict(poses=[there[0], dict(there[0], frame=100)]), [], "right-hand", 70, 80))
        with rules.by(63):
            self.assertFalse(solver.under_way(dict(poses=poses), [], "right-hand", 66, 78))


if __name__ == "__main__":
    unittest.main()
