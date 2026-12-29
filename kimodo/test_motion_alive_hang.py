"""Idle arms, measured back from the solved joint rotations."""
import unittest

import numpy as np

import motion_around
import motion_interaction
import motion_keys
import motion_keys_solve as solver
import motion_readback
import motion_rules


BOTH = ["left-foot@ground", "right-foot@ground"]
FREE = dict(leftHand=dict(relax=True), rightHand=dict(relax=True))


def bend(lean=60, pitch=45, height=.9, yaw=0, side=0, twist=0, size=1., **hands):
    return dict(pelvis=dict(position=[0, height*size, 0], pitchDegrees=pitch, yawDegrees=yaw),
                spine=dict(leanDegrees=lean, sideDegrees=side, twistDegrees=twist), support=BOTH, **hands)


def take(row, n=41, base=None, **more):
    poses = row if isinstance(row, list) else [dict(row, frame=f) for f in (0, n-1)]
    args = dict(poses=poses, frames=n, **more)
    if base is not None:
        args["base"] = {}
    stepped, _, sourced = motion_keys.walked(args, base, n)
    r, p = solver.solve(stepped, base, n, sourced)[:2]
    return motion_around.of_request(args, dict(local_rot_mats=r, root_positions=p), solver.skeleton(77))


def arm(stage, side):
    return stage.joint(side+"Hand")-stage.joint(side+"Arm")


class HangingTests(unittest.TestCase):
    def test_gravity_at_rest_even_without_drag(self):
        for lean, pitch in ((0, 0), (30, 20), (45, 40), (60, 45), (70, 60)):
            for live in (0, .6):
                with self.subTest(lean=lean, alive=live):
                    stage = take(bend(lean, pitch, **({} if live else FREE)), layers=dict(alive=live))
                    for side in ("Left", "Right"):
                        way = arm(stage, side)[25]
                        angle = motion_interaction.between(way, np.array([0., -1., 0.]))
                        self.assertTrue(4 < angle < 22, angle)
                        self.assertGreater(way[2], .01)

    def test_turn_tilt_style_and_scale(self):
        for size, style in ((.58, "tired"), (1.4, "heavy"), (1., "proud"), (1., "nervous")):
            with self.subTest(style=style):
                stage = take(bend(45, 45, 1., 118, 14, 22, size), characterScale=size, style={style: 1.}, layers=dict(alive=.5))
                for side in ("Left", "Right"):
                    way = arm(stage, side)[25]
                    self.assertLess(motion_interaction.between(way, np.array([0., -1., 0.])), 26.)
                    self.assertGreater(way @ solver.body(118)[:, 2], 0.)

    def test_floor_thigh_knee_and_seat(self):
        seat = dict(name="seat", boxMin=[-.38, .32, -.3], boxMax=[.38, .44, .27])
        for pose in (bend(40, 42, .48, **FREE), bend(60, 48, .63, **FREE),
                     dict(pose=dict(preset="crouch"), **FREE), dict(pose=dict(preset="seated"), support=["pelvis@seat"], **FREE)):
            sits = "pelvis@seat" in pose.get("support", ())
            with self.subTest(pose=pose):
                stage = take(pose, obstacles=[seat] if sits else [])
                for side in ("Left", "Right"):
                    elbow, wrist, tip, hip, knee, foot = (stage.joint(side+key) for key in ("ForeArm", "Hand", "HandMiddleEnd", "Leg", "Shin", "Foot"))
                    for a, b in ((elbow, wrist), (wrist, tip)):
                        self.assertGreater(motion_readback._apart(a, b, hip, knee).min(), .09)
                        self.assertGreater(motion_readback._apart(a, b, knee, foot).min(), .08)
                    for key in ("Hand", "HandIndexEnd", "HandMiddleEnd", "HandPinkyEnd"):
                        point = stage.joint(side+key)
                        self.assertGreaterEqual(point[:, 1].min(), 0.)
                        if sits:
                            self.assertGreater(solver.known(seat).distance(point).min(), .01)

    def test_bend_past_the_knees_and_return(self):
        rows = [dict(frame=f, **bend(lean, pitch, h, **FREE)) for f, lean, pitch, h in
                ((0, 0, 0, .98), (10, 0, 0, .98), (32, 60, 45, .55), (55, 60, 45, .55), (77, 0, 0, .98), (87, 0, 0, .98))]
        stage = take(rows, 88, layers=dict(alive=.6))
        for side in ("Left", "Right"):
            hand, tip, hip, knee = (stage.joint(side+part) for part in ("Hand", "HandMiddleEnd", "Leg", "Shin"))
            self.assertGreater(motion_readback._apart(hand, tip, hip, knee).min(), .09)
            self.assertGreater(tip[:, 1].min(), 0.)
            self.assertLess(tip[:, 1].min(), .12)
        self.assertLess(solver.angles(stage.local[:, [12, 13, 40, 41]]).max(), 14.)

    def test_equal_first_and_last_poses_are_no_loop_while_the_trunk_stays_bent(self):
        stand = dict(pelvis=dict(position=[0, .98, 0]), support=BOTH, **FREE)
        down = dict(frame=30, pelvis=dict(position=[0, .86, -.18], pitchDegrees=45), spine=dict(leanDegrees=50), support=BOTH, **FREE)
        for live in (0, .6):
            stage = take([dict(stand, frame=0), down, dict(stand, frame=59)], n=60, layers=dict(alive=live))
            for side in ("Left", "Right"):
                with self.subTest(alive=live, side=side):
                    angle = motion_interaction.between(arm(stage, side)[:8], np.array([0., -1., 0.]))
                    self.assertLess(angle.max(), 25)

    def test_shoulder_limits_lying_on_all_fours_and_inverted(self):
        for tilt, height in ((-90, .22), (90, .56), (175, 1.6), (-125, 1.6)):
            with self.subTest(pitch=tilt):
                stage = take(dict(bend(0, tilt, height, **FREE), support=[]))
                for (name, side), values in motion_interaction.angles(stage).items():
                    if name.startswith("shoulder") or name == "elbow":
                        self.assertLessEqual(values.max(), motion_rules.JOINTS[name]["limit"][1], (name, side))

    def test_flip_in_flight(self):
        rows = [dict(frame=f, pelvis=dict(position=[0, 1., 0], pitchDegrees=angle), **FREE)
                for f, angle in ((0, 0), (12, 0), (32, 180), (52, 360), (64, 360))]
        stage = take(rows, 65, ballistic=[dict(startFrame=12, endFrame=52)], layers=dict(alive=.6))
        self.assertLess(stage.turn("Chest")[32, 1, 1], -.9)
        for (region, side), angles in motion_interaction.angles(stage).items():
            if region.startswith("shoulder") or region == "elbow":
                self.assertLessEqual(angles.max(), motion_rules.JOINTS[region]["limit"][1], (region, side))
        self.assertFalse(motion_interaction._idle_arms(motion_interaction.Scene(stage), motion_interaction.Request(stage)))

    def test_quick_bow_has_follow_through_and_no_pop(self):
        rows = [dict(bend(lean, pitch, **FREE), frame=f) for f, lean, pitch in ((0, 0, 0), (12, 0, 0), (26, 50, 40), (50, 50, 40))]
        stage = take(rows, 51, layers=dict(alive=.6))
        way = arm(stage, "Left")
        self.assertGreater(np.ptp(way[12:34, 2]), .02)
        self.assertLess(solver.angles(stage.local[:, [12, 13, 40, 41]]).max(), 14.)
        pops = motion_interaction.flow(motion_interaction.Scene(stage), motion_interaction.Request(stage))
        self.assertFalse([r for r in pops if r.get("part", "").endswith("arm") and r["kind"] in ("single_frame_pop", "bone_spins")])

    def test_walk_and_run_keep_opposing_swings(self):
        for move, length in (("walk", 2.8), ("run", 10.)):
            with self.subTest(move=move):
                stage = take([dict(frame=0, move=move, pelvis=dict(position=[0, 1, 0])),
                              dict(frame=100, pelvis=dict(position=[0, 1, length]), **FREE)], 101, layers=dict(alive=.6))
                a, b = (arm(stage, side)[20:80, 2] for side in ("Left", "Right"))
                self.assertLess(np.corrcoef(a, b)[0, 1], -.5)
                self.assertGreater(np.ptp(a), .18)

    def test_clip_and_occupied_arm_keep_their_rotations(self):
        clip = take(bend(0, 0))
        bag = dict(name="bag", held=[dict(joint="left-hand", startFrame=0, endFrame=41, snap=True, hangs=True)])
        for kwargs in (dict(base=(clip.local, clip.root)), dict(leftHand=dict(position=[.24, .71, .43])),
                       dict(objects=[bag]), dict(leftHand=dict(fingers=dict(middle=1., ring=1., pinky=1.))),
                       dict(leftHand=dict(fingers="grip")), dict(contacts=[dict(joint="left-hand", startFrame=0, endFrame=41)])):
            row = bend(leftHand=kwargs.pop("leftHand", dict(relax=True)))
            with self.subTest(hand=row["leftHand"], extra=list(kwargs)):
                with motion_rules.by(5):
                    old = take(row, layers=dict(alive=.6), **kwargs)
                now = take(row, layers=dict(alive=.6), **kwargs)
                np.testing.assert_array_equal(now.local[:, 11:15], old.local[:, 11:15])
                self.assertNotIn("left-arm", [r["part"] for r in motion_interaction.flow(motion_interaction.Scene(now), motion_interaction.Request(now))
                                              if r["kind"] == "idle_arm"])

    def test_release_still_meets_the_written_hand(self):
        place = dict(position=[.26, .69, .58])
        rows = [dict(bend(leftHand=hand), frame=f) for f, hand in ((0, place), (20, place), (50, dict(relax=True)))]
        stage = take(rows, 60, layers=dict(alive=.6))
        np.testing.assert_allclose(stage.palms["left"][0][20], place["position"], atol=.01)
        self.assertGreater(arm(stage, "Left")[-1, 2], 0.)

    def test_reach_release_and_reach_again_while_bending(self):
        place = dict(space="pelvis", position=[-.28, .1, .28])
        for start, lean, pitch in ((0, 25, 0), (15, 45, 40)):
            with self.subTest(lean=lean, pitch=pitch):
                rows = [dict(bend(start, 0, .95, rightHand=place), frame=0),
                        dict(bend(lean, pitch, .95, rightHand=dict(relax=True)), frame=42),
                        dict(bend(start, 0, .95, rightHand=place), frame=84)]
                stage = take(rows, 85, layers=dict(alive=.6))
                stepped, _, sourced = motion_keys.walked(stage.args, None, stage.n)
                trace = solver.trace(stepped, None, stage.n, sourced, stage.tracks)
                self.assertLess(trace["clamps"]["right-hand"].max(), .001)
                hand = stage.palms["right"][0]
                self.assertLess(np.linalg.norm(np.diff(hand, 2, axis=0), axis=1).max(), .012)
                # There is time to hang freely before and after the middle key.
                free = take([dict(row, rightHand=dict(relax=True)) for row in rows], 85, layers=dict(alive=.6))
                np.testing.assert_allclose(hand[32:53], free.palms["right"][0][32:53], atol=.001)

    def test_old_bow_rejudged_only_under_six(self):
        with motion_rules.by(5):
            stage = take(bend(**FREE))
            self.assertAlmostEqual(motion_interaction.between(arm(stage, "Left")[20], np.array([0., -1., 0.])), 95., delta=1)
            old = motion_interaction.report(stage, every=True)
            self.assertNotIn("idle_arm", [r["kind"] for r in old["findings"]])
        report = motion_interaction.report(stage, every=True)
        bad = [r for r in report["findings"] if r["kind"] == "idle_arm"]
        self.assertEqual(len(bad), 2)
        self.assertIn("position", bad[0]["fix"])
        self.assertLess(report["scoreV2"], old["scoreV2"])
        self.assertEqual(report["score"], old["score"])


if __name__ == "__main__":
    unittest.main()
