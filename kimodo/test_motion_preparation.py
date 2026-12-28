"""Check the delivered hands and head on a flat floor."""
import unittest

import numpy as np

import motion_keys as keys
import motion_keys_solve as solver
import motion_rules as rules
from test_motion_steps import pose


def solve(poses, **more):
    args = dict(poses=poses, **more)
    n, sk = keys.length(args), solver.skeleton(77)
    stepped, notes, sourced = keys.walked(args, None, n)
    solver.SOLVED.clear()
    r, p, _, detours, _ = solver.solve(stepped, None, n, sourced)
    data = dict(local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
    solver.SOLVED.clear()
    tracks = solver.replay(data, sk)
    trace = solver.trace(stepped, None, n, sourced, tracks, detours)
    return tracks, solver.report(stepped, data, sk, trace), stepped, notes


class PreparationTests(unittest.TestCase):
    def test_two_steps_fit_if_the_right_foot_opens_the_turn(self):
        poses = [pose(0, move="walk"), pose(28, z=.57, yaw=60)]
        tracks, report, stepped, notes = solve(poses)
        self.assertEqual(notes, [])
        self.assertEqual(stepped["gait"][0]["falls"], [["right", 14], ["left", 26]])
        self.assertTrue(report["passed"], report["warnings"])
        self.assertFalse(report["reach"])
        np.testing.assert_allclose(tracks["root_positions"][-1], [0., 1., .57], atol=.001)

    def test_the_walk_leaves_time_for_the_button(self):
        goal = [-.24, 1.36, 2.05]
        for at in (63, 70, 80, 120):
            with self.subTest(at=at):
                poses = [pose(0, move="walk"), pose(60, z=1.6), pose(at, z=1.6, rightHand=dict(position=goal)), pose(at+12, z=1.6)]
                with rules.by(5):
                    old, _, _, _ = solve(poses)
                tracks, report, step, notes = solve(poses)
                self.assertEqual(notes, [])
                self.assertTrue(report["passed"], report["warnings"])
                hand = solver.points(tracks, solver.skeleton(77), "right-hand")
                speed = np.linalg.norm(np.diff(hand, axis=0), axis=1)*solver.FPS
                self.assertEqual(np.flatnonzero(np.linalg.norm(hand-goal, axis=1) < .0001)[0], at)
                self.assertLess(speed.max(), rules.FINDINGS["hand_flies"].warning)
                np.testing.assert_array_equal(tracks["global_rot_mats"][:, 10:15], old["global_rot_mats"][:, 10:15])
                if at == 120:
                    np.testing.assert_array_equal(tracks["local_rot_mats"], old["local_rot_mats"])
                else:
                    self.assertNotIn("rightHand", next(p for p in step["poses"] if p["frame"] == 60))
                    swings = {p["frame"]: p["rightHand"]["position"] for p in step["poses"] if p.get("rightHand", {}).get("swings")}
                    self.assertEqual(list(swings), [16, 30] if at == 63 else [16, 30, 45])
                    if at == 70:
                        self.assertGreater(swings[45][2], 0.)   # No time to swing back behind the hips.

    def test_written_release_ends_the_swing_even_before_a_reach(self):
        poses = [pose(0, move="walk"), pose(60, z=1.6, rightHand=dict(relax=True, fingers="open")),
                 pose(63, z=1.6, rightHand=dict(position=[-.24, 1.36, 2.05]))]
        with rules.by(5):
            old = solve(poses)[0]
        tracks, _, step, _ = solve(poses)
        self.assertEqual(step["poses"][-2]["rightHand"], poses[1]["rightHand"])
        np.testing.assert_array_equal(tracks["local_rot_mats"], old["local_rot_mats"])

    def test_early_reach_keeps_the_opposite_hand_and_weight_on_time(self):
        for at in (63, 70, 80):
            poses = [pose(0, move="walk"), pose(60, z=1.6), pose(at, z=1.6, rightHand=dict(position=[-.24, 1.36, 2.05])),
                     pose(at+12, z=1.6)]
            with rules.by(5):
                old = solve(poses, layers=dict(alive=.6))[0]
            tracks = solve(poses, layers=dict(alive=.6))[0]
            np.testing.assert_array_equal(tracks["root_positions"], old["root_positions"])
            np.testing.assert_array_equal(tracks["global_rot_mats"][:, 11:15], old["global_rot_mats"][:, 11:15])

    def test_a_low_target_needs_the_lean_after_the_last_step(self):
        goal = [-.24, .84, 2.18]
        poses = [pose(0, move="walk"), pose(60, z=1.6),
                 pose(70, z=1.72, spine=dict(leanDegrees=35), rightHand=dict(position=goal))]
        with rules.by(5):
            old = solve(poses)[0]
        tracks, report, _, _ = solve(poses)
        np.testing.assert_array_equal(tracks["local_rot_mats"], old["local_rot_mats"])
        self.assertTrue(report["passed"], report["warnings"])

    def test_one_head_key_leaves_a_later_turn_and_reach_free(self):
        for turn in (True, False):
            with self.subTest(turn=turn):
                poses = [pose(0, head=dict(yawDegrees=0)), pose(15)]
                poses += ([pose(70, move="turn"), pose(110, yaw=90)] if turn else
                          [pose(70, rightHand=dict(relax=True)), pose(110, rightHand=dict(position=[-.45, 1.32, .4]))])
                layers = dict(alive=dict(head=1))
                with rules.by(5):
                    old = solve(poses, layers=layers)[0]
                tracks = solve(poses, layers=layers)[0]
                np.testing.assert_array_equal(tracks["local_rot_mats"][:16, 4:7], old["local_rot_mats"][:16, 4:7])
                r = tracks["global_rot_mats"]
                head = solver.inv(r[:, 3]) @ r[:, 6]
                yaw = np.degrees(np.arctan2(head[:, 0, 2], head[:, 2, 2]))
                self.assertGreater(yaw[85] if turn else -yaw[100], 15.)

    def test_a_written_look_keeps_both_neighbouring_poses(self):
        poses = [pose(0), pose(55), pose(70, head=dict(yawDegrees=24)), pose(85), pose(150)]
        layers = dict(alive=dict(head=1))
        with rules.by(5):
            old = solve(poses, layers=layers)[0]
        tracks = solve(poses, layers=layers)[0]
        neck = tracks["local_rot_mats"][:, 4:7]
        before = old["local_rot_mats"][:, 4:7]
        np.testing.assert_array_equal(neck[55:86], before[55:86])
        for at in (40, 110):
            self.assertGreater(np.max(abs(neck[at]-before[at])), .01)
        for at in (54, 86):
            self.assertLess(np.max(abs(neck[at]-before[at])), .02)

    def test_a_palm_can_miss_while_its_contact_passes(self):
        poses = [pose(0, rightHand=dict(position=[-.23, 1.2, .45], palm="outward")), pose(20)]
        tracks, report, _, _ = solve(poses, contacts=[dict(joint="right-hand", startFrame=0, endFrame=21)])
        held = next(row for row in report["contacts"] if row["joint"] == "right-hand")
        normal = -tracks["global_rot_mats"][10, solver.SIDES["right"]["arm"][3], :, 1]
        self.assertTrue(held["passed"] and report["passed"])
        self.assertAlmostEqual(held["palmDegrees"], np.degrees(np.arccos(-normal[0])), delta=.051)
        self.assertTrue(any("palm" in text and "frame 10" in text for text in report["warnings"]))
        self.assertTrue(all("palmDegrees" not in c for c in report["contacts"] if c["joint"].endswith("foot")))

    def test_position_takes_priority_but_the_original_direction_is_measured(self):
        hand = dict(position=[-.23, 1.56, .64], palm=[0, 0, 1])
        _, report, _, _ = solve([pose(0, rightHand=hand), pose(20)],
                                contacts=[dict(joint="right-hand", startFrame=0, endFrame=21)])
        held = next(row for row in report["contacts"] if row["joint"] == "right-hand")
        self.assertTrue(report["passed"], report["warnings"])
        self.assertAlmostEqual(held["maxDriftMetres"], .00793, delta=.0001)
        self.assertAlmostEqual(held["palmDegrees"], 19.8, delta=.1)
        self.assertFalse(any("palm" in text for text in report["warnings"]))

    def test_contact_between_keys_inherits_the_written_palm_until_release(self):
        hand = dict(position=[-.23, 1.2, .45], palm="down")
        poses = [pose(0, rightHand=hand), pose(20, rightHand=hand), pose(35, rightHand=dict(relax=True)), pose(50)]
        contacts = [dict(joint="right-hand", startFrame=a, endFrame=b) for a, b in ((5, 16), (40, 46))]
        tracks, report, _, _ = solve(poses, contacts=contacts)
        first, last = [row for row in report["contacts"] if row["joint"] == "right-hand"]
        normal = -tracks["global_rot_mats"][10, solver.SIDES["right"]["arm"][3], :, 1]
        self.assertAlmostEqual(first["palmDegrees"], np.degrees(np.arccos(-normal[1])), delta=.051)
        self.assertNotIn("palmDegrees", last)

    def test_the_wish_turns_with_the_door(self):
        door = dict(name="door", origin=[.7, 0, .42], keys=[dict(frame=0, degrees=0), dict(frame=20, degrees=15)])
        hand = dict(position=[-.55, 1.1, 0], space="door", palm=[0, 0, 2])
        poses = [pose(0, leftHand=hand), pose(20, leftHand=hand)]
        tracks, report, _, _ = solve(poses, objects=[door], contacts=[dict(joint="left-hand", object="door", startFrame=0, endFrame=20)])
        held = next(row for row in report["contacts"] if row["joint"] == "left-hand")
        self.assertEqual(held["palmFrame"], 10)
        normal = -tracks["global_rot_mats"][10, solver.SIDES["left"]["arm"][3], :, 1]
        wish = solver.tracks_of(dict(objects=[door]), 21)["door"][0][10, :, 2]
        self.assertAlmostEqual(held["palmDegrees"], np.degrees(np.arccos(np.clip(normal @ wish, -1., 1.))), delta=.051)

    def test_replay_uses_the_receipt_rule_and_checks_the_measured_palm(self):
        args = dict(poses=[pose(0, move="walk", head=dict(yawDegrees=0)), pose(60, z=1.6),
                           pose(63, z=1.6, rightHand=dict(position=[-.24, 1.36, 2.05], palm="down")), pose(79, z=1.6)],
                    layers=dict(alive=dict(head=1)), contacts=[dict(joint="right-hand", startFrame=63, endFrame=80)])
        sk = solver.skeleton(77)
        for rule in (5, rules.NOW):
            with rules.by(rule):
                stepped, notes, src = keys.walked(args, None, 80)
                r, p, _, detours, _ = solver.solve(stepped, None, 80, src)
                data = dict(local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
                report = keys.assess(args, stepped, notes, data, sk, None, src, detours)
                report["pins"], report["segments"] = keys.pins("take", args, 80)
                report["fewerPins"] = keys.fewer(report["pins"], args, solver.replay(data, sk), sk)
            solver.SOLVED.clear()
            held = next(row for row in report["contacts"] if row["joint"] == "right-hand")
            self.assertEqual("palmDegrees" in held, rule == rules.NOW)
            self.assertEqual(keys.verify(data, args, dict(keys=report))["passed"], report["passed"])
            if rule == rules.NOW:
                held["palmDegrees"] += 10
                with self.assertRaisesRegex(ValueError, "Contacts"):
                    keys.verify(data, args, dict(keys=report), new=True)
