"""Check the delivered hands and head on a flat floor."""
import unittest
from unittest.mock import patch

import numpy as np

import motion_idle
import motion_keys as keys
import motion_keys_solve as solver
import motion_rules as rules
from test_motion_keys import older_legs
from test_motion_steps import pose


def solve(poses, *, now=False, **more):
    """These takes are held against rules 5 to the last bit, up to rules 63. Since 64 a walk starts, swings and stops as recorded people do: now=True."""
    if not now and rules.rule() > 63:
        with rules.by(63):
            return solve(poses, **more)
    args = dict(poses=poses, **more)
    n, sk = keys.length(args), solver.skeleton(77)
    stepped, notes, sourced = keys.walked(args, None, n)
    r, p, _, detours, _ = solver.solve(stepped, None, n, sourced)
    data = dict(local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
    tracks = solver.replay(data, sk)
    trace = solver.trace(stepped, None, n, sourced, tracks, detours)
    return tracks, solver.report(stepped, data, sk, trace), stepped, notes


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(older_legs())

    def test_two_steps_fit_if_the_right_foot_opens_the_turn(self):
        for count in ({}, dict(steps=2)):
            with self.subTest(count=count):
                poses = [pose(0, move="walk", **count), pose(28, z=.57, yaw=60)]
                tracks, report, stepped, notes = solve(poses)
                self.assertEqual(notes, [])
                self.assertEqual(stepped["gait"][0]["falls"], [["right", 14], ["left", 26]])
                self.assertTrue(report["passed"], report["warnings"])
                self.assertFalse(report["reach"])
                np.testing.assert_allclose(tracks["root_positions"][-1], [0., 1., .57], atol=.001)

    def test_either_foot_can_be_planted_before_the_walk_ends(self):
        poses = [pose(0, move="walk", steps=4), pose(60, z=1.6), pose(90, z=1.6)]
        for side in ("left", "right"):
            with self.subTest(side=side):
                contacts = [dict(joint=side+"-foot", startFrame=55, endFrame=91)]
                with rules.by(5):
                    old, before, _, _ = solve(poses, contacts=contacts)
                tracks, report, stepped, notes = solve(poses, contacts=contacts)
                self.assertEqual(notes, [])
                self.assertTrue(report["passed"], report["warnings"])
                falls = stepped["gait"][0]["falls"]
                self.assertEqual([s for s, f in falls][::2], [side, side])
                self.assertEqual(len(falls), 4)
                self.assertEqual(before["passed"], side == "right")
                if before["passed"]:
                    np.testing.assert_array_equal(tracks["local_rot_mats"], old["local_rot_mats"])

    def test_the_hand_is_there_in_time_on_the_walk_of_today(self):
        goal = [-.24, 1.36, 2.05]
        for at in (63, 70, 80, 120):
            with self.subTest(at=at):
                poses = [pose(0, move="walk"), pose(60, z=1.6), pose(at, z=1.6, rightHand=dict(position=goal)), pose(at+12, z=1.6)]
                tracks, report, _, _ = solve(poses, now=True)
                self.assertTrue(report["passed"], report["warnings"])
                hand = solver.points(tracks, solver.skeleton(77), "right-hand")
                self.assertLess(np.linalg.norm(hand[at]-goal), .005)
                self.assertLess((np.linalg.norm(np.diff(hand, axis=0), axis=1)*solver.FPS).max(), 5.)
        # A hold at the stop, a low place after the last step and a foot that is planted early do not fail it either.
        for poses, more in (([pose(0, move="walk"), pose(60, z=1.6, ease="hold"), pose(85, z=1.6, rightHand=dict(position=[-.24, 1.36, 2.05]))], {}),
                            ([pose(0, move="walk", steps=4), pose(60, z=1.6), pose(90, z=1.6)], dict(contacts=[dict(joint="left-foot", startFrame=55, endFrame=91)]))):
            _, report, _, _ = solve(poses, now=True, **more)
            self.assertTrue(report["passed"], report["warnings"])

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
                if at >= 80:
                    np.testing.assert_array_equal(tracks["local_rot_mats"], old["local_rot_mats"])
                else:
                    self.assertNotIn("rightHand", next(p for p in step["poses"] if p["frame"] == 60))
                    swings = {p["frame"]: p["rightHand"]["position"] for p in step["poses"] if p.get("rightHand", {}).get("swings")}
                    self.assertEqual(list(swings), [16, 30] if at == 63 else [16, 30, 45])
                    if at == 70:
                        self.assertGreater(swings[45][2], 0.)   # No time to swing back behind the hips.

    def test_contact_start_is_the_deadline_even_if_the_key_is_later(self):
        goal = [-.24, 1.36, 2.05]
        poses = [pose(0, move="walk"), pose(60, z=1.6), pose(90, z=1.6, rightHand=dict(position=goal))]
        tracks, report, _, _ = solve(poses, contacts=[dict(joint="right-hand", startFrame=63, endFrame=91)])
        hand = solver.points(tracks, solver.skeleton(77), "right-hand")
        self.assertTrue(report["passed"], report["warnings"])
        self.assertLess(np.linalg.norm(hand[63]-goal), .001)
        self.assertLess(np.linalg.norm(np.diff(hand, axis=0), axis=1).max()*solver.FPS, rules.FINDINGS["hand_flies"].warning)

    def test_the_arm_swings_again_after_one_hand_target_on_the_way(self):
        goal = [-.25, 1.3, 1.1]
        # Halfway between landings, near a landing and on the landing itself.
        for at, extra in ((27, dict(layers=dict(alive=.6))), (30, {}), (36, {})):
            with self.subTest(at=at):
                poses = [pose(0, move="walk"), dict(frame=at, rightHand=dict(position=goal)), pose(90, z=2.6)]
                with rules.by(5):
                    old = solve(poses, **extra)[0]
                tracks, report, step, _ = solve(poses, **extra)
                hand = solver.points(tracks, solver.skeleton(77), "right-hand")
                np.testing.assert_allclose(hand[at], goal, atol=.0001)
                self.assertTrue(report["passed"], report["reach"])
                self.assertFalse(report["reach"])
                self.assertTrue(step["poses"][-1]["rightHand"]["relax"])
                np.testing.assert_array_equal(hand, solver.points(old, solver.skeleton(77), "right-hand"))

    def test_fingers_alone_leave_the_walking_arm_free(self):
        poses = [pose(0, move="walk"), dict(frame=30, rightHand=dict(fingers="grip")), pose(60, z=1.6)]
        with rules.by(5):
            old = solve(poses)[0]
        tracks, report, step, _ = solve(poses)
        self.assertEqual([p["frame"] for p in step["poses"] if "rightHand" in p], [16, 30, 45, 60])
        self.assertTrue(report["passed"], report["warnings"])
        np.testing.assert_array_equal(tracks["local_rot_mats"], old["local_rot_mats"])

    def test_fingers_at_the_stop_allow_the_arm_to_come_down(self):
        poses = [pose(0, move="walk"), pose(60, z=1.6, rightHand=dict(fingers="open"))]
        stepped, _, _ = keys.walked(dict(poses=poses), None, 61)
        self.assertTrue(any(p.get("rightHand", {}).get("swings") for p in stepped["poses"]))
        self.assertEqual(stepped["poses"][-1]["rightHand"], dict(fingers="open", relax=True))

    def test_a_hand_prepared_on_a_footfall_stays_placed_at_the_stop(self):
        ready = dict(space="pelvis", position=[-.22, .19, .28])
        poses = [pose(0, move="walk"), dict(frame=45, name="ready", rightHand=ready), pose(60, z=1.6),
                 pose(90, z=1.6, rightHand=dict(position=[-.24, 1.36, 2.05]))]
        _, report, step, _ = solve(poses)
        self.assertEqual([p["frame"] for p in step["poses"] if "rightHand" in p], [45, 90])
        self.assertEqual([t["frame"] for t in report["targets"] if t["joint"] == "right-hand"], [45, 90])
        self.assertIn(dict(frame=45, name="ready"), report["poses"])
        self.assertFalse(any(t["frame"] == 45 and t["joint"] != "right-hand" for t in report["targets"]))
        self.assertTrue(report["passed"], report["warnings"])

    def test_a_finger_change_and_a_grip_do_not_free_the_arm(self):
        hand = dict(position=[-.26, .2, .3], space="pelvis")
        for start, objects in (([pose(0, rightHand=hand)], []),
                               ([], [dict(name="bag", held=[dict(joint="right-hand", startFrame=0, endFrame=81, snap=True)])])):
            with self.subTest(objects=objects):
                poses = [*start, pose(20, move="walk", rightHand=dict(fingers="grip")), pose(80, z=1.6)]
                stepped, _, _ = keys.walked(dict(poses=poses, objects=objects), None, 81)
                self.assertFalse(any("rightHand" in p for p in stepped["poses"] if p["frame"] > 20))
                self.assertTrue(any(p.get("leftHand", {}).get("swings") for p in stepped["poses"]))

    def test_a_hold_at_the_stop_keeps_the_arm_down(self):
        poses = [pose(0, move="walk"), pose(60, z=1.6, ease="hold"),
                 pose(65, z=1.6, rightHand=dict(position=[-.24, 1.36, 2.05]))]
        with rules.by(5):
            old = solve(poses)[0]
        tracks = solve(poses)[0]
        np.testing.assert_array_equal(tracks["local_rot_mats"], old["local_rot_mats"])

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
            with patch.object(motion_idle, "follow", lambda life, side, swing: swing):          # Since rule 64 that arm trails the first step anyway.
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
        # Both arms return from the last swing to a release at 60. The free wrist
        # now stays in front during the lean. The reaching hand still arrives at 70.
        local, before = tracks["local_rot_mats"], old["local_rot_mats"]
        np.testing.assert_array_equal(local[:46], before[:46])
        np.testing.assert_array_equal(local[:, np.r_[:12, 15:39, 43:77]], before[:, np.r_[:12, 15:39, 43:77]])
        np.testing.assert_allclose(local[70, 39:43], before[70, 39:43], rtol=0, atol=1e-12)     # The last digit depends on the processor.
        for data, ahead in ((old, False), (tracks, True)):
            wrist = data["posed_joints"][70, 14]-data["posed_joints"][70, 12]
            self.assertEqual(wrist[2] > 0., ahead)
        np.testing.assert_allclose(solver.points(tracks, solver.skeleton(77), "right-hand")[70], goal, atol=.02)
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

    def test_a_long_look_and_the_path_between_head_keys_stay_written(self):
        for poses in ([pose(0, head=dict(lookAt=[1, 1.6, 1])), pose(150)],
                      [pose(0, head=dict(yawDegrees=45)), pose(150, head=dict(yawDegrees=45))],
                      [pose(0, head=dict(yawDegrees=76)), pose(15), pose(70, move="turn"), pose(110, yaw=90)],
                      [pose(0, head=dict(yawDegrees=45)), pose(20), pose(80, rightHand=dict(position=[-.35, 1.3, .4])),
                       pose(120), pose(150, head=dict(yawDegrees=-20))]):
            with self.subTest(poses=poses):
                layers = dict(alive=dict(head=.6))
                with rules.by(5):
                    old = solve(poses, layers=layers)[0]
                tracks = solve(poses, layers=layers)[0]
                np.testing.assert_array_equal(tracks["local_rot_mats"], old["local_rot_mats"])

    def test_a_palm_can_miss_while_its_contact_passes(self):
        poses = [pose(0, rightHand=dict(position=[-.23, 1.2, .45], palm="backward")), pose(20)]
        tracks, report, _, _ = solve(poses, contacts=[dict(joint="right-hand", startFrame=0, endFrame=21)])
        held = next(row for row in report["contacts"] if row["joint"] == "right-hand")
        normal = -tracks["global_rot_mats"][10, solver.SIDES["right"]["arm"][3], :, 1]
        self.assertTrue(held["passed"] and report["passed"])
        self.assertAlmostEqual(held["palmDegrees"], np.degrees(np.arccos(-normal[2])), delta=.051)
        messages = [text for text in report["warnings"] if "palm" in text]
        self.assertEqual(len(messages), 1)
        self.assertIn("frame 10", messages[0])
        self.assertTrue(all("palmDegrees" not in c for c in report["contacts"] if c["joint"].endswith("foot")))

    def test_a_contact_and_a_target_have_the_same_warning_limit(self):
        poses = [pose(0, rightHand=dict(position=[-.23, 1.2, .45], palm="outward")), pose(20)]
        _, report, _, _ = solve(poses, contacts=[dict(joint="right-hand", startFrame=0, endFrame=21)])
        held = next(row for row in report["contacts"] if row["joint"] == "right-hand")
        self.assertTrue(55 < held["palmDegrees"] < solver.PALM)
        self.assertFalse(any("palm" in text for text in report["warnings"]))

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

    def test_the_door_does_not_turn_a_world_direction(self):
        door = dict(name="door", origin=[-.23, 1.2, .45], keys=[dict(frame=0, degrees=0), dict(frame=20, degrees=60)])
        hand = dict(position=door["origin"], palm=[0, 0, 1])
        tracks, report, _, _ = solve([pose(0, rightHand=hand), pose(20)], objects=[door],
                                     contacts=[dict(joint="right-hand", object="door", startFrame=0, endFrame=21)])
        held = next(row for row in report["contacts"] if row["joint"] == "right-hand")
        normal = -tracks["global_rot_mats"][10, solver.SIDES["right"]["arm"][3], :, 1]
        self.assertAlmostEqual(held["palmDegrees"], np.degrees(np.arccos(normal[2])), delta=.051)

    def test_an_interrupted_replay_can_retry_even_if_another_request_replaces_the_cache(self):
        args = dict(poses=[pose(0), pose(20)])
        check = solver.Solver(args, None, 21, {})
        remember = solver.remember

        def replace(which, work):
            answer = remember(which, work)
            solver.SOLVED.clear()
            return answer

        with patch.object(solver, "SOLVED", {}):
            with patch.object(solver.Solver, "run", side_effect=InterruptedError), self.assertRaises(InterruptedError):
                check.solved_again()
            with patch.object(solver, "remember", side_effect=replace) as saved:
                result = check.solved_again()
            saved.assert_called_once()
            self.assertEqual(result.detours, [])
            self.assertIs(check.solved_again(), result)

    def test_replay_uses_the_receipt_rule_and_checks_the_measured_palm(self):
        args = dict(poses=[pose(0, move="walk", head=dict(yawDegrees=0)), pose(60, z=1.6),
                           pose(63, z=1.6, rightHand=dict(position=[-.24, 1.36, 2.05], palm="down")), pose(79, z=1.6)],
                    layers=dict(alive=dict(head=1)), contacts=[dict(joint="right-hand", startFrame=63, endFrame=80)])
        sk = solver.skeleton(77)
        for rule in (3, 5, rules.NOW):
            with rules.by(rule):
                stepped, notes, src = keys.walked(args, None, 80)
                r, p, _, detours, _ = solver.solve(stepped, None, 80, src)
                data = dict(local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
                report = keys.assess(args, stepped, notes, data, sk, None, src, detours)
                report["pins"], report["segments"] = keys.pins("take", args, 80)
                report["fewerPins"] = keys.fewer(report["pins"], args, solver.replay(data, sk), sk)
            held = next(row for row in report["contacts"] if row["joint"] == "right-hand")
            self.assertEqual("palmDegrees" in held, rule == rules.NOW)
            self.assertEqual(keys.verify(data, args, dict(keys=report))["passed"], report["passed"])
            if rule == rules.NOW:
                held["palmDegrees"] += 10
                with self.assertRaisesRegex(ValueError, "Contacts"):
                    keys.verify(data, args, dict(keys=report), new=True)
            self.assertEqual(rules.rule(), rules.NOW)
