"""Idle hands on a bend, on the breath and in a pair."""
import unittest

import numpy as np

import motion_alive
import motion_idle
import motion_keys
import motion_keys_solve as solver
import motion_rules
import test_motion_keys


def bend(point=(.26, .82, .08)):
    return dict(poses=[dict(frame=f, pelvis=dict(position=[0, 1.008, 0], pitchDegrees=p),
                            leftHand=dict(position=list(point))) for f, p in ((0, 0), (30, 50), (60, 0))],
                layers=dict(alive=0))


def stepped(args):
    return motion_keys.walked(args, None, 61)[0]


def life(poses, alive=.6, **more):
    args = dict(poses=poses, layers=dict(alive=alive))
    track = motion_alive.Life(dict(args, **more), 121)
    zero = np.zeros(121)
    track.pelvis(np.zeros((121, 3)), np.zeros((121, 3)))
    track.torso(zero, zero, zero)
    return track


def drift(track, side="left"):
    zero = np.zeros(121)
    chest = np.tile(np.eye(3), (121, 1, 1)), np.zeros((121, 3))
    point = np.tile([.26 if side == "left" else -.26, .82, .08], (121, 1))
    return track.hand(side, point, chest, zero, zero)[0]-point


def waiting():
    return [dict(frame=f, leftHand=dict(position=[.26, .82, .08])) for f in (0, 60, 120)]


class BendTests(unittest.TestCase):
    def test_repeated_world_point_while_pelvis_drops(self):
        args = bend([.31, .82, .08])
        args["poses"][1]["pelvis"]["position"][1] = .90
        self.assertGreater(stepped(args)["poses"][1]["leftHand"]["position"][2], .25)

    def test_contact_role_and_purpose_can_belong_to_the_other_hand(self):
        for detail in (dict(role="contact"), dict(purpose="右手拿杯子")):
            args = bend()
            args["poses"][1].update(rightHand=dict(position=[-.35, .65, .41], fingers="grip"), **detail)
            self.assertGreater(stepped(args)["poses"][1]["leftHand"]["position"][2], .25)

    def test_keep_a_deliberate_move_even_when_both_endpoints_are_near_rest(self):
        args = bend([.25, .82, .08])
        args["poses"][1]["leftHand"]["position"] = [.36, .82, .08]
        self.assertEqual(stepped(args)["poses"], args["poses"])

    def test_a_rail_a_check_and_a_held_object_protect_a_bent_wait(self):
        hold = dict(joint="left-hand", startFrame=0, endFrame=61)
        for field in (dict(contacts=[hold]), dict(taskChecks=dict(bodyTouches=[hold])),
                      dict(surfaceChecks=[dict(part="left-hand", startFrame=0, endFrame=61)]),
                      dict(targets=[dict(joint="left-hand", frame=30)]),
                      dict(objects=[dict(name="load", origin=[1., 1., 1.], held=[hold])]),
                      dict(obstacles=[dict(boxMin=[.25, .60, .20], boxMax=[.4, .65, .26])])):
            args = dict(bend([.24, .62, .23]), **field)
            for p in args["poses"]:
                p.update(pelvis=dict(position=[0, .74, 0], pitchDegrees=38), spine=dict(leanDegrees=23))
            self.assertEqual(stepped(args)["poses"], args["poses"])

    def test_whole_take_bent_with_a_moving_pelvis(self):
        args = bend()
        for i, row in enumerate(args["poses"]):
            row.update(pelvis=dict(position=[0., .86+.04*i, 0.], pitchDegrees=25),
                       spine=dict(leanDegrees=28))
            row["leftHand"]["position"] = [.28, .68+.04*i, .08]
        for row in stepped(args)["poses"]:
            self.assertGreater(row["leftHand"]["position"][2], .25)

    def test_pelvis_space_and_the_other_hands_contact(self):
        args = bend()
        for row in args["poses"]:
            row["leftHand"] = dict(space="pelvis", position=[.28, -.18, .08], fingers="relaxed")
        args["poses"][1].update(role="contact", purpose="Right hand takes the cup",
                                rightHand=dict(position=[-.36, .55, .48], fingers="grip"))
        hand = stepped(args)["poses"][1]["leftHand"]
        self.assertEqual(hand.get("space", "world"), "world")
        self.assertGreater(hand["position"][2], .25)

    def test_loose_rest_and_a_nearby_solid(self):
        args = bend([.36, .82, .08])
        args["obstacles"] = [dict(boxMin=[.46, .70, .01], boxMax=[.60, .9, .15])]
        self.assertGreater(stepped(args)["poses"][1]["leftHand"]["position"][2], .25)

    def test_seated_hand_above_thigh_only_turns_the_elbow(self):
        args = bend()
        hand = dict(space="pelvis", position=[-.20, .08, .26], palm="down", fingers="relaxed")
        for row in args["poses"]:
            row.pop("leftHand")
            row.update(pelvis=dict(position=[0, .53, 0], pitchDegrees=14), spine=dict(leanDegrees=66, sideDegrees=11),
                       rightFoot=dict(position=[-.17, 0, .35]), rightHand=hand)
        result = stepped(args)["poses"][1]["rightHand"].copy()
        self.assertGreater(result.pop("swivelDegrees", 0), 0)
        self.assertEqual(result, hand)

    def test_explicit_breath_on_unwritten_arms(self):
        poses = [dict(frame=f, pelvis=dict(position=[0., 1., 0.])) for f in (0, 60, 120)]
        spec = dict(breath=dict(periodSeconds=4., amplitudeDegrees=1.5))
        top = np.zeros((121, 3))
        self.assertGreater(np.ptp(life(poses, layers=spec).hang("left", top)[:, 0]), .5)
        for layers in (dict(spec, alive=0), dict(breath=dict(amplitudeDegrees=0))):
            np.testing.assert_array_equal(life(poses, layers=layers).hang("left", top), 0.)

    def test_single_world_key_during_a_long_squat(self):
        poses = [dict(frame=0, leftHand=dict(relax=True)),
                 dict(frame=24, pelvis=dict(position=[-.10, .68, .35], pitchDegrees=40),
                      leftHand=dict(position=[.1, .70, .20])),
                 dict(frame=50, pelvis=dict(position=[-.12, .44, .5], pitchDegrees=42))]
        hand = stepped(dict(poses=poses))["poses"][1]["leftHand"]
        self.assertEqual(hand["position"], [.1, .7, .2])
        self.assertGreater(hand.get("swivelDegrees", 0), 0)

    def test_single_low_point_is_ambiguous(self):
        args = bend([.22, .62, .24])
        for i in (0, 2):
            args["poses"][i]["leftHand"] = dict(relax=True)
        args["poses"][1].update(pelvis=dict(position=[0, .72, 0], pitchDegrees=30),
                                spine=dict(leanDegrees=35))
        hand = stepped(args)["poses"][1]["leftHand"]
        self.assertEqual(hand["position"], [.22, .62, .24])
        self.assertGreater(hand.get("swivelDegrees", 0), 0)

    def test_body_balance_reach_and_explicit_elbow(self):
        for point in ([.13, .57, .12], [.17, .90, .08], [.18, 1., -.10], [.19, 1.12, -.21],
                      [.54, .85, .1], [.10, .72, .24]):
            args = bend(point)
            for row in stepped(args)["poses"]:
                self.assertEqual(row["leftHand"]["position"], list(point))
        for extra in (dict(leftHand=dict(position=[.41, .83, .08])),
                      dict(leftHand=dict(position=[.26, .82, .08], swivelDegrees=10)),
                      dict(purpose="Left hand balances"), dict(support=["left-hand@rail"])):
            args = bend()
            args["poses"][1].update(extra)
            self.assertEqual(stepped(args)["poses"], args["poses"])

    def test_other_hand_is_busy_only_after_both_arms_are_free(self):
        poses = [dict(frame=0, leftHand=dict(relax=True), rightHand=dict(relax=True)),
                 dict(frame=60, leftHand=dict(relax=True), rightHand=dict(relax=True)),
                 dict(frame=120, rightHand=dict(position=[-.3, .8, .4]))]
        track = life(poses, contacts=[dict(joint="right-hand", startFrame=100, endFrame=121)])
        swing = np.ones((121, 2))
        result = motion_idle.follow(track, "right", swing)
        self.assertLess(result[30, 0], 1.)
        np.testing.assert_array_equal(result[100:], swing[100:])

    def test_breath_during_a_long_wait_before_a_reach(self):
        rows = waiting()
        rows[-1]["leftHand"]["position"] = [.41, .98, .48]
        move = drift(life(rows))
        self.assertGreater(move[:60, 1].max(), .003)
        np.testing.assert_array_equal(move[60:], 0.)

    def test_release_trails_only_between_the_last_place_and_relax(self):
        pair = dict(leftHand=dict(position=[.24, .62, .3], palm="down"),
                    rightHand=dict(position=[-.24, .62, .3], palm="down"))
        poses = [dict(frame=f, **pair) for f in (0, 30)]
        poses.append(dict(frame=60, leftHand=dict(relax=True), rightHand=dict(relax=True)))
        track = life(poses)
        chest = np.tile(np.eye(3), (121, 1, 1)), np.zeros((121, 3))
        point = np.tile([-.24, .62, .3], (121, 1))
        point[:, 1] += np.clip((track.t-30)/100, 0., .3)

        def released(track):
            return track.hand("right", point, chest, np.zeros(121), np.zeros(121))[0]

        after = released(track)
        self.assertLess(after[45, 1], point[45, 1])
        np.testing.assert_array_equal(after[:31], point[:31])
        np.testing.assert_array_equal(after[60:], point[60:])
        held = dict(joint="right-hand", startFrame=25, endFrame=65)
        np.testing.assert_array_equal(released(life(poses, contacts=[held])), point)
        poses[1]["auto"] = True
        np.testing.assert_array_equal(released(life(poses)), point)
        poses[1].pop("auto")
        poses[1]["rightHand"] = dict(space="panel", position=[0., 0., -.12])
        np.testing.assert_array_equal(released(life(poses)), point)


class IdleTests(test_motion_keys.KeyTests):
    def test_unoccupied_hand_in_a_deep_squat_and_receipt(self):
        poses = []
        for f, y, pitch, lean, point in ((0, .53, 20, 43, [.20, .34, .30]),
                                         (12, .50, 22, 46, [.20, .34, .30]),
                                         (24, .60, 18, 34, [.24, .45, .28])):
            poses.append(dict(frame=f, pelvis=dict(position=[-.10, y, .08], yawDegrees=-15, pitchDegrees=pitch),
                              spine=dict(leanDegrees=lean), leftHand=dict(position=point),
                              leftFoot=dict(position=[.11, 0., 0.]), rightFoot=dict(position=[-.21, 0., .21])))
        args = dict(poses=poses, layers=dict(alive=.6))
        result, data, tracks = self.author(**args)
        self.assertIn("followed the shoulder", result["keys"]["idle"])
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        self.assertGreater(palm[12, 2], .40)
        self.assertLessEqual(palm[12, 2], .451)
        self.assertGreater(palm[12, 1], .12)
        motion_keys.verify(data, args, result)

    def test_bent_arm_follows_the_shoulder_and_the_receipt_replays(self):
        args = bend()
        result, data, tracks = self.author(**args)
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        self.assertGreater(palm[30, 2]-palm[0, 2], .25)
        self.assertEqual(result["keys"]["idle"], "Idle left hand at frame 30 followed the shoulder. Use contacts to keep the point fixed.")
        self.assertTrue(all(t["passed"] for t in result["keys"]["targets"]))
        motion_keys.verify(data, args, result)

    def test_written_or_measured_points_stay(self):
        for field in (dict(contacts=[dict(joint="left-hand", startFrame=0, endFrame=61)]),
                      dict(objects=[dict(name="bag", origin=[.3, .82, .08])]),
                      dict(objects=[dict(name="bag", held=[dict(joint="left-hand", startFrame=20, endFrame=40)])]),
                      dict(obstacles=[dict(boxMin=[.34, .7, 0], boxMax=[.5, 1., .3])]),
                      dict(surfaceChecks=[dict(part="left-hand", startFrame=25, endFrame=35)]),
                      dict(taskChecks=dict(places=[dict(joint="left-hand", frame=30)])),
                      dict(targets=[dict(joint="left-hand", frame=30)])):
            args = dict(bend(), **field)
            self.assertEqual(stepped(args)["poses"], args["poses"])
        for extra in (dict(role="contact"), dict(purpose="press a button"), dict(support=["left-hand"]),
                      dict(leftHand=dict(position=[.31, .82, .08])), dict(leftHand=dict(position=[.26, .82, .08], palm="down"))):
            args = bend()
            args["poses"][1].update(extra)
            self.assertEqual(stepped(args)["poses"], args["poses"])
        for point in ([.18, 1., 0], [.14, 1., -.24], [.2, 1.3, .31], [.2, 1.6, -.17]):
            args = bend(point)
            self.assertEqual(stepped(args)["poses"], args["poses"])

    def test_turned_scaled_right_hand_and_consecutive_bends(self):
        poses = [dict(frame=f, pelvis=dict(position=[0., 2.016, 0.], yawDegrees=90, pitchDegrees=a),
                      rightHand=dict(position=[.16, 1.64, .52])) for f, a in ((0, 45), (15, 40), (60, 0))]
        result = stepped(dict(poses=poses, characterScale=2.))
        self.assertIn("right hand at frames 0, 15", result["idleReport"])
        self.assertGreater(result["poses"][0]["rightHand"]["position"][0], .3)
        self.assertEqual(poses[0]["rightHand"]["position"], [.16, 1.64, .52])

    def test_written_hand_breathes_between_targets(self):
        track = life(waiting())
        move = drift(track)
        self.assertGreater(move[:, 1].max(), .003)
        self.assertLessEqual(np.linalg.norm(move, axis=1).max(), .01)
        np.testing.assert_array_equal(move[[0, 60, 120]], 0.)
        self.assertGreater(np.corrcoef(move[:, 1], track.inhale)[0, 1], .5)

    def test_written_targets_on_the_saved_motion(self):
        args = dict(poses=waiting(), layers=dict(alive=.6))
        result, data, tracks = self.author(**args)
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        np.testing.assert_allclose(palm[[0, 60, 120]], np.tile([.26, .82, .08], (3, 1)), atol=.001)
        self.assertGreater(np.ptp(palm[:, 1]), .005)
        motion_keys.verify(data, args, result)

    def test_two_hands_carry_as_one(self):
        poses = [dict(frame=f, leftHand=dict(space="box", position=[.26, 0, 0]),
                      rightHand=dict(space="box", position=[-.26, 0, 0])) for f in (0, 60, 120)]
        obj = dict(name="box", held=[dict(joint="chest", startFrame=0, endFrame=121)])
        track = life(poses, objects=[obj])
        self.assertGreater(drift(track).max(), .003)
        np.testing.assert_allclose(drift(track), drift(track, "right"), atol=1e-12)

    def test_a_bent_wait_without_upright_reference_keeps_its_target(self):
        args = bend([.24, .62, .23])
        for p in args["poses"]:
            p.update(pelvis=dict(position=[0, .74, 0], pitchDegrees=38), spine=dict(leanDegrees=23))
        rows = stepped(args)["poses"]
        for p in rows:
            self.assertEqual(p["leftHand"]["position"], [.24, .62, .23])
            self.assertGreater(p["leftHand"].get("swivelDegrees", 0), 0)

    def test_life_off_contacts_and_checks(self):
        hold = dict(joint="left-hand", startFrame=0, endFrame=121)
        for extra in (dict(alive=0), dict(contacts=[hold]), dict(taskChecks=dict(touches=[hold])),
                      dict(surfaceChecks=[dict(part="left-hand", startFrame=0, endFrame=121)]),
                      dict(objects=[dict(name="cup", held=[hold])], taskChecks=dict(supports=[dict(object="cup", surface="table", startFrame=0, endFrame=121)]))):
            np.testing.assert_array_equal(drift(life(waiting(), **extra)), 0.)

    def test_a_surface_beside_the_hand_and_an_object_that_passes(self):
        box = dict(boxMin=[.29, .7, .05], boxMax=[.4, 1., .2])
        np.testing.assert_array_equal(drift(life(waiting(), obstacles=[box])), 0.)
        obj = dict(name="block", keys=[dict(frame=0, position=[1., .82, .08]), dict(frame=60, position=[.29, .82, .08])])
        np.testing.assert_array_equal(drift(life(waiting(), objects=[obj])), 0.)
        self.assertGreater(drift(life(waiting(), objects=[dict(name="block", origin=[2., 1., 1.])])).max(), .003)

    def test_a_written_breath_and_its_off_switch(self):
        layers = dict(alive=.6, breath=dict(periodSeconds=2))
        move = drift(life(waiting(), layers=layers))
        self.assertGreater(move[24, 1], .005)
        self.assertLess(move[52, 1], 0.)
        np.testing.assert_array_equal(drift(life(waiting(), layers=dict(layers, alive=0))), 0.)

    def test_step_leads_and_the_loop_closes(self):
        import motion_idle
        poses = [dict(frame=f, pelvis=dict(position=[0., 1., 0.])) for f in (0, 60, 120)]
        track = life(poses, gait=[dict(startFrame=10, endFrame=100, falls=[("right", 30)])])
        swing = np.zeros((121, 2))
        swing[117] = 12.
        np.testing.assert_array_equal(motion_idle.follow(track, "right", swing.copy()), swing)
        late = motion_idle.follow(track, "left", swing.copy())
        self.assertIn(late[:, 0].argmax(), range(4))
        np.testing.assert_array_equal(late[0], late[-1])

    def test_a_side_step_or_a_turn_across_zero(self):
        import motion_idle
        for start, end, first in ((dict(position=[0., 1., 0.]), dict(position=[-.3, 1., 0.]), "right"),
                                  (dict(yawDegrees=350), dict(yawDegrees=10), "left")):
            track = life([dict(frame=0, pelvis=start), dict(frame=120, pelvis=end)])
            swing = np.ones((121, 2))
            np.testing.assert_array_equal(motion_idle.follow(track, first, swing.copy()), swing)

    def test_turn_leads_with_the_turning_side(self):
        import motion_idle
        for yaw, second in ((45, "right"), (-45, "left")):
            poses = [dict(frame=f, pelvis=dict(yawDegrees=y), leftHand=dict(relax=True), rightHand=dict(relax=True))
                     for f, y in ((0, 0), (120, yaw))]
            swing = np.zeros((121, 2))
            swing[50] = 10.
            for side in ("left", "right"):
                after = motion_idle.follow(life(poses), side, swing.copy())
                if side == second:
                    self.assertIn(after[:, 0].argmax(), range(53, 57))
                    self.assertTrue(7.5 <= after.max() <= 9.)
                else:
                    np.testing.assert_array_equal(after, swing)

    def test_jumps_pushes_and_written_pairs_stay_together(self):
        import motion_idle
        swing = np.arange(242.).reshape(121, 2)
        for pose in (dict(move="jump"), dict(support=["left-hand", "right-hand"]),
                     dict(leftHand=dict(position=[.2, 1., .3]), rightHand=dict(position=[-.2, 1., .3]))):
            for side in ("left", "right"):
                np.testing.assert_array_equal(motion_idle.follow(life([dict(frame=0, **pose)]), side, swing.copy()), swing)

    def test_older_rules_keep_the_points_and_the_clock(self):
        with motion_rules.by(63):
            self.assertEqual(stepped(bend())["poses"], bend()["poses"])
            np.testing.assert_array_equal(drift(life(waiting())), 0.)
            top = np.zeros((121, 3))
            track = life([dict(frame=0)])
            with motion_rules.by(62):
                old = track.hang("right", top)
            np.testing.assert_array_equal(track.hang("right", top), old)

    def test_old_receipt_and_channels_still_match(self):
        args = dict(bend(), layers=dict(alive=.6))
        with motion_rules.by(62):
            _, before, _ = self.author(**args)
        with motion_rules.by(63):
            result, data, _ = self.author(**args)
        for key in ("local_rot_mats", "root_positions"):
            np.testing.assert_array_equal(data[key], before[key])
        self.assertNotIn("idle", result["keys"])
        motion_keys.verify(data, args, result)
