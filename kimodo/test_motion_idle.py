"""Idle hands on a bend, on the breath and in a pair."""
import unittest
from unittest.mock import patch

import numpy as np

import motion_alive
import motion_idle
import motion_keys
import motion_keys_solve as solver
import motion_rules
import motion_ways
import test_motion_keys
from test_motion_way_path import pull


def bend(point=(.26, .82, .08)):
    return dict(poses=[dict(frame=f, pelvis=dict(position=[0, 1.008, 0], pitchDegrees=p),
                            leftHand=dict(position=list(point))) for f, p in ((0, 0), (30, 50), (60, 0))],
                layers=dict(alive=0))


def taking(args):
    """The right hand takes something meanwhile. Alone, a hand that comes to a place may well be the reach itself."""
    for row in args["poses"][1:-1]:
        row["rightHand"] = dict(position=[-.3, .5, .55], fingers="grip")
    return args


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

    def test_a_reach_is_not_idle(self):
        """Counter, shelf and floor with nothing modelled there, and hands written without fingers. The body bends, and then the place lies near a hanging hand."""
        rest, seen = dict(relax=True), 0
        for height in (.75, .3):
            for who in (("right",), ("left", "right")):
                hands = {side+"Hand": dict(position=[.22*solver.SIDES[side]["sign"], height, .45]) for side in who}
                free = {side+"Hand": rest for side in who}
                low = dict(pelvis=dict(position=[0, min(1., height+.3), -.15], pitchDegrees=35), spine=dict(leanDegrees=30))
                walk = {key: dict(position=[*hand["position"][:2], 2.4]) for key, hand in hands.items()}
                for name, poses in dict(
                        auto=[dict(frame=0, way="auto", **free), dict(frame=40, **hands), dict(frame=70, **hands), dict(frame=100, **free)],
                        written=[dict(frame=0, **free), dict(frame=40, **low, **hands), dict(frame=70, **low, **hands), dict(frame=100, **free)],
                        walked=[dict(frame=0, way="auto", **free), dict(frame=120, **walk), dict(frame=150, **free)],
                        **{way: [dict(frame=0), dict(frame=45, way=way, **hands), dict(frame=90, **free)] for way in ("bend", "squat", "kneel")}).items():
                    with self.subTest(name, height=height, hands=who):
                        args = motion_keys.prepared(dict(poses=poses, layers=dict(alive=0)))
                        filled, rows = motion_keys.chosen(args)
                        seen += any(row.get("done") for row in rows or ())
                        self.assertNotIn("_idlePoses", motion_keys.walked(filled, None, motion_keys.length(filled))[0])
        self.assertEqual(seen, 20)                               # All but the four whose body is written.

    def test_the_advice_of_the_engine_keeps_the_hand_in_its_place(self):
        """Whoever pastes what the engine offers gets a written body, and the place may lie near the hip then."""
        tried = 0
        for x, y, z in ((.6, .8, -.3), (-.2, .8, 0.), (-.35, .8, .15), (-.6, .8, .75), (.4, .8, -.45)):
            hand = dict(rightHand=dict(position=[x, y, z]))
            args = motion_keys.prepared(dict(poses=[dict(frame=0), dict(frame=60, **hand), dict(frame=90, **hand), dict(frame=150, rightHand=dict(relax=True))]))
            advice = [row for row in motion_ways.advise(motion_keys.fit(args)) if "write" in row]
            tried += bool(advice)
            args = motion_keys.prepared(motion_ways.applied(args, advice))
            with self.subTest(x=x, z=z):
                self.assertNotIn("_idlePoses", motion_keys.walked(args, None, motion_keys.length(args))[0])
        self.assertEqual(tried, 5)
        # Taken from the floor and carried to a table. The arm that swings on the way there has nothing to do.
        low, table = (dict(rightHand=dict(position=place)) for place in ([-.17, .1, .4], [-.17, .85, 1.7]))
        args = motion_keys.prepared(dict(poses=[dict(frame=0), dict(frame=50, **low), dict(frame=65, **low), dict(frame=160, **table), dict(frame=180, **table), dict(frame=230, rightHand=dict(relax=True))]))
        args = motion_keys.prepared(motion_ways.applied(args, motion_ways.advise(motion_keys.fit(args))))
        done = motion_keys.walked(args, None, motion_keys.length(args))[0]
        self.assertTrue(any(pose.get("leftHand", {}).get("swings") for pose in done["poses"]))
        self.assertNotIn("_idlePoses", done)

    def test_an_arm_that_nobody_placed_before_eases_into_hanging(self):
        """It jumped by 17 degrees where its approach began, and for that a good way out from under a board was thrown away."""
        args = motion_keys.prepared(pull(left=True, yaw=45., height=.8))
        filled, _ = motion_keys.chosen(args)
        paths = motion_keys.walked(filled, None, 181)[0]["_idlePaths"]
        weight = paths["right"][1][:, 0]
        self.assertEqual(weight[0], 0.)
        self.assertLess(np.abs(np.diff(weight[:40])).max(), .2)

    def test_hands_that_press_on_the_thighs_together_stay(self):
        hands = {side+"Hand": dict(position=[.13*solver.SIDES[side]["sign"], .64, .25]) for side in ("left", "right")}
        poses = [dict(frame=f, pelvis=dict(position=[0, .56, 0]), spine=dict(leanDegrees=lean), support=["pelvis@bench"], leftFoot=dict(position=[.12, 0, .42]), rightFoot=dict(position=[-.12, 0, .42]), **hands)
                 for f, lean in ((0, 33), (30, 46), (60, 40))]
        self.assertNotIn("_idlePoses", stepped(dict(poses=poses, layers=dict(alive=0))))

    def test_a_point_at_standing_height_follows_all_the_way_down(self):
        """Written beside the hip of the stand, it is above the shoulder of who crouches."""
        poses = [dict(frame=0, pelvis=dict(position=[0, 1.008, 0]), leftHand=dict(relax=True)),
                 dict(frame=30, pelvis=dict(position=[0, .45, -.1], pitchDegrees=30), spine=dict(leanDegrees=40), leftHand=dict(position=[.2, .96, .06], fingers="relaxed")),
                 dict(frame=60, pelvis=dict(position=[0, 1.008, 0], pitchDegrees=0), spine=dict(leanDegrees=0), leftHand=dict(relax=True))]
        hand = stepped(taking(dict(poses=poses, layers=dict(alive=0))))["poses"][1]["leftHand"]
        self.assertLess(hand["position"][1], .5)
        # Farther out it is a reach.
        reach = dict(position=[.55, .96, .06])
        self.assertEqual(stepped(dict(poses=[poses[0], dict(poses[1], leftHand=reach), poses[2]], layers=dict(alive=0)))["poses"][1]["leftHand"], reach)

    def test_contact_role_and_purpose_can_belong_to_the_other_hand(self):
        for detail in (dict(role="contact"), dict(purpose="右手拿杯子")):
            args = bend()
            args["poses"][1].update(rightHand=dict(position=[-.35, .65, .41], fingers="grip"), **detail)
            self.assertGreater(stepped(args)["poses"][1]["leftHand"]["position"][2], .25)

    def test_gesture_with_a_still_trunk_keeps_both_points(self):
        args = bend()
        for row in args["poses"]:
            row["pelvis"]["pitchDegrees"] = 45
        args["poses"][1]["leftHand"]["position"][0] += .17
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
        for row in stepped(taking(args))["poses"]:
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

    def test_flat_palm_on_seated_thigh_stays(self):
        args = bend()
        hand = dict(space="pelvis", position=[-.20, .08, .26], palm="down", fingers="relaxed")
        for row in args["poses"]:
            row.pop("leftHand")
            row.update(pelvis=dict(position=[0, .53, 0], pitchDegrees=14), spine=dict(leanDegrees=66, sideDegrees=11),
                       rightFoot=dict(position=[-.17, 0, .35]), rightHand=hand)
        result = stepped(args)["poses"][1]["rightHand"].copy()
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
        poses[2]["rightHand"] = dict(position=[-.15, .05, .9], fingers="grip")          # Still on its way there at frame 24.
        hand = stepped(dict(poses=poses))["poses"][1]["leftHand"]
        self.assertGreater(hand["position"][2], .4)

    def test_single_low_point_follows_between_releases(self):
        args = bend([.22, .62, .24])
        for i in (0, 2):
            args["poses"][i]["leftHand"] = dict(relax=True)
        args["poses"][1].update(pelvis=dict(position=[0, .72, 0], pitchDegrees=30),
                                spine=dict(leanDegrees=35))
        self.assertEqual(stepped(args)["poses"][1]["leftHand"], args["poses"][1]["leftHand"])
        hand = stepped(taking(args))["poses"][1]["leftHand"]
        self.assertGreater(hand["position"][2], .35)
        self.assertEqual(hand["palm"], "inward")

    def test_authored_orientation_and_a_reach_stay(self):
        for extra in (dict(palm=[1., 0., 0.]), dict(fingers="point"), dict(wristDegrees=15),
                      dict(palm="up"), dict(position=[.54, .85, .1])):
            args = bend()
            args["poses"][1]["leftHand"].update(extra)
            self.assertEqual(stepped(args)["poses"], args["poses"])

    def test_hand_task_in_pose_name_and_elbow_check(self):
        for detail in ("Left hand braces on the rail", "左手撑住膝盖"):
            args = bend()
            args["poses"][1]["name"] = detail
            self.assertEqual(stepped(args)["poses"], args["poses"])
        args = dict(bend(), taskChecks=dict(relative=[dict(joint="left-elbow")]))
        self.assertEqual(stepped(args)["poses"], args["poses"])

    def test_small_variations_and_head_delay_do_not_pin_the_arm(self):
        args = dict(bend(), offsets=[dict(part="head", frames=2)])
        hand = args["poses"][1]["leftHand"]
        hand.update(position=[.34, .79, .16], swivelDegrees=10)
        result = stepped(taking(args))["poses"][1]["leftHand"]
        self.assertEqual(result["swivelDegrees"], 10)
        self.assertGreater(result["position"][2], .3)

    def test_a_chest_space_rest_follows_on_either_side(self):
        for side, sign in (("left", 1.), ("right", -1.)):
            args = bend()
            for row in args["poses"]:
                row.pop("leftHand")
                row[side+"Hand"] = dict(position=[.24*sign, -.36, .12], space="chest")
            hand = stepped(args)["poses"][1][side+"Hand"]
            self.assertEqual(hand["space"], "world")
            self.assertGreater(hand["position"][2], .3)

    def test_the_approach_to_a_grip_stays_with_the_working_hand(self):
        args = bend()
        args["poses"].insert(2, dict(frame=40, leftHand=dict(position=[.35, .62, .4], fingers="grip")))
        self.assertEqual(stepped(args)["poses"], args["poses"])

    def test_high_placed_arm_has_one_release_hint(self):
        args = bend()
        xyz = np.zeros((61, 77, 3))
        xyz[30, test_motion_keys.ARM["left"], 1] = [1., 1.10, .83]
        self.assertIn('"leftHand":{"relax":true}', motion_idle.advice(args, dict(posed_joints=xyz)))
        for height in (1.06, .95):
            xyz[30, test_motion_keys.ARM["left"][1], 1] = height
            self.assertIsNone(motion_idle.advice(args, dict(posed_joints=xyz)))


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
                              spine=dict(leanDegrees=lean), leftHand=dict(position=point), rightHand=dict(position=[-.28, .12, .5], fingers="grip"),
                              leftFoot=dict(position=[.11, 0., 0.]), rightFoot=dict(position=[-.21, 0., .21])))
        args = dict(poses=poses, layers=dict(alive=.6))
        result, data, tracks = self.author(**args)
        self.assertIn("followed the shoulder", result["keys"]["idle"])
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        self.assertGreater(palm[12, 2], .40)
        self.assertGreater(palm[12, 1], .12)
        motion_keys.verify(data, args, result)

    def test_the_elbow_does_not_snap_open_when_a_quick_bend_comes_up(self):
        """The hand hangs just above the floor and the body rises 4 cm in one frame."""
        def row(frame, y, z, pitch, lean, hand, ease="smooth"):
            coin = dict(position=[-.17, .07, .21], palm="down", fingers="grip") if "position" in hand else dict(relax=True)
            return dict(frame=frame, pelvis=dict(position=[0, y, z], pitchDegrees=pitch, yawDegrees=0), spine=dict(leanDegrees=lean), leftHand=hand, rightHand=coin, ease=ease)
        rest, near = dict(relax=True), dict(position=[.33, .5, .16], palm="inward", fingers="relaxed")
        report, _, tracks = self.author(frames=48, layers=dict(alive=.6), flow=dict(start=True, end=True), poses=[
            row(0, 1.008, 0, 0, 2, rest), row(7, .88, -.07, 32, 38, rest), row(12, .78, -.085, 43, 44, rest), row(17, .69, -.1, 52, 48, near), row(20, .68, -.1, 53, 49, near, "hold"),
            row(25, .72, -.1, 48, 42, dict(near, position=[.31, .58, .17])), row(34, .96, -.02, 12, 14, rest), row(41, 1.008, 0, 0, 2, rest), row(47, 1.008, 0, 0, 2, rest, "hold")])
        self.assertIn("left hand at frames 17, 20, 25", report["keys"]["idle"])
        _, upper, lower, wrist = solver.SIDES["left"]["arm"]
        bones = [np.diff(tracks["posed_joints"][:, pair], axis=1)[:, 0] for pair in ([upper, lower], [lower, wrist])]
        one, two = (way/np.linalg.norm(way, axis=1, keepdims=True) for way in bones)
        bend = np.degrees(np.arccos(np.clip((one*two).sum(1), -1, 1)))
        self.assertLess(np.abs(np.diff(bend))[17:30].max(), 16.)

    def test_the_hand_that_trails_has_caught_up_when_its_arm_is_free(self):
        """The arm is down 20 to 30 frames after it let go, however late the next pose is. What was left of the delay then went in one frame, 8 cm or 22 degrees."""
        for height, ahead in ((.8, .5), (.6, .5), (.3, .45)):
            hands = {side+"Hand": dict(position=[.15*solver.SIDES[side]["sign"], height, ahead]) for side in ("left", "right")}
            free = dict(leftHand=dict(relax=True), rightHand=dict(relax=True))
            args = motion_keys.prepared(dict(poses=[dict(frame=0, way="auto"), dict(frame=60, **hands), dict(frame=90, **hands), dict(frame=150, **free)]))
            report, _, tracks = self.author(**args)
            with patch.object(motion_idle, "release", lambda life, side, point: point):
                _, _, together = self.author(**args)
            jolt, plain = (np.linalg.norm(np.diff(one["posed_joints"][90:140, [solver.SIDES[side]["arm"][3] for side in ("left", "right")]], n=2, axis=0), axis=2).max()
                           for one in (tracks, together))
            with self.subTest(height=height):
                self.assertNotIn("pose_jump", [row["kind"] for row in report["keys"]["interaction"]["worst"]])
                self.assertLess(jolt, plain+.015)

    def test_the_way_behind_the_shoulder_begins_with_the_arm(self):
        """Before a cupboard the idle hand goes behind the shoulder. 41 percent of that way was there at once when the arm set off, 7 to 12 cm in one frame."""
        free = dict(leftHand=dict(relax=True), rightHand=dict(relax=True))
        down = dict(pelvis=dict(position=[-.02, .8, .02], pitchDegrees=45), spine=dict(leanDegrees=30), leftHand=dict(position=[.24, .61, .26], fingers="relaxed"),
                    rightHand=dict(position=[-.2, .35, .28], fingers="grip"))
        report, _, tracks = self.author(layers=dict(alive=.6), obstacles=[dict(name="cupboard", boxMin=[-.47, 0, .4], boxMax=[.6, .45, .8])], poses=[
            dict(frame=0, **free), dict(frame=28, pelvis=dict(position=[-.02, .9, .01], pitchDegrees=25), spine=dict(leanDegrees=16), **free), dict(frame=60, **down), dict(frame=90, **down),
            dict(frame=135, pelvis=dict(position=[0, 1.008, 0], pitchDegrees=0), spine=dict(leanDegrees=0), **free)])
        self.assertIn("left hand at frames 60, 90", report["keys"]["idle"])
        _, shoulder, _, wrist = solver.SIDES["left"]["arm"]
        way = tracks["posed_joints"][:, wrist]-tracks["posed_joints"][:, shoulder]
        self.assertLess(30*np.linalg.norm(np.diff(way, axis=0), axis=1).max(), 1.5)

    def test_a_reach_that_is_moved_all_the_same_does_not_pass(self):
        """The targets of the solver are where the hand was moved to. The check goes by what was written."""
        args = dict(poses=[dict(frame=0, way="auto", rightHand=dict(relax=True)), dict(frame=40, rightHand=dict(position=[-.22, .62, .5])), dict(frame=80, rightHand=dict(relax=True))], frames=81)
        report, _, _ = self.author(**args)
        self.assertTrue(report["keys"]["passed"], report["keys"]["warnings"])
        self.assertNotIn("idle", report["keys"])
        with patch.object(motion_idle, "_resting", lambda body, side, *_: [40] if side == "right" else []):
            report, _, _ = self.author(**args)
        self.assertFalse(report["keys"]["passed"])
        self.assertIn("was taken for idle at frame 40", report["keys"]["warnings"][0])
        self.assertRegex(report["keys"]["idle"], r"From where they were written: right \d+ cm\.$")

    def test_the_answer_says_which_written_points_were_moved(self):
        args = motion_keys.prepared(bend())
        job = self.home/"jobs"/("d"*32)
        job.mkdir(parents=True)
        report = motion_keys.keyframe(job, args, lambda stage: None)
        self.assertEqual(report["measured"][-1], report["keys"]["idle"])
        self.assertIn("frame 30", report["measured"][-1])

    def test_bent_arm_follows_the_shoulder_and_the_receipt_replays(self):
        args = bend()
        result, data, tracks = self.author(**args)
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        self.assertGreater(palm[30, 2]-palm[0, 2], .25)
        self.assertRegex(result["keys"]["idle"], r"^Idle left hand at frame 30 followed the shoulder\. Use contacts to keep the point fixed\. From where they were written: left \d+ cm\.$")
        self.assertTrue(all(t["passed"] for t in result["keys"]["targets"]))
        motion_keys.verify(data, args, result)

    def test_sparse_rest_tracks_the_moving_shoulder_between_keys(self):
        args = bend()
        args["poses"][1]["leftHand"]["palm"] = "inward"
        args["poses"].insert(2, dict(frame=42, pelvis=dict(position=[0, .91, .11], pitchDegrees=60)))
        result, data, tracks = self.author(**args)
        xyz = tracks["posed_joints"]
        shoulder, _, wrist = (xyz[:, j] for j in test_motion_keys.ARM["left"])
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        self.assertLess(np.linalg.norm((palm-shoulder)[42]-(palm-shoulder)[30]), .08)
        self.assertLess(np.linalg.norm(np.diff(wrist, axis=0), axis=1).max(),
                        1.3*np.linalg.norm(np.diff(shoulder, axis=0), axis=1).max())
        self.assertEqual(len([t for t in result["keys"]["targets"] if t["joint"] == "left-hand"]), 3)
        motion_keys.verify(data, args, result)

    def test_releasing_the_idle_hand_does_not_move_the_working_side(self):
        args = dict(bend(), layers=dict(alive=.5))
        for row in args["poses"]:
            row["rightHand"] = dict(position=[-.28, .92, .44], fingers="grip")
        with patch.object(motion_idle, "hanging", lambda args, frames: args):
            before, _, original = self.author(**args)
        after, data, tracks = self.author(**args)
        self.assertIn("left hand", after["keys"]["idle"])
        arm = test_motion_keys.ARM["right"]
        np.testing.assert_allclose(original["root_positions"], tracks["root_positions"], atol=1e-6)
        np.testing.assert_allclose(original["posed_joints"][:, arm], tracks["posed_joints"][:, arm], atol=1e-6)
        self.assertEqual([t for t in before["keys"]["targets"] if t["joint"] == "right-hand"],
                         [t for t in after["keys"]["targets"] if t["joint"] == "right-hand"])
        motion_keys.verify(data, args, after)

    def test_written_or_measured_points_stay(self):
        for field in (dict(contacts=[dict(joint="left-hand", startFrame=0, endFrame=61)]),
                      dict(objects=[dict(name="bag", origin=[.3, .82, .08])]),
                      dict(objects=[dict(name="bag", held=[dict(joint="left-hand", startFrame=20, endFrame=40)])]),
                      dict(obstacles=[dict(boxMin=[.29, .7, 0], boxMax=[.5, 1., .3])]),
                      dict(surfaceChecks=[dict(part="left-hand", startFrame=25, endFrame=35)]),
                      dict(taskChecks=dict(places=[dict(joint="left-hand", frame=30)])),
                      dict(targets=[dict(joint="left-hand", frame=30)])):
            args = dict(bend(), **field)
            self.assertEqual(stepped(args)["poses"], args["poses"])
        for extra in (dict(role="contact"), dict(purpose="press a button"), dict(support=["left-hand"]),
                      dict(leftHand=dict(position=[.26, .82, .08], palm="forward"))):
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

    def test_low_hand_in_a_bent_wait_has_a_downward_forearm(self):
        args = bend([.24, .62, .23])
        for p in args["poses"]:
            p.update(pelvis=dict(position=[0, .74, 0], pitchDegrees=38), spine=dict(leanDegrees=23), rightHand=dict(position=[-.3, .5, .55], fingers="grip"))
        result, data, tracks = self.author(**args)
        xyz = tracks["posed_joints"]
        shoulder, elbow, wrist = (xyz[:, j] for j in test_motion_keys.ARM["left"])
        arm = wrist-elbow
        angle = np.degrees(np.arccos(-arm[:, 1]/np.linalg.norm(arm, axis=1)))
        self.assertLess(angle.max(), 30.)
        self.assertGreater(arm[:, 2].min(), .01)
        self.assertLess((elbow-shoulder)[:, 1].max(), -.2)
        self.assertTrue(all(t["passed"] for t in result["keys"]["targets"]))
        motion_keys.verify(data, args, result)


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
