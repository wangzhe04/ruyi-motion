"""Life and style: they move the body, and never what stands, sits or holds."""
import unittest
from unittest.mock import patch

import numpy as np

import motion_alive as alive
import motion_keys
import motion_keys_solve as solver
import test_motion_keys
from test_motion_timeline import BOTH, pose

FEET = {side: test_motion_keys.LEG[side][2] for side in ("left", "right")}


def stand(frame, **more):
    return pose(**{"frame": frame, "leftFoot": dict(position=[.12, 0, .04], yawDegrees=8), "rightFoot": dict(position=[-.12, 0, -.03], yawDegrees=-9), **more})


class TrackTests(unittest.TestCase):
    def test_relaxed_arm_refines_one_step_edges_without_relaxing_clearance(self):
        give = np.array([5., 0., 5., 0., 5., 5., 5., 0., 10., 5., 0., 5.])
        near = np.ones(len(give), bool)
        near[9] = False
        for limit in (.001, .37, 2.4, 4.999):
            out = solver._refine_arm_give(give, near, lambda v: v < limit)
            edges = [2, 4, 6]
            self.assertTrue((out[edges] >= limit).all())
            self.assertTrue((out[edges]-limit <= 5./32).all())
            np.testing.assert_array_equal(np.delete(out, edges), np.delete(give, edges))
        self.assertEqual(give[2], 5.)
        np.testing.assert_array_equal(solver._refine_arm_give(give, ~near, lambda x: x < 5.), give)
        self.assertIs(solver._refine_arm_give(give, near & False, self.fail), give)

    def test_bend_guard_is_relative_to_the_bones_and_compares_solves(self):
        for side in solver.SIDES.values():
            for limb in ("arm", "leg"):
                a, b, c = side[limb][-3:]
                for scale in (.4, 1., 2.5):
                    pose = np.zeros((5, 77, 3))
                    pose[:, [a, b, c]] = scale*np.array([[0., 0., 0.], [.3, .3, 0.], [0., .6, 0.]])
                    pose[3:] += 3.*scale
                    other = pose.copy()
                    self.assertFalse(motion_keys._bend_jump(pose, other))
                    other[3, b, 0] -= .03*scale
                    self.assertFalse(motion_keys._bend_jump(pose, other))
                    other[3, b, 0] -= .57*scale
                    self.assertTrue(motion_keys._bend_jump(pose, other))
                    other[3, c, 0] -= .6*scale
                    self.assertFalse(motion_keys._bend_jump(pose, other))
                    self.assertFalse(motion_keys._bend_jump(pose, pose+scale))

    def test_a_spring_comes_to_rest_and_never_blows_up(self):
        push = np.zeros((600, 1))
        push[10:14] = 1.
        for hertz, damping in ((.4, .1), (2.4, .4), (6., .9)):
            x = alive.spring(push, hertz, damping)[:, 0]
            with self.subTest(hertz=hertz):
                self.assertGreater(x[10:40].max(), 0.)
                self.assertLess(abs(x[-1]), .05*np.abs(x).max()+1e-9)
        # A steady push ends where the spring balances it.
        steady = alive.spring(np.ones((400, 1)), 2., .5)[-1, 0]
        self.assertAlmostEqual(steady, 1/(2*np.pi*2./30)**2, places=6)

    def test_a_loop_meets_itself(self):
        for track in (alive.wander(121, (5.1, 2.9), 1., True), alive.Life(dict(poses=[stand(0), stand(60), stand(120)], layers=dict(alive=1)), 121).loop):
            if isinstance(track, bool):
                self.assertTrue(track)
                continue
            self.assertAlmostEqual(track[0], track[-1], places=9)
            self.assertAlmostEqual(track[1]-track[0], track[-1]-track[-2], delta=2e-3)
        open_one = alive.wander(121, (5.1, 2.9), 1., False)
        self.assertEqual((open_one[0], open_one[-1]), (0., 0.))
        self.assertFalse(alive.closed([stand(0), stand(60), stand(120, pelvis=dict(position=[0, .98, .4]))]))

    def test_styles_add_up(self):
        self.assertEqual(alive.look_of({})["lean"], 0.)
        both = alive.look_of(dict(style=dict(tired=.5, proud=.5)))
        self.assertAlmostEqual(both["lean"], .5*(alive._LOOK["tired"]["lean"]+alive._LOOK["proud"]["lean"]))
        self.assertEqual(alive.spec_of(dict(layers=dict(alive=dict(head=1)))), dict(sway=0., breath=0., drag=0., head=1., shoulders=0.))
        # A breath that the caller writes is the only one.
        self.assertEqual(alive.spec_of(dict(layers=dict(alive=1, breath={})))["breath"], 0.)

    def test_loop_after_angles_restored_early(self):
        start = dict(frame=0, pelvis=dict(position=[0, .98, 0]))
        bend = dict(frame=10, pelvis=dict(pitchDegrees=30), spine=dict(leanDegrees=50), head=dict(yawDegrees=20))
        up = dict(frame=20, pelvis=dict(pitchDegrees=0), spine=dict(leanDegrees=0), head=dict(yawDegrees=360))
        end = dict(start, frame=40)
        with alive.motion_rules.by(5):
            self.assertTrue(alive.closed([start, bend, end]))
        self.assertFalse(alive.closed([start, bend, end]))
        self.assertTrue(alive.closed([start, bend, up, end]))
        self.assertFalse(alive.closed([start, bend, up, dict(frame=30, spine=dict(leanDegrees=5)), end]))
        self.assertFalse(alive.closed([start, dict(frame=10, rightHand=dict(relax=True)), end]))
        # The place of the pelvis stays like an angle until it is written again, and need not be written again when nothing moved it.
        self.assertTrue(alive.closed([start, bend, up, dict(frame=40, pelvis=dict(pitchDegrees=0))]))
        still = dict(frame=0, pelvis=dict(pitchDegrees=0))
        self.assertTrue(alive.closed([still, dict(frame=10, pelvis=dict(pitchDegrees=9)), dict(still, frame=20)]))
        self.assertFalse(alive.closed([still, dict(frame=10, pelvis=dict(position=[0, 1.4, 0])), dict(still, frame=20)]))


class LifeTests(test_motion_keys.KeyTests):
    def both(self, poses, more, **args):
        return [self.author(poses=poses, **extra, **args) for extra in ({}, more)]

    def still(self, tracks):
        """Metres that each standing foot wanders."""
        return max(float(np.abs(tracks["posed_joints"][:, [j, j+1]]-tracks["posed_joints"][:1, [j, j+1]]).max()) for j in FEET.values())

    def test_without_the_keys_nothing_changes(self):
        poses = [stand(0), stand(40, pelvis=dict(position=[.05, .95, 0]))]
        plain, given = self.both(poses, dict(layers=dict(alive=0)))
        for key in ("local_rot_mats", "root_positions"):
            np.testing.assert_array_equal(plain[1][key], given[1][key])

    def test_a_clip_that_goes_back_ends_where_it_began(self):
        """The hands rest at written places. The weight that goes to the other side for them stayed there at the end, 2.4 cm beside the start."""
        rest = dict(leftHand=dict(position=[.25, .95, .1]), rightHand=dict(position=[-.25, .95, .1]))
        out = dict(leftHand=dict(position=[.25, 1.25, .3]), rightHand=dict(position=[-.25, 1.25, .3]))
        poses = [stand(0, **rest), stand(30, **out), stand(60, **rest)]
        for part in ("sway", "head", "drag"):
            with self.subTest(part=part):
                _, _, tracks = self.author(poses=poses, layers=dict(alive={part: .6}))
                np.testing.assert_allclose(tracks["posed_joints"][-1], tracks["posed_joints"][0], atol=2e-3)

    def test_a_hold_lives_and_the_feet_stand(self):
        (dead, _, still), (result, _, lives) = self.both([stand(0), stand(149)], dict(layers=dict(alive=1)))
        head = lambda tracks: float(np.ptp(tracks["posed_joints"][:, 6], axis=0).max())  # noqa: E731
        self.assertLess(head(still), 1e-6)
        self.assertTrue(.006 < head(lives) < .06, head(lives))
        self.assertLess(self.still(lives), 2e-4)
        self.assertTrue(result["keys"]["passed"])
        # It starts and ends as written, so that the clip joins others.
        for f in (0, -1):
            np.testing.assert_allclose(lives["root_positions"][f], still["root_positions"][f], atol=1e-6)
        chest = np.degrees(test_motion_keys.Rotation.from_matrix(lives["global_rot_mats"][0, 3].T @ lives["global_rot_mats"][:, 3]).magnitude())
        self.assertTrue(.8 < chest.max() < 5., chest.max())

    def test_the_head_leads_a_turn(self):
        poses = [stand(0), dict(pose(frame=20), move="turn"), pose(frame=60, pelvis=dict(position=[0, .98, 0], yawDegrees=90))]
        _, _, tracks = self.author(poses=poses, layers=dict(alive=1))
        way = lambda j: np.degrees(np.unwrap(np.arctan2(tracks["global_rot_mats"][:, j, 0, 2], tracks["global_rot_mats"][:, j, 2, 2])))  # noqa: E731
        half = lambda track: int(np.argmax(track > 45.))  # noqa: E731
        self.assertGreaterEqual(half(way(0))-half(way(6)), 4)

    def test_hands_of_the_scene_and_seats_stay(self):
        seat = ["pelvis@chair", *BOTH]
        table = dict(position=[-.2, .74, .45], palm="down")
        poses = [dict(frame=f, support=seat, pelvis=dict(position=[0, .55, 0]), leftFoot=dict(position=[.12, 0, .4]), rightFoot=dict(position=[-.12, 0, .38]), rightHand=table) for f in (0, 60, 120)]
        for more in (dict(layers=dict(alive=1)), dict(style=dict(tired=1)), dict(style=dict(exaggerated=1, nervous=1), layers=dict(alive=1))):
            with self.subTest(more=more):
                result, _, tracks = self.author(poses=poses, contacts=[dict(joint="right-hand", startFrame=0, endFrame=121)], **more)
                self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
                palm = solver.points(tracks, test_motion_keys.SK, "right-hand")
                self.assertLess(np.abs(palm-palm[0]).max(), .003)
                self.assertLess(np.abs(tracks["root_positions"]-tracks["root_positions"][0]).max(), 1e-3)
                self.assertLess(self.still(tracks), 1e-3)

    def test_styles_look_like_what_they_say(self):
        arms = dict(position=[-.22, -.1, .3], space="chest")
        poses = [stand(0), stand(30, rightHand=arms), stand(60)]
        found = {}
        for name in (None, *alive.STYLES):
            result, _, tracks = self.author(poses=poses, layers=dict(alive=.5), **({"style": {name: 1}} if name else {}))
            self.assertTrue(result["keys"]["passed"], (name, result["keys"]["warnings"]))
            self.assertLess(self.still(tracks), 3e-4)
            up = tracks["global_rot_mats"][30, 3]
            x = tracks["posed_joints"][30]
            found[name] = dict(lean=np.degrees(np.arctan2(up[2, 1], up[1, 1])), height=x[6, 1], shoulders=x[[12, 40], 1].mean()-x[4, 1])
        plain = found[None]
        self.assertGreater(found["tired"]["lean"], plain["lean"]+10.)
        self.assertLess(found["tired"]["height"], plain["height"]-.05)
        self.assertLess(found["proud"]["lean"], plain["lean"]-5.)
        self.assertGreater(found["nervous"]["shoulders"], plain["shoulders"]+.012)
        self.assertLess(found["heavy"]["height"], plain["height"]-.03)

    def test_an_exaggerated_move_goes_farther_and_winds_up(self):
        poses = [stand(0), stand(20), stand(32, spine=dict(leanDegrees=25)), stand(52, spine=dict(leanDegrees=25)), stand(70)]
        for p in poses:
            p.setdefault("spine", dict(leanDegrees=0))
        (_, _, plain), (_, _, more) = self.both(poses, dict(style=dict(exaggerated=1)))
        lean = lambda tracks: np.degrees(np.arctan2(tracks["global_rot_mats"][:, 3, 2, 1], tracks["global_rot_mats"][:, 3, 1, 1]))  # noqa: E731
        self.assertGreater(lean(more).max(), lean(plain).max()+3.)
        self.assertLess(lean(more)[14:24].min(), -1.5)

    def test_a_flight_keeps_its_arc(self):
        up = lambda f, y, support: pose(frame=f, support=support, pelvis=dict(position=[0, y, 0]))  # noqa: E731
        poses = [up(0, .98, BOTH), up(12, .72, BOTH), up(20, 1.02, BOTH), up(32, 1.02, BOTH), up(42, .8, BOTH), up(60, .98, BOTH)]
        flight = dict(ballistic=[dict(startFrame=20, endFrame=32)])
        (_, _, plain), (result, _, lively) = self.both(poses, dict(layers=dict(alive=1), style=dict(exaggerated=1)), **flight)
        np.testing.assert_allclose(lively["root_positions"][21:32, 1], plain["root_positions"][21:32, 1], atol=.006)

    def test_shoulders_can_be_written(self):
        poses = [stand(0), stand(20, shoulders=dict(left=dict(raiseDegrees=20))), stand(40, shoulders=dict(left=dict(raiseDegrees=0)))]
        _, _, tracks = self.author(poses=poses)
        height = tracks["posed_joints"][:, [12, 40], 1]
        self.assertGreater(height[20, 0]-height[0, 0], .03)
        self.assertLess(abs(height[20, 1]-height[0, 1]), .002)
        self.assertLess(abs(height[40, 0]-height[0, 0]), .002)

    def test_style_holds_back_where_the_body_has_no_room(self):
        # A beam just before the forehead: the straight stand passes, the bent back of a tired one would not.
        beam = [dict(name="beam", boxMin=[-.5, 1.45, .17], boxMax=[.5, 1.8, .3])]
        args = dict(poses=[stand(0), stand(45), stand(90)], obstacles=beam)
        plain = self.author(**args)[0]["keys"]
        self.assertTrue(plain["passed"], plain["warnings"])
        self.assertNotIn("eased", plain)
        tired = dict(args, style=dict(tired=1))
        with patch.object(motion_keys.motion_alive, "relief", lambda rows, n: np.ones(n)):
            self.assertFalse(self.author(**tired)[0]["keys"]["passed"])
        result, data, _ = self.author(**tired)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertTrue(all(0 <= row["startFrame"] < row["endFrame"] <= 91 and row["share"] < 1 for row in keys["eased"]), keys["eased"])
        # The check of the receipt builds the same report, and refuses windows that nobody asked for.
        self.assertTrue(motion_keys.verify(data, tired, result)["passed"])
        with self.assertRaisesRegex(ValueError, "Eased does not match"):
            motion_keys.verify(data, tired, dict(result, keys=dict(keys, eased=[dict(startFrame=5, endFrame=400, share=0.)])))

    def test_no_style_takes_a_hand_away_from_its_place(self):
        # The hand is nearly as far as the arm goes. A proud chest would carry the shoulder back and the hand with it.
        grip = dict(position=[.2, 1.25, .6], palm="forward")
        poses = [stand(0), stand(30, leftHand=grip), stand(60, leftHand=grip), stand(90)]
        args = dict(poses=poses, contacts=[dict(joint="left-hand", startFrame=30, endFrame=61)])
        plain = self.author(**args)[0]["keys"]
        self.assertTrue(plain["passed"], plain["warnings"])
        proud = dict(args, style=dict(proud=1), layers=dict(alive=1, reachLean=False))
        # It is short only on the way there, which is no fault of the take since rules 64. Here it shows that the chest gives way.
        with patch.object(motion_keys.motion_alive, "relief", lambda rows, n: np.ones(n)), patch("motion_keys_solve.under_way", return_value=False):
            self.assertFalse(self.author(**proud)[0]["keys"]["passed"])
        result, data, _ = self.author(**proud)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertTrue(motion_keys.verify(data, proud, result)["passed"])

    def test_life_tips_no_limit(self):
        """A place just within the limit, a leg just clear of the other: a hair more is what life must not add."""
        n = 60
        short, own = np.zeros(n), np.zeros(n)
        own[20:24], short[20:24] = .0195, .0203
        nothing = dict(global_rot_mats=np.tile(np.eye(3), (n, 77, 1, 1)), posed_joints=np.zeros((n, 77, 3)))
        with patch.object(motion_keys, "overlaps", return_value=[]), patch.object(motion_keys.motion_readback, "tangled", return_value=([], [])), patch.object(
                motion_keys.motion_readback, "legs_through", return_value=[]):
            ask = lambda short: motion_keys.crowded(dict(poses=[stand(0), stand(59)]), (), nothing, {"left-hand": short}, {"left-hand": own}, None, n, .45, 6, plain=nothing)  # noqa: E731
            rows = ask(short)
            self.assertTrue(rows and rows[0]["startFrame"] <= 20 and rows[0]["endFrame"] >= 24)
            self.assertEqual(ask(np.where(own > 0, .0199, 0.)), ())
            motion_keys.motion_readback.legs_through.return_value = [dict(startFrame=30, endFrame=34)]
            self.assertEqual([(row["startFrame"], row["endFrame"]) for row in ask(own)], [(24, 40)])
            motion_keys.motion_readback.legs_through.return_value = []
            motion_keys.motion_readback.tangled.return_value = (["The left thigh is 0.15 m inside the torso."+motion_keys.motion_readback.FAILS], [45])
            self.assertTrue(ask(own))

    def test_a_walk_that_has_no_room_stays_where_it_is(self):
        """The frame in which the first foot leaves had taken the name of the pelvis: where the life held back, the body stood 206 m away."""
        way = [dict(frame=0, pelvis=dict(position=[0, 1, 0])), dict(frame=40, move="walk", pelvis=dict(position=[0, 1, 0])), dict(frame=120, pelvis=dict(position=[0, 1, 3]))]
        args = dict(poses=way, gait=[dict(startFrame=40, endFrame=120, falls=[["left", 60], ["right", 78]])], layers=dict(alive=1))
        p, turned = np.zeros((130, 3)), np.zeros((130, 3))
        p[:, 1], p[:, 2] = 1., np.interp(np.arange(130), (40, 120), (0, 3))
        for share in (1., .5, 0.):
            life = alive.Life(dict(args, eased=[dict(startFrame=0, endFrame=130, share=share)]), 130)
            moved = np.abs(life.pelvis(turned.copy(), p.copy())[1]-p).max()
            self.assertLess(moved, .09*max(share, 1e-9)+1e-9, share)
            self.assertLess(np.abs(np.stack(life.torso(*np.zeros((3, 130))))).max(), 30.)

    def test_windows_without_room_join(self):
        rows = alive.crowded([(10, 20), (24, 30), (60, 62)], [], .45, 80)
        self.assertEqual(rows, [dict(startFrame=4, endFrame=36, share=.45), dict(startFrame=54, endFrame=68, share=.45)])
        gain = alive.relief(rows, 80)
        self.assertAlmostEqual(gain[20], .45)
        self.assertEqual(gain[79], 1.-.55*float(alive.ease(1.-12/14.)))
        self.assertLess(np.abs(np.diff(gain)).max(), .12)

    def test_what_the_poses_do_wrong_is_no_reason_to_solve_five_times(self):
        import motion_keys_solve as solver
        both = ["left-foot@ground", "right-foot@ground"]
        poses = [dict(frame=0, support=both), dict(frame=30, support=both, rightHand=dict(position=[-.3, 1.1, .45])), dict(frame=60, support=both, rightHand=dict(position=[-.3, 1.1, .45])), dict(frame=90, support=both)]
        wall = dict(name="wall", boxMin=[-1, .8, .3], boxMax=[0, 1.4, .6])
        true, calls = solver.solve, []
        # What a repair would do is tried after this, with solutions of its own.
        with patch.object(solver, "solve", side_effect=lambda *a, **k: calls.append(1) or true(*a, **k)), patch("motion_fixes.review", return_value=[]):
            result, _, _ = self.author(poses=poses, obstacles=[wall], layers=dict(alive=.6))
        self.assertFalse(result["keys"]["passed"])                      # The hand is written into the wall, and that is what is told.
        self.assertTrue(any("wall" in w for w in result["keys"]["warnings"]))
        self.assertNotIn("eased", result["keys"])
        self.assertLessEqual(len(calls), 2)

    def test_the_receipt_check_reads_the_same(self):
        hand = dict(position=[-.3, .1, .3], space="chest", palm="inward")
        poses = [stand(0), stand(15, rightHand=hand, accent=.8), stand(40, rightHand=hand), stand(70)]
        args = dict(poses=poses, layers=dict(alive=1), style=dict(tired=.7, exaggerated=.5), tempo=dict(bpm=120))
        result, data, _ = self.author(**args)
        outcome = motion_keys.verify(data, args, result)
        self.assertEqual((outcome["passed"], outcome["failedTargets"]), (True, 0))


if __name__ == "__main__":
    unittest.main()
