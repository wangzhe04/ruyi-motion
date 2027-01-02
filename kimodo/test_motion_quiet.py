"""Quiet intervals, measured in reference metres at 30 frames per second."""
import unittest

import numpy as np

import motion_alive
import motion_idle
import motion_rules


N = 151
ZERO = np.zeros(N)
CHEST = np.tile(np.eye(3), (N, 1, 1)), np.tile([0., 1.2, 0.], (N, 1))


def wait(**pose):
    return [dict(frame=f, **pose) for f in (0, N-1)]


def track(poses, alive=.6, root=None, **kwargs):
    life = motion_alive.Life(dict(poses=poses, layers=dict(alive=alive), **kwargs), N, np.arange(N, dtype=float))
    if root is None:
        root = np.tile([0., 1., 0.], (N, 1))
    tilt, at = life.pelvis(np.zeros_like(root), root)
    spine = life.torso(ZERO, ZERO, ZERO)
    return life, tilt, at-root, spine


def palm(space="world", side="left", **kwargs):
    x = .33 if side == "left" else -.33
    pos = [x, dict(chest=.1, pelvis=.3, world=1.3)[space], .32]
    poses = wait(**{side+"Hand": dict(position=pos, space=space, fingers="point")})
    life = track(poses, **kwargs)[0]
    point = np.tile([x, 1.3, .32], (N, 1))
    moved, wrist = life.hand(side, point, CHEST, ZERO+float(space != "world"), ZERO)
    return moved-point, wrist


class QuietTests(unittest.TestCase):
    def test_free_keys_remain_readable_and_move_between_them(self):
        for space in ("chest", "pelvis", "world"):
            with self.subTest(space=space):
                move, wrist = palm(space)
                horizontal = move[30:90, ::2]
                self.assertGreater(np.linalg.norm(np.diff(horizontal, axis=0), axis=1).sum(), .04)
                self.assertLess(np.linalg.norm(move, axis=1).mean(), .02)
                self.assertGreater(np.ptp(wrist), 1.)
                np.testing.assert_array_equal(move[[0, -1]], 0.)
                np.testing.assert_array_equal(wrist[[0, -1]], 0.)
                power = abs(np.fft.rfft(move[:, ::2], axis=0))**2
                self.assertLess(power[6:].sum(), .15*power.sum())
        other = palm(side="right")[0]
        self.assertLess(abs(np.corrcoef(move[:, 2], other[:, 2])[0, 1]), .8)

    def test_no_extra_motion_in_a_measured_window(self):
        window = dict(joint="left-hand", startFrame=30, endFrame=90)
        for detail in (dict(contacts=[window]), dict(taskChecks=dict(touches=[window])),
                       dict(surfaceChecks=[dict(part="left-hand", startFrame=30, endFrame=90)])):
            move, wrist = palm(**detail)
            np.testing.assert_array_equal(move[30:90], 0.)
            np.testing.assert_array_equal(wrist[30:90], 0.)
        load = [dict(name="cup", origin=[.33, 1.3, .32], held=[window])]
        np.testing.assert_array_equal(palm(objects=load)[0], palm(objects=load, alive=dict(breath=.6))[0])
        for detail in (dict(tempo=dict(bpm=120)), dict(alive=0), dict(alive=dict(head=1))):
            np.testing.assert_array_equal(palm(**detail)[0], 0.)
        with motion_rules.by(63):
            np.testing.assert_array_equal(palm()[0], 0.)

    def test_seat_tips_without_lifting_or_sliding(self):
        root = np.tile([0., .55, 0.], (N, 1))
        for surface in ("bench", "bed", "ground"):
            poses = wait(support=["pelvis@"+surface])
            _, tilt, move, _ = track(poses, root=root)
            self.assertGreater(np.ptp(tilt[:, 2]), 1.)
            self.assertGreater(np.linalg.norm(np.diff(move, axis=0), axis=1).sum(), .018)
            self.assertLess(np.abs(move).max(), .007)
            np.testing.assert_array_equal(move[:, 1], 0.)
            np.testing.assert_array_equal(move[[0, -1]], 0.)
            with motion_rules.by(63):
                np.testing.assert_array_equal(track(poses, root=root)[2], 0.)
            np.testing.assert_array_equal(track(poses, alive=dict(breath=1), root=root)[2], 0.)
        np.testing.assert_array_equal(track(wait(), alive=dict(sway=0, drag=.6))[2], 0.)

    def test_folded_legs_and_low_seats_without_a_support_label(self):
        for height, feet in ((.39, -.21), (.59, .36), (.17, .42)):
            with self.subTest(height=height):
                poses = wait(leftFoot=dict(position=[.14, 0., feet]), rightFoot=dict(position=[-.14, 0., feet]))
                life, _, move, _ = track(poses, root=np.tile([0., height, 0.], (N, 1)))
                self.assertTrue(life.seat.all())
                self.assertLess(np.abs(move).max(), .007)

    def test_a_low_lift_does_not_become_a_seat(self):
        poses = wait(leftFoot=dict(position=[.12, 0., .32]), rightFoot=dict(position=[-.12, 0., .32]))
        root = np.tile([0., 1., 0.], (N, 1))
        root[:, 1] -= .47*np.exp(-((np.arange(N)-65)/24)**2)
        self.assertFalse(track(poses, root=root)[0].seat.any())

    def test_marks_suppress_the_added_motion_on_both_sides_of_a_loop(self):
        poses = [dict(frame=f, pelvis=dict(position=[0., .6, 0.]), support=["pelvis@bench"])
                 for f in (0, 32, 62, 95, 125, 150)]
        poses[1]["role"] = "hold"
        poses[3]["ease"] = "hold"
        life, _, move, _ = track(poses)
        self.assertTrue(life.loop)
        np.testing.assert_array_equal(move[32:63], 0.)
        np.testing.assert_array_equal(move[95:126], 0.)
        np.testing.assert_array_equal(move[[0, -1]], 0.)
        self.assertGreater(np.ptp(move[63:95, 0]), .001)
        for mark in (dict(accent=.8), dict(hit=dict(joint="right-hand"))):
            poses[2].update(mark)
            _, _, move, _ = track(poses)
            np.testing.assert_array_equal(move[62:71], 0.)

    def test_wrist_can_give_without_lifting_a_palm_off_the_chest(self):
        poses = wait(rightHand=dict(position=[0., 0., .16], space="chest"))
        life = track(poses)[0]
        point = CHEST[1]+[0., 0., .16]
        at, wrist = life.hand("right", point, CHEST, ZERO+1, ZERO)
        np.testing.assert_array_equal(at, point)
        self.assertGreater(np.ptp(wrist), 2.)
        target = dict(joint="right-hand", frame=56)
        life = track(poses, targets=[target])[0]
        self.assertEqual(life.hand("right", point, CHEST, ZERO+1, ZERO)[1][56], 0.)

    def test_withdraw_only_after_both_grips_open(self):
        def pair(f, z, fingers):
            return dict(frame=f, leftHand=dict(position=[.25, 0., z], space="box", fingers=fingers),
                        rightHand=dict(position=[-.25, 0., z], space="box", fingers=fingers))
        poses = [pair(25, .05, "open"), pair(55, -.4, "relaxed")]
        point = np.tile([-.25, .95, .4], (N, 1))
        point[:, 2] -= .01*np.clip(np.arange(N)-25, 0, 30)
        life = track(poses)[0]
        self.assertGreater(motion_idle.release(life, "right", point)[40, 2], point[40, 2])
        for detail in (dict(contacts=[dict(joint="left-hand", startFrame=0, endFrame=30)]),
                       dict(tempo=dict(bpm=120)), dict(alive=0)):
            np.testing.assert_array_equal(motion_idle.release(track(poses, **detail)[0], "right", point), point)
        poses[0]["leftHand"]["fingers"] = "grip"
        np.testing.assert_array_equal(motion_idle.release(track(poses)[0], "right", point), point)

    def test_drag_and_style_scale_the_same_trajectory(self):
        move = palm(alive=.4)[0]
        self.assertGreater(np.ptp(move[:, 0]), .01)
        np.testing.assert_allclose(palm(alive=.2)[0], .5*move, atol=1e-12)
        self.assertGreater(np.ptp(palm(alive=.4, style=dict(heavy=.5))[0][:, 0]), np.ptp(move[:, 0]))

    def test_a_low_hand_can_swing_even_when_the_elbow_is_almost_straight(self):
        poses = wait(leftHand=dict(position=[.26, -.17, .09], space="pelvis"))
        # Measure the swing alone. A written hand also rises on the inhale.
        life = track(poses, alive=dict(drag=.6))[0]
        point = np.tile([.26, .83, .09], (N, 1))
        at, _ = life.hand("left", point, CHEST, ZERO+1., ZERO+1.)
        self.assertGreater(np.ptp(at[:, 2]), .02)
        radius = np.linalg.norm(at-[.165, 1.432, -.004], axis=1)
        self.assertLess(np.ptp(radius), .003)

    def test_no_second_start_just_after_a_handle_is_released(self):
        poses = [dict(frame=0), dict(frame=110, leftHand=dict(space="handle", position=[0., 0., 0.])),
                 dict(frame=150, leftHand=dict(relax=True))]
        contact = dict(joint="left-hand", object="handle", startFrame=50, endFrame=111)
        life = track(poses, contacts=[contact], objects=[dict(name="handle", mechanism=dict(kind="hinge"))])[0]
        np.testing.assert_array_equal(life.quiet.hanging("left")[110:], 0.)

    def test_stop_keeps_the_pelvis_clock_and_delays_the_head(self):
        root = np.tile([0., 1., 0.], (N, 1))
        root[:, 2] = np.minimum(np.arange(N)-45, 0)*.015
        life, _, move, spine = track(wait(), alive=dict(drag=.6, head=.6), root=root)
        np.testing.assert_array_equal(move, 0.)
        head = life.head(np.zeros_like(root), False, False)[:, 1]
        self.assertGreater(head[46:61].max(), .75)
        self.assertIn(head[45:66].argmax()-spine[0][45:66].argmax(), range(4, 10))
        with motion_rules.by(63):
            before = track(wait(), root=root)[2]
        np.testing.assert_array_equal(track(wait(), root=root)[2], before)


class SolvedTests(unittest.TestCase):
    def test_two_seconds_after_a_gesture(self):
        from test_motion_alive_hang import take
        for space, height in (("world", 0.), ("pelvis", 1.), ("chest", 1.2)):
            poses = []
            for f in (0, 40, 150):
                x, y, z = (.31, 1.29, .34) if f else (.28, .87, .11)
                hands = {s+"Hand": dict(position=[sign*x, y-height, z], space=space, fingers="point", palm="inward")
                         for s, sign in (("left", 1.), ("right", -1.))}
                poses.append(dict(frame=f, pelvis=dict(position=[0., 1., 0.]),
                                  support=["left-foot@ground", "right-foot@ground"],
                                  leftFoot=dict(position=[.12, 0., 0.]), rightFoot=dict(position=[-.12, 0., 0.]), **hands))
            with self.subTest(space=space):
                stage = take(poses, N, layers=dict(alive=.6))
                paths, spans = [], []
                for side in ("Left", "Right"):
                    wrist = (stage.joint(side+"Hand")-stage.joint("Chest"))[40:100, ::2]
                    elbow = (stage.joint(side+"ForeArm")-stage.joint("Chest"))[40:100, ::2]
                    self.assertGreater(np.ptp(elbow, axis=0).max(), .005)
                    smooth = np.stack([np.convolve(np.pad(v, 4, mode="edge"), np.ones(9)/9, "valid") for v in wrist.T], axis=1)
                    paths.append(np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum())
                    spans.append(np.linalg.norm(smooth[:, None]-smooth, axis=2).max())
                self.assertTrue(.045 < max(paths) < .095, paths)
                self.assertTrue(.025 < max(spans) < .055, spans)
