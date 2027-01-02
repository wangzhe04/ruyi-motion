"""Evidence that a new footprint, a pivot, a scuff and a change of level are different events."""
from copy import deepcopy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from motion_around import Stage
import motion_keys
import motion_landings as landing
import motion_rules
from test_motion_keys import KeyTests, SK


def synthetic(*, delta=(0., .28), pelvis=(0., .12), mass=None, lift=.06, yaw=0., support=True,
              toe=False, level=0., scale=1., ground=0., opposite=0., space=None):
    """Two feet at rest, one moving between frames 3 and 10. Supply region heights directly."""
    n = 16
    t = np.clip((np.arange(n)-3)/7, 0., 1.)
    at = np.zeros((n, 2, 3, 3))
    at[:, :, :, 2] = [-.08, .04, .12]
    angle = np.radians(yaw*t)
    distance = at[:, 0, :, 2]-(.12 if toe else 0.)
    at[:, 0, :, 0] = np.sin(angle[:, None])*distance+t[:, None]*delta[0]
    at[:, 0, :, 2] = np.cos(angle[:, None])*distance+t[:, None]*delta[1]
    gap = np.zeros((n, 2, 3))
    gap[4:10, 0] = lift
    if toe:
        gap[:, 0, 2] = 0.
    if not support:
        gap[4:10, 1] = lift
    plane = np.zeros_like(gap)
    plane[10:, 0] = level
    plane[:, 1] = opposite

    def advance(direction):
        return np.outer(t, [direction[0], 0., direction[1]])*scale

    return landing.trace(at*scale, gap*scale, plane*scale+ground, (gap+plane)*scale,
                         advance(pelvis), advance(mass if mass is not None else pelvis), scale, ground, space)


def check(m, count=1, start=0, end=16):
    return landing.check(m, dict(count=count, startFrame=start, endFrame=end, evidence="travel"))


class Evidence(unittest.TestCase):
    def test_the_first_touch_not_the_end_of_settling_owns_the_event(self):
        m = synthetic()
        self.assertTrue(check(m)["passed"])
        self.assertTrue(check(m, 0, 0, 10)["passed"])
        self.assertTrue(check(m, 1, 10, 11)["passed"])
        self.assertTrue(check(m, 0, 11, 16)["passed"])
        row, = m.events
        self.assertEqual((row["startFrame"], row["frame"], row["endFrame"]), (4, 10, 11))
        self.assertEqual(row["supportFrames"], 6)

    def test_no_liftoff_no_stride_even_if_the_foot_stops_after_sliding(self):
        for height in (0., .005):
            m = synthetic(lift=height)
            answer = check(m)
            self.assertFalse(answer["passed"])
            self.assertEqual((answer["steps"], answer["landings"]), (0, 0))
            self.assertEqual(answer["events"][0]["focus"], "slide")

    def test_a_heel_rock_and_a_pivot_over_the_toes_are_not_steps(self):
        for angle in (0., 90., -90.):
            m = synthetic(delta=(0., 0.), toe=True, yaw=angle)
            self.assertTrue(check(m, 0)["passed"])
            self.assertEqual(check(m)["landings"], 0)
            if angle:
                self.assertEqual(m.events[0]["focus"], "pivot")

    def test_turning_in_place_is_a_landing_but_a_curved_stride_still_travels(self):
        at_rest = check(synthetic(yaw=74., pelvis=(.01, .01)), 0)
        self.assertEqual((at_rest["landings"], at_rest["events"][0]["focus"]), (1, "turn"))
        arc = synthetic(yaw=74., delta=(.24, .25), pelvis=(.09, .10))
        self.assertTrue(check(arc)["passed"])

    def test_sideways_backward_and_mirrored_steps_in_scene_metres(self):
        for x, z in ((1., 0.), (-1., 0.), (0., -1.), (0., 1.)):
            for size in (.65, 1.5):
                m = synthetic(delta=(.28*x, .28*z), pelvis=(.13*x, .13*z), ground=.85, scale=size)
                self.assertEqual(check(m)["stepFrames"], [10])
                self.assertAlmostEqual(m.events[0]["travelMetres"], .28*size)

    def test_a_small_foot_adjustment_or_a_stationary_body_does_not_advance(self):
        for m in (synthetic(delta=(0., .08)), synthetic(pelvis=(0., 0.)), synthetic(mass=(0., -.08))):
            self.assertTrue(check(m, 0)["passed"])
            self.assertEqual(m.events[0]["focus"], "adjust")

    def test_a_tread_and_a_jump_do_not_certify_a_level_step(self):
        m = synthetic(level=.12, lift=.18)
        self.assertEqual(check(m)["events"][0]["focus"], "level")
        self.assertTrue(check(m, 0)["passed"])
        jump = synthetic(support=False)
        for expected in (0, 1):
            answer = check(jump, expected)
            self.assertEqual((answer["landings"], answer["uncertain"]), (1, 1))
            self.assertIsNone(answer["passed"])
        self.assertFalse(check(jump, 2)["passed"])
        self.assertIsNone(check(None, 0)["passed"])
        self.assertIsNone(check(synthetic(opposite=.2))["passed"])
        self.assertIsNone(check(synthetic(space=np.repeat([0, 1], 8)))["passed"])

    def test_only_two_consecutive_high_and_low_samples_change_support(self):
        h = np.array([0., 0., .03, .015, .03, .03, 0., .011, .009, .008])
        np.testing.assert_array_equal(landing.stance(h), [1, 1, 1, 1, 0, 0, 0, 0, 1, 1])


class Authoring(KeyTests):
    @staticmethod
    def deck(data, *, moving=True, visible=True):
        """Add the same yaw, translation and rise to every body point and to the supporting surface."""
        n = len(data["root_positions"])
        t = np.linspace(0., 1., n) if moving else np.zeros(n)
        turn = Rotation.from_euler("y", 1.8*t[:, None]).as_matrix()
        shift = np.stack([.8*t, .42+.15*t, .2+.55*t], axis=1)
        xyz = data["posed_joints"] @ turn.swapaxes(1, 2)+shift[:, None]
        tracks = dict(posed_joints=xyz, global_rot_mats=turn[:, None] @ data["global_rot_mats"], root_positions=xyz[:, 0])
        bed = dict(name="bed", kind="floor", boxMin=[-2., -.08, -2.], boxMax=[2., 0., 2.], object="deck")
        return Stage(tracks, SK, obstacles=[bed] if visible else [], moving={"deck": (turn, shift)}, homes={"deck": np.zeros(3)})

    def test_platform_travel_alone_cannot_create_a_step_or_slide(self):
        _, _, tracks = self.author(poses=[dict(frame=0)], frames=36)
        deck = self.deck(tracks)
        prior = deck.root.copy()
        m = landing.measure(deck)
        self.assertTrue(check(m, 0, end=36)["passed"])
        self.assertEqual(m.events, [])
        np.testing.assert_array_equal(deck.root, prior)
        floating = landing.measure(self.deck(tracks, visible=False))
        self.assertIsNone(check(floating, 0, end=36)["passed"])

    def test_same_level_platform_keeps_the_footfalls_of_the_ground_take(self):
        poses = [dict(frame=0, move="walk", steps=4, pelvis=dict(position=[0., 1., 0.])),
                 dict(frame=64, pelvis=dict(position=[0., 1., 1.4]))]
        _, _, tracks = self.author(poses=poses, frames=65)
        ground = landing.measure(Stage(tracks, SK))
        high = landing.measure(self.deck(tracks, moving=False))
        ride = landing.measure(self.deck(tracks))
        self.assertTrue(check(ride, 4, end=65)["passed"])
        self.assertEqual(ground.events, high.events)
        self.assertEqual(ride.events, [dict(event, platform="deck") for event in ground.events])
        self.assertEqual(landing.drags(self.deck(tracks)), [])

    def test_a_turn_has_landings_but_fails_the_same_number_of_travel_steps(self):
        args = dict(poses=[dict(frame=0, move="turn", steps=4, pelvis=dict(position=[0., 1., 0.], yawDegrees=0.)),
                           dict(frame=64, pelvis=dict(position=[0., 1., 0.], yawDegrees=150.))], frames=65)
        base = dict(count=4, startFrame=0, endFrame=65)
        args["taskChecks"] = dict(steps=[base])
        with motion_rules.by(13):
            old, prior, _ = self.author(**args)
        motion_keys.verify(prior, args, old)
        args["taskChecks"]["steps"].append(dict(base, evidence="travel"))
        r, data, _ = self.author(**args)
        for key in ("local_rot_mats", "root_positions"):
            np.testing.assert_allclose(prior[key], data[key], atol=.01)     # Legs that stand may get a little straighter since rules 64.
        ordinary, measured = r["keys"]["task"]["checks"]["steps"]
        self.assertEqual(ordinary, old["keys"]["task"]["checks"]["steps"][0])
        self.assertTrue(ordinary["passed"])
        self.assertEqual((measured["steps"], measured["landings"]), (0, 4))
        self.assertFalse(measured["passed"])
        motion_keys.verify(data, args, r, new=True)
        fake = deepcopy(r)
        fake["keys"]["task"]["checks"]["steps"][1]["steps"] = 4
        with self.assertRaises(ValueError):
            motion_keys.verify(data, args, fake, new=True)


class DragEvidence(unittest.TestCase):
    @staticmethod
    def tracks(distance=.16, *, yaw=0., pitch=0., lift=0., floor=0., duration=10):
        """Translate, turn or roll a whole rigid skeleton about a left toe. Preserve every joint distance."""
        import motion_skin
        bind = motion_skin.body()["bind"]
        at = bind[None, :, :3, 3]
        rotation = bind[None, :, :3, :3]
        vertices = motion_skin.all_of("left-foot", rotation, at)[0]
        toe = vertices[(vertices[:, 1] < .01) & (vertices[:, 2] > np.percentile(vertices[:, 2], 90))].mean(0)
        t = np.clip((np.arange(duration+10)-4)/duration, 0., 1.)
        turn = Rotation.from_euler("yx", np.stack([yaw*t, pitch*t], axis=1), degrees=True).as_matrix()
        xyz = (at-toe) @ turn.swapaxes(1, 2)+toe
        rotated = turn[:, None] @ rotation
        y = motion_skin.all_of("left-foot", rotated, xyz)[:, :, 1]
        xyz[:, :, 1] += (floor-landing.lowest(y)+lift*np.sin(t*np.pi))[:, None]
        xyz[:, :, 0] += distance*t[:, None]
        return dict(posed_joints=xyz, global_rot_mats=rotated, root_positions=xyz[:, 0])

    def test_ankle_lift_does_not_hide_a_drag_on_the_toes(self):
        for pitch in (0., 35.):
            for size in (.7, 1., 1.4):
                scene = Stage(self.tracks(pitch=pitch), SK, size=size)
                row, = [r for r in landing.drags(scene) if r["joint"] == "left-foot"]
                self.assertEqual((row["surface"], row["startFrame"], row["endFrame"]), ("ground", 4, 15))
                self.assertAlmostEqual(row["driftMetres"], .16*size, delta=.004)
                self.assertGreaterEqual(row["pointCount"], 3)
                self.assertIn(row["peakFrame"], range(5, 15))

    def test_crop_charges_only_pairs_of_frames_inside_the_window(self):
        scene = Stage(self.tracks(), SK)
        for span in ((4, 5), (5, 11), (10, 20), (14, 16)):
            self.assertEqual(landing.drags(scene, window=span), [])
        row, = [r for r in landing.drags(scene, window=(6, 14)) if r["foot"] == "left"]
        self.assertEqual((row["startFrame"], row["endFrame"], row["driftMetres"]), (6, 14, .112))

    def test_landings_and_slides_share_an_existing_measurement_even_if_unavailable(self):
        from unittest.mock import patch
        scene = Stage(self.tracks(), SK)
        measured = landing.measure(scene)
        expected = landing.drags(scene)
        with patch.object(landing, "measure", side_effect=AssertionError("measured twice")):
            self.assertEqual(landing.drags(scene, measured=measured), expected)
            self.assertEqual(landing.drags(scene, measured=None), [])

    def test_sole_motion_is_a_versioned_review_and_leaves_both_verdicts_alone(self):
        import motion_task
        from unittest.mock import patch
        scene = Stage(self.tracks(), SK)
        keys = dict(passed=True)
        goals = dict(steps=[dict(startFrame=0, endFrame=scene.n, count=0, evidence="travel")])
        with motion_rules.by(14):
            self.assertIs(motion_task.soles(scene, keys), ...)
            self.assertNotIn("soleMotion", keys)
        with motion_rules.by(15):
            self.assertIs(motion_task.soles(scene, keys, category="grip"), ...)
            self.assertNotIn("soleMotion", keys)
            measured = motion_task.soles(scene, keys, (6, 14), "support")
            with patch.object(landing, "measure", side_effect=AssertionError("measured twice")):
                task = motion_task.report(scene, keys, goals, {}, measured=measured)
        self.assertTrue(task["geometryPassed"])
        self.assertTrue(task["declaredPassed"])
        self.assertEqual(task["checks"]["steps"][0]["steps"], 0)
        self.assertEqual(task["review"][0]["kind"], "soleMotion")
        self.assertEqual(task["review"][0]["driftMetres"], .112)

    def test_a_fixed_toe_a_lift_a_short_scuff_and_an_unsupported_glide_do_not_qualify(self):
        for kwargs in (dict(distance=0., yaw=90.), dict(distance=0., pitch=52.), dict(lift=.09), dict(distance=.08),
                       dict(floor=.32), dict(floor=.008), dict(floor=-.08), dict(duration=2)):
            scene = Stage(self.tracks(**kwargs), SK)
            self.assertFalse([r for r in landing.drags(scene) if r["foot"] == "left"], kwargs)

    def test_support_motion_is_removed_even_at_ground_level(self):
        for distance in (0., .16):
            scene = Authoring.deck(self.tracks(distance))
            rows = [r for r in landing.drags(scene) if r["foot"] == "left"]
            self.assertEqual(len(rows), int(distance > 0.))
            if rows:
                self.assertEqual((rows[0]["surface"], rows[0]["platform"], rows[0]["driftMetres"]), ("bed", "deck", .16))
        scene = Authoring.deck(self.tracks(0.))
        spin, shift = scene.moving["deck"]
        scene.xyz[:, :, 1] -= shift[:, 1, None]
        shift[:, 1] = 0.
        self.assertEqual(landing.drags(scene), [])

    def test_long_slides_count_the_boundary_between_chunks_once(self):
        row, = [r for r in landing.drags(Stage(self.tracks(.32, duration=160), SK)) if r["foot"] == "left"]
        self.assertEqual((row["startFrame"], row["endFrame"], row["driftMetres"]), (4, 165, .32))

    def test_a_jump_off_a_tread_has_no_common_surface(self):
        tracks = self.tracks(.75, lift=.22, duration=18)
        y = np.clip((22-np.arange(28))/18, 0., 1.)*.28
        tracks["posed_joints"][:, :, 1] += y[:, None]
        tread = dict(name="box", kind="floor", boxMin=[-1., .18, -1.], boxMax=[.35, .28, 1.])
        scene = Stage(tracks, SK, obstacles=[tread])
        self.assertEqual(landing.drags(scene), [])


if __name__ == "__main__":
    unittest.main()
