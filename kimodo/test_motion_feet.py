"""Feet of a motion out of the model: how far they slide, which joints go too far, and the pass that holds a foot that stands. Every answer is
known beforehand, because the motions are made up here."""
import json
from pathlib import Path
import re
import unittest
import unittest.mock

import numpy as np
from scipy.spatial.transform import Rotation

from compose import skeleton
import motion_feet as feet
import motion_rules as rules
from motion_edit import solve_limb
from motion_quality import effector_index, pose_tracks

FLAT = .0808                                  # An ankle over a foot that is flat on the ground.
HIGH = 1.0                                    # The hips of somebody whose knees are a little bent.


def turned(degrees, axis="y"):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def person(n=60, joints=30, *, root=None, left=(0., 0., 0.), right=(0., 0., 0.), yaw=None, pitch=None, hips=None):
    """Somebody who stands with straight arms at his sides. root: his way in metres. left, right: how far each ankle is from its place under a
    body that never moved, one row or one for each frame. yaw, pitch: turns of the left foot in the world about its ankle, in degrees.
    hips: degrees that he turns over his feet. His left foot turns along unless yaw takes that off."""
    sk = skeleton(joints)
    names = sk.bone_order_names
    r = np.tile(np.eye(3), (n, joints, 1, 1))
    p = np.tile([0., HIGH, 0.], (n, 1))+(0. if root is None else np.asarray(root, float))
    if hips is not None:
        r[:, 0] = Rotation.from_euler("y", (np.zeros(n)+hips)[:, None], degrees=True).as_matrix()
    for name, bend in (("Leg", -12.), ("Shin", 24.), ("Foot", -12.)):      # Knees are never quite straight.
        for side in ("Left", "Right"):
            r[:, names.index(side+name)] = turned(bend, "x")
    for side, degrees in (("Left", 70.), ("Right", -70.)):
        r[:, names.index(side+"Arm")] = turned(-degrees, "z")
    for name, way in (("left-foot", left), ("right-foot", right)):
        data = pose_tracks(r, p, sk, 30)
        ankle = data["posed_joints"][:, effector_index(sk, name)]
        x = .10 if name == "left-foot" else -.10
        solve_limb(r, data, sk, name, np.array([x, FLAT, 0.])+np.asarray(way, float)-ankle)
    foot, shin = names.index("LeftFoot"), names.index("LeftShin")
    if yaw is not None or pitch is not None:
        world = pose_tracks(r, p, sk, 30)["global_rot_mats"]
        extra = Rotation.from_euler("yx", np.stack([np.zeros(n)+(0. if yaw is None else yaw), np.zeros(n)+(0. if pitch is None else pitch)], 1), degrees=True).as_matrix()
        r[:, foot] = world[:, shin].swapaxes(-1, -2) @ extra @ world[:, foot]
    return r, p, sk


def on_steps(n=90, slip=.05, high=(.18, .36)):
    """Somebody goes up two steps and stands there, the left foot on the first and the right one on the second. Both creep."""
    left = ramp(n, 10, 20, [0., high[0], .3])+ramp(n, 30, 80, [0., 0., slip])
    right = ramp(n, 22, 32, [0., high[1], .3])+ramp(n, 40, 80, [slip, 0., 0.])
    for way, a, b in ((left, 10, 20), (right, 22, 32)):
        way[:, 1] += .06*np.sin(np.pi*np.interp(np.arange(n), [a, b], [0., 1.]))
    return person(n, left=left, right=right, root=ramp(n, 10, 34, [0., high[0]-.02, .15]))


def ramp(n, a, b, way):
    """0 up to frame a, way from frame b on, even in between."""
    return np.interp(np.arange(n), [a, b], [0., 1.])[:, None]*np.asarray(way, float)


def stair_edit(jitter, travel=.12, drop=.03, frames=23, *, right_until=32):
    left = ramp(90, 10, 20, [0., .18, .3])
    right = ramp(90, 22, 32, [0., .36, .3])
    root = ramp(90, 10, 34, [0., .16, .15])
    left[20:, 1] += jitter*np.sin(np.arange(70)*np.pi/5)
    right[32:right_until, 1] += .003*np.sin(np.arange(right_until-32)*np.pi/5)
    amount = np.interp(np.arange(90), [55-frames, 55, 55+frames], [0., 1., 0.])
    left[:, 0] += travel*amount
    root[:, 1] -= drop*amount
    return person(90, 77, root=root, left=left, right=right)


def walking(n=161, stride=.32, slip=.02, joints=30):
    t = np.arange(n)
    root = np.stack([t*0., t*0.-.02, t*stride/32], axis=1)

    def foot(phase):
        cycle, at = np.divmod(t+phase, 32)
        step = np.clip((at-20)/12, 0., 1.)
        z = (cycle+(10-phase)/32)*stride + slip*(np.minimum(at, 20)/20-.5) + (stride-slip)*step
        return np.stack([t*0., .09*np.sin(np.pi*step), z], axis=1)

    return person(n, joints, root=root, left=foot(0), right=foot(16))


def places(r, p, sk, name):
    return pose_tracks(r, p, sk, 30)["posed_joints"][:, sk.bone_order_names.index(name)]


class Measures(unittest.TestCase):
    def test_a_slow_rise_is_not_a_staircase_even_with_the_other_foot_up(self):
        left = ramp(60, 0, 59, [0., .12, .30])+[0., .12, 0.]
        for h in (0., .12):
            r, p, sk = person(left=left, right=[0., h, 0.])
            self.assertFalse(feet.footing(feet.Legs(r, p, sk), 0))

    def test_a_glide_near_the_floor_threshold_is_counted_once(self):
        way = ramp(135, 0, 134, [0., 0., .40])
        for frequency in (.1, .65):
            with self.subTest(frequency=frequency):
                way[:, 1] = .017+.002*np.sin(np.arange(135)*frequency)
                r, p, sk = person(135, root=way, left=way, right=way)
                self.assertAlmostEqual(feet.measure(r, p, sk)["slideMetres"], .80, 4)

    def test_the_top_of_a_jump_is_not_a_step_even_when_it_is_slow(self):
        up = np.zeros((60, 3))
        up[:, 1] = np.maximum(0., .25-.0018*(np.arange(60)-30)**2)
        r, p, sk = person(left=up, right=up, root=up)
        self.assertFalse(any(a <= 30 < b for a, b in feet.footing(feet.Legs(r, p, sk), 0)))

    def test_two_raised_feet_without_a_rise_of_the_body_are_uncertain(self):
        way = ramp(60, 5, 55, [.03, 0., 0.])+[0., .25, 0.]
        r, p, sk = person(left=way, right=way)
        self.assertIsNone(feet.measure(r, p, sk)["slideMetres"])
        q, root, told = feet.hold(r, p, sk)
        self.assertEqual(told["stands"], 0)
        self.assertEqual(q.tobytes(), r.tobytes())

    def test_one_ruler_including_between_floor_and_step(self):
        for height in (0., .016, .018, .02, .18):
            for distance, frames, expected in ((.03, 50, .03), (.04, 1, 0.), (.025, 1, .025), (.12, 5, .12)):
                with self.subTest(height=height, distance=distance):
                    up = np.array([0., height, 0.])
                    r, p, sk = person(root=up, right=up, left=up+ramp(60, 5, 5+frames, [distance, 0., 0.]))
                    told = feet.measure(r, p, sk)
                    for name in ("slideMetres", "wholeFootMetres"):
                        self.assertAlmostEqual(told[name], expected, 5)

    def test_finish_keeps_the_original_intervals_across_a_speed_threshold(self):
        r, p, sk = person(left=ramp(60, 25, 26, [.033, 0., 0.]), right=ramp(60, 20, 30, [.002, 0., 0.]))
        q, root, _ = person(left=ramp(60, 25, 26, [.034, 0., 0.]))
        data = pose_tracks(r, p, sk, 30)
        data.update(local_rot_mats=r, root_positions=p)
        told = dict(stands=2, givenBack=0, loweredMetres=0., heelDegrees=0.)
        with unittest.mock.patch.object(feet, "hold", return_value=(q, root, told)):
            _, report = feet.finish(data, sk, window=(15, 40))
        self.assertAlmostEqual(report["slideBeforeMetres"], .035, 4)
        self.assertAlmostEqual(report["slideMetres"], .034, 4)
        self.assertAlmostEqual(report["wholeFootMetres"], .034, 4)

    def test_finish_returns_the_original_if_the_correction_adds_slide_or_a_toe_tip_jump(self):
        r, p, sk = person(joints=77)
        data = pose_tracks(r, p, sk, 30)
        for name in ("slide", "tip"):
            q = r.copy()
            if name == "tip":
                q[25, sk.bone_order_names.index("RightToeBase")] = turned(20.)
            else:
                q, _, _ = person(joints=77, left=ramp(60, 20, 40, [.002, 0., 0.]))
            told = dict(stands=2, givenBack=0, loweredMetres=0., heelDegrees=0.)
            with self.subTest(name), unittest.mock.patch.object(feet, "hold", return_value=(q, p, told)):
                result, report = feet.finish(data, sk)
                self.assertIs(result, data)
                self.assertEqual((report["stands"], report["givenBack"]), (0, 2))

    def test_no_stand_can_be_inferred_from_a_single_frame(self):
        r, p, sk = person(1)
        data, report = feet.finish(dict(local_rot_mats=r, root_positions=p), sk)
        self.assertEqual(report["stands"], 0)
        self.assertIsNone(report["slideMetres"])
        self.assertIn("not sure", report["note"])

    def test_an_unsupported_raised_foot_is_left_alone_and_not_reported_as_zero(self):
        for h in (.12, .35):
            with self.subTest(h=h):
                r, p, sk = person(left=ramp(60, 5, 55, [.03, 0., 0.])+[0., h, 0.])
                q, root, told = feet.hold(r, p, sk)
                self.assertEqual(told["stands"], 1)
                self.assertEqual(q.tobytes(), r.tobytes())
                data = dict(local_rot_mats=r, root_positions=p)
                for way in ("model", "held"):
                    result, report = feet.finish(data, sk, way)
                    self.assertIs(result, data)
                    self.assertNotIn("stepFrames", report)
                    self.assertIsNone(report["slideMetres"])
                    self.assertIn("not sure", report["note"])
                    self.assertNotIn("0 cm", report["note"])

    def test_a_faster_circle_in_the_air_does_not_establish_support(self):
        import motion_findings
        angle = np.linspace(0., 2*np.pi, 31)
        for speed in (.54, .56):
            with self.subTest(speed=speed):
                radius = speed/(2*feet.FPS*np.sin(np.pi/30))
                left = np.stack([radius*np.cos(angle), np.full(31, .12), .15+radius*np.sin(angle)], axis=1)
                r, p, sk = person(31, 77, left=left)
                self.assertFalse(feet.steps(feet.Legs(r, p, sk), 0))
                _, report = feet.finish(pose_tracks(r, p, sk, 30), sk)
                self.assertEqual(report["beyondDegrees"], 0.)
                self.assertIsNone(report["slideMetres"])
                self.assertEqual([row["code"] for row in motion_findings.feet(dict(feet=report), {})], ["feet_uncertain"])

    def test_height_jitter_on_a_step_does_not_hide_drift_as_zero(self):
        up = np.array([0., .18, 0.])
        for pad in (0, 15):
            with self.subTest(pad=pad):
                n = 60+2*pad
                left = up+ramp(n, pad+5, pad+55, [.03, 0., 0.])
                left[pad:pad+60, 1] += .003*np.sin(np.arange(60)*np.pi/5)
                r, p, sk = person(n, 77, root=up, left=left, right=up)
                _, report = feet.finish(pose_tracks(r, p, sk, 30), sk)
                for field in ("slideBeforeMetres", "slideMetres", "wholeFootMetres"):
                    self.assertIsNone(report[field])

    def test_ascent_does_not_hide_a_wavering_foot_on_a_step(self):
        import motion_findings
        for jitter, distance, code in ((.003, None, "feet_uncertain"), (0., .24, "feet_slide")):
            with self.subTest(jitter=jitter):
                r, p, sk = stair_edit(jitter)
                data, report = feet.finish(pose_tracks(r, p, sk, 30), sk, window=(25, 86))
                toe = data["posed_joints"][25:86, sk.bone_order_names.index("LeftToeBase")]
                self.assertAlmostEqual(np.linalg.norm(np.diff(toe[:, [0, 2]], axis=0), axis=1).sum(), .24, 4)
                for field in ("slideBeforeMetres", "slideMetres", "wholeFootMetres"):
                    self.assertEqual(report[field], distance)
                self.assertEqual([row["code"] for row in motion_findings.feet(dict(feet=report), {})], [code])

    def test_a_fast_glide_after_an_ascent_stays_on_the_confirmed_step(self):
        r, p, sk = stair_edit(0., frames=5)
        _, report = feet.finish(pose_tracks(r, p, sk, 30), sk, "model", window=(25, 86))
        self.assertEqual(report["slideMetres"], .24)

    def test_only_the_wavering_end_of_an_ascent_is_uncertain(self):
        r, p, sk = stair_edit(.003)
        end = 20+feet.HIGH["frames"]
        data = pose_tracks(r[:end], p[:end], sk, 30)
        _, early = feet.finish(data, sk, "model", window=(0, 19))
        _, late = feet.finish(data, sk, "model", window=(20, end))
        self.assertIsNotNone(early["slideMetres"])
        self.assertIsNone(late["slideMetres"])

    def test_a_foot_that_stands_does_not_slide(self):
        for joints in (30, 77):
            told = feet.measure(*person(joints=joints))
            self.assertAlmostEqual(told["slideMetres"], 0., 6)
            self.assertAlmostEqual(told["wholeFootMetres"], 0., 6)
            self.assertEqual(told["beyondDegrees"], 0.)

    def test_the_way_of_a_dragged_foot_is_told_in_metres(self):
        told = feet.measure(*person(left=ramp(60, 10, 30, [0., 0., .12])))
        self.assertAlmostEqual(told["slideMetres"], .12, 4)
        self.assertAlmostEqual(told["wholeFootMetres"], .12, 4)
        both = feet.measure(*person(left=ramp(60, 10, 30, [0., 0., .12]), right=ramp(60, 35, 50, [.05, 0., 0.])))
        self.assertAlmostEqual(both["slideMetres"], .17, 4)

    def test_a_foot_in_the_air_does_not_slide(self):
        way = ramp(60, 10, 30, [0., 0., .4])
        way[:, 1] = .1*np.sin(np.pi*np.interp(np.arange(60), [8, 32], [0., 1.]))
        # The first and the last of it are as low as a foot that stands.
        self.assertLess(feet.measure(*person(left=way))["slideMetres"], .05)
        quick = ramp(60, 10, 14, [0., 0., .2])                                          # 1.5 m/s
        self.assertAlmostEqual(feet.measure(*person(left=quick, root=quick*.5))["slideMetres"], 0., 6)

    def test_a_foot_that_turns_on_its_ankle_moves_its_toe_and_not_the_whole_foot(self):
        told = feet.measure(*person(yaw=np.interp(np.arange(60), [10, 40], [0., 30.])))
        self.assertAlmostEqual(told["slideMetres"], np.radians(30)*.1323, 3)
        self.assertLess(told["wholeFootMetres"], .002)

    def test_the_worst_joint_is_named_with_its_frame(self):
        r, p, sk = person()
        ankle = sk.bone_order_names.index("RightFoot")
        r[33, ankle] = turned(-41., "x")
        told = feet.measure(r, p, sk)
        self.assertAlmostEqual(told["beyondDegrees"], 11., 4)
        self.assertEqual((told["beyondJoint"], told["beyondFrame"]), ("right ankle", 33))
        r[20, sk.bone_order_names.index("LeftShin")] = turned(-30., "x")                # A knee that bends the wrong way.
        told = feet.measure(r, p, sk)
        self.assertAlmostEqual(told["beyondDegrees"], 22., 4)
        self.assertEqual((told["beyondJoint"], told["beyondFrame"]), ("left knee", 20))

    def test_a_foot_that_is_turned_sideways_in_its_shin_is_past_its_limit(self):
        r, p, sk = person(hips=np.full(60, 50.), yaw=np.full(60, -50.))
        told = feet.measure(r, p, sk)
        self.assertEqual(told["beyondJoint"], "left ankle")
        self.assertAlmostEqual(told["beyondDegrees"], 50.-rules.generated("limits")["ankle sideways"][1], 0)
        self.assertEqual(feet.measure(*person(hips=np.full(60, 25.), yaw=np.full(60, -25.)))["beyondDegrees"], 0.)

    def test_feet_that_stand_on_steps_slide_as_those_on_the_floor(self):
        r, p, sk = on_steps()
        told = feet.measure(r, p, sk)
        self.assertAlmostEqual(told["slideMetres"], .10, 2)
        self.assertGreater(told["stepFrames"], 55)
        np.testing.assert_allclose(told["stepHeights"], [.18, .36], atol=.012)
        for still in (person(), person(root=[0., 0., 0.], left=drift(60, 5, 55, [0., 0., .06]))):
            self.assertNotIn("stepFrames", feet.measure(*still))
        # Somebody who lies there with his feet a little up does not stand on them.
        self.assertNotIn("stepFrames", feet.measure(*person(root=[0., -.85, 0.], left=[0., .15, .75], right=[0., .15, .75])))
        # Neither a step nor the top of a jump is a rest.
        t = (np.arange(60)-30)/30
        up = np.zeros((60, 3))
        up[:, 1] = np.maximum(0., .3-4.9*t*t)
        self.assertNotIn("stepFrames", feet.measure(*person(left=up, right=up, root=up)))

    def test_robots_and_other_bodies_are_not_measured(self):
        for joints in (22, 34):
            self.assertIsNone(feet.measure(np.tile(np.eye(3), (40, joints, 1, 1)), np.zeros((40, 3)), skeleton(joints)))

    def test_every_number_stands_in_the_table_and_is_explained(self):
        rows = rules.TABLE["generated"]["values"]
        text = "".join(path.read_text("utf8") for path in Path(feet.__file__).parent.glob("motion_*.py"))
        self.assertEqual(set(re.findall(r'\.generated\("([^"]+)"\)', text)), set(rows))
        for name, row in rows.items():
            with self.subTest(name=name):
                self.assertTrue(row["means"].endswith(".") and row["unit"])
                self.assertEqual(rules.generated(name), row["value"])
        self.assertIsInstance(rules.TABLE["generated"]["version"], int)
        json.dumps(rules.TABLE, allow_nan=False)


def drift(n, a, b, way):
    """A foot that ought to stand and creeps from frame a to frame b."""
    return ramp(n, a, b, way)


class Hold(unittest.TestCase):
    def test_a_brief_pivot_in_a_long_stand_keeps_its_heading(self):
        yaw = np.interp(np.arange(300), [130, 136, 142], [0., 24., 0.])
        r, p, sk = person(300, 77, yaw=yaw)
        toe = places(r, p, sk, "LeftToeBase")
        r, p, sk = person(300, 77, yaw=yaw, left=toe[0]-toe)
        q, root, _ = feet.hold(r, p, sk)
        self.assertLess(np.abs(places(q, root, sk, "LeftFoot")-places(r, p, sk, "LeftFoot")).max(), .001)

    def test_a_kick_ends_where_the_model_put_it_in_either_direction(self):
        way = ramp(90, 0, 35, [.06, 0., 0.])+ramp(90, 35, 89, [0., .4, .45])
        for path, endpoint in ((way, -1), (way[::-1], 0)):
            r, p, sk = person(90, left=path)
            q, root, _ = feet.hold(r, p, sk)
            self.same(r, q, endpoint)
            self.same(p, root, endpoint)

    def test_protected_stands_outside_the_edit_do_not_count(self):
        way = ramp(90, 10, 18, [0., .25, .10])+ramp(90, 18, 89, [0., .1, .35])
        r, p, sk = person(90, root=way, left=way, right=way)
        pins = [*range(20), *range(51, 90)]
        _, report = feet.finish(pose_tracks(r, p, sk, 30), sk, window=(19, 52), still=pins, still_feet=(pins, pins))
        self.assertEqual((report["stands"], report["givenBack"]), (0, 0))
        # Both feet are up and no step is confirmed there, so the new part has no sliding to report rather than none at all.
        self.assertIsNone(report["slideMetres"])
        self.assertEqual(report["note"], "Foot sliding in the new part is unknown. We are not sure where the feet stand.")

    def test_a_slow_rise_across_floor_height_keeps_its_speed(self):
        way = ramp(90, 0, 89, [0., .04, .145])
        r, p, sk = person(90, 77, root=way, left=way, right=way)
        held, _ = feet.finish(pose_tracks(r, p, sk, 30), sk)
        before = pose_tracks(r, p, sk, 30)["posed_joints"]
        indices = [k for k, name in enumerate(sk.bone_order_names) if name.endswith(("Leg", "Shin", "Foot", "ToeBase", "ToeEnd"))]
        for order in (1, 2):
            a, b = (np.linalg.norm(np.diff(v[:, indices], order, axis=0), axis=-1) for v in (before, held["posed_joints"]))
            self.assertLessEqual((b-a).max(), .005)

    def test_a_pinned_leg_keeps_its_stored_channels_when_the_other_leg_changes(self):
        r, p, sk = person(60, 77, right=ramp(60, 5, 55, [.03, 0., 0.]))
        data = pose_tracks(r, p, sk, 30)
        ankle = sk.bone_order_names.index("LeftFoot")
        keys = ("posed_joints", "global_rot_mats", "posed_joints_norootpos")
        data["posed_joints_norootpos"] = data["posed_joints"]-p[:, None]
        for key in keys:
            data[key][15, ankle] = np.nextafter(data[key][15, ankle], 1.)
        held, report = feet.finish(data, sk, still_feet=([15], ()))
        self.assertLess(report["slideMetres"], .001)
        for key in keys:
            self.same(data[key], held[key], (15, ankle))

    def test_walk_keeps_its_gain_and_model_keeps_every_byte(self):
        for joints in (30, 77):
            for stride, slip in ((.32, .02), (.48, .03)):
                with self.subTest(joints=joints, stride=stride):
                    r, p, sk = walking(stride=stride, slip=slip, joints=joints)
                    data = {k: v.astype("f4") for k, v in pose_tracks(r, p, sk, 30).items()}
                    original = {k: v.tobytes() for k, v in data.items()}
                    model, before = feet.finish(data, sk, "model")
                    held, after = feet.finish(data, sk)
                    self.assertAlmostEqual(before["slideMetres"], 10*slip, 3)
                    self.assertLess(after["slideMetres"], .10)
                    self.assertEqual({k: v.tobytes() for k, v in model.items()}, original)
                    was, now = (np.array(feet.Legs(row["local_rot_mats"], row["root_positions"], sk).places) for row in (model, held))
                    self.assertLessEqual(np.linalg.norm(now-was, axis=-1).max(), .03)
                    for order in (1, 2):
                        a, b = (np.linalg.norm(np.diff(track, order, axis=2), axis=-1) for track in (was, now))
                        self.assertLessEqual((b-a).max(), .005)

    def test_no_joint_speeds_up_or_snaps_at_a_pin(self):
        for joints in (30, 77):
            r, p, sk = person(joints=joints, yaw=np.interp(np.arange(60), [54, 58], [0., 24.]),
                              right=drift(60, 5, 55, [0., 0., .03]))
            q, root, _ = feet.hold(r, p, sk, still_feet=([58, 59], ()))
            was, now = (np.array(feet.Legs(m, x, sk).places) for m, x in ((r, p), (q, root)))
            for order in (1, 2):
                with self.subTest(joints=joints, order=order):
                    a, b = (np.linalg.norm(np.diff(track, order, axis=2), axis=-1) for track in (was, now))
                    self.assertLessEqual((b-a).max(), .005)
            self.assertLess(np.ptp(now[1, 3, :, 2]), .001)

    def test_real_correction_including_a_heel_lift_is_bounded(self):
        low = np.interp(np.arange(60), [10, 25, 35, 50], [0., 1., 1., 0.])[:, None]*[0., -.33, .1155]
        r, p, sk = person(root=low)
        q, root, told = feet.hold(r, p, sk)
        was, now = (np.array(feet.Legs(m, x, sk).places) for m, x in ((r, p), (q, root)))
        self.assertLessEqual(np.linalg.norm(now-was, axis=-1).max(), .03)
        self.assertGreater(told["heelDegrees"], 0.)
        self.assertLess(feet.measure(q, root, sk)["beyondDegrees"], feet.measure(r, p, sk)["beyondDegrees"])
        self.assertLess(np.abs(now[:, 3]-was[:, 3]).max(), .001)

    def same(self, one, other, where=slice(None)):
        self.assertEqual(one[where].tobytes(), other[where].tobytes())

    def test_a_foot_that_creeps_stays_where_it_stands(self):
        for joints in (30, 77):
            r, p, sk = person(joints=joints, left=drift(60, 5, 55, [.01, 0., .03]))
            q, root, told = feet.hold(r, p, sk)
            before, after = feet.measure(r, p, sk), feet.measure(q, root, sk)
            self.assertGreater(before["slideMetres"], .03)
            self.assertLess(after["slideMetres"], .001)
            self.assertEqual((told["stands"], told["givenBack"]), (2, 0))
            # The hips stay over the same place of the ground, and nothing but the legs changes.
            self.same(p, root, (slice(None), [0, 2]))
            legs = [sk.bone_order_names.index(side+part) for side in ("Left", "Right") for part in ("Leg", "Shin", "Foot", "ToeBase")]
            self.same(np.delete(r, legs, 1), np.delete(q, legs, 1))
            self.assertLess(np.abs(places(r, p, sk, "LeftToeBase")[:, 1]-places(q, root, sk, "LeftToeBase")[:, 1]).max(), .002)

    def test_feet_on_steps_are_held_there(self):
        for slip in (.03, .05):
            with self.subTest(slip=slip):
                r, p, sk = on_steps(slip=slip)
                q, root, told = feet.hold(r, p, sk)
                before, after = feet.measure(r, p, sk), feet.measure(q, root, sk)
                self.assertGreater(before["slideMetres"], 1.8*slip)
                self.assertLess(after["slideMetres"], .25*before["slideMetres"])
                self.assertGreaterEqual(told["stands"], 4)                          # Two on the floor, two on the steps.
                for name in ("LeftToeBase", "RightToeBase"):
                    was, now = places(r, p, sk, name), places(q, root, sk, name)
                    self.assertLess(np.abs(now-was)[:, 1].max(), .004)
                    self.assertLess(np.linalg.norm(now-was, axis=1).max(), rules.generated("hold.most")+1e-4)

    def test_no_foot_is_moved_more_than_a_little_from_where_the_model_put_it(self):
        most = rules.generated("hold.most")
        for way in (.06, .10, .14):
            with self.subTest(way=way):
                r, p, sk = person(90, left=drift(90, 5, 85, [0., 0., way]))
                q, root, told = feet.hold(r, p, sk)
                toe, was = places(q, root, sk, "LeftToeBase"), places(r, p, sk, "LeftToeBase")
                self.assertLess(np.linalg.norm(toe-was, axis=1).max(), most+1e-4)
                self.assertLessEqual(told["movedMetres"], most)
                self.assertLess(feet.measure(q, root, sk)["slideMetres"], way-1.5*most)
                # What is more than that still slides, and begins and ends softly.
                self.assertLess(np.abs(np.diff(toe[:, 2], 2)).max(), .002)

    def test_somebody_who_stands_still_is_left_alone(self):
        r, p, sk = person()
        q, root, told = feet.hold(r, p, sk)
        self.assertLess(np.abs(q-r).max(), 1e-9)
        self.assertLess(np.abs(root-p).max(), 1e-9)

    def test_a_clean_step_stays_as_it_is(self):
        way = ramp(60, 20, 32, [0., 0., .3])
        way[:, 1] = .12*np.sin(np.pi*np.interp(np.arange(60), [19, 33], [0., 1.]))
        r, p, sk = person(left=way, root=ramp(60, 16, 40, [0., 0., .15]))
        q, root, told = feet.hold(r, p, sk)
        self.assertLess(np.abs(places(q, root, sk, "LeftToeBase")-places(r, p, sk, "LeftToeBase")).max(), .002)
        self.assertLess(np.abs(places(q, root, sk, "RightToeBase")-places(r, p, sk, "RightToeBase")).max(), .002)

    def test_a_foot_that_creeps_between_two_steps_still_steps_as_high(self):
        way = drift(80, 0, 26, [0., 0., .05])+ramp(80, 30, 42, [0., 0., .3])+drift(80, 46, 79, [.04, 0., 0.])
        way[:, 1] = .12*np.sin(np.pi*np.interp(np.arange(80), [29, 43], [0., 1.]))
        r, p, sk = person(80, left=way, root=ramp(80, 16, 56, [0., 0., .2]))
        q, root, told = feet.hold(r, p, sk)
        toe = places(q, root, sk, "LeftToeBase")
        self.assertLess(np.ptp(toe[2:27, 2]), .001)
        self.assertLess(np.ptp(toe[48:78, 0]), .001)
        self.assertAlmostEqual(toe[:, 1].max(), places(r, p, sk, "LeftToeBase")[:, 1].max(), 2)
        # Nothing jerks where a hold begins or ends.
        self.assertLess(np.abs(np.diff(toe-places(r, p, sk, "LeftToeBase"), 2, axis=0)).max(), .012)

    def test_a_turn_on_the_ball_of_the_foot_stays_a_turn(self):
        yaw = np.interp(np.arange(60), [15, 40], [0., 60.])
        r, p, sk = person(yaw=yaw)
        # Turned about the ankle, so its toe goes round. Held, the toe stays and the foot has the same turn.
        q, root, told = feet.hold(r, p, sk)
        foot = sk.bone_order_names.index("LeftFoot")
        a, b = (pose_tracks(m, w, sk, 30)["global_rot_mats"][:, foot] for m, w in ((r, p), (q, root)))
        self.assertLess(np.degrees(Rotation.from_matrix(a.swapaxes(-1, -2) @ b).magnitude()).max(), .5)

    def test_a_foot_that_turns_away_with_the_hips_at_the_end_of_its_stand_is_let_go(self):
        """Somebody turns on the spot. His foot stands, turns along in its last frames and leaves."""
        n, frames = 110, np.arange(110)
        hips = np.interp(frames, [60, 84], [0., 48.])
        heading = np.interp(frames, [76, 80, 86], [0., 24., 48.])                         # Of the foot in the world.
        way = np.zeros((n, 3))
        way[:, 1] = .12*np.sin(np.pi*np.interp(frames, [80, 92], [0., 1.]))
        r, p, sk = person(n, left=way, hips=hips, yaw=heading-hips)
        q, root, told = feet.hold(r, p, sk)
        self.assertGreaterEqual(told["stands"], 2)
        foot = sk.bone_order_names.index("LeftFoot")
        before, after = (np.abs(np.degrees(Rotation.from_matrix(m[:, foot]).as_rotvec()[:, 1])) for m in (r, q))
        self.assertGreater(before.max(), 25.)
        self.assertLess((after-before).max(), 6.)
        self.assertLess(after.max(), before.max()+3.)
        # Before that it keeps its heading as ever.
        toe, ankle = (places(q, root, sk, name)[5:70] for name in ("LeftToeBase", "LeftFoot"))
        self.assertLess(np.ptp((toe-ankle)[:, 0]), .001)

    def test_a_pinned_foot_keeps_its_turn_at_the_end_of_a_stand(self):
        heading = np.interp(np.arange(60), [54, 58], [0., 24.])
        r, p, sk = person(yaw=heading)
        still = [58, 59]
        q, root, told = feet.hold(r, p, sk, still=still, still_feet=(still, still))
        self.same(q, r, still)
        self.same(root, p, still)

    def test_a_heading_that_would_twist_the_ankle_further_is_let_go_and_the_toe_is_held(self):
        """The ankle is near its limit all the time and the foot turns slowly with the hips. Held to one heading it would go past it."""
        drifts = np.interp(np.arange(60), [5, 55], [0., 9.])
        r, p, sk = person(hips=34.+drifts, yaw=np.full(60, -34.))
        self.assertLess(feet.measure(r, p, sk)["beyondDegrees"], 1.)
        q, root, told = feet.hold(r, p, sk)
        self.assertLess(feet.measure(q, root, sk)["beyondDegrees"], 1.)
        self.assertEqual((told["stands"], told["givenBack"]), (2, 0))
        self.assertGreater(feet.measure(r, p, sk)["slideMetres"], .04)
        self.assertLess(feet.measure(q, root, sk)["slideMetres"], .01)

    def test_a_flat_foot_that_wobbles_a_little_keeps_its_heel_too(self):
        r, p, sk = person(yaw=4.*np.sin(np.arange(60)/4.))
        q, root, told = feet.hold(r, p, sk)
        self.assertGreater(np.ptp(places(r, p, sk, "LeftToeBase")[:, 0]), .01)
        for name in ("LeftToeBase", "LeftFoot"):
            self.assertLess(np.ptp(places(q, root, sk, name)[2:-2, 0]), .002, name)

    def test_a_jump_keeps_its_flight(self):
        up = np.zeros((60, 3))
        up[:, 1] = np.maximum(0., .25-.0018*(np.arange(60)-30)**2)
        air = up[:, 1] > .06
        r, p, sk = person(left=up+drift(60, 0, 15, [0., 0., .04]), right=up, root=up)
        q, root, told = feet.hold(r, p, sk)
        self.same(p, root, air)
        middle = np.flatnonzero(air)[len(np.flatnonzero(air))//2]
        self.assertLess(np.abs(places(q, root, sk, "RightToeBase")-places(r, p, sk, "RightToeBase")).max(), .002)
        self.assertLess(np.abs(places(q, root, sk, "LeftToeBase")-places(r, p, sk, "LeftToeBase"))[middle].max(), .045)

    def test_somebody_who_skates_goes_on_skating(self):
        way = ramp(90, 0, 89, [0., 0., .9])                                                # 0.3 m/s on both feet, all the time.
        r, p, sk = person(90, left=way, right=way, root=way)
        q, root, told = feet.hold(r, p, sk)
        self.same(q, r)
        self.same(root, p)
        self.assertEqual(told["stands"], 0)

    def test_frames_that_have_to_stay_stay_and_name_the_place(self):
        r, p, sk = person(left=drift(60, 5, 55, [0., 0., .06]))
        still = [*range(12), *range(48, 60)]
        q, root, told = feet.hold(r, p, sk, still=still, still_feet=(still, still))
        self.same(q, r, still)
        self.same(root, p, still)
        toe, was = places(q, root, sk, "LeftToeBase"), places(r, p, sk, "LeftToeBase")
        self.assertLess(np.abs(np.diff(toe[:, 2])).max(), np.abs(np.diff(was[:, 2])).max()+.0005)
        one = [30]
        r, p, sk = person(left=drift(60, 5, 55, [0., 0., .03]))
        was = places(r, p, sk, "LeftToeBase")
        q, root, told = feet.hold(r, p, sk, still=one, still_feet=(one, ()))
        self.same(q, r, one)
        np.testing.assert_allclose(places(q, root, sk, "LeftToeBase")[5:55], np.tile(was[30], (50, 1)), atol=.001)

    def test_the_hips_come_down_a_little_for_a_leg_that_is_too_short(self):
        away = ramp(60, 10, 45, [0., 0., .13])                                             # The hips leave, and the left foot is dragged along.
        r, p, sk = person(left=away*.55, right=away, root=away+[0., .012, 0.])
        q, root, told = feet.hold(r, p, sk)
        self.assertGreater(told["loweredMetres"], .002)
        self.assertLess(told["loweredMetres"], rules.generated("hold.lower")+1e-9)
        self.assertTrue((root[:, 1] <= p[:, 1]+1e-12).all())
        self.assertLess(feet.measure(q, root, sk)["slideMetres"], .6*feet.measure(r, p, sk)["slideMetres"])

    def test_no_knee_goes_straight_that_was_bent(self):
        """The body leaves over a foot that creeps after it. Held back, its leg is short, also in the frames in which it has left already."""
        n, frames = 70, np.arange(70)
        for high in (0., -.012):
            with self.subTest(high=high):
                ahead = ramp(n, 10, 60, [0., 0., .42])
                way = ramp(n, 10, 40, [0., 0., .045])+ramp(n, 41, 58, [0., 0., .4])
                way[:, 1] = .05*np.sin(np.pi*np.interp(frames, [40, 58], [0., 1.]))
                r, p, sk = person(n, left=way, right=ahead, root=ahead+[0., high, 0.])
                q, root, told = feet.hold(r, p, sk)
                self.assertEqual(told["givenBack"], 0)
                self.assertGreater(told["movedMetres"], .02)

                def reach(r, p):
                    legs = feet.Legs(r, p, sk)
                    return np.linalg.norm(legs.ankle(0)-legs.places[0][0], axis=1)/sum(np.linalg.norm(legs.bones[0][k]) for k in (1, 2))
                before, after = reach(r, p), reach(q, root)
                self.assertGreater(before.max(), .97)
                self.assertLess((after-np.maximum(before, rules.generated("hold.reach"))).max(), 5e-5)

    def test_the_heel_comes_up_before_the_ankle_goes_too_far(self):
        low = np.zeros((60, 3))
        low[:, 1] = -.14*np.interp(np.arange(60), [10, 25, 35, 50], [0., 1., 1., 0.])       # A squat whose full heel lift fits within 3 cm.
        low[:, 2] = -.35*low[:, 1]
        r, p, sk = person(root=low)
        before = feet.measure(r, p, sk)
        self.assertGreater(before["beyondDegrees"], 4.)
        q, root, told = feet.hold(r, p, sk)
        self.assertEqual(feet.measure(q, root, sk)["beyondDegrees"], 0.)
        self.assertGreater(told["heelDegrees"], 3.)
        for name in ("LeftToeBase", "RightToeBase"):
            self.assertLess(np.abs(places(q, root, sk, name)-places(r, p, sk, name)).max(), .001, name)
        self.assertGreater(places(q, root, sk, "LeftFoot")[30, 1], places(r, p, sk, "LeftFoot")[30, 1]+.005)
        # The toes stay flat on the ground while the heel is up.
        toe = sk.bone_order_names.index("LeftToeBase")
        a, b = (pose_tracks(m, w, sk, 30)["global_rot_mats"][:, toe] for m, w in ((r, p), (q, root)))
        self.assertLess(np.abs(a-b).max(), 1e-6)

    def test_what_would_bend_a_joint_further_is_given_back(self):
        r, p, sk = person(left=drift(60, 5, 55, [0., 0., .06]))
        real = feet._held

        def bad(*args, **options):
            q, root, told = real(*args, **options)
            if any(row[0] == 0 for row in told["rows"]):
                q = q.copy()
                q[30, sk.bone_order_names.index("LeftShin")] = turned(-30., "x")
            return q, root, told
        with unittest.mock.patch.object(feet, "_held", bad):
            q, root, told = feet.hold(r, p, sk)
        self.assertEqual(told["givenBack"], 1)
        self.assertLess(np.abs(q-r)[:, [sk.bone_order_names.index("Left"+part) for part in ("Leg", "Shin", "Foot")]].max(), 1e-9)

        def always(*args, **options):
            q, root, told = real(*args, **options)
            q = q.copy()
            q[30, sk.bone_order_names.index("LeftShin")] = turned(-30., "x")
            return q, root, told
        with unittest.mock.patch.object(feet, "_held", always):
            q, root, told = feet.hold(r, p, sk)
        self.same(q, r)
        self.same(root, p)
        self.assertEqual(told["stands"], 0)

    def test_other_bodies_come_back_as_they_were(self):
        for joints in (22, 34):
            r, p = np.tile(np.eye(3), (40, joints, 1, 1)), np.zeros((40, 3))
            q, root, told = feet.hold(r, p, skeleton(joints))
            self.assertIs(q, r)
            self.assertIs(root, p)
            self.assertIsNone(told)

    def test_short_clips_and_their_edges(self):
        for n in (2, 3, 5, 9):
            r, p, sk = person(n, left=drift(n, 0, n-1, [0., 0., .01]))
            q, root, told = feet.hold(r, p, sk)
            self.assertEqual((q.shape, root.shape), (r.shape, p.shape))
            self.assertTrue(np.isfinite(q).all() and np.isfinite(root).all())


class Pick(unittest.TestCase):
    def row(self, slide=.05, beyond=0., legs=.2, **more):
        return dict(slideMetres=slide, beyondDegrees=beyond, legsMetres=legs, **more)

    def test_an_uncertain_take_keeps_the_better_measured_take_in_contention(self):
        rows = [self.row(.2402), self.row(0.), self.row(None, 1.01)]
        self.assertEqual(feet.pick(rows, 0.), 1)
        self.assertEqual(feet.pick([self.row(.24), self.row(.12), self.row(None, 1.)], 0.), 1)

    def test_missing_slide_does_not_outweigh_a_missed_target(self):
        self.assertEqual(feet.pick([self.row(None), self.row(.01, missesMetres=.3)], .08), 0)
        self.assertEqual(feet.pick([self.row(None), self.row(.01)], .08), 1)
        self.assertEqual(feet.pick([self.row(.20), self.row(.01, missesMetres=.05)], None), 0)

    def test_the_least_of_centimetres_and_degrees_is_taken(self):
        self.assertEqual(feet.pick([self.row(.30), self.row(.12), self.row(.20)], .08), 1)
        self.assertEqual(feet.pick([self.row(.12, 9.), self.row(.18)], .08), 1)            # 4 cm and 9 degrees against 10 cm.
        # What the clip slid as well earns nothing, and what is equal stays the first.
        self.assertEqual(feet.pick([self.row(.07), self.row(.01), self.row(.03)], .08), 0)

    def test_legs_that_go_through_each_other_are_taken_only_if_all_do(self):
        self.assertEqual(feet.pick([self.row(.01, legs=.03), self.row(.40)], .08), 1)
        self.assertEqual(feet.pick([self.row(.30, legs=.03), self.row(.10, legs=.01)], .08), 1)

    def test_the_gap_of_the_legs_is_measured_between_their_bones(self):
        r, p, sk = person()
        legs = feet.Legs(r, p, sk)
        self.assertAlmostEqual(feet.gap(legs), .20, 2)
        r, p, sk = person(left=ramp(60, 20, 30, [-.20, 0., 0.])*np.array([1., 0., 0.]))
        self.assertLess(feet.gap(feet.Legs(r, p, sk)), .02)

    def test_it_is_said_in_one_sentence_which_and_why(self):
        rows = [self.row(.304), self.row(.031), self.row(.12, 9.2, beyondJoint="left ankle")]
        self.assertEqual(feet.chosen(rows, 1), "Made 3 and used number 2: its feet slide 3 cm. Number 1: 30 cm. Number 3: 12 cm, the left ankle 9 degrees past its limit.")
        self.assertEqual(feet.chosen([self.row(.02, legs=.01), self.row(.05)], 1), "Made 2 and used number 2: its feet slide 5 cm. Number 1: 2 cm, one leg goes through the other.")


if __name__ == "__main__":
    unittest.main()
