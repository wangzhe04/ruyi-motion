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


def person(n=60, joints=30, *, root=None, left=(0., 0., 0.), right=(0., 0., 0.), yaw=None, pitch=None):
    """Somebody who stands with straight arms at his sides. root: his way in metres. left, right: how far each ankle is from its place under a
    body that never moved, one row or one for each frame. yaw, pitch: turns of the left foot in the world about its ankle, in degrees."""
    sk = skeleton(joints)
    names = sk.bone_order_names
    r = np.tile(np.eye(3), (n, joints, 1, 1))
    p = np.tile([0., HIGH, 0.], (n, 1))+(0. if root is None else np.asarray(root, float))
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


def ramp(n, a, b, way):
    """0 up to frame a, way from frame b on, even in between."""
    return np.interp(np.arange(n), [a, b], [0., 1.])[:, None]*np.asarray(way, float)


def places(r, p, sk, name):
    return pose_tracks(r, p, sk, 30)["posed_joints"][:, sk.bone_order_names.index(name)]


class Measures(unittest.TestCase):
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
    def same(self, one, other, where=slice(None)):
        self.assertEqual(one[where].tobytes(), other[where].tobytes())

    def test_a_foot_that_creeps_stays_where_it_stands(self):
        for joints in (30, 77):
            r, p, sk = person(joints=joints, left=drift(60, 5, 55, [.02, 0., .06]))
            q, root, told = feet.hold(r, p, sk)
            before, after = feet.measure(r, p, sk), feet.measure(q, root, sk)
            self.assertGreater(before["slideMetres"], .06)
            self.assertLess(after["slideMetres"], .001)
            self.assertEqual((told["stands"], told["givenBack"]), (2, 0))
            # The hips stay over the same place of the ground, and nothing but the legs changes.
            self.same(p, root, (slice(None), [0, 2]))
            legs = [sk.bone_order_names.index(side+part) for side in ("Left", "Right") for part in ("Leg", "Shin", "Foot", "ToeBase")]
            self.same(np.delete(r, legs, 1), np.delete(q, legs, 1))
            self.assertLess(np.abs(places(r, p, sk, "LeftToeBase")[:, 1]-places(q, root, sk, "LeftToeBase")[:, 1]).max(), .002)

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

    def test_the_heel_comes_up_before_the_ankle_goes_too_far(self):
        low = np.zeros((60, 3))
        low[:, 1] = -.33*np.interp(np.arange(60), [10, 25, 35, 50], [0., 1., 1., 0.])       # Down on flat feet with the knees far in front.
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
