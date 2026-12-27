"""Feet of a motion out of the model: how far they slide, which joints go too far, and the pass that holds a foot that stands. Every answer is
known beforehand, because the motions are made up here."""
import json
from pathlib import Path
import re
import unittest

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


if __name__ == "__main__":
    unittest.main()
