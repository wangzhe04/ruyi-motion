"""A placed route must keep its curve, footfalls and clearance in the scene."""
import numpy as np

import motion_fit
import motion_keys
import motion_kit
import motion_rules
import motion_steps
from test_motion_keys import KeyTests


def corner(sign=1):
    poses = []
    for f, x, z, yaw in ((0, 0., 0., 0.), (53, 0., 1.2, 45.), (105, 1.2, 1.2, 90.)):
        poses.append(dict(frame=f, pelvis=dict(position=[x*sign, .99, z], yawDegrees=yaw*sign),
                          support=list(motion_steps.BOTH), **({"move": "walk"} if f < 105 else {})))
    return dict(poses=poses)


def gait(args):
    return motion_steps.expand(args)[0]["gait"]


def axes(yaw):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


class TravelRotation(KeyTests):
    def assert_placed(self, original, moved, yaw, position):
        self.assertEqual(len(original), len(moved))
        for first, second in zip(original, moved):
            self.assertEqual(first["falls"], second["falls"])
            self.assertEqual(first["holds"], second["holds"])
            headings = np.asarray(second["heading"])-first["heading"]-yaw
            np.testing.assert_allclose((headings+180.) % 360.-180., 0., atol=.0001)
            for key in ("pelvis", "left", "right"):
                a, b = (np.asarray(r["pelvis"] if key == "pelvis" else r["feet"][key])[:, :3] for r in (first, second))
                np.testing.assert_allclose((b-position) @ axes(yaw), a, atol=.00001)

    def test_both_bends_keep_their_marks_across_the_heading_seam(self):
        position = [2.35, 0., -1.3]
        with motion_rules.by(11):
            for side in (-1, 1):
                req = corner(side)
                original = gait(req)
                for yaw in (30., -45., -179.999, 179.999, 147.3):
                    with self.subTest(side=side, yaw=yaw):
                        moved = motion_fit.moved(req, position, yaw)
                        for row in moved["poses"]:
                            body = row["pelvis"]
                            body["yawDegrees"] = (body["yawDegrees"]+180.) % 360.-180.
                        self.assert_placed(original, gait(moved), yaw, position)

    def test_non_axis_aligned_chair_approach_from_either_side(self):
        # Feet turn to face the seat, then turn away from the back before sitting.
        anchors = dict(start=dict(position=[-1.2, .99, 1.66], yawDegrees=90.),
                       bend=dict(position=[0., .99, 1.66], yawDegrees=135.),
                       arrive=dict(position=[0., .99, .46], yawDegrees=180.),
                       ready=dict(position=[0., .99, .46], yawDegrees=0.))
        poses = [dict(frame=f, pelvis=dict(anchor=name), support=list(motion_steps.BOTH),
                      **({"move": mode} if mode else {}))
                 for f, name, mode in ((0, "start", "walk"), (53, "bend", "walk"), (105, "arrive", "turn"), (168, "ready", None))]

        def journey(side, yaw, offset):
            chair = dict(preset="chair", side=side, position=offset, yawDegrees=yaw, anchors=anchors)
            return gait(motion_kit.expand(dict(kits=[chair], poses=poses)))

        with motion_rules.by(11):
            for side in ("left", "right"):
                original = journey(side, 0., [0., 0., 0.])
                self.assertEqual(len(original), 2)
                offset = [1.25, 0., -2.5]
                placed = journey(side, 39., offset)
                self.assert_placed(original, placed, 39., offset)
                self.assertAlmostEqual(placed[-1]["heading"][-1], 39., places=5)

    def test_wall_clearance_changes_only_for_a_real_collision(self):
        wall = dict(name="divider", boxMin=[-.48, 0., .2], boxMax=[-.28, .75, 1.12])
        req = motion_fit.moved(dict(corner(), obstacles=[wall]), [.75, 0., 1.3], 45.)
        with motion_rules.by(10):
            previous, data, _ = self.author(**req)
            self.assertFalse(previous["keys"]["passed"])
            self.assertTrue(any(r["obstacle"] == "divider" and r["depthMetres"] > .04 for r in previous["keys"]["clearance"]))
        self.assertFalse(motion_keys.verify(data, req, previous)["passed"])
        with motion_rules.by(11):
            current, _, _ = self.author(**req)
            self.assertTrue(current["keys"]["passed"], current["keys"]["warnings"])
            self.assertEqual(current["keys"]["clearance"], [])
            wall["boxMax"][0] = -.20
            blocked = motion_fit.moved(dict(corner(), obstacles=[wall]), [.75, 0., 1.3], 45.)
            actual, _, _ = self.author(**blocked)
            self.assertFalse(actual["keys"]["passed"])
            self.assertTrue(actual["keys"]["clearance"])


if __name__ == "__main__":
    import unittest
    unittest.main()
