"""A knee under a known floor, as distinct from a knee resting on it."""
import unittest

import numpy as np

import motion_keys
import motion_keys_solve as solver
import motion_readback as back
import motion_rules as rules
from test_motion_keys import KeyTests, SK
from test_motion_readback import body


def kneel(height=.46, scale=1., floor=0., support="ground"):
    def point(x, y, z):
        return [scale*x, floor+scale*y, scale*z]
    pose = dict(frame=0, support=["left-foot@"+support], pelvis=dict(position=point(0, height, -.25), pitchDegrees=12),
                leftFoot=point(.15, 0, .06), rightFoot=dict(position=point(-.13, .09, -.66), pitchDegrees=72))
    return dict(poses=[pose], frames=10, characterScale=scale, groundMetres=floor)


class KneeFloor(KeyTests):
    def test_a_knee_under_the_floor_used_to_be_only_advice(self):
        args = dict(frames=10, poses=[dict(frame=0, pelvis=[0, .46, -.25], rightFoot=[-.13, .09, -.66])])
        with rules.by(8):
            old, saved, _ = self.author(**args)
        self.assertTrue(old["keys"]["passed"])
        self.assertTrue(motion_keys.verify(saved, args, old)["passed"])
        result, data, tracks = self.author(**args)
        self.assertLess(tracks["posed_joints"][:, SK.bone_order_names.index("RightShin"), 1].max(), -.04)
        self.assertFalse(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertIn("right knee", result["keys"]["warnings"][0])
        self.assertTrue(result["keys"]["warnings"][0].endswith(back.FAILS))
        self.assertFalse(motion_keys.verify(data, args, result, new=True)["passed"])
        with self.assertRaisesRegex(ValueError, "older engine"):
            motion_keys.verify(saved, args, old, new=True)

    def test_the_floor_and_the_body_have_their_own_scale(self):
        for size, floor in ((.8, .4), (1.4, -.5)):
            for height, ok in ((.46, False), (.57, True)):
                with self.subTest(size=size, height=height):
                    result, _, tracks = self.author(**kneel(height, size, floor))
                    y = tracks["posed_joints"][0, SK.bone_order_names.index("RightShin"), 1]-floor/size
                    self.assertAlmostEqual(y, .052 if ok else -.046, delta=.005)
                    self.assertEqual(result["keys"]["passed"], ok, result["keys"]["warnings"])

    def test_a_foot_on_a_platform_no_longer_excuses_the_knee(self):
        with rules.by(63):
            self.assertTrue(self.author(**kneel(support="step"))[0]["keys"]["passed"])
        result, _, _ = self.author(**kneel(support="step"))
        self.assertFalse(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertIn("right knee", result["keys"]["warnings"][0])

    def test_only_the_grounded_part_of_a_step_counts(self):
        points = dict(leftFoot=np.zeros((15, 3)), rightFoot=np.zeros((15, 3)))
        points["leftFoot"][:2, 1] = -.18
        points["leftFoot"][2:4, 1] = points["rightFoot"][2:4, 1] = .18
        asked = dict(poses=[dict(frame=0), dict(frame=5, support=["right-foot@step"]),
                            dict(frame=9, support=["left-foot@ground"])],
                     contacts=[dict(joint="right-foot", object="pedal", startFrame=10, endFrame=12)],
                     ballistic=[dict(startFrame=12, endFrame=14)])
        self.assertEqual(np.flatnonzero(motion_keys._on_floor(asked, points)).tolist(), [4, 9, 14])

    @rules.by(63)
    def test_old_knee_check_counts_only_consecutive_frames_below_the_limit(self):
        tracks = body(10)
        xyz = tracks["posed_joints"].copy()
        low = dict(tracks, posed_joints=xyz)
        at = np.ones(10, dtype=bool)

        def fails(**kw):
            return any(text.endswith(back.FAILS) for text in back.grounded(low, SK, on_floor=at, **kw)[0])

        knee = SK.bone_order_names.index("LeftShin")
        xyz[:, knee, 1] = -.01
        self.assertFalse(fails())
        xyz[0:4, knee, 1] = xyz[5:9, knee, 1] = -.03
        self.assertFalse(fails())
        xyz[9, knee, 1] = -.03
        self.assertTrue(fails())
        self.assertFalse(fails(before=low))
        self.assertFalse(fails(fixed=True))
        at[6] = False
        self.assertFalse(fails())
        at[6] = True
        # A deeper warning elsewhere must not hide the reason for failure.
        xyz[:, SK.bone_order_names.index("LeftHand"), 1] = -.18
        self.assertTrue(fails(limit=1))
        # Identify the sustained contact, even if the knee was lower on a step.
        at[:4] = False
        xyz[0, knee, 1] = -.12
        lines, frames = back.grounded(low, SK, on_floor=at, limit=1)
        self.assertEqual(frames, [5])
        self.assertIn("frames 5 to 9", lines[0])


class StandTests(KeyTests):
    def test_who_stands_up_has_nearly_straight_knees(self):
        """Recorded people stand with the straighter knee bent by 5 degrees, and nobody here got below 16. A leg that the body passes over quickly keeps its bend."""
        def knee(height):
            stand = [dict(frame=f, support=["left-foot@ground", "right-foot@ground"], pelvis=dict(position=[0, height, 0])) for f in (0, 20)]
            x, (hip, mid, end) = self.author(poses=stand, frames=30, layers=dict(alive=0, upright=False))[2]["posed_joints"][10], solver.SIDES["left"]["leg"][:3]
            upper, lower = x[mid]-x[hip], x[end]-x[mid]
            return np.degrees(np.arccos(upper @ lower/np.linalg.norm(upper)/np.linalg.norm(lower)))
        self.assertLess(knee(1.008), 10.)
        self.assertAlmostEqual(knee(1.), 17.5, delta=1.)
        self.assertEqual([round(float(solver.straight(pace)[0]), 3) for pace in (0., .05, .5, 2.)], [.998, .998, .99, .99])
        with rules.by(63):
            self.assertGreater(knee(1.008), 16.)
            self.assertEqual(solver.straight(), (.99, .985))


if __name__ == "__main__":
    unittest.main()
